"""Module 6b: Read-Only Database Query Executor with authorizer, timeout, and row limits."""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

logger = logging.getLogger("queryai.query_executor")

SQLITE_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}

BLOCKED_SQLITE_FUNCTIONS = {
    "load_extension",
    "fts3_tokenizer",
    "sqlite_compileoption_used",
    "sqlite_compileoption_get",
    "sqlite_source_id",
    "sqlite_version",
    "randomblob",
    "zeroblob",
}


@dataclass
class ExecutionResult:
    success: bool
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    execution_time_ms: float = 0.0
    error: str | None = None


class QueryExecutor:
    """Executes validated read-only SQL queries with database-level read-only enforcement."""

    def __init__(
        self,
        database_url: str,
        max_result_rows: int = 500,
        timeout_seconds: int = 5,
    ) -> None:
        self.database_url = database_url
        self.max_result_rows = max_result_rows
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _sqlite_authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        trigger_name: str | None,
    ) -> int:
        if action not in SQLITE_ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and arg1 and arg1.lower().startswith("sqlite_"):
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() in BLOCKED_SQLITE_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def execute_readonly(self, sql: str) -> ExecutionResult:
        t0 = time.perf_counter()
        if self.database_url.startswith("sqlite:///"):
            return self._execute_sqlite_readonly(sql, t0)
        return self._execute_sqlalchemy_readonly(sql, t0)

    def _execute_sqlite_readonly(self, sql: str, start_time: float) -> ExecutionResult:
        raw_path = self.database_url.replace("sqlite:///", "", 1)
        db_path = Path(raw_path).resolve()
        if not db_path.exists():
            return ExecutionResult(
                success=False,
                execution_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                error="Database file does not exist.",
            )

        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = None
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=float(self.timeout_seconds))
            deadline = time.monotonic() + float(self.timeout_seconds)

            def _progress() -> int:
                return 1 if time.monotonic() > deadline else 0

            conn.set_progress_handler(_progress, 5000)
            conn.set_authorizer(self._sqlite_authorizer)

            cursor = conn.cursor()
            cursor.execute(sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchmany(self.max_result_rows)
            rows = [dict(zip(columns, row)) for row in fetched]
            elapsed = round((time.perf_counter() - start_time) * 1000, 2)
            return ExecutionResult(
                success=True,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                execution_time_ms=elapsed,
            )
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                msg = f"Query exceeded {self.timeout_seconds}s execution timeout."
            return ExecutionResult(
                success=False,
                execution_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                error=self._sanitize_error(msg),
            )
        except sqlite3.DatabaseError as exc:
            return ExecutionResult(
                success=False,
                execution_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                error=self._sanitize_error(str(exc)),
            )
        finally:
            if conn is not None:
                conn.close()

    def _execute_sqlalchemy_readonly(self, sql: str, start_time: float) -> ExecutionResult:
        engine = create_engine(self.database_url, future=True)
        try:
            with engine.connect() as conn:
                if engine.dialect.name == "postgresql":
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                    conn.execute(
                        text(f"SET LOCAL statement_timeout = '{int(self.timeout_seconds * 1000)}ms'")
                    )
                res = conn.execute(text(sql))
                columns = list(res.keys())
                fetched = res.fetchmany(self.max_result_rows)
                rows = [dict(zip(columns, row)) for row in fetched]
            return ExecutionResult(
                success=True,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                execution_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
        except Exception as exc:
            return ExecutionResult(
                success=False,
                execution_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
                error=self._sanitize_error(str(exc)),
            )
        finally:
            engine.dispose()

    @staticmethod
    def _sanitize_error(message: str) -> str:
        """Strip internal file paths or stack noise before surfacing errors to LLM or client."""
        clean = message.strip().splitlines()[0] if message else "Database execution error."
        return clean[:300]
