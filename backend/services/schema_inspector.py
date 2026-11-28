"""Module 1: Database Schema Intelligence via SQLAlchemy introspection and business metadata."""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from backend.models.schemas import (
    ColumnInfo,
    ForeignKeyInfo,
    JoinPath,
    SchemaResponse,
    TableSchema,
)

logger = logging.getLogger("queryai.schema_inspector")


class SchemaInspector:
    """Extracts live relational metadata, business terminology, and RBAC-filtered views."""

    def __init__(self, database_url: str, metadata_path: Path | str) -> None:
        self.database_url = database_url
        self.metadata_path = Path(metadata_path)
        self.engine: Engine = create_engine(database_url, future=True)
        self.dialect = self.engine.dialect.name
        self._business_meta = self._load_business_metadata()

    def _load_business_metadata(self) -> dict[str, Any]:
        if not self.metadata_path.exists():
            logger.warning("Schema metadata file not found at %s", self.metadata_path)
            return {"tables": {}}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def is_role_authorized(self, table_name: str, role: str) -> bool:
        """Check whether the given RBAC role is allowed to access table_name."""
        table_meta = self._business_meta.get("tables", {}).get(table_name)
        if not table_meta:
            return role == "admin"
        allowed = table_meta.get("allowed_roles", ["admin"])
        return role in allowed

    def get_authorized_tables(self, role: str = "admin") -> list[str]:
        inspector = inspect(self.engine)
        all_tables = sorted(inspector.get_table_names())
        return [t for t in all_tables if self.is_role_authorized(t, role)]

    def get_all_table_names(self) -> list[str]:
        inspector = inspect(self.engine)
        return sorted(inspector.get_table_names())

    def _fetch_sample_values(self, table_name: str, col_name: str, limit: int = 6) -> list[Any]:
        """Fetch distinct non-sensitive sample values safely."""
        try:
            stmt = text(
                f'SELECT DISTINCT "{col_name}" FROM "{table_name}" '
                f'WHERE "{col_name}" IS NOT NULL LIMIT :lim'
            )
            with self.engine.connect() as conn:
                rows = conn.execute(stmt, {"lim": limit}).fetchall()
            return [r[0] for r in rows]
        except Exception as exc:
            logger.debug("Sample fetch skipped for %s.%s: %s", table_name, col_name, exc)
            return []

    def get_schema(self, role: str = "admin", include_samples: bool = True) -> SchemaResponse:
        """Introspect database schema and merge business metadata + authorized sample values."""
        inspector = inspect(self.engine)
        meta_tables = self._business_meta.get("tables", {})
        tables: list[TableSchema] = []

        for table_name in sorted(inspector.get_table_names()):
            if not self.is_role_authorized(table_name, role):
                continue

            t_meta = meta_tables.get(table_name, {})
            col_meta_map = t_meta.get("columns", {})
            pk_constraint = inspector.get_pk_constraint(table_name) or {}
            pk_cols = set(pk_constraint.get("constrained_columns") or [])

            columns: list[ColumnInfo] = []
            for col in inspector.get_columns(table_name):
                c_name = col["name"]
                c_meta = col_meta_map.get(c_name, {})
                samples: list[Any] = []
                if include_samples and c_meta.get("sample_authorized", False):
                    samples = self._fetch_sample_values(table_name, c_name)

                columns.append(
                    ColumnInfo(
                        name=c_name,
                        data_type=str(col["type"]),
                        nullable=bool(col.get("nullable", True)),
                        primary_key=c_name in pk_cols,
                        description=c_meta.get("description", ""),
                        synonyms=c_meta.get("synonyms", []),
                        sample_values=samples,
                    )
                )

            fks: list[ForeignKeyInfo] = []
            for fk in inspector.get_foreign_keys(table_name):
                constrained = fk.get("constrained_columns") or []
                referred_table = fk.get("referred_table") or ""
                referred_cols = fk.get("referred_columns") or []
                if constrained and referred_table and referred_cols:
                    if self.is_role_authorized(referred_table, role):
                        fks.append(
                            ForeignKeyInfo(
                                column=constrained[0],
                                referred_table=referred_table,
                                referred_column=referred_cols[0],
                            )
                        )

            tables.append(
                TableSchema(
                    table=table_name,
                    description=t_meta.get("description", ""),
                    synonyms=t_meta.get("synonyms", []),
                    allowed_roles=t_meta.get("allowed_roles", ["admin"]),
                    sensitive=bool(t_meta.get("sensitive", False)),
                    columns=columns,
                    foreign_keys=fks,
                )
            )

        return SchemaResponse(
            dialect=self.dialect,
            role=role,
            table_count=len(tables),
            tables=tables,
        )

    def get_table_column_map(self, role: str = "admin") -> dict[str, set[str]]:
        schema = self.get_schema(role=role, include_samples=False)
        return {t.table: {c.name for c in t.columns} for t in schema.tables}

    def get_all_table_column_map(self) -> dict[str, set[str]]:
        inspector = inspect(self.engine)
        return {
            t: {c["name"] for c in inspector.get_columns(t)}
            for t in inspector.get_table_names()
        }

    def get_fk_edges(self, role: str = "admin") -> list[JoinPath]:
        schema = self.get_schema(role=role, include_samples=False)
        edges: list[JoinPath] = []
        for t in schema.tables:
            for fk in t.foreign_keys:
                edges.append(
                    JoinPath(
                        left_table=t.table,
                        left_column=fk.column,
                        right_table=fk.referred_table,
                        right_column=fk.referred_column,
                    )
                )
        return edges

    def find_join_paths(self, tables: list[str], role: str = "admin") -> tuple[list[str], list[JoinPath]]:
        """Expand intermediate FK tables via BFS so multi-table queries have connected join paths."""
        if len(tables) <= 1:
            return list(tables), []

        edges = self.get_fk_edges(role=role)
        adjacency: dict[str, list[tuple[str, JoinPath]]] = {}
        for edge in edges:
            adjacency.setdefault(edge.left_table, []).append((edge.right_table, edge))
            rev = JoinPath(
                left_table=edge.right_table,
                left_column=edge.right_column,
                right_table=edge.left_table,
                right_column=edge.left_column,
            )
            adjacency.setdefault(edge.right_table, []).append((edge.left_table, rev))

        expanded_tables = list(dict.fromkeys(tables))
        collected_joins: dict[tuple[str, str, str, str], JoinPath] = {}

        anchor = expanded_tables[0]
        for target in expanded_tables[1:]:
            if anchor == target:
                continue
            queue: deque[tuple[str, list[JoinPath]]] = deque([(anchor, [])])
            visited = {anchor}
            found_path: list[JoinPath] = []
            while queue:
                curr, path = queue.popleft()
                if curr == target:
                    found_path = path
                    break
                for nxt, edge in adjacency.get(curr, []):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, path + [edge]))
            for jp in found_path:
                if jp.left_table not in expanded_tables:
                    expanded_tables.append(jp.left_table)
                if jp.right_table not in expanded_tables:
                    expanded_tables.append(jp.right_table)
                key = tuple(sorted([(jp.left_table, jp.left_column), (jp.right_table, jp.right_column)]))
                flat_key = (key[0][0], key[0][1], key[1][0], key[1][1])
                collected_joins[flat_key] = jp

        return expanded_tables, list(collected_joins.values())

    def format_table_document(self, table: TableSchema) -> str:
        """Render a rich text description of a table for semantic indexing and LLM context."""
        col_parts = []
        for c in table.columns:
            pk_flag = " [PK]" if c.primary_key else ""
            desc = f" — {c.description}" if c.description else ""
            samples = (
                f" (examples: {', '.join(repr(v) for v in c.sample_values[:5])})"
                if c.sample_values
                else ""
            )
            col_parts.append(f"  - {c.name} ({c.data_type}{pk_flag}){desc}{samples}")

        fk_parts = [
            f"  - {fk.column} -> {fk.referred_table}.{fk.referred_column}"
            for fk in table.foreign_keys
        ]
        synonyms_line = f"Synonyms: {', '.join(table.synonyms)}\n" if table.synonyms else ""
        fk_block = "Foreign Keys:\n" + "\n".join(fk_parts) if fk_parts else "Foreign Keys: None"
        return (
            f"Table: {table.table}\n"
            f"Description: {table.description}\n"
            f"{synonyms_line}"
            f"Columns:\n" + "\n".join(col_parts) + "\n" + fk_block
        )
