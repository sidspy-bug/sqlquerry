"""Module 6a: SQL Validation and Security via SQLGlot AST inspection + RBAC."""

from __future__ import annotations

import logging

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp

from backend.models.schemas import ValidationCheck, ValidationReport
from backend.services.schema_inspector import SchemaInspector

logger = logging.getLogger("queryai.sql_validator")

FORBIDDEN_EXPRESSION_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "Command",
    "Transaction",
    "Commit",
    "Rollback",
    "Pragma",
    "Attach",
    "Detach",
    "Set",
    "Grant",
    "Revoke",
    "LoadData",
    "Merge",
    "Cache",
    "Use",
)

FORBIDDEN_FUNCTIONS = {
    "load_extension",
    "fts3_tokenizer",
    "sqlite_compileoption_used",
    "sqlite_compileoption_get",
    "sqlite_source_id",
    "sqlite_version",
    "randomblob",
    "zeroblob",
    "sleep",
    "pg_sleep",
    "benchmark",
    "eval",
    "exec",
}

FORBIDDEN_SYSTEM_TABLES = {
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
    "sqlite_temp_schema",
    "sqlite_sequence",
}


class SQLValidator:
    """Performs AST parsing, read-only enforcement, schema checking, and RBAC validation."""

    def __init__(self, schema_inspector: SchemaInspector, max_result_rows: int = 500) -> None:
        self.inspector = schema_inspector
        self.max_result_rows = max_result_rows
        self._forbidden_types = tuple(
            getattr(exp, name)
            for name in FORBIDDEN_EXPRESSION_NAMES
            if hasattr(exp, name)
        )

    def validate(self, sql: str, role: str = "admin") -> ValidationReport:
        checks: list[ValidationCheck] = []
        errors: list[str] = []
        is_auth_error = False

        raw_sql = (sql or "").strip()
        if not raw_sql:
            return ValidationReport(
                passed=False,
                is_auth_error=False,
                statement_type="EMPTY",
                errors=["Generated SQL is empty."],
                checks=[ValidationCheck(name="Non-empty SQL", passed=False, detail="SQL string is empty.")],
            )

        # 1. Parse SQL with SQLGlot
        try:
            parsed_list = [stmt for stmt in sqlglot.parse(raw_sql, read="sqlite") if stmt is not None]
        except sqlglot_errors.ParseError as exc:
            return ValidationReport(
                passed=False,
                is_auth_error=False,
                statement_type="PARSE_ERROR",
                errors=[f"SQL syntax parse error: {exc}"],
                checks=[ValidationCheck(name="SQLGlot AST Parse", passed=False, detail=str(exc))],
            )

        if len(parsed_list) != 1:
            msg = f"Expected exactly 1 SQL statement, found {len(parsed_list)}."
            return ValidationReport(
                passed=False,
                is_auth_error=True,
                statement_type="MULTI_STATEMENT",
                errors=[msg],
                checks=[ValidationCheck(name="Single Statement Check", passed=False, detail=msg)],
            )

        checks.append(ValidationCheck(name="SQLGlot AST Parse", passed=True, detail="Parsed 1 AST statement."))
        ast = parsed_list[0]
        stmt_type = type(ast).__name__.upper()

        # 2. Statement Type Check (read-only SELECT / set-operations only)
        allowed_roots = tuple(
            t for t in (exp.Select, exp.Union, exp.Intersect, exp.Except) if t is not None
        )
        root_ok = isinstance(ast, allowed_roots)
        if not root_ok:
            msg = f"Disallowed SQL statement type '{stmt_type}'. Only read-only SELECT queries are permitted."
            errors.append(msg)
            is_auth_error = True
        checks.append(
            ValidationCheck(
                name="Statement Type Check",
                passed=root_ok,
                detail=f"Root AST node: {stmt_type}",
            )
        )

        # 3. Walk AST for any embedded DML/DDL/Command nodes or dangerous functions
        forbidden_hits: list[str] = []
        bad_func_hits: list[str] = []
        for node in ast.walk():
            if self._forbidden_types and isinstance(node, self._forbidden_types):
                forbidden_hits.append(type(node).__name__)
            if isinstance(node, exp.Anonymous):
                fn_name = (node.name or "").lower()
                if fn_name in FORBIDDEN_FUNCTIONS:
                    bad_func_hits.append(fn_name)
            elif isinstance(node, exp.Func):
                fn_name = (node.sql_name() or "").lower()
                if fn_name in FORBIDDEN_FUNCTIONS:
                    bad_func_hits.append(fn_name)

        ast_safe = not forbidden_hits and not bad_func_hits
        if forbidden_hits:
            errors.append(f"Forbidden AST operations detected: {', '.join(sorted(set(forbidden_hits)))}")
            is_auth_error = True
        if bad_func_hits:
            errors.append(f"Blocked unsafe SQL functions: {', '.join(sorted(set(bad_func_hits)))}")
            is_auth_error = True
        checks.append(
            ValidationCheck(
                name="AST Security & Function Check",
                passed=ast_safe,
                detail="No DML/DDL nodes or dangerous functions found." if ast_safe else "; ".join(errors),
            )
        )

        # 4. Schema Reference & RBAC Authorization Check
        all_tables_map = {k.lower(): v for k, v in self.inspector.get_all_table_column_map().items()}
        auth_tables_map = {k.lower(): v for k, v in self.inspector.get_table_column_map(role=role).items()}

        cte_names = {
            cte.alias_or_name.lower()
            for cte in ast.find_all(exp.CTE)
            if cte.alias_or_name
        }

        referenced_tables: list[str] = []
        alias_to_table: dict[str, str] = {}
        schema_errors: list[str] = []
        auth_errors: list[str] = []

        for tbl_node in ast.find_all(exp.Table):
            t_name = (tbl_node.name or "").lower()
            if not t_name:
                continue
            if t_name in cte_names:
                alias = (tbl_node.alias_or_name or t_name).lower()
                alias_to_table[alias] = t_name
                continue
            if t_name in FORBIDDEN_SYSTEM_TABLES or t_name.startswith("sqlite_") or t_name.startswith("pragma_"):
                auth_errors.append(f"Access to system table '{t_name}' is prohibited.")
                is_auth_error = True
                continue
            if t_name not in all_tables_map:
                schema_errors.append(f"Unknown table '{t_name}' does not exist in the database schema.")
                continue
            if t_name not in auth_tables_map:
                auth_errors.append(
                    f"RBAC denied: role '{role}' is not authorized to query table '{t_name}'."
                )
                is_auth_error = True
                continue
            if t_name not in referenced_tables:
                referenced_tables.append(t_name)
            alias = (tbl_node.alias_or_name or t_name).lower()
            alias_to_table[alias] = t_name
            alias_to_table[t_name] = t_name

        # Collect SELECT aliases and CTE output projections so ORDER BY / HAVING / CTE refs are allowed
        select_aliases: set[str] = set()
        for alias_node in ast.find_all(exp.Alias):
            if alias_node.alias:
                select_aliases.add(alias_node.alias.lower())

        # Check column references against known authorized columns
        authorized_cols_union: set[str] = set()
        for t_name in referenced_tables:
            authorized_cols_union |= {c.lower() for c in auth_tables_map.get(t_name, set())}

        for col_node in ast.find_all(exp.Column):
            col_name = (col_node.name or "").lower()
            if not col_name or col_name == "*":
                continue
            qualifier = (col_node.table or "").lower()
            if qualifier:
                resolved_tbl = alias_to_table.get(qualifier)
                if resolved_tbl and resolved_tbl in auth_tables_map:
                    valid_cols = {c.lower() for c in auth_tables_map[resolved_tbl]}
                    if col_name not in valid_cols:
                        schema_errors.append(
                            f"Unknown column '{col_node.table}.{col_node.name}' on table '{resolved_tbl}'."
                        )
            else:
                if (
                    referenced_tables
                    and col_name not in authorized_cols_union
                    and col_name not in select_aliases
                ):
                    schema_errors.append(
                        f"Unknown column '{col_node.name}' in tables [{', '.join(referenced_tables)}]."
                    )

        errors.extend(auth_errors)
        errors.extend(schema_errors)

        checks.append(
            ValidationCheck(
                name="Schema Reference Check",
                passed=len(schema_errors) == 0,
                detail="All referenced tables and columns exist in schema."
                if not schema_errors
                else "; ".join(schema_errors),
            )
        )
        checks.append(
            ValidationCheck(
                name="RBAC Authorization Check",
                passed=len(auth_errors) == 0,
                detail=f"Role '{role}' authorized for [{', '.join(referenced_tables) or 'none'}]."
                if not auth_errors
                else "; ".join(auth_errors),
            )
        )

        passed = len(errors) == 0
        sanitized_sql = raw_sql
        if passed and isinstance(ast, exp.Select) and ast.args.get("limit") is None:
            sanitized_sql = ast.limit(self.max_result_rows).sql(dialect="sqlite")
        elif passed:
            sanitized_sql = ast.sql(dialect="sqlite")

        return ValidationReport(
            passed=passed,
            is_auth_error=is_auth_error,
            statement_type=stmt_type,
            referenced_tables=referenced_tables,
            sanitized_sql=sanitized_sql if passed else "",
            errors=errors,
            checks=checks,
        )
