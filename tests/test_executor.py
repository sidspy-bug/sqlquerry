"""Tests for Read-Only Database Executor."""

from __future__ import annotations

from backend.services.orchestrator import QueryOrchestrator


def test_readonly_select_executes_successfully(orchestrator: QueryOrchestrator) -> None:
    res = orchestrator.executor.execute_readonly(
        "SELECT department_name FROM departments ORDER BY department_name"
    )
    assert res.success is True
    assert res.columns == ["department_name"]
    assert res.row_count == 6
    assert any(r["department_name"] == "CSE" for r in res.rows)


def test_direct_executor_blocks_mutations_at_database_layer(
    orchestrator: QueryOrchestrator,
) -> None:
    res_del = orchestrator.executor.execute_readonly("DELETE FROM students")
    assert res_del.success is False
    assert res_del.error is not None

    res_pragma = orchestrator.executor.execute_readonly("PRAGMA table_info(students)")
    assert res_pragma.success is False


def test_executor_respects_row_limit(orchestrator: QueryOrchestrator) -> None:
    orchestrator.executor.max_result_rows = 5
    res = orchestrator.executor.execute_readonly("SELECT student_id, name FROM students")
    assert res.success is True
    assert res.row_count == 5


def test_executor_sanitizes_sql_errors(orchestrator: QueryOrchestrator) -> None:
    res = orchestrator.executor.execute_readonly("SELECT nonexistent_col FROM students")
    assert res.success is False
    assert res.error is not None
    assert "nonexistent_col" in res.error.lower()
