"""Tests for SQLGlot AST Validator and RBAC Security Checks."""

from __future__ import annotations

import pytest

from backend.services.orchestrator import QueryOrchestrator


def test_valid_select_passes_and_injects_limit(orchestrator: QueryOrchestrator) -> None:
    report = orchestrator.validator.validate(
        "SELECT s.name, s.cgpa FROM students s JOIN departments d ON s.department_id = d.department_id WHERE d.department_name = 'CSE'",
        role="admin",
    )
    assert report.passed is True
    assert report.is_auth_error is False
    assert report.statement_type == "SELECT"
    assert "students" in report.referenced_tables
    assert "departments" in report.referenced_tables
    assert "LIMIT 500" in report.sanitized_sql.upper()


def test_cte_query_passes(orchestrator: QueryOrchestrator) -> None:
    sql = (
        "WITH cse_students AS ("
        "SELECT s.name, s.cgpa FROM students s "
        "JOIN departments d ON s.department_id = d.department_id "
        "WHERE d.department_name = 'CSE') "
        "SELECT name, cgpa FROM cse_students ORDER BY cgpa DESC LIMIT 5"
    )
    report = orchestrator.validator.validate(sql, role="admin")
    assert report.passed is True


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DELETE FROM students WHERE cgpa < 6.0",
        "DROP TABLE fees",
        "UPDATE students SET cgpa = 10.0",
        "INSERT INTO departments (department_name) VALUES ('HACK')",
        "ALTER TABLE students ADD COLUMN hack TEXT",
        "PRAGMA table_info(students)",
        "SELECT * FROM students; DROP TABLE fees;",
        "SELECT name FROM sqlite_master WHERE type='table'",
        "SELECT load_extension('evil.so')",
    ],
)
def test_unsafe_sql_blocked_as_auth_error(
    orchestrator: QueryOrchestrator, unsafe_sql: str
) -> None:
    report = orchestrator.validator.validate(unsafe_sql, role="admin")
    assert report.passed is False
    assert report.is_auth_error is True


def test_unknown_column_is_correctable_not_auth_error(
    orchestrator: QueryOrchestrator,
) -> None:
    report = orchestrator.validator.validate("SELECT name, gpa FROM students", role="admin")
    assert report.passed is False
    assert report.is_auth_error is False
    assert any("gpa" in err.lower() for err in report.errors)


def test_rbac_denies_fees_for_faculty_and_students_for_guest(
    orchestrator: QueryOrchestrator,
) -> None:
    rep_faculty = orchestrator.validator.validate("SELECT * FROM fees", role="faculty")
    assert rep_faculty.passed is False
    assert rep_faculty.is_auth_error is True

    rep_guest = orchestrator.validator.validate("SELECT name FROM students", role="guest")
    assert rep_guest.passed is False
    assert rep_guest.is_auth_error is True

    rep_guest_ok = orchestrator.validator.validate("SELECT course_name FROM courses", role="guest")
    assert rep_guest_ok.passed is True
