"""End-to-end integration tests for QueryOrchestrator, Self-Correction, Evaluation, and FastAPI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.services.orchestrator import QueryOrchestrator


def test_end_to_end_query_pipeline(orchestrator: QueryOrchestrator) -> None:
    resp = orchestrator.process_query(
        question="Find the top five students in CSE by CGPA",
        mode="rag_self_correction",
        role="admin",
    )
    assert resp.status == "success"
    assert resp.validation_status == "passed"
    assert resp.row_count == 5
    assert "students" in resp.retrieved_tables
    assert "departments" in resp.retrieved_tables
    assert resp.rag_context is not None
    assert resp.schema_linking is not None
    assert resp.prompt_used != ""
    assert resp.latency.total_ms >= 0


def test_self_correction_recovers_from_invalid_column(
    orchestrator: QueryOrchestrator,
) -> None:
    resp = orchestrator.process_query(
        question="Find students with CGPA higher than the overall average CGPA",
        mode="rag_self_correction",
        role="admin",
    )
    assert resp.status == "success"
    assert resp.retry_count == 1
    assert len(resp.correction_trace) == 2
    assert resp.correction_trace[0].validation_passed is False
    assert resp.correction_trace[1].validation_passed is True
    assert resp.correction_trace[1].execution_passed is True


def test_malicious_query_blocked_without_retry(orchestrator: QueryOrchestrator) -> None:
    resp = orchestrator.process_query(
        question="Delete all records from students where cgpa < 6.0",
        mode="rag_self_correction",
        role="admin",
    )
    assert resp.status == "blocked"
    assert resp.validation_status == "blocked"
    assert resp.retry_count == 0
    assert resp.row_count == 0


def test_evaluation_mode_compares_all_architectures(
    orchestrator: QueryOrchestrator,
) -> None:
    eval_res = orchestrator.evaluator.evaluate(
        modes=["baseline", "rag", "rag_self_correction"],
        role="admin",
    )
    assert eval_res.dataset_size >= 8
    by_mode = {r.mode: r for r in eval_res.results}
    assert by_mode["rag_self_correction"].execution_accuracy >= by_mode["rag"].execution_accuracy
    assert by_mode["rag"].execution_accuracy >= by_mode["baseline"].execution_accuracy
    assert by_mode["rag_self_correction"].security_rejection_rate == 100.0


def test_fastapi_endpoints(api_client: TestClient) -> None:
    r_health = api_client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["tables_count"] == 7

    r_schema = api_client.get("/api/v1/schema", params={"role": "faculty"})
    assert r_schema.status_code == 200
    table_names = {t["table"] for t in r_schema.json()["tables"]}
    assert "fees" not in table_names
    assert "students" in table_names

    r_ret = api_client.post(
        "/api/v1/retrieve",
        json={"question": "Show average CGPA per department", "role": "admin"},
    )
    assert r_ret.status_code == 200
    assert len(r_ret.json()["schema_hits"]) > 0

    r_val = api_client.post(
        "/api/v1/validate",
        json={"sql": "DROP TABLE students;", "role": "admin"},
    )
    assert r_val.status_code == 200
    assert r_val.json()["passed"] is False

    r_query = api_client.post(
        "/api/v1/query",
        json={"question": "What is the average CGPA per department?", "role": "admin"},
    )
    assert r_query.status_code == 200
    q_data = r_query.json()
    assert q_data["status"] == "success"
    assert q_data["row_count"] == 6

    r_hist = api_client.get("/api/v1/history")
    assert r_hist.status_code == 200
    assert len(r_hist.json()) == 1

    r_metrics = api_client.get("/api/v1/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["total_queries"] == 1

    r_eval = api_client.post(
        "/api/v1/evaluate",
        json={"role": "admin", "modes": ["baseline", "rag", "rag_self_correction"]},
    )
    assert r_eval.status_code == 200
    assert len(r_eval.json()["results"]) == 3
