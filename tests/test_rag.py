"""Tests for Embedding Engine, Dual FAISS RAG Engine, and Schema Linking."""

from __future__ import annotations

import numpy as np

from backend.services.orchestrator import QueryOrchestrator


def test_embedding_dimension_and_l2_normalization(orchestrator: QueryOrchestrator) -> None:
    vecs = orchestrator.embedding_engine.encode(
        ["Find top students in CSE", "Show pending fees by department"]
    )
    assert vecs.shape == (2, 384)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_schema_and_fewshot_rag_retrieval(orchestrator: QueryOrchestrator) -> None:
    ctx = orchestrator.rag_engine.retrieve(
        question="Find the top five students in CSE by CGPA",
        role="admin",
        schema_top_k=4,
        examples_top_k=3,
    )
    retrieved_tables = {h.table for h in ctx.schema_hits}
    assert "students" in retrieved_tables
    assert "departments" in retrieved_tables
    assert len(ctx.example_hits) == 3
    assert any("cgpa" in ex.sql.lower() for ex in ctx.example_hits)


def test_rag_respects_rbac_filtering(orchestrator: QueryOrchestrator) -> None:
    ctx_faculty = orchestrator.rag_engine.retrieve(
        question="Which students have pending or overdue fees?",
        role="faculty",
        schema_top_k=7,
        examples_top_k=5,
    )
    assert all(h.table != "fees" for h in ctx_faculty.schema_hits)
    assert all("fees" not in ex.tables for ex in ctx_faculty.example_hits)

    ctx_guest = orchestrator.rag_engine.retrieve(
        question="List all students and their enrollments",
        role="guest",
        schema_top_k=7,
        examples_top_k=5,
    )
    guest_tables = {h.table for h in ctx_guest.schema_hits}
    assert guest_tables.issubset({"departments", "courses", "faculty"})


def test_schema_linker_value_match_and_fk_expansion(orchestrator: QueryOrchestrator) -> None:
    question = "Calculate total pending fees for CSE students"
    rag_ctx = orchestrator.rag_engine.retrieve(question=question, role="admin", schema_top_k=3)
    linking = orchestrator.schema_linker.link(question=question, rag_context=rag_ctx, role="admin")

    assert "departments" in linking.linked_tables
    assert "fees" in linking.linked_tables
    assert "students" in linking.linked_tables  # FK bridge between departments and fees
    assert len(linking.join_paths) >= 1
    assert any(lk.match_type == "value" and "CSE" in lk.target for lk in linking.links)
