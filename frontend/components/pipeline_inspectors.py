"""Pipeline Inspectors: RAG, Schema Linking, Prompt, SQL Editor, Validation & Self-Correction."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.models.schemas import QueryResponse


def render_rag_inspector(resp: QueryResponse) -> None:
    if not resp.rag_context:
        st.info("RAG retrieval is disabled in `baseline` mode.")
        return

    rag = resp.rag_context
    st.caption(
        f"Embedding backend: `{rag.embedding_backend}` ({rag.embedding_dimension}-dim cosine similarity via FAISS)"
    )
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Retrieved Schema Metadata (Top-K)")
        if rag.schema_hits:
            df_s = pd.DataFrame(
                [{"Table": h.table, "Similarity": h.score} for h in rag.schema_hits]
            )
            fig = px.bar(
                df_s,
                x="Similarity",
                y="Table",
                orientation="h",
                range_x=[0, 1],
                title="Schema RAG Similarity Scores",
            )
            fig.update_layout(height=240, margin={"l": 10, "r": 10, "t": 35, "b": 10})
            st.plotly_chart(fig, use_container_width=True)
            for hit in rag.schema_hits:
                with st.expander(f"`{hit.table}` (score: {hit.score:.4f})"):
                    st.code(hit.document, language="text")
        else:
            st.write("No schema hits retrieved.")

    with col2:
        st.markdown("#### Retrieved Few-Shot SQL Examples")
        if rag.example_hits:
            for ex in rag.example_hits:
                with st.expander(f"{ex.id} · score={ex.score:.4f} · {ex.question}"):
                    st.caption(f"Tables: {', '.join(ex.tables)} | Category: {ex.category}")
                    st.code(ex.sql, language="sql")
        else:
            st.write("No few-shot examples retrieved.")


def render_schema_linking_inspector(resp: QueryResponse) -> None:
    if not resp.schema_linking:
        st.info("Schema Linking is disabled in `baseline` mode.")
        return

    linking = resp.schema_linking
    st.markdown(f"**Linked Tables (after FK expansion):** `{', '.join(linking.linked_tables) or 'None'}`")
    if linking.links:
        df_links = pd.DataFrame(
            [
                {
                    "NL Mention": lk.mention,
                    "Entity Type": lk.entity_type,
                    "Database Target": lk.target,
                    "Match Strategy": lk.match_type,
                    "Confidence": lk.confidence,
                    "Detail": lk.detail,
                }
                for lk in linking.links
            ]
        )
        st.dataframe(df_links, use_container_width=True, hide_index=True)

    if linking.join_paths:
        st.markdown("**Discovered Foreign-Key Join Paths:**")
        for jp in linking.join_paths:
            st.code(jp.condition, language="sql")


def render_prompt_inspector(resp: QueryResponse) -> None:
    st.caption(
        f"Provider: `{resp.llm_provider}` | Model: `{resp.llm_model}` | "
        f"Fallback: `{resp.is_fallback_llm}` | Tokens: {resp.token_usage.total_tokens} "
        f"(prompt={resp.token_usage.prompt_tokens}, completion={resp.token_usage.completion_tokens})"
    )
    st.code(resp.prompt_used, language="text")


def render_sql_and_validation_inspector(
    resp: QueryResponse,
    on_validate_and_run: Callable[[str], dict],
) -> None:
    col_sql, col_val = st.columns([1.2, 1.0])

    with col_sql:
        st.markdown("#### Generated SQL & Interactive Editor")
        if resp.explanation:
            st.info(resp.explanation)
        st.code(resp.generated_sql or "-- No SQL generated", language="sql")

        edited_sql = st.text_area(
            "Edit SQL & test AST validation + read-only execution:",
            value=resp.generated_sql,
            height=110,
            key="sql_editor_box",
        )
        if st.button("Validate & Run Edited SQL", key="run_edited_sql_btn"):
            manual_res = on_validate_and_run(edited_sql)
            st.session_state.manual_sql_result = manual_res

        if "manual_sql_result" in st.session_state and st.session_state.manual_sql_result:
            mres = st.session_state.manual_sql_result
            if mres["status"] == "success":
                st.success(f"Manual SQL succeeded ({mres['row_count']} rows, {mres.get('execution_time_ms', 0)} ms)")
                if mres["results"]:
                    st.dataframe(pd.DataFrame(mres["results"]), use_container_width=True, hide_index=True)
            else:
                st.error(f"Manual SQL {mres['status']}: {mres.get('error')}")

    with col_val:
        st.markdown("#### SQLGlot AST & Security Validation")
        val = resp.validation
        if val:
            if val.passed:
                st.success(f"Validation Passed · Root AST: `{val.statement_type}`")
            elif val.is_auth_error:
                st.error(f"Security / RBAC Blocked · Root AST: `{val.statement_type}`")
            else:
                st.warning(f"Validation Failed · Root AST: `{val.statement_type}`")

            checks_df = pd.DataFrame(
                [
                    {
                        "Check": c.name,
                        "Status": "✅ Pass" if c.passed else "❌ Fail",
                        "Detail": c.detail,
                    }
                    for c in val.checks
                ]
            )
            st.dataframe(checks_df, use_container_width=True, hide_index=True)

    if resp.correction_trace:
        st.markdown("#### Bounded Self-Correction Trace")
        trace_df = pd.DataFrame(
            [
                {
                    "Attempt": t.attempt,
                    "AST Valid": "✅" if t.validation_passed else "❌",
                    "DB Executed": "✅" if t.execution_passed else "❌",
                    "SQL": t.generated_sql,
                    "Feedback / Error": t.error or "None",
                }
                for t in resp.correction_trace
            ]
        )
        st.dataframe(trace_df, use_container_width=True, hide_index=True)
