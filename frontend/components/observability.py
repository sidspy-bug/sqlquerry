"""Observability Dashboard & Comparative Evaluation View."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.models.schemas import (
    EvaluationResponse,
    HistoryEntry,
    MetricsSummary,
    QueryResponse,
)


def render_observability_dashboard(
    last_response: QueryResponse | None,
    metrics: MetricsSummary,
    history: list[HistoryEntry],
) -> None:
    st.subheader("Pipeline Observability & Performance Monitor")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Queries", metrics.total_queries)
    k2.metric("Success / Blocked", f"{metrics.successful_queries} / {metrics.blocked_queries}")
    k3.metric("Avg Latency (ms)", f"{metrics.avg_total_ms:.1f}")
    k4.metric("Total Tokens", metrics.total_tokens)
    k5.metric("Correction Rate", f"{metrics.correction_success_rate:.1f}%")

    if last_response:
        st.markdown("#### Latest Query Latency Breakdown (ms)")
        lat = last_response.latency
        lat_df = pd.DataFrame(
            [
                {"Stage": "Embedding", "Latency (ms)": lat.embedding_ms},
                {"Stage": "RAG Retrieval", "Latency (ms)": lat.retrieval_ms},
                {"Stage": "Schema Linking", "Latency (ms)": lat.linking_ms},
                {"Stage": "LLM Inference", "Latency (ms)": lat.llm_ms},
                {"Stage": "AST Validation", "Latency (ms)": lat.validation_ms},
                {"Stage": "DB Execution", "Latency (ms)": lat.execution_ms},
            ]
        )
        fig = px.bar(
            lat_df,
            x="Stage",
            y="Latency (ms)",
            color="Stage",
            text_auto=".2f",
            title=f"Total End-to-End: {lat.total_ms:.2f} ms",
        )
        fig.update_layout(showlegend=False, height=300, margin={"l": 20, "r": 20, "t": 40, "b": 20})
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Recent Execution History")
    if history:
        hist_df = pd.DataFrame([h.model_dump() for h in history])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.info("No queries executed in this session yet.")


def render_evaluation_dashboard(
    run_eval_fn: Callable[[], EvaluationResponse],
) -> None:
    st.subheader("Research Evaluation Mode: Baseline vs. RAG vs. RAG + Self-Correction")
    st.write(
        "Evaluates `knowledge_base/eval_dataset.json` independently across all three architectural configurations."
    )

    if st.button("Run Comparative Benchmark", type="primary", key="run_eval_btn"):
        with st.spinner("Running benchmark across Baseline LLM, LLM+RAG, and LLM+RAG+Self-Correction..."):
            st.session_state.eval_result = run_eval_fn()

    eval_res: EvaluationResponse | None = st.session_state.get("eval_result")
    if not eval_res:
        st.info("Click **Run Comparative Benchmark** to measure Execution Accuracy, Exact Match, Recall@K, Correction Rate, and Security Rejection Rate.")
        return

    df_modes = pd.DataFrame([r.model_dump() for r in eval_res.results])
    st.dataframe(df_modes, use_container_width=True, hide_index=True)

    melted = df_modes.melt(
        id_vars=["mode"],
        value_vars=[
            "execution_accuracy",
            "exact_match_accuracy",
            "valid_sql_rate",
            "recall_at_k",
            "correction_success_rate",
            "security_rejection_rate",
        ],
        var_name="Metric",
        value_name="Score (%)",
    )
    fig = px.bar(
        melted,
        x="Metric",
        y="Score (%)",
        color="mode",
        barmode="group",
        range_y=[0, 105],
        title="Architectural Ablation Comparison",
    )
    fig.update_layout(height=380, margin={"l": 20, "r": 20, "t": 45, "b": 20})
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Per-Case Evaluation Details"):
        st.dataframe(pd.DataFrame(eval_res.details), use_container_width=True, hide_index=True)
