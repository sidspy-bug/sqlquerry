"""QueryAI Interactive Streamlit Frontend & Observability Dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import streamlit as st

# Ensure project root is importable when launched via `streamlit run frontend/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import get_settings
from backend.models.schemas import (
    EvaluationResponse,
    HealthResponse,
    HistoryEntry,
    MetricsSummary,
    PipelineMode,
    QueryResponse,
    SchemaResponse,
    UserRole,
)
from backend.services.orchestrator import QueryOrchestrator
from frontend.components.chat_input import render_query_input
from frontend.components.observability import (
    render_evaluation_dashboard,
    render_observability_dashboard,
)
from frontend.components.pipeline_inspectors import (
    render_prompt_inspector,
    render_rag_inspector,
    render_schema_linking_inspector,
    render_sql_and_validation_inspector,
)
from frontend.components.results_viz import render_results_and_charts
from frontend.components.schema_explorer import render_schema_explorer

st.set_page_config(
    page_title="QueryAI — Conversational Database Intelligence",
    page_icon="🧠",
    layout="wide",
)

# Sync Streamlit Cloud Secrets into environment variables before Settings() is loaded
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)) and _k not in os.environ:
            os.environ[_k] = str(_v)
except Exception:
    pass


@st.cache_resource
def get_local_orchestrator() -> QueryOrchestrator:
    return QueryOrchestrator(get_settings())


class _BackendBridge:
    """Supports both direct in-process modular monolith and FastAPI REST mode."""

    def __init__(self, use_api: bool, api_base_url: str) -> None:
        self.use_api = use_api
        self.api_base_url = api_base_url.rstrip("/")
        self.orch = None if use_api else get_local_orchestrator()

    def health(self) -> HealthResponse:
        if self.use_api:
            r = httpx.get(f"{self.api_base_url}/api/v1/health", timeout=10.0)
            r.raise_for_status()
            return HealthResponse(**r.json())
        assert self.orch is not None
        return self.orch.get_health()

    def schema(self, role: UserRole) -> SchemaResponse:
        if self.use_api:
            r = httpx.get(f"{self.api_base_url}/api/v1/schema", params={"role": role}, timeout=10.0)
            r.raise_for_status()
            return SchemaResponse(**r.json())
        assert self.orch is not None
        return self.orch.schema_inspector.get_schema(role=role, include_samples=True)

    def query(
        self,
        question: str,
        mode: PipelineMode,
        role: UserRole,
        schema_top_k: int,
        examples_top_k: int,
    ) -> QueryResponse:
        if self.use_api:
            r = httpx.post(
                f"{self.api_base_url}/api/v1/query",
                json={
                    "question": question,
                    "mode": mode,
                    "role": role,
                    "schema_top_k": schema_top_k,
                    "examples_top_k": examples_top_k,
                },
                timeout=45.0,
            )
            r.raise_for_status()
            return QueryResponse(**r.json())
        assert self.orch is not None
        return self.orch.process_query(
            question=question,
            mode=mode,
            role=role,
            schema_top_k=schema_top_k,
            examples_top_k=examples_top_k,
        )

    def execute_manual_sql(self, sql: str, role: UserRole) -> dict:
        if self.use_api:
            r = httpx.post(
                f"{self.api_base_url}/api/v1/execute",
                json={"sql": sql, "role": role},
                timeout=15.0,
            )
            r.raise_for_status()
            return r.json()
        assert self.orch is not None
        report = self.orch.validator.validate(sql=sql, role=role)
        if not report.passed:
            return {
                "status": "blocked" if report.is_auth_error else "error",
                "error": "; ".join(report.errors),
                "results": [],
                "row_count": 0,
            }
        res = self.orch.executor.execute_readonly(report.sanitized_sql)
        return {
            "status": "success" if res.success else "error",
            "error": res.error,
            "results": res.rows,
            "row_count": res.row_count,
            "execution_time_ms": res.execution_time_ms,
        }

    def metrics(self) -> MetricsSummary:
        if self.use_api:
            r = httpx.get(f"{self.api_base_url}/api/v1/metrics", timeout=10.0)
            r.raise_for_status()
            return MetricsSummary(**r.json())
        assert self.orch is not None
        return self.orch.get_metrics()

    def history(self) -> list[HistoryEntry]:
        if self.use_api:
            r = httpx.get(f"{self.api_base_url}/api/v1/history", timeout=10.0)
            r.raise_for_status()
            return [HistoryEntry(**item) for item in r.json()]
        assert self.orch is not None
        return self.orch.get_history()

    def evaluate(self, role: UserRole) -> EvaluationResponse:
        if self.use_api:
            r = httpx.post(
                f"{self.api_base_url}/api/v1/evaluate",
                json={"role": role, "modes": ["baseline", "rag", "rag_self_correction"]},
                timeout=120.0,
            )
            r.raise_for_status()
            return EvaluationResponse(**r.json())
        assert self.orch is not None
        return self.orch.evaluator.evaluate(
            modes=["baseline", "rag", "rag_self_correction"],
            role=role,
        )


def main() -> None:
    settings = get_settings()
    st.title("🧠 QueryAI — Conversational Database Intelligence")
    st.caption(
        "Context-aware Text-to-SQL with FAISS RAG · Schema Linking · SQLGlot AST Security · Execution-Guided Self-Correction"
    )

    with st.sidebar:
        st.header("Pipeline Configuration")
        conn_mode = st.radio(
            "Execution Architecture",
            options=["In-Process Monolith", "FastAPI REST API"],
            index=0,
        )
        use_api = conn_mode == "FastAPI REST API"
        api_url = st.text_input("FastAPI URL", value=settings.api_base_url) if use_api else settings.api_base_url

        mode: PipelineMode = st.selectbox(
            "Pipeline Mode",
            options=["rag_self_correction", "rag", "baseline"],
            format_func=lambda m: {
                "rag_self_correction": "LLM + RAG + Self-Correction",
                "rag": "LLM + RAG",
                "baseline": "Baseline LLM (No RAG)",
            }[m],
        )
        role: UserRole = st.selectbox(
            "RBAC Role",
            options=["admin", "analyst", "faculty", "guest"],
            help="Controls table authorization (`faculty` cannot query `fees`; `guest` can only query public catalog tables).",
        )
        schema_top_k = st.slider("Schema RAG Top-K", min_value=1, max_value=7, value=settings.schema_top_k)
        examples_top_k = st.slider("Few-Shot RAG Top-K", min_value=1, max_value=6, value=settings.examples_top_k)

        with st.expander("LLM Provider & API Key", expanded=False):
            provider_choices = ["nvidia", "groq", "openai", "gemini", "demo"]
            default_idx = provider_choices.index(settings.llm_provider) if settings.llm_provider in provider_choices else 0
            selected_provider = st.selectbox("Provider", options=provider_choices, index=default_idx)
            custom_model = st.text_input(
                "Model Name",
                value=settings.nvidia_model if selected_provider == "nvidia" else (
                    settings.groq_model if selected_provider == "groq" else (
                        settings.openai_model if selected_provider == "openai" else settings.gemini_model
                    )
                ),
            )
            custom_base_url = (
                st.text_input("NVIDIA / OpenAI-Compatible Base URL", value=settings.nvidia_base_url)
                if selected_provider == "nvidia"
                else settings.nvidia_base_url
            )
            runtime_api_key = st.text_input(
                "API Key (session-only override)",
                value="",
                type="password",
                placeholder="Paste nvapi-... or gsk_... (or set in .env)",
            )

        bridge = _BackendBridge(use_api=use_api, api_base_url=api_url)
        if not use_api and bridge.orch is not None:
            llm_cfg = bridge.orch.llm_engine.settings
            llm_cfg.llm_provider = selected_provider
            if selected_provider == "nvidia":
                llm_cfg.nvidia_model = custom_model
                llm_cfg.nvidia_base_url = custom_base_url
                if runtime_api_key.strip():
                    llm_cfg.nvidia_api_key = runtime_api_key.strip()
            elif selected_provider == "groq":
                llm_cfg.groq_model = custom_model
                if runtime_api_key.strip():
                    llm_cfg.groq_api_key = runtime_api_key.strip()
            elif selected_provider == "openai":
                llm_cfg.openai_model = custom_model
                if runtime_api_key.strip():
                    llm_cfg.openai_api_key = runtime_api_key.strip()
            elif selected_provider == "gemini":
                llm_cfg.gemini_model = custom_model
                if runtime_api_key.strip():
                    llm_cfg.gemini_api_key = runtime_api_key.strip()
        try:
            health = bridge.health()
            st.success(
                f"Status: `{health.status}`\n\n"
                f"Tables: `{health.tables_count}` | Embedder: `{health.embedding_backend}`\n\n"
                f"LLM: `{health.llm_provider}`"
            )
        except Exception as exc:
            st.error(f"Backend unreachable: {exc}")
            st.stop()

        if not use_api and st.button("Rebuild FAISS Vector Index", use_container_width=True):
            assert bridge.orch is not None
            bridge.orch.rag_engine.build_or_load_indexes(force_rebuild=True)
            st.toast("Rebuilt FAISS schema & examples indexes!")

    tab_query, tab_schema, tab_obs, tab_eval = st.tabs(
        [
            "💬 Query & Pipeline Inspector",
            "🗂️ Database Schema Explorer",
            "📊 Observability & History",
            "🧪 Evaluation Mode",
        ]
    )

    with tab_query:
        question, submitted = render_query_input()
        if submitted and question.strip():
            st.session_state.manual_sql_result = None
            with st.spinner("Running QueryAI pipeline..."):
                st.session_state.last_response = bridge.query(
                    question=question.strip(),
                    mode=mode,
                    role=role,
                    schema_top_k=schema_top_k,
                    examples_top_k=examples_top_k,
                )

        last_resp: QueryResponse | None = st.session_state.get("last_response")
        if last_resp:
            st.divider()
            sub_res, sub_sql, sub_rag, sub_link, sub_prompt = st.tabs(
                [
                    "📈 Results & Analytics",
                    "🛡️ SQL Editor & AST Validator",
                    "🔎 RAG Inspector",
                    "🔗 Schema Linking",
                    "📝 Prompt Inspector",
                ]
            )
            with sub_res:
                render_results_and_charts(last_resp)
            with sub_sql:
                render_sql_and_validation_inspector(
                    last_resp,
                    on_validate_and_run=lambda sql: bridge.execute_manual_sql(sql, role=role),
                )
            with sub_rag:
                render_rag_inspector(last_resp)
            with sub_link:
                render_schema_linking_inspector(last_resp)
            with sub_prompt:
                render_prompt_inspector(last_resp)

    with tab_schema:
        render_schema_explorer(bridge.schema(role=role))

    with tab_obs:
        render_observability_dashboard(
            last_response=st.session_state.get("last_response"),
            metrics=bridge.metrics(),
            history=bridge.history(),
        )

    with tab_eval:
        render_evaluation_dashboard(lambda: bridge.evaluate(role=role))


if __name__ == "__main__":
    main()
