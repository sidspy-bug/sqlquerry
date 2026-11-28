"""Query Orchestrator: Coordinates the end-to-end QueryAI Text-to-SQL pipeline."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from backend.config import Settings
from backend.models.schemas import (
    HealthResponse,
    HistoryEntry,
    LatencyMetrics,
    MetricsSummary,
    PipelineMode,
    QueryResponse,
    RAGContext,
    SchemaLinkingResult,
    UserRole,
)
from backend.services.embedding_engine import EmbeddingEngine
from backend.services.evaluator import Evaluator
from backend.services.llm_engine import LLMEngine
from backend.services.prompt_builder import PromptBuilder
from backend.services.query_executor import QueryExecutor
from backend.services.rag_engine import RAGEngine
from backend.services.schema_inspector import SchemaInspector
from backend.services.schema_linker import SchemaLinker
from backend.services.self_correction import SelfCorrectionEngine
from backend.services.sql_validator import SQLValidator
from database.seed import ensure_database_seeded

logger = logging.getLogger("queryai.orchestrator")


class QueryOrchestrator:
    """Central coordinator tying schema intelligence, RAG, linking, LLM, AST validation, execution, and telemetry."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        db_url = settings.resolved_database_url
        ensure_database_seeded(db_url)

        kb_dir = settings.resolve_path(settings.knowledge_base_dir)
        vs_dir = settings.resolve_path(settings.vector_store_dir)

        self.schema_inspector = SchemaInspector(
            database_url=db_url,
            metadata_path=kb_dir / "schema_metadata.json",
        )
        self.embedding_engine = EmbeddingEngine(
            model_name=settings.embedding_model,
            backend=settings.embedding_backend,
        )
        self.rag_engine = RAGEngine(
            embedding_engine=self.embedding_engine,
            schema_inspector=self.schema_inspector,
            knowledge_base_dir=kb_dir,
            vector_store_dir=vs_dir,
        )
        self.schema_linker = SchemaLinker(self.schema_inspector)
        self.prompt_builder = PromptBuilder()
        self.llm_engine = LLMEngine(settings)
        self.validator = SQLValidator(
            schema_inspector=self.schema_inspector,
            max_result_rows=settings.max_result_rows,
        )
        self.executor = QueryExecutor(
            database_url=db_url,
            max_result_rows=settings.max_result_rows,
            timeout_seconds=settings.query_timeout_seconds,
        )
        self.self_correction = SelfCorrectionEngine(
            prompt_builder=self.prompt_builder,
            llm_engine=self.llm_engine,
            validator=self.validator,
            executor=self.executor,
            max_retries=settings.max_retries,
        )
        self.evaluator = Evaluator(
            orchestrator=self,
            dataset_path=kb_dir / "eval_dataset.json",
        )

        self._history: list[HistoryEntry] = []
        self._retrieval_latencies: list[float] = []
        self._llm_latencies: list[float] = []
        self._execution_latencies: list[float] = []
        self._retried_count = 0
        self._corrected_success_count = 0

    def process_query(
        self,
        question: str,
        mode: PipelineMode = "rag_self_correction",
        role: UserRole = "admin",
        schema_top_k: int | None = None,
        examples_top_k: int | None = None,
        record_history: bool = True,
    ) -> QueryResponse:
        t_total = time.perf_counter()
        s_k = schema_top_k or self.settings.schema_top_k
        e_k = examples_top_k or self.settings.examples_top_k
        authorized_tables = self.schema_inspector.get_authorized_tables(role=role)

        embed_ms = 0.0
        retrieval_ms = 0.0
        linking_ms = 0.0
        rag_context: RAGContext | None = None
        schema_linking: SchemaLinkingResult | None = None
        retrieved_tables: list[str] = []

        if mode != "baseline":
            t0 = time.perf_counter()
            q_vec = self.embedding_engine.encode_one(question)
            embed_ms = round((time.perf_counter() - t0) * 1000, 2)

            t1 = time.perf_counter()
            rag_context = self.rag_engine.retrieve(
                question=question,
                role=role,
                schema_top_k=s_k,
                examples_top_k=e_k,
                query_vector=q_vec,
            )
            retrieval_ms = round((time.perf_counter() - t1) * 1000, 2)

            t2 = time.perf_counter()
            schema_linking = self.schema_linker.link(
                question=question,
                rag_context=rag_context,
                role=role,
            )
            linking_ms = round((time.perf_counter() - t2) * 1000, 2)
            retrieved_tables = schema_linking.linked_tables or [
                h.table for h in rag_context.schema_hits
            ]

        outcome = self.self_correction.run(
            question=question,
            mode=mode,
            role=role,
            dialect=self.schema_inspector.dialect,
            authorized_tables=authorized_tables,
            rag_context=rag_context,
            schema_linking=schema_linking,
            business_rules=self.rag_engine.business_rules,
        )

        total_ms = round((time.perf_counter() - t_total) * 1000, 2)
        status: str
        if outcome.success:
            status = "success"
        elif outcome.blocked:
            status = "blocked"
        else:
            status = "error"

        val_status = (
            "passed"
            if outcome.validation.passed
            else ("blocked" if outcome.blocked else "failed")
        )

        exec_res = outcome.execution
        response = QueryResponse(
            status=status,  # type: ignore[arg-type]
            question=question,
            mode=mode,
            role=role,
            generated_sql=outcome.final_sql,
            explanation=outcome.explanation,
            llm_provider=outcome.llm_result.provider,
            llm_model=outcome.llm_result.model,
            is_fallback_llm=outcome.llm_result.is_fallback,
            llm_fallback_reason=outcome.llm_result.fallback_reason,
            retrieved_tables=retrieved_tables,
            rag_context=rag_context,
            schema_linking=schema_linking,
            prompt_used=outcome.prompt_used,
            validation=outcome.validation,
            validation_status=val_status,
            retry_count=outcome.retry_count,
            correction_trace=outcome.trace,
            columns=exec_res.columns if exec_res else [],
            results=exec_res.rows if exec_res else [],
            row_count=exec_res.row_count if exec_res else 0,
            execution_time_ms=outcome.total_execution_ms,
            latency=LatencyMetrics(
                embedding_ms=embed_ms,
                retrieval_ms=retrieval_ms,
                linking_ms=linking_ms,
                llm_ms=outcome.total_llm_ms,
                validation_ms=outcome.total_validation_ms,
                execution_ms=outcome.total_execution_ms,
                total_ms=total_ms,
            ),
            token_usage=outcome.total_tokens,
            error=outcome.error,
        )

        if record_history:
            self._record_telemetry(response)

        logger.info(
            "Query processed | mode=%s role=%s status=%s retries=%d total_ms=%.2f",
            mode,
            role,
            status,
            outcome.retry_count,
            total_ms,
        )
        return response

    def _record_telemetry(self, resp: QueryResponse) -> None:
        self._history.insert(
            0,
            HistoryEntry(
                timestamp=datetime.now(timezone.utc).isoformat(),
                question=resp.question,
                mode=resp.mode,
                role=resp.role,
                status=resp.status,
                generated_sql=resp.generated_sql,
                retry_count=resp.retry_count,
                total_ms=resp.latency.total_ms,
                total_tokens=resp.token_usage.total_tokens,
                row_count=resp.row_count,
                error=resp.error,
            ),
        )
        self._history = self._history[:200]
        self._retrieval_latencies.append(resp.latency.retrieval_ms)
        self._llm_latencies.append(resp.latency.llm_ms)
        self._execution_latencies.append(resp.latency.execution_ms)
        if resp.retry_count > 0:
            self._retried_count += 1
            if resp.status == "success":
                self._corrected_success_count += 1

    def get_history(self, limit: int = 50) -> list[HistoryEntry]:
        return self._history[:limit]

    def get_metrics(self) -> MetricsSummary:
        total = len(self._history)
        if total == 0:
            return MetricsSummary()
        succ = sum(1 for h in self._history if h.status == "success")
        blocked = sum(1 for h in self._history if h.status == "blocked")
        failed = sum(1 for h in self._history if h.status == "error")
        return MetricsSummary(
            total_queries=total,
            successful_queries=succ,
            blocked_queries=blocked,
            failed_queries=failed,
            avg_total_ms=round(sum(h.total_ms for h in self._history) / total, 2),
            avg_retrieval_ms=round(sum(self._retrieval_latencies) / total, 2),
            avg_llm_ms=round(sum(self._llm_latencies) / total, 2),
            avg_execution_ms=round(sum(self._execution_latencies) / total, 2),
            total_tokens=sum(h.total_tokens for h in self._history),
            total_retries=sum(h.retry_count for h in self._history),
            correction_success_rate=round(
                100.0 * self._corrected_success_count / self._retried_count
                if self._retried_count
                else 100.0,
                2,
            ),
        )

    def get_health(self) -> HealthResponse:
        tables = self.schema_inspector.get_all_table_names()
        return HealthResponse(
            status="healthy" if tables and self.rag_engine.is_ready() else "degraded",
            database_connected=len(tables) > 0,
            tables_count=len(tables),
            embedding_backend=self.embedding_engine.backend_name,
            vector_index_ready=self.rag_engine.is_ready(),
            llm_provider=self.settings.llm_provider,
        )
