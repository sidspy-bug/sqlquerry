"""FastAPI REST API endpoints for QueryAI (Section 7)."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from backend.models.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    HealthResponse,
    HistoryEntry,
    MetricsSummary,
    QueryRequest,
    QueryResponse,
    RAGContext,
    RetrieveRequest,
    SchemaResponse,
    UserRole,
    ValidateRequest,
    ValidationReport,
)
from backend.services.orchestrator import QueryOrchestrator

router = APIRouter(prefix="/api/v1", tags=["QueryAI"])


def get_orchestrator(request: Request) -> QueryOrchestrator:
    return request.app.state.orchestrator


@router.post("/query", response_model=QueryResponse)
def process_query(payload: QueryRequest, request: Request) -> QueryResponse:
    orch = get_orchestrator(request)
    return orch.process_query(
        question=payload.question,
        mode=payload.mode,
        role=payload.role,
        schema_top_k=payload.schema_top_k,
        examples_top_k=payload.examples_top_k,
    )


@router.get("/schema", response_model=SchemaResponse)
def get_schema(
    request: Request,
    role: UserRole = Query(default="admin"),
    include_samples: bool = Query(default=True),
) -> SchemaResponse:
    orch = get_orchestrator(request)
    return orch.schema_inspector.get_schema(role=role, include_samples=include_samples)


@router.post("/retrieve", response_model=RAGContext)
def retrieve_context(payload: RetrieveRequest, request: Request) -> RAGContext:
    orch = get_orchestrator(request)
    return orch.rag_engine.retrieve(
        question=payload.question,
        role=payload.role,
        schema_top_k=payload.schema_top_k,
        examples_top_k=payload.examples_top_k,
    )


@router.post("/validate", response_model=ValidationReport)
def validate_sql(payload: ValidateRequest, request: Request) -> ValidationReport:
    orch = get_orchestrator(request)
    return orch.validator.validate(sql=payload.sql, role=payload.role)


@router.post("/execute")
def execute_validated_sql(payload: ValidateRequest, request: Request) -> dict:
    orch = get_orchestrator(request)
    report = orch.validator.validate(sql=payload.sql, role=payload.role)
    if not report.passed:
        return {
            "status": "blocked" if report.is_auth_error else "error",
            "validation": report.model_dump(),
            "columns": [],
            "results": [],
            "row_count": 0,
            "error": "; ".join(report.errors),
        }
    exec_res = orch.executor.execute_readonly(report.sanitized_sql)
    return {
        "status": "success" if exec_res.success else "error",
        "validation": report.model_dump(),
        "columns": exec_res.columns,
        "results": exec_res.rows,
        "row_count": exec_res.row_count,
        "execution_time_ms": exec_res.execution_time_ms,
        "error": exec_res.error,
    }


@router.get("/history", response_model=list[HistoryEntry])
def get_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[HistoryEntry]:
    orch = get_orchestrator(request)
    return orch.get_history(limit=limit)


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    orch = get_orchestrator(request)
    return orch.get_health()


@router.get("/metrics", response_model=MetricsSummary)
def get_metrics(request: Request) -> MetricsSummary:
    orch = get_orchestrator(request)
    return orch.get_metrics()


@router.post("/evaluate", response_model=EvaluationResponse)
def run_evaluation(payload: EvaluationRequest, request: Request) -> EvaluationResponse:
    orch = get_orchestrator(request)
    return orch.evaluator.evaluate(modes=payload.modes, role=payload.role)
