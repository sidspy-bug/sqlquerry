"""Structured Pydantic schemas for QueryAI API, pipeline stages, and observability."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PipelineMode = Literal["baseline", "rag", "rag_self_correction"]
UserRole = Literal["admin", "analyst", "faculty", "guest"]


class ColumnInfo(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    sample_values: list[Any] = Field(default_factory=list)


class ForeignKeyInfo(BaseModel):
    column: str
    referred_table: str
    referred_column: str


class TableSchema(BaseModel):
    table: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    allowed_roles: list[str] = Field(default_factory=list)
    sensitive: bool = False
    columns: list[ColumnInfo] = Field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = Field(default_factory=list)


class SchemaResponse(BaseModel):
    dialect: str = "sqlite"
    role: str = "admin"
    table_count: int
    tables: list[TableSchema]


class RetrievedSchemaItem(BaseModel):
    table: str
    score: float
    document: str
    columns: list[str] = Field(default_factory=list)


class RetrievedExampleItem(BaseModel):
    id: str
    question: str
    sql: str
    tables: list[str] = Field(default_factory=list)
    category: str = ""
    score: float


class RAGContext(BaseModel):
    embedding_backend: str
    embedding_dimension: int = 384
    schema_hits: list[RetrievedSchemaItem] = Field(default_factory=list)
    example_hits: list[RetrievedExampleItem] = Field(default_factory=list)


class SchemaLinkItem(BaseModel):
    mention: str
    entity_type: Literal["table", "column", "value", "join_bridge"]
    target: str
    match_type: Literal["semantic", "lexical", "value", "fk_expansion"]
    confidence: float
    detail: str = ""


class JoinPath(BaseModel):
    left_table: str
    left_column: str
    right_table: str
    right_column: str

    @property
    def condition(self) -> str:
        return f"{self.left_table}.{self.left_column} = {self.right_table}.{self.right_column}"


class SchemaLinkingResult(BaseModel):
    linked_tables: list[str] = Field(default_factory=list)
    links: list[SchemaLinkItem] = Field(default_factory=list)
    join_paths: list[JoinPath] = Field(default_factory=list)


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    detail: str


class ValidationReport(BaseModel):
    passed: bool
    is_auth_error: bool = False
    statement_type: str = "UNKNOWN"
    referenced_tables: list[str] = Field(default_factory=list)
    sanitized_sql: str = ""
    errors: list[str] = Field(default_factory=list)
    checks: list[ValidationCheck] = Field(default_factory=list)


class CorrectionAttempt(BaseModel):
    attempt: int
    generated_sql: str
    validation_passed: bool
    execution_passed: bool
    error: str | None = None


class LatencyMetrics(BaseModel):
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    linking_ms: float = 0.0
    llm_ms: float = 0.0
    validation_ms: float = 0.0
    execution_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: PipelineMode = "rag_self_correction"
    role: UserRole = "admin"
    schema_top_k: int | None = None
    examples_top_k: int | None = None


class QueryResponse(BaseModel):
    status: Literal["success", "error", "blocked"]
    question: str
    mode: PipelineMode
    role: UserRole
    generated_sql: str = ""
    explanation: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    is_fallback_llm: bool = False
    llm_fallback_reason: str | None = None
    retrieved_tables: list[str] = Field(default_factory=list)
    rag_context: RAGContext | None = None
    schema_linking: SchemaLinkingResult | None = None
    prompt_used: str = ""
    validation: ValidationReport | None = None
    validation_status: str = "not_run"
    retry_count: int = 0
    correction_trace: list[CorrectionAttempt] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    results: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    execution_time_ms: float = 0.0
    latency: LatencyMetrics = Field(default_factory=LatencyMetrics)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    role: UserRole = "admin"
    schema_top_k: int = 4
    examples_top_k: int = 3


class ValidateRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=5000)
    role: UserRole = "admin"


class HistoryEntry(BaseModel):
    timestamp: str
    question: str
    mode: str
    role: str
    status: str
    generated_sql: str
    retry_count: int
    total_ms: float
    total_tokens: int
    row_count: int
    error: str | None = None


class MetricsSummary(BaseModel):
    total_queries: int = 0
    successful_queries: int = 0
    blocked_queries: int = 0
    failed_queries: int = 0
    avg_total_ms: float = 0.0
    avg_retrieval_ms: float = 0.0
    avg_llm_ms: float = 0.0
    avg_execution_ms: float = 0.0
    total_tokens: int = 0
    total_retries: int = 0
    correction_success_rate: float = 0.0


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    tables_count: int
    embedding_backend: str
    vector_index_ready: bool
    llm_provider: str


class EvaluationRequest(BaseModel):
    role: UserRole = "admin"
    modes: list[PipelineMode] = Field(
        default_factory=lambda: ["baseline", "rag", "rag_self_correction"]
    )


class EvaluationModeResult(BaseModel):
    mode: PipelineMode
    total_cases: int
    execution_accuracy: float
    exact_match_accuracy: float
    valid_sql_rate: float
    recall_at_k: float
    correction_success_rate: float
    security_rejection_rate: float
    avg_latency_ms: float
    total_tokens: int


class EvaluationResponse(BaseModel):
    dataset_size: int
    results: list[EvaluationModeResult]
    details: list[dict[str, Any]] = Field(default_factory=list)
