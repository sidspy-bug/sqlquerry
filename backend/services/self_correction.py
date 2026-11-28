"""Module 7: Execution-Guided Bounded Self-Correction Engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from backend.models.schemas import (
    CorrectionAttempt,
    PipelineMode,
    RAGContext,
    SchemaLinkingResult,
    TokenUsage,
    UserRole,
    ValidationReport,
)
from backend.services.llm_engine import LLMEngine, LLMGenerationResult
from backend.services.prompt_builder import PromptBuilder
from backend.services.query_executor import ExecutionResult, QueryExecutor
from backend.services.sql_validator import SQLValidator

logger = logging.getLogger("queryai.self_correction")


@dataclass
class SelfCorrectionOutcome:
    success: bool
    blocked: bool
    final_sql: str
    explanation: str
    prompt_used: str
    llm_result: LLMGenerationResult
    validation: ValidationReport
    execution: ExecutionResult | None
    retry_count: int
    trace: list[CorrectionAttempt] = field(default_factory=list)
    total_llm_ms: float = 0.0
    total_validation_ms: float = 0.0
    total_execution_ms: float = 0.0
    total_tokens: TokenUsage = field(default_factory=TokenUsage)
    error: str | None = None


class SelfCorrectionEngine:
    """Implements bounded retry loop (MAX_RETRIES=3) using sanitized validation/execution feedback."""

    def __init__(
        self,
        prompt_builder: PromptBuilder,
        llm_engine: LLMEngine,
        validator: SQLValidator,
        executor: QueryExecutor,
        max_retries: int = 3,
    ) -> None:
        self.prompt_builder = prompt_builder
        self.llm_engine = llm_engine
        self.validator = validator
        self.executor = executor
        self.max_retries = max_retries

    def run(
        self,
        question: str,
        mode: PipelineMode,
        role: UserRole,
        dialect: str,
        authorized_tables: list[str],
        rag_context: RAGContext | None,
        schema_linking: SchemaLinkingResult | None,
        business_rules: dict | None,
    ) -> SelfCorrectionOutcome:
        import time

        attempts_allowed = self.max_retries if mode == "rag_self_correction" else 1
        trace: list[CorrectionAttempt] = []

        total_llm_ms = 0.0
        total_val_ms = 0.0
        total_exec_ms = 0.0
        prompt_toks = 0
        comp_toks = 0

        last_prompt = ""
        last_llm: LLMGenerationResult | None = None
        last_val: ValidationReport | None = None
        last_exec: ExecutionResult | None = None

        for attempt_idx in range(attempts_allowed):
            last_prompt = self.prompt_builder.build(
                question=question,
                mode=mode,
                dialect=dialect,
                authorized_tables=authorized_tables,
                rag_context=rag_context,
                schema_linking=schema_linking,
                business_rules=business_rules,
                correction_history=trace,
            )

            last_llm = self.llm_engine.generate(
                prompt=last_prompt,
                question=question,
                mode=mode,
                rag_context=rag_context,
                retry_attempt=attempt_idx,
            )
            total_llm_ms += last_llm.latency_ms
            prompt_toks += last_llm.token_usage.prompt_tokens
            comp_toks += last_llm.token_usage.completion_tokens

            t_val = time.perf_counter()
            last_val = self.validator.validate(last_llm.sql, role=role)
            total_val_ms += round((time.perf_counter() - t_val) * 1000, 2)

            if not last_val.passed:
                err_msg = "; ".join(last_val.errors)
                trace.append(
                    CorrectionAttempt(
                        attempt=attempt_idx + 1,
                        generated_sql=last_llm.sql,
                        validation_passed=False,
                        execution_passed=False,
                        error=err_msg,
                    )
                )
                # Security invariant: authorization failures must NEVER be bypassed via regeneration
                if last_val.is_auth_error:
                    logger.warning("Blocked unauthorized SQL without retry: %s", err_msg)
                    return SelfCorrectionOutcome(
                        success=False,
                        blocked=True,
                        final_sql=last_llm.sql,
                        explanation=last_llm.explanation,
                        prompt_used=last_prompt,
                        llm_result=last_llm,
                        validation=last_val,
                        execution=None,
                        retry_count=attempt_idx,
                        trace=trace,
                        total_llm_ms=round(total_llm_ms, 2),
                        total_validation_ms=round(total_val_ms, 2),
                        total_execution_ms=round(total_exec_ms, 2),
                        total_tokens=TokenUsage(
                            prompt_tokens=prompt_toks,
                            completion_tokens=comp_toks,
                            total_tokens=prompt_toks + comp_toks,
                        ),
                        error=err_msg,
                    )
                continue

            exec_res = self.executor.execute_readonly(last_val.sanitized_sql)
            last_exec = exec_res
            total_exec_ms += exec_res.execution_time_ms

            if exec_res.success:
                trace.append(
                    CorrectionAttempt(
                        attempt=attempt_idx + 1,
                        generated_sql=last_val.sanitized_sql,
                        validation_passed=True,
                        execution_passed=True,
                        error=None,
                    )
                )
                return SelfCorrectionOutcome(
                    success=True,
                    blocked=False,
                    final_sql=last_val.sanitized_sql,
                    explanation=last_llm.explanation,
                    prompt_used=last_prompt,
                    llm_result=last_llm,
                    validation=last_val,
                    execution=exec_res,
                    retry_count=attempt_idx,
                    trace=trace,
                    total_llm_ms=round(total_llm_ms, 2),
                    total_validation_ms=round(total_val_ms, 2),
                    total_execution_ms=round(total_exec_ms, 2),
                    total_tokens=TokenUsage(
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        total_tokens=prompt_toks + comp_toks,
                    ),
                )

            trace.append(
                CorrectionAttempt(
                    attempt=attempt_idx + 1,
                    generated_sql=last_val.sanitized_sql,
                    validation_passed=True,
                    execution_passed=False,
                    error=exec_res.error,
                )
            )

        final_error = trace[-1].error if trace else "Unable to generate a valid query."
        assert last_llm is not None and last_val is not None
        return SelfCorrectionOutcome(
            success=False,
            blocked=False,
            final_sql=last_val.sanitized_sql or last_llm.sql,
            explanation=last_llm.explanation,
            prompt_used=last_prompt,
            llm_result=last_llm,
            validation=last_val,
            execution=last_exec,
            retry_count=max(0, len(trace) - 1),
            trace=trace,
            total_llm_ms=round(total_llm_ms, 2),
            total_validation_ms=round(total_val_ms, 2),
            total_execution_ms=round(total_exec_ms, 2),
            total_tokens=TokenUsage(
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                total_tokens=prompt_toks + comp_toks,
            ),
            error=final_error,
        )
