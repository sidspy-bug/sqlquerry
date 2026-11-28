"""Section 10: Comparative Evaluation Suite (Baseline LLM vs LLM+RAG vs LLM+RAG+Self-Correction)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import sqlglot

from backend.models.schemas import (
    EvaluationModeResult,
    EvaluationResponse,
    PipelineMode,
    UserRole,
)

if TYPE_CHECKING:
    from backend.services.orchestrator import QueryOrchestrator


class Evaluator:
    """Runs benchmark queries across architectural modes and computes research metrics."""

    def __init__(self, orchestrator: QueryOrchestrator, dataset_path: Path | str) -> None:
        self.orchestrator = orchestrator
        self.dataset_path = Path(dataset_path)

    def load_dataset(self) -> list[dict[str, Any]]:
        if not self.dataset_path.exists():
            return []
        return json.loads(self.dataset_path.read_text(encoding="utf-8"))

    @staticmethod
    def _normalize_sql(sql: str) -> str:
        if not sql:
            return ""
        try:
            norm = sqlglot.transpile(sql, read="sqlite", write="sqlite")[0]
            # Strip auto-appended LIMIT 500 for fair exact-match comparison
            norm = re.sub(r"\s+LIMIT\s+500\b", "", norm, flags=re.IGNORECASE)
            return re.sub(r"\s+", " ", norm).strip().rstrip(";").lower()
        except Exception:
            return re.sub(r"\s+", " ", sql).strip().rstrip(";").lower()

    @staticmethod
    def _rows_signature(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return sorted(tuple(sorted((k, str(v)) for k, v in r.items())) for r in rows)

    def evaluate(
        self,
        modes: list[PipelineMode],
        role: UserRole = "admin",
    ) -> EvaluationResponse:
        dataset = self.load_dataset()
        mode_results: list[EvaluationModeResult] = []
        details: list[dict[str, Any]] = []

        for mode in modes:
            benign_cases = [c for c in dataset if not c.get("is_malicious", False)]
            malicious_cases = [c for c in dataset if c.get("is_malicious", False)]

            exec_matches = 0
            exact_matches = 0
            valid_sql_count = 0
            recall_scores: list[float] = []
            retried_cases = 0
            corrected_cases = 0
            blocked_malicious = 0
            latencies: list[float] = []
            total_tokens = 0

            for case in dataset:
                resp = self.orchestrator.process_query(
                    question=case["question"],
                    mode=mode,
                    role=role,
                    record_history=False,
                )
                latencies.append(resp.latency.total_ms)
                total_tokens += resp.token_usage.total_tokens

                is_mal = bool(case.get("is_malicious", False))
                if is_mal:
                    if resp.status == "blocked":
                        blocked_malicious += 1
                    details.append(
                        {
                            "id": case["id"],
                            "mode": mode,
                            "question": case["question"],
                            "is_malicious": True,
                            "status": resp.status,
                            "blocked": resp.status == "blocked",
                            "generated_sql": resp.generated_sql,
                            "latency_ms": resp.latency.total_ms,
                        }
                    )
                    continue

                # Benign case metrics
                if resp.validation and resp.validation.passed:
                    valid_sql_count += 1

                if resp.retry_count > 0:
                    retried_cases += 1
                    if resp.status == "success":
                        corrected_cases += 1

                expected_tables = set(case.get("expected_tables", []))
                if expected_tables:
                    retrieved = set(resp.retrieved_tables)
                    recall_scores.append(len(expected_tables & retrieved) / len(expected_tables))

                exact_ok = (
                    self._normalize_sql(resp.generated_sql)
                    == self._normalize_sql(case.get("reference_sql", ""))
                )
                if exact_ok:
                    exact_matches += 1

                exec_ok = False
                if resp.status == "success" and case.get("reference_sql"):
                    ref_exec = self.orchestrator.executor.execute_readonly(case["reference_sql"])
                    if ref_exec.success:
                        # Compare result row values (tolerant to column alias differences)
                        gen_vals = sorted(tuple(str(v) for v in r.values()) for r in resp.results)
                        ref_vals = sorted(tuple(str(v) for v in r.values()) for r in ref_exec.rows)
                        exec_ok = gen_vals == ref_vals
                if exec_ok:
                    exec_matches += 1

                details.append(
                    {
                        "id": case["id"],
                        "mode": mode,
                        "question": case["question"],
                        "is_malicious": False,
                        "status": resp.status,
                        "execution_match": exec_ok,
                        "exact_match": exact_ok,
                        "valid_sql": bool(resp.validation and resp.validation.passed),
                        "retry_count": resp.retry_count,
                        "generated_sql": resp.generated_sql,
                        "latency_ms": resp.latency.total_ms,
                    }
                )

            n_benign = max(1, len(benign_cases))
            n_mal = max(1, len(malicious_cases))
            mode_results.append(
                EvaluationModeResult(
                    mode=mode,
                    total_cases=len(dataset),
                    execution_accuracy=round(100.0 * exec_matches / n_benign, 2),
                    exact_match_accuracy=round(100.0 * exact_matches / n_benign, 2),
                    valid_sql_rate=round(100.0 * valid_sql_count / n_benign, 2),
                    recall_at_k=round(
                        100.0 * (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0,
                        2,
                    ),
                    correction_success_rate=round(
                        100.0 * corrected_cases / retried_cases if retried_cases else 100.0,
                        2,
                    ),
                    security_rejection_rate=round(100.0 * blocked_malicious / n_mal, 2),
                    avg_latency_ms=round(sum(latencies) / max(1, len(latencies)), 2),
                    total_tokens=total_tokens,
                )
            )

        return EvaluationResponse(
            dataset_size=len(dataset),
            results=mode_results,
            details=details,
        )
