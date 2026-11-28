"""Module 5a: Structured Prompt Builder for Baseline, RAG, and Self-Correction modes."""

from __future__ import annotations

import json
from typing import Sequence

from backend.models.schemas import (
    CorrectionAttempt,
    PipelineMode,
    RAGContext,
    SchemaLinkingResult,
)


class PromptBuilder:
    """Constructs prompts for Baseline LLM, LLM + RAG, and LLM + RAG + Self-Correction."""

    def build(
        self,
        question: str,
        mode: PipelineMode,
        dialect: str,
        authorized_tables: Sequence[str],
        rag_context: RAGContext | None = None,
        schema_linking: SchemaLinkingResult | None = None,
        business_rules: dict | None = None,
        correction_history: list[CorrectionAttempt] | None = None,
    ) -> str:
        if mode == "baseline":
            return self._build_baseline_prompt(question, dialect, authorized_tables)

        return self._build_rag_prompt(
            question=question,
            dialect=dialect,
            authorized_tables=authorized_tables,
            rag_context=rag_context,
            schema_linking=schema_linking,
            business_rules=business_rules,
            correction_history=correction_history or [],
        )

    def _build_baseline_prompt(
        self,
        question: str,
        dialect: str,
        authorized_tables: Sequence[str],
    ) -> str:
        return (
            "SYSTEM:\n"
            "You are a database query generation engine.\n\n"
            "RULES:\n"
            "- Generate only a single read-only SELECT SQL query.\n"
            f"- Follow the {dialect.upper()} dialect.\n"
            f"- Available table names: {', '.join(authorized_tables)}.\n"
            "- Return ONLY valid JSON with keys \"sql\" and \"explanation\".\n\n"
            f"USER QUESTION:\n{question}\n"
        )

    def _build_rag_prompt(
        self,
        question: str,
        dialect: str,
        authorized_tables: Sequence[str],
        rag_context: RAGContext | None,
        schema_linking: SchemaLinkingResult | None,
        business_rules: dict | None,
        correction_history: list[CorrectionAttempt],
    ) -> str:
        schema_sections: list[str] = []
        if rag_context and rag_context.schema_hits:
            for hit in rag_context.schema_hits:
                schema_sections.append(f"[Score: {hit.score:.3f}]\n{hit.document}")
        schema_block = "\n\n".join(schema_sections) if schema_sections else "No schema retrieved."

        linking_lines: list[str] = []
        if schema_linking:
            if schema_linking.links:
                for lk in schema_linking.links[:12]:
                    linking_lines.append(
                        f"- '{lk.mention}' -> {lk.target} ({lk.match_type}, conf={lk.confidence:.2f})"
                    )
            if schema_linking.join_paths:
                linking_lines.append("Recommended Join Paths:")
                for jp in schema_linking.join_paths:
                    linking_lines.append(f"- {jp.condition}")
        linking_block = "\n".join(linking_lines) if linking_lines else "None"

        examples_sections: list[str] = []
        if rag_context and rag_context.example_hits:
            for idx, ex in enumerate(rag_context.example_hits, start=1):
                examples_sections.append(
                    f"Example {idx} (similarity={ex.score:.3f}):\n"
                    f"Question: {ex.question}\n"
                    f"SQL: {ex.sql}"
                )
        examples_block = "\n\n".join(examples_sections) if examples_sections else "None"

        terms_lines: list[str] = []
        if business_rules:
            for item in business_rules.get("terminology", []):
                terms_lines.append(
                    f"- {item['term']}: {item['definition']} (Hint: {item['sql_hint']})"
                )
        terms_block = "\n".join(terms_lines) if terms_lines else "None"

        feedback_block = ""
        if correction_history:
            fb_lines = ["PREVIOUS ATTEMPTS & SANITIZED FEEDBACK (FIX THESE ERRORS):"]
            for attempt in correction_history:
                fb_lines.append(
                    f"Attempt {attempt.attempt}: SQL={attempt.generated_sql} | Error={attempt.error}"
                )
            feedback_block = "\n" + "\n".join(fb_lines) + "\n"

        expected_format = json.dumps(
            {
                "sql": "SELECT name, cgpa FROM students WHERE cgpa > 8.0;",
                "explanation": "Retrieves students with CGPA above 8.0.",
            },
            indent=2,
        )

        return (
            "SYSTEM:\n"
            "You are a database query generation engine.\n\n"
            "RULES:\n"
            "- Generate only a single read-only SELECT SQL query.\n"
            f"- Use only authorized tables: {', '.join(authorized_tables)}.\n"
            f"- Follow the {dialect.upper()} dialect.\n"
            "- Do not invent table or column names not present in SCHEMA.\n"
            "- Return ONLY valid JSON matching the expected format.\n\n"
            f"SCHEMA:\n{schema_block}\n\n"
            f"SCHEMA LINKING & JOIN HINTS:\n{linking_block}\n\n"
            f"BUSINESS TERMINOLOGY:\n{terms_block}\n\n"
            f"EXAMPLES:\n{examples_block}\n"
            f"{feedback_block}\n"
            f"USER QUESTION:\n{question}\n\n"
            f"EXPECTED JSON RESPONSE:\n{expected_format}\n"
        )
