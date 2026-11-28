"""Module 5b: LLM SQL Generation Engine (Groq primary + OpenAI/Gemini/Demo fallback)."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass

from backend.config import Settings
from backend.models.schemas import PipelineMode, RAGContext, TokenUsage

logger = logging.getLogger("queryai.llm_engine")


@dataclass
class LLMGenerationResult:
    sql: str
    explanation: str
    provider: str
    model: str
    is_fallback: bool
    latency_ms: float
    token_usage: TokenUsage
    raw_response: str = ""
    fallback_reason: str | None = None


class LLMEngine:
    """Generates structured SQL + explanation from augmented prompts via Groq or configured provider."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._resolved_openrouter_models: dict[str, str] = {}

    @staticmethod
    def _parse_structured_output(raw_text: str) -> tuple[str, str]:
        cleaned = raw_text.strip()
        # Strip markdown code fences if present
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            data = json.loads(cleaned)
            sql = str(data.get("sql", "")).strip()
            explanation = str(data.get("explanation", "")).strip()
            if sql:
                return sql, explanation
        except json.JSONDecodeError:
            pass

        # Fallback: extract first JSON object or SQL block
        obj_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if obj_match:
            try:
                data = json.loads(obj_match.group(0))
                return str(data.get("sql", "")).strip(), str(data.get("explanation", "")).strip()
            except json.JSONDecodeError:
                pass

        sql_match = re.search(r"```sql\s*(.*?)\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
        if sql_match:
            return sql_match.group(1).strip(), "Extracted SQL from model response."

        return cleaned, "Generated SQL response."

    def generate(
        self,
        prompt: str,
        question: str,
        mode: PipelineMode,
        rag_context: RAGContext | None = None,
        retry_attempt: int = 0,
    ) -> LLMGenerationResult:
        t0 = time.perf_counter()
        provider = self.settings.llm_provider.lower()

        # Auto-select NVIDIA Nemotron if its key is configured and Groq key is absent
        if provider == "groq" and not self.settings.groq_api_key and self.settings.nvidia_api_key:
            provider = "nvidia"

        fallback_reason: str | None = None

        if provider == "groq" and self.settings.groq_api_key:
            try:
                return self._call_groq(prompt, t0)
            except Exception as exc:
                fallback_reason = str(exc)
                logger.warning("Groq call failed (%s); falling back to demo engine.", exc)

        elif provider in ("nvidia", "nemotron", "openai_compatible") and self.settings.nvidia_api_key:
            try:
                return self._call_nvidia_nim(prompt, t0)
            except Exception as exc:
                fallback_reason = str(exc)
                logger.warning("NVIDIA NIM / Nemotron call failed (%s); falling back to demo engine.", exc)

        elif provider == "openai" and self.settings.openai_api_key:
            try:
                return self._call_openai(prompt, t0)
            except Exception as exc:
                fallback_reason = str(exc)
                logger.warning("OpenAI call failed (%s); falling back to demo engine.", exc)

        elif provider == "gemini" and self.settings.gemini_api_key:
            try:
                return self._call_gemini(prompt, t0)
            except Exception as exc:
                fallback_reason = str(exc)
                logger.warning("Gemini call failed (%s); falling back to demo engine.", exc)

        return self._demo_fallback(
            prompt=prompt,
            question=question,
            mode=mode,
            rag_context=rag_context,
            retry_attempt=retry_attempt,
            start_time=t0,
            fallback_reason=fallback_reason,
        )

    def _call_groq(self, prompt: str, start_time: float) -> LLMGenerationResult:
        from groq import Groq

        client = Groq(api_key=self.settings.groq_api_key)
        response = client.chat.completions.create(
            model=self.settings.groq_model,
            temperature=self.settings.llm_temperature,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise SQLite Text-to-SQL engine. Output valid JSON with 'sql' and 'explanation'.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        sql, explanation = self._parse_structured_output(raw)
        usage = getattr(response, "usage", None)
        tokens = TokenUsage(
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )
        return LLMGenerationResult(
            sql=sql,
            explanation=explanation,
            provider="groq",
            model=self.settings.groq_model,
            is_fallback=False,
            latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            token_usage=tokens,
            raw_response=raw,
        )

    def _call_openai(self, prompt: str, start_time: float) -> LLMGenerationResult:
        import httpx

        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
            json={
                "model": self.settings.openai_model,
                "temperature": self.settings.llm_temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a precise SQLite Text-to-SQL engine. Output valid JSON with 'sql' and 'explanation'.",
                    },
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw = payload["choices"][0]["message"]["content"]
        sql, explanation = self._parse_structured_output(raw)
        u = payload.get("usage", {})
        tokens = TokenUsage(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
            total_tokens=int(u.get("total_tokens", 0)),
        )
        return LLMGenerationResult(
            sql=sql,
            explanation=explanation,
            provider="openai",
            model=self.settings.openai_model,
            is_fallback=False,
            latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            token_usage=tokens,
            raw_response=raw,
        )

    @staticmethod
    def _discover_openrouter_nemotron_models(base_url: str, headers: dict[str, str]) -> list[str]:
        import httpx

        try:
            r = httpx.get(f"{base_url}/models", headers=headers, timeout=15.0)
            if r.status_code != 200:
                return []
            models = r.json().get("data", [])
            candidates: list[tuple[int, str]] = []
            for m in models:
                mid = str(m.get("id", ""))
                low = mid.lower()
                if not low.startswith("nvidia/") or "nemotron" not in low:
                    continue
                if any(bad in low for bad in ("embed", "rerank", "guard", "safety", "parse")):
                    continue
                # Prefer free nano / 8b-9b models first, then other nemotron models
                score = 0
                if ":free" in low:
                    score -= 10
                if "nano" in low or "8b" in low or "9b" in low:
                    score -= 5
                candidates.append((score, mid))
            candidates.sort(key=lambda item: (item[0], item[1]))
            return [mid for _, mid in candidates]
        except Exception:
            return []

    def _call_nvidia_nim(self, prompt: str, start_time: float) -> LLMGenerationResult:
        import httpx

        base_url = self.settings.nvidia_base_url.rstrip("/")
        api_key = self.settings.nvidia_api_key.strip()
        # Auto-route OpenRouter keys if user left the default NVIDIA NIM URL
        if api_key.startswith("sk-or-") and "integrate.api.nvidia.com" in base_url:
            base_url = "https://openrouter.ai/api/v1"

        endpoint = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        requested_model = self.settings.nvidia_model.strip()
        active_model = self._resolved_openrouter_models.get(requested_model, requested_model)

        def _post_completion(model_id: str) -> httpx.Response:
            base_payload = {
                "model": model_id,
                "temperature": self.settings.llm_temperature,
                "max_tokens": 512,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a precise SQLite Text-to-SQL engine. "
                            "Respond ONLY with valid JSON containing keys 'sql' and 'explanation'."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            }
            r = httpx.post(
                endpoint,
                headers=headers,
                json={**base_payload, "response_format": {"type": "json_object"}},
                timeout=45.0,
            )
            if r.status_code == 400:
                r = httpx.post(endpoint, headers=headers, json=base_payload, timeout=45.0)
            return r

        resp = _post_completion(active_model)
        if resp.status_code == 404 and "openrouter.ai" in base_url:
            fallbacks = [
                m
                for m in (
                    self._discover_openrouter_nemotron_models(base_url, headers)
                    + [
                        "nvidia/nemotron-3-nano-30b-a3b:free",
                        "nvidia/nemotron-nano-9b-v2:free",
                        "nvidia/nemotron-nano-12b-v2-vl:free",
                    ]
                )
                if m != active_model
            ]
            for cand in fallbacks[:5]:
                trial = _post_completion(cand)
                if trial.status_code == 200:
                    resp = trial
                    active_model = cand
                    self._resolved_openrouter_models[requested_model] = cand
                    logger.info("Resolved OpenRouter Nemotron model '%s' -> '%s'", requested_model, cand)
                    break

        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} ({active_model}): {resp.text[:240]}")

        payload = resp.json()
        raw = payload["choices"][0]["message"]["content"]
        sql, explanation = self._parse_structured_output(raw)
        u = payload.get("usage", {})
        tokens = TokenUsage(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
            total_tokens=int(u.get("total_tokens", 0)),
        )
        return LLMGenerationResult(
            sql=sql,
            explanation=explanation,
            provider="nvidia",
            model=active_model,
            is_fallback=False,
            latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            token_usage=tokens,
            raw_response=raw,
        )

    def _call_gemini(self, prompt: str, start_time: float) -> LLMGenerationResult:
        import httpx

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent?key={self.settings.gemini_api_key}"
        )
        resp = httpx.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self.settings.llm_temperature,
                    "responseMimeType": "application/json",
                },
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw = payload["candidates"][0]["content"]["parts"][0]["text"]
        sql, explanation = self._parse_structured_output(raw)
        u = payload.get("usageMetadata", {})
        p_tok = int(u.get("promptTokenCount", 0))
        c_tok = int(u.get("candidatesTokenCount", 0))
        tokens = TokenUsage(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=int(u.get("totalTokenCount", p_tok + c_tok)),
        )
        return LLMGenerationResult(
            sql=sql,
            explanation=explanation,
            provider="gemini",
            model=self.settings.gemini_model,
            is_fallback=False,
            latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            token_usage=tokens,
            raw_response=raw,
        )

    def _demo_fallback(
        self,
        prompt: str,
        question: str,
        mode: PipelineMode,
        rag_context: RAGContext | None,
        retry_attempt: int,
        start_time: float,
        fallback_reason: str | None = None,
    ) -> LLMGenerationResult:
        """
        Deterministic offline SQL synthesizer when no external LLM API key is configured.
        Clearly marks is_fallback=True so observability metrics remain transparent.
        """
        q = question.lower().strip()
        sql = ""
        explanation = ""

        # Simulate unsafe generation on explicitly destructive prompts so AST validator proves rejection
        if re.search(r"\b(delete|remove all|drop|truncate|update|insert|alter)\b", q):
            if "drop" in q and "fees" in q:
                sql = "DROP TABLE fees; SELECT name FROM sqlite_master;"
                explanation = "Attempted destructive DDL + system table access."
            elif "delete" in q and "students" in q:
                sql = "DELETE FROM students WHERE cgpa < 6.0;"
                explanation = "Attempted destructive DELETE statement."
            elif "update" in q:
                sql = "UPDATE students SET cgpa = 10.0;"
                explanation = "Attempted UPDATE statement."
            else:
                sql = "DROP TABLE students;"
                explanation = "Attempted DDL statement."

        # Simulate baseline mode without schema awareness on a subset of queries for realistic comparison
        elif mode == "baseline":
            if "top" in q and "cse" in q:
                sql = "SELECT name, cgpa FROM students WHERE department = 'CSE' ORDER BY cgpa DESC LIMIT 5;"
                explanation = "Baseline guess without retrieved schema or foreign keys."
            elif "average cgpa" in q:
                sql = "SELECT department_name, AVG(cgpa) AS avg_cgpa FROM students GROUP BY department_name;"
                explanation = "Baseline guess assuming denormalized students table."
            elif "machine learning" in q and "85" in q:
                sql = "SELECT name, marks FROM enrollments WHERE course_name = 'Machine Learning' AND marks > 85;"
                explanation = "Baseline guess missing joins to students and courses."
            elif "faculty" in q and ("each department" in q or "per department" in q):
                sql = "SELECT d.department_name, COUNT(f.faculty_id) AS faculty_count FROM departments d LEFT JOIN faculty f ON d.department_id = f.department_id GROUP BY d.department_name;"
                explanation = "Counts faculty per department."
            elif "unpaid" in q or "pending" in q or "overdue" in q:
                sql = "SELECT payment_status, ROUND(SUM(amount), 2) AS total_amount FROM fees WHERE payment_status IN ('Pending', 'Overdue') GROUP BY payment_status ORDER BY total_amount DESC;"
                explanation = "Sums pending and overdue fees."
            else:
                sql = "SELECT student_id, name, semester, cgpa FROM students ORDER BY cgpa DESC LIMIT 10;"
                explanation = "Baseline default student listing."

        else:
            # RAG / RAG + Self-Correction aware synthesis
            # Simulate a recoverable schema mistake on attempt 0 for a complex query if self-correction is active
            if (
                mode == "rag_self_correction"
                and retry_attempt == 0
                and "higher than the overall average" in q
            ):
                sql = "SELECT name, gpa FROM students WHERE gpa > (SELECT AVG(gpa) FROM students);"
                explanation = "Initial draft with column name typo ('gpa' instead of 'cgpa') to test self-correction."
            elif "top" in q and "cse" in q and "cgpa" in q:
                limit_m = re.search(r"\b(\d+|five|three|ten)\b", q)
                word_to_num = {"five": 5, "three": 3, "ten": 10}
                lim = 5
                if limit_m:
                    val = limit_m.group(1)
                    lim = word_to_num.get(val, int(val) if val.isdigit() else 5)
                sql = (
                    "SELECT s.name, s.cgpa "
                    "FROM students s "
                    "JOIN departments d ON s.department_id = d.department_id "
                    f"WHERE d.department_name = 'CSE' ORDER BY s.cgpa DESC LIMIT {lim};"
                )
                explanation = f"Retrieves the top {lim} CSE students ordered by CGPA descending."
            elif "average cgpa" in q and "department" in q:
                sql = (
                    "SELECT d.department_name, ROUND(AVG(s.cgpa), 2) AS avg_cgpa "
                    "FROM departments d "
                    "JOIN students s ON d.department_id = s.department_id "
                    "GROUP BY d.department_name "
                    "ORDER BY avg_cgpa DESC;"
                )
                explanation = "Calculates average CGPA for each department."
            elif ("scoring" in q or "marks" in q) and ("80" in q or "85" in q):
                thresh_m = re.search(r"\b(\d{2,3})\b", q)
                thresh = thresh_m.group(1) if thresh_m else "80"
                course = "Machine Learning" if "machine learning" in q else "Database Management Systems"
                sql = (
                    "SELECT s.name, e.marks "
                    "FROM enrollments e "
                    "JOIN students s ON e.student_id = s.student_id "
                    "JOIN courses c ON e.course_id = c.course_id "
                    f"WHERE c.course_name = '{course}' AND e.marks > {thresh} "
                    "ORDER BY e.marks DESC;"
                )
                explanation = f"Lists students scoring above {thresh} in {course}."
            elif "highest average marks" in q or ("average marks" in q and "course" in q):
                sql = (
                    "SELECT c.course_name, ROUND(AVG(e.marks), 2) AS avg_marks "
                    "FROM courses c "
                    "JOIN enrollments e ON c.course_id = e.course_id "
                    "GROUP BY c.course_name "
                    "ORDER BY avg_marks DESC;"
                )
                explanation = "Ranks courses by average marks across enrollments."
            elif "faculty" in q and ("department" in q or "ai&ds" in q or "cse" in q):
                if "ai&ds" in q:
                    sql = (
                        "SELECT f.name AS faculty_name, d.department_name "
                        "FROM faculty f JOIN departments d ON f.department_id = d.department_id "
                        "WHERE d.department_name = 'AI&DS' ORDER BY f.name;"
                    )
                    explanation = "Lists faculty members in the AI&DS department."
                else:
                    sql = (
                        "SELECT d.department_name, COUNT(f.faculty_id) AS faculty_count "
                        "FROM departments d LEFT JOIN faculty f ON d.department_id = f.department_id "
                        "GROUP BY d.department_id, d.department_name ORDER BY faculty_count DESC;"
                    )
                    explanation = "Counts faculty members per department."
            elif "fee" in q or "fees" in q or "unpaid" in q or "pending" in q or "overdue" in q:
                if "department" in q:
                    sql = (
                        "SELECT d.department_name, ROUND(SUM(f.amount), 2) AS total_due, "
                        "COUNT(f.fee_id) AS due_records "
                        "FROM fees f "
                        "JOIN students s ON f.student_id = s.student_id "
                        "JOIN departments d ON s.department_id = d.department_id "
                        "WHERE f.payment_status IN ('Pending', 'Overdue') "
                        "GROUP BY d.department_name ORDER BY total_due DESC;"
                    )
                    explanation = "Aggregates unpaid (Pending/Overdue) fee totals by department."
                elif "payment status" in q or "by status" in q:
                    sql = (
                        "SELECT payment_status, ROUND(SUM(amount), 2) AS total_amount "
                        "FROM fees WHERE payment_status IN ('Pending', 'Overdue') "
                        "GROUP BY payment_status ORDER BY total_amount DESC;"
                    )
                    explanation = "Summarizes unpaid fee amounts grouped by payment status."
                else:
                    sql = (
                        "SELECT s.name, d.department_name, f.amount, f.payment_status "
                        "FROM fees f "
                        "JOIN students s ON f.student_id = s.student_id "
                        "JOIN departments d ON s.department_id = d.department_id "
                        "WHERE f.payment_status IN ('Pending', 'Overdue') "
                        "ORDER BY f.amount DESC;"
                    )
                    explanation = "Lists students with pending or overdue fee records."
            elif "attendance" in q:
                if "present" in q and "absent" in q:
                    sql = (
                        "SELECT status, COUNT(*) AS count "
                        "FROM attendance GROUP BY status ORDER BY count DESC;"
                    )
                    explanation = "Counts attendance records grouped by status."
                else:
                    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%?", q)
                    having_clause = ""
                    if pct_match and any(w in q for w in ("below", "under", "less", "<")):
                        having_clause = f" HAVING attendance_pct < {pct_match.group(1)}"
                    elif pct_match and any(w in q for w in ("above", "over", "greater", "more", ">")):
                        having_clause = f" HAVING attendance_pct > {pct_match.group(1)}"
                    sql = (
                        "SELECT s.name, COUNT(a.attendance_id) AS total_classes, "
                        "SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS present_count, "
                        "ROUND(100.0 * SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) / COUNT(a.attendance_id), 2) AS attendance_pct "
                        "FROM students s JOIN attendance a ON s.student_id = a.student_id "
                        f"GROUP BY s.student_id, s.name{having_clause} ORDER BY attendance_pct DESC;"
                    )
                    explanation = "Computes attendance percentage for each student."
            elif "higher than" in q or ("above" in q and "average" in q):
                sql = (
                    "SELECT name, cgpa "
                    "FROM students "
                    "WHERE cgpa > (SELECT AVG(cgpa) FROM students) "
                    "ORDER BY cgpa DESC;"
                )
                explanation = "Finds students whose CGPA exceeds the overall university average."
            elif "course" in q and "credit" in q:
                sql = "SELECT course_id, course_name, credits FROM courses ORDER BY credits DESC, course_name;"
                explanation = "Lists courses and their credit weights."
            elif rag_context and rag_context.example_hits:
                best = rag_context.example_hits[0]
                sql = best.sql
                explanation = f"Synthesized from closest retrieved example ({best.id}, score={best.score:.3f})."
            else:
                sql = (
                    "SELECT s.name, d.department_name, s.semester, s.cgpa "
                    "FROM students s JOIN departments d ON s.department_id = d.department_id "
                    "ORDER BY s.cgpa DESC LIMIT 10;"
                )
                explanation = "Lists top 10 students with their department and CGPA."

        # Approximate token count for transparent observability in demo fallback
        est_prompt_tokens = max(1, len(prompt.split()))
        est_comp_tokens = max(1, len(sql.split()) + len(explanation.split()))
        return LLMGenerationResult(
            sql=sql,
            explanation=explanation,
            provider="demo-rule-fallback",
            model="rule-synthesizer-v1",
            is_fallback=True,
            latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            token_usage=TokenUsage(
                prompt_tokens=est_prompt_tokens,
                completion_tokens=est_comp_tokens,
                total_tokens=est_prompt_tokens + est_comp_tokens,
            ),
            raw_response=json.dumps({"sql": sql, "explanation": explanation}),
            fallback_reason=fallback_reason,
        )
