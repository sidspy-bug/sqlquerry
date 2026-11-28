# QueryAI — Conversational Database Intelligence Platform

QueryAI converts natural-language questions into validated, schema-aware, read-only SQL queries and retrieves real-time analytics from relational databases.

## Architecture Highlights

- **Module 1 — Database Schema Intelligence** ([`backend/services/schema_inspector.py`](backend/services/schema_inspector.py)): SQLAlchemy introspection + business terminology + RBAC role filtering + authorized sample values.
- **Module 2 — Embedding Engine** ([`backend/services/embedding_engine.py`](backend/services/embedding_engine.py)): 384-dimensional L2-normalized embeddings via `all-MiniLM-L6-v2` (with deterministic hashing fallback if offline).
- **Module 3 — Dual RAG Engine** ([`backend/services/rag_engine.py`](backend/services/rag_engine.py)): Separate FAISS `IndexFlatIP` indexes for **Schema RAG** and **Few-Shot SQL RAG**.
- **Module 4 — Schema Linking** ([`backend/services/schema_linker.py`](backend/services/schema_linker.py)): Semantic + lexical + value matching + BFS foreign-key join path expansion.
- **Module 5 — Prompt Builder & LLM Engine** ([`backend/services/prompt_builder.py`](backend/services/prompt_builder.py), [`backend/services/llm_engine.py`](backend/services/llm_engine.py)): Groq API primary (plus OpenAI/Gemini adapters and transparent offline demo synthesizer).
- **Module 6 — SQLGlot AST Validator & Read-Only Executor** ([`backend/services/sql_validator.py`](backend/services/sql_validator.py), [`backend/services/query_executor.py`](backend/services/query_executor.py)): Single-statement SELECT enforcement, DML/DDL/system-table rejection, RBAC authorization, SQLite `mode=ro` + `set_authorizer` + timeout + row cap.
- **Module 7 — Bounded Self-Correction** ([`backend/services/self_correction.py`](backend/services/self_correction.py)): `MAX_RETRIES=3` feedback loop for correctable schema/syntax errors (never retries authorization failures).
- **Evaluation Mode** ([`backend/services/evaluator.py`](backend/services/evaluator.py)): Compares `Baseline LLM` vs. `LLM + RAG` vs. `LLM + RAG + Self-Correction`.

## Quick Start

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   copy .env.example .env
   # Add your GROQ_API_KEY or NVIDIA_API_KEY (Nemotron 8B) in .env
   # Optional: runs with offline demo fallback if no API key is set
   ```

3. **Seed the University Management SQLite database:**
   ```bash
   python -m database.seed
   ```

4. **Launch the Streamlit Observability Dashboard:**
   ```bash
   streamlit run frontend/app.py
   ```

5. **Optional — Launch the FastAPI REST API:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
   Interactive API docs: `http://localhost:8000/docs`

6. **Run the Test Suite:**
   ```bash
   pytest -v
   ```

7. **Docker Compose (API + Frontend):**
   ```bash
   docker compose up --build
   ```

## Deploy to Streamlit Community Cloud (Zero Terminal After Push)

1. Push this repository to GitHub (e.g., via VS Code Source Control or GitHub Desktop).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repository (`sidspy-bug/sqlquerry`), branch `main`, and **Main file path**: `frontend/app.py`.
4. Open **Advanced settings → Secrets** and paste your LLM configuration:
   ```toml
   LLM_PROVIDER = "nvidia"
   NVIDIA_API_KEY = "your-openrouter-or-nvidia-key"
   NVIDIA_BASE_URL = "https://openrouter.ai/api/v1"
   NVIDIA_MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"
   ```
5. Click **Deploy** — QueryAI automatically seeds `database/university.db` and builds the FAISS vector indexes on first boot.

