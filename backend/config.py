"""Application configuration and logging setup for QueryAI."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "QueryAI"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = Field(default=f"sqlite:///{(BASE_DIR / 'database' / 'university.db').as_posix()}")
    max_result_rows: int = 500
    query_timeout_seconds: int = 5

    # LLM configuration
    llm_provider: str = "groq"  # groq | nvidia | openai | gemini | demo
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "nvidia/nemotron-3-nano-30b-a3b:free"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    llm_temperature: float = 0.0

    # Embedding & RAG
    embedding_backend: str = "sentence_transformers"  # sentence_transformers | hashing
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_store_dir: str = str(BASE_DIR / "vector_store")
    knowledge_base_dir: str = str(BASE_DIR / "knowledge_base")
    logs_dir: str = str(BASE_DIR / "logs")

    schema_top_k: int = 4
    examples_top_k: int = 3
    max_retries: int = 3

    # API / Frontend
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    streamlit_port: int = 8501
    api_base_url: str = "http://localhost:8000"

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (BASE_DIR / p)

    @property
    def resolved_database_url(self) -> str:
        if self.database_url.startswith("sqlite:///"):
            raw = self.database_url.replace("sqlite:///", "", 1)
            p = self.resolve_path(raw)
            return f"sqlite:///{p.as_posix()}"
        return self.database_url


def configure_logging(settings: Settings) -> logging.Logger:
    """Configure structured console and file logging."""
    logs_path = settings.resolve_path(settings.logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)
    log_file = logs_path / "queryai.log"

    root = logging.getLogger("queryai")
    if not root.handlers:
        level = getattr(logging, settings.log_level.upper(), logging.INFO)
        root.setLevel(level)
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(stream_handler)
        root.addHandler(file_handler)
    return root


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    configure_logging(settings)
    return settings
