"""Shared pytest fixtures for QueryAI unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import BASE_DIR, Settings
from backend.main import create_app
from backend.services.orchestrator import QueryOrchestrator
from database.seed import seed_database


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    db_path = tmp_path / "university.db"
    seed_database(db_path, reset=True)

    vs_dir = tmp_path / "vector_store"
    logs_dir = tmp_path / "logs"
    vs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        app_env="test",
        database_url=f"sqlite:///{db_path.as_posix()}",
        llm_provider="demo",
        embedding_backend="hashing",
        vector_store_dir=str(vs_dir),
        knowledge_base_dir=str(BASE_DIR / "knowledge_base"),
        logs_dir=str(logs_dir),
        max_retries=3,
        max_result_rows=500,
    )


@pytest.fixture()
def orchestrator(test_settings: Settings) -> QueryOrchestrator:
    return QueryOrchestrator(test_settings)


@pytest.fixture()
def api_client(test_settings: Settings):
    app = create_app(custom_settings=test_settings)
    with TestClient(app) as client:
        yield client
