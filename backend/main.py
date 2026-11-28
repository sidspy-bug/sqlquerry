"""FastAPI application entry point for QueryAI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.config import Settings, get_settings
from backend.services.orchestrator import QueryOrchestrator


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.orchestrator = QueryOrchestrator(settings)
        yield

    app = FastAPI(
        title="QueryAI API",
        description="Context-aware conversational database intelligence platform with RAG, Schema Linking, SQLGlot AST validation, and bounded self-correction.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
