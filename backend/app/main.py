"""FastAPI application entrypoint and lifecycle management for StemForge Studio."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.db.repository import ProjectRepository
from app.jobs.queue import AudioJobQueue
from app.jobs.ws_manager import WebSocketManager


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create a configured StemForge Studio FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        repository = ProjectRepository(resolved_settings)
        await repository.initialize()
        ws_manager = WebSocketManager()
        job_queue = AudioJobQueue(
            settings=resolved_settings,
            repository=repository,
            ws_manager=ws_manager,
        )
        await job_queue.start()

        app.state.settings = resolved_settings
        app.state.repository = repository
        app.state.ws_manager = ws_manager
        app.state.job_queue = job_queue

        try:
            yield
        finally:
            await job_queue.stop()

    app = FastAPI(
        title="StemForge Studio Engine",
        description="Motor de processamento DSP, streaming parcial e separação sonora por IA do StemForge Studio.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    app.include_router(api_router)
    return app


app = create_app()
