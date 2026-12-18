"""FastAPI entrypoint for the AI Image Detection backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db.repository import HistoryRepository
from app.ml.detector import ImageDetector
from app.routes.detect import router as detect_router
from app.routes.history import router as history_router
from app.routes.research import router as research_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.repository = HistoryRepository(settings)
    app.state.detector = ImageDetector(settings)
    try:
        yield
    finally:
        app.state.detector.shutdown()
        app.state.repository.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "BCA Semester AI/ML Research API for probabilistic detection of AI-generated "
        "vs real photographs with Grad-CAM explainability."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detect_router)
app.include_router(history_router)
app.include_router(research_router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }
