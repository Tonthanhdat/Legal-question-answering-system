from __future__ import annotations

from fastapi import FastAPI

from backend_api.config import get_settings
from backend_api.routers.auth import router as auth_router
from backend_api.routers.chat import router as chat_router
from backend_api.routers.ingestion import router as ingestion_router
from backend_api.routers.query import router as query_router
from backend_api.schemas import HealthResponse, RootResponse


settings = get_settings()

app = FastAPI(
    title="Law QA Backend API",
    version="0.2.0",
    description="Backend API for document ingestion and task orchestration.",
)

app.include_router(auth_router, prefix=settings.api_prefix)
app.include_router(ingestion_router, prefix=settings.api_prefix)
app.include_router(query_router, prefix=settings.api_prefix)
app.include_router(chat_router, prefix=settings.api_prefix)


@app.get("/", response_model=RootResponse)
def root() -> RootResponse:
    return RootResponse(
        service="backend_api",
        status="ingestion_api_ready",
        phase="product_system_mode_seed_runtime",
    )


@app.get("/health", response_model=HealthResponse)
def healthcheck() -> HealthResponse:
    return HealthResponse(status="ok")
