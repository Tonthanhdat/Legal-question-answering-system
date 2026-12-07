# FILE MAP — backend_api/main.py
#
# Vai trò:
# - Entry point của FastAPI backend chạy trong container `backend`.
# - Tạo đối tượng `app`, đăng ký toàn bộ router và cung cấp endpoint kiểm tra
#   trạng thái ở `/` và `/health`.
#
# Luồng runtime:
# frontend_web/app.js -> Nginx proxy `/api/` -> app này -> router tương ứng.
# `settings.api_prefix` mặc định là `/api/v1`, vì vậy các router được expose
# dưới `/api/v1/auth`, `/api/v1/chat`, `/api/v1/ingestion` và `/api/v1` cho
# nhóm query.
#
# Thành phần:
# - `settings`: BackendSettings được cache ở tầng dependency/config; quyết định
#   prefix API, auth, upload directory và các thông số pipeline.
# - `auth_router`: login/session/logout.
# - `ingestion_router`: preview, upload, task status, review, publish/lifecycle.
# - `query_router`: tìm kiếm, library, document detail, artifact report và RAG.
# - `chat_router`: tạo/lưu/đổi tên/archive chat session và chat turns.
#
# Trạng thái endpoint:
# - `/` chỉ phản ánh backend đã import/khởi động, không kiểm tra MongoDB hay
#   worker; `status` hiện là chuỗi mô tả phase.
# - `/health` luôn trả `{"status": "ok"}` khi process FastAPI còn phục vụ;
#   đây không phải health check đầy đủ cho các dependency bên ngoài.
#
# File nên đọc tiếp: config.py, dependencies.py, schemas.py và bốn router.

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
