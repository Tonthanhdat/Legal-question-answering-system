# FILE MAP — backend_api/dependencies.py
#
# Vai trò: dependency injection cho settings, MongoDB, Celery và kiểm soát quyền.
# Mỗi request có thể lấy `MongoHandler` mới rồi đóng trong generator `finally`;
# Celery dùng Redis broker/backend theo Settings.
#
# Mô hình auth:
# - `AuthenticatedUser` là user đã xác thực, gồm username/role/display_name.
# - Bearer token được tìm trong `auth_sessions` của MongoDB.
# - `x-admin-token` là cơ chế admin token riêng, được so với ADMIN_API_TOKEN.
# - `_auth_not_configured()` cho biết hệ thống chưa có user/token để tránh bắt
#   login trong môi trường local chưa cấu hình.
#
# Các mức quyền và tác động:
# - `viewer`: xem nội dung công khai, search/library/chat tùy endpoint.
# - `editor`: thêm preview/upload và theo dõi task ingestion.
# - `admin`: các thao tác quản trị, publish/reject/lifecycle và dữ liệu chưa công bố.
# - `require_authenticated_user`, `require_viewer_access`,
#   `require_editor_access`, `require_admin_access`: dependency ném HTTP 401/403
#   khi token thiếu, hết hạn hoặc role không đủ.
# - `can_access_unpublished`: trả bool thay vì ném lỗi, dùng khi lọc document.
#
# Trạng thái auth: chưa cấu hình -> cho phép chế độ local theo rule endpoint;
# session hợp lệ -> xác định role; session hết hạn/không tồn tại -> anonymous.

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

from celery import Celery
from fastapi import Depends, Header, HTTPException, status

from backend_api.config import BackendSettings, get_settings
from data_pipeline.db_handlers import MongoHandler


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    username: str
    role: str
    display_name: str | None = None
    auth_mode: str = "session"
    expires_at: str | None = None


ROLE_LEVELS = {
    "viewer": 1,
    "editor": 2,
    "admin": 3,
}


@lru_cache(maxsize=1)
def get_backend_settings() -> BackendSettings:
    return get_settings()


@lru_cache(maxsize=1)
def get_celery_app() -> Celery:
    settings = get_backend_settings()
    return Celery(
        "law_backend_client",
        broker=settings.pipeline.celery_broker_url,
        backend=settings.pipeline.celery_backend_url,
    )


def get_mongo_handler() -> Iterator[MongoHandler]:
    settings = get_backend_settings()
    handler = MongoHandler(settings.pipeline)
    try:
        yield handler
    finally:
        handler.close()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _auth_not_configured() -> bool:
    settings = get_backend_settings()
    return not settings.auth_enabled and not settings.admin_api_token.strip()


def _valid_admin_token(x_admin_token: str | None) -> bool:
    settings = get_backend_settings()
    expected = settings.admin_api_token.strip()
    if not expected:
        return _auth_not_configured()
    return x_admin_token == expected


def _parse_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    cleaned = token.strip()
    return cleaned or None


def _session_user_from_token(session_token: str) -> AuthenticatedUser | None:
    settings = get_backend_settings()
    handler = MongoHandler(settings.pipeline)
    try:
        session_doc = handler.auth_session_collection.find_one(
            {"session_token": session_token, "revoked_at": {"$exists": False}},
            {"_id": 0},
        )
        if not session_doc:
            return None

        expires_at_raw = str(session_doc.get("expires_at") or "").strip()
        if not expires_at_raw:
            return None
        expires_at = datetime.fromisoformat(expires_at_raw)
        if expires_at <= _utc_now():
            handler.auth_session_collection.update_one(
                {"session_token": session_token},
                {"$set": {"revoked_at": _utc_now().isoformat(), "revoked_reason": "expired"}},
            )
            return None

        handler.auth_session_collection.update_one(
            {"session_token": session_token},
            {"$set": {"last_used_at": _utc_now().isoformat()}},
        )
        return AuthenticatedUser(
            username=str(session_doc.get("username") or ""),
            role=str(session_doc.get("role") or "viewer"),
            display_name=(str(session_doc.get("display_name")) if session_doc.get("display_name") else None),
            auth_mode="session",
            expires_at=expires_at_raw,
        )
    finally:
        handler.close()


def get_optional_current_user(
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
) -> AuthenticatedUser | None:
    if _auth_not_configured():
        return AuthenticatedUser(
            username="open-mode",
            role="admin",
            display_name="Open mode",
            auth_mode="open",
        )

    if _valid_admin_token(x_admin_token):
        return AuthenticatedUser(
            username="admin-token",
            role="admin",
            display_name="Admin Token",
            auth_mode="admin_token",
        )

    session_token = _parse_bearer_token(authorization)
    if not session_token:
        return None
    return _session_user_from_token(session_token)


def _has_role(user: AuthenticatedUser | None, required_role: str) -> bool:
    if user is None:
        return False
    return ROLE_LEVELS.get(str(user.role), 0) >= ROLE_LEVELS.get(required_role, 0)


def require_admin_token(x_admin_token: str | None = Header(default=None)) -> None:
    if _valid_admin_token(x_admin_token):
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Admin token is required for this action.",
    )


def is_admin_token(
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
) -> bool:
    user = get_optional_current_user(authorization=authorization, x_admin_token=x_admin_token)
    return _has_role(user, "admin")


def _resolve_role_dependency(required_role: str, user: AuthenticatedUser | None) -> AuthenticatedUser:
    if _auth_not_configured():
        return user or AuthenticatedUser(
            username="open-mode",
            role="admin",
            display_name="Open mode",
            auth_mode="open",
        )
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is required for this action.",
        )
    if not _has_role(user, required_role):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"{required_role.title()} role is required for this action.",
        )
    return user


def require_authenticated_user(
    user: AuthenticatedUser | None = Depends(get_optional_current_user),
) -> AuthenticatedUser:
    return _resolve_role_dependency("viewer", user)


def require_viewer_access(
    user: AuthenticatedUser | None = Depends(get_optional_current_user),
) -> AuthenticatedUser:
    return _resolve_role_dependency("viewer", user)


def require_editor_access(
    user: AuthenticatedUser | None = Depends(get_optional_current_user),
) -> AuthenticatedUser:
    return _resolve_role_dependency("editor", user)


def require_admin_access(
    user: AuthenticatedUser | None = Depends(get_optional_current_user),
) -> AuthenticatedUser:
    return _resolve_role_dependency("admin", user)


def can_access_unpublished(
    user: AuthenticatedUser | None = Depends(get_optional_current_user),
) -> bool:
    if _auth_not_configured():
        return True
    return _has_role(user, "editor")
