# FILE MAP — backend_api/config.py
#
# Vai trò: gom cấu hình riêng của API từ environment hoặc `.env.keys`, sau đó
# trả về immutable `BackendSettings`. File này không gọi database; nó chỉ chuẩn
# bị dependency cho backend.
#
# Biến/cấu hình chính:
# - `AuthSeedUser`: username/password/role/display_name của user seed.
# - `BackendSettings.upload_dir`: thư mục upload dùng chung với worker.
# - `upload_staging_dir`: `${UPLOAD_DIR}/staging`, nơi file còn chờ Celery.
# - `api_prefix`: mặc định `/api/v1`.
# - `admin_api_token`: token legacy/admin fallback.
# - `auth_users`: danh sách parse từ `AUTH_USERS`, format user:password:role[:name].
# - `auth_session_ttl_hours`: thời hạn session, tối thiểu 1 giờ.
# - `auth_enabled`: True khi có ít nhất một user hợp lệ.
# - `llamaparse_*`: bật OCR preview khi có `LLAMAPARSE_API_KEY`.
# - `pipeline`: Settings của MongoDB/Neo4j/MinIO/Qdrant/Redis từ data_pipeline.
#
# Trạng thái cấu hình:
# - Không có AUTH_USERS và không có ADMIN_API_TOKEN: auth có thể ở trạng thái
#   chưa cấu hình; dependency sẽ quyết định endpoint nào được mở.
# - Có ADMIN_API_TOKEN nhưng chưa có user `admin`: tự thêm admin seed dùng token
#   làm password.
# - Có LLAMAPARSE_API_KEY: preview thử OCR cloud, lỗi OCR vẫn fallback extract
#   local; không có key: preview local với `ocr_status=disabled`.
#
# Hàm đầu mối: `_parse_auth_users()` và `get_settings()`.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from data_pipeline.config import Settings as PipelineSettings
from data_pipeline.config import get_settings as get_pipeline_settings
from shared_config.secrets import get_setting


@dataclass(frozen=True, slots=True)
class AuthSeedUser:
    username: str
    password: str
    role: Literal["admin", "editor", "viewer"]
    display_name: str | None = None


@dataclass(frozen=True, slots=True)
class BackendSettings:
    upload_dir: Path
    upload_staging_dir: Path
    api_prefix: str
    admin_api_token: str
    auth_users: tuple[AuthSeedUser, ...]
    auth_session_ttl_hours: int
    auth_enabled: bool
    llamaparse_api_key: str
    llamaparse_base_url: str
    llamaparse_enabled: bool
    llamaparse_poll_seconds: float
    llamaparse_timeout_seconds: int
    pipeline: PipelineSettings


def _parse_auth_users(raw_value: str | None) -> list[AuthSeedUser]:
    users: list[AuthSeedUser] = []
    if not raw_value:
        return users

    for raw_entry in raw_value.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        parts = [part.strip() for part in entry.split(":")]
        if len(parts) < 3:
            continue
        username, password, role = parts[:3]
        display_name = parts[3] if len(parts) >= 4 and parts[3] else None
        if not username or not password or role not in {"admin", "editor", "viewer"}:
            continue
        users.append(
            AuthSeedUser(
                username=username,
                password=password,
                role=role,
                display_name=display_name,
            )
        )
    return users


def get_settings() -> BackendSettings:
    upload_dir = Path(get_setting("UPLOAD_DIR", "/app/shared_uploads")).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    upload_staging_dir = (upload_dir / "staging").resolve()
    upload_staging_dir.mkdir(parents=True, exist_ok=True)
    admin_api_token = get_setting("ADMIN_API_TOKEN", "") or ""
    auth_users = _parse_auth_users(get_setting("AUTH_USERS", ""))
    if admin_api_token and not any(user.username == "admin" for user in auth_users):
        auth_users.append(
            AuthSeedUser(
                username="admin",
                password=admin_api_token,
                role="admin",
                display_name="Admin",
            )
        )
    auth_session_ttl_hours = int(get_setting("AUTH_SESSION_TTL_HOURS", "24") or "24")
    llamaparse_api_key = get_setting("LLAMAPARSE_API_KEY", "") or ""
    llamaparse_base_url = get_setting("LLAMAPARSE_BASE_URL", "https://api.cloud.llamaindex.ai") or "https://api.cloud.llamaindex.ai"
    llamaparse_poll_seconds = float(get_setting("LLAMAPARSE_POLL_SECONDS", "2.0") or "2.0")
    llamaparse_timeout_seconds = int(get_setting("LLAMAPARSE_TIMEOUT_SECONDS", "45") or "45")
    return BackendSettings(
        upload_dir=upload_dir,
        upload_staging_dir=upload_staging_dir,
        api_prefix=get_setting("API_PREFIX", "/api/v1"),
        admin_api_token=admin_api_token,
        auth_users=tuple(auth_users),
        auth_session_ttl_hours=max(auth_session_ttl_hours, 1),
        auth_enabled=bool(auth_users),
        llamaparse_api_key=llamaparse_api_key,
        llamaparse_base_url=llamaparse_base_url.rstrip("/"),
        llamaparse_enabled=bool(llamaparse_api_key),
        llamaparse_poll_seconds=max(llamaparse_poll_seconds, 0.5),
        llamaparse_timeout_seconds=max(llamaparse_timeout_seconds, 5),
        pipeline=get_pipeline_settings(),
    )
