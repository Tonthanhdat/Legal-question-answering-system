# FILE MAP — shared_config/secrets.py
#
# Vai trò: nguồn đọc cấu hình bí mật chung cho backend, worker và RAG.
# Ưu tiên environment process; nếu thiếu thì đọc file `.env.keys` hoặc đường dẫn
# từ `LAW_QA_SECRETS_FILE`. File parser hỗ trợ comment, `export KEY=VALUE` và
# quote đơn/đôi; không log giá trị bí mật.
#
# `load_local_secrets()` được lru_cache để tránh đọc file mỗi lần get_setting();
# `refresh_local_secrets()` xóa cache khi cần reload. Vì environment có ưu tiên,
# thay đổi `.env.keys` sau khi process chạy cần refresh/restart mới chắc chắn có hiệu lực.

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os


SECRETS_FILE_ENV_NAME = "LAW_QA_SECRETS_FILE"
DEFAULT_SECRETS_FILENAME = ".env.keys"


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def get_secrets_file_path() -> Path:
    override = os.getenv(SECRETS_FILE_ENV_NAME)
    if override:
        return Path(override).expanduser().resolve()
    return get_project_root() / DEFAULT_SECRETS_FILENAME


def _strip_wrapping_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists() or not path.is_file():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        values[key] = _strip_wrapping_quotes(value.strip())
    return values


@lru_cache(maxsize=1)
def load_local_secrets() -> dict[str, str]:
    return _parse_env_file(get_secrets_file_path())


def refresh_local_secrets() -> None:
    load_local_secrets.cache_clear()


def get_setting(name: str, default: str | None = None) -> str | None:
    env_value = os.getenv(name)
    if env_value is not None:
        return env_value
    return load_local_secrets().get(name, default)


def has_setting(name: str) -> bool:
    return get_setting(name) is not None
