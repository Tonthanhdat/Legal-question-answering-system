# FILE MAP — data_pipeline/config.py
#
# Vai trò: cấu hình hạ tầng dùng chung cho backend và worker.
# `Settings` là immutable snapshot của MongoDB, Neo4j, MinIO, Qdrant và Redis.
# `get_settings()` đọc environment trước, sau đó fallback `.env.keys` qua
# `shared_config.secrets.get_setting()`.
#
# Field quan trọng:
# - `mongo_uri`, `mongo_database`: database document/task/chat/auth.
# - `neo4j_uri/user/password`: legal graph và relation expansion.
# - `minio_endpoint`, credential, bucket, prefix staging/published/exports:
#   lưu file gốc và file export; public endpoint dùng để tạo presigned URL.
# - `qdrant_url`, `qdrant_collection`, `embedding_model_name`:
#   vector index; `vector_indexing_enabled=False` mặc định thì ingestion không
#   load model và `upsert_document()` trả 0.
# - `celery_broker_url`, `celery_backend_url`: Redis queue/result.
#
# Trạng thái quan trọng: `MINIO_SECURE` đổi scheme; `VECTOR_INDEXING_ENABLED`
# bật thêm Qdrant + SentenceTransformer; thiếu biến sẽ dùng localhost/default
# phù hợp chạy ngoài Docker.

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from shared_config.secrets import get_setting


def _get_bool(name: str, default: bool) -> bool:
    raw_value = get_setting(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _derive_minio_public_endpoint(endpoint: str, *, secure: bool) -> str:
    scheme = "https" if secure else "http"
    parsed = urlparse(endpoint if "://" in endpoint else f"{scheme}://{endpoint}")
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if secure else 9000)

    if host in {"minio", "law_minio"}:
        host = "localhost"

    return f"{scheme}://{host}:{port}"


@dataclass(frozen=True, slots=True)
class Settings:
    mongo_uri: str
    mongo_database: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    minio_endpoint: str
    minio_access_key: str
    minio_secret_key: str
    minio_secure: bool
    minio_bucket: str
    minio_prefix: str
    minio_staging_prefix: str
    minio_published_prefix: str
    minio_exports_prefix: str
    minio_public_endpoint: str
    qdrant_url: str
    qdrant_collection: str
    embedding_model_name: str
    vector_indexing_enabled: bool
    celery_broker_url: str
    celery_backend_url: str


def get_settings() -> Settings:
    minio_secure = _get_bool("MINIO_SECURE", False)
    minio_endpoint = get_setting("MINIO_ENDPOINT", "localhost:9000")
    minio_prefix = get_setting("MINIO_PREFIX", "docs") or "docs"
    return Settings(
        mongo_uri=get_setting("MONGO_URI", "mongodb://admin:admin123@localhost:27017/"),
        mongo_database=get_setting("MONGO_DATABASE", "LawDatabase"),
        neo4j_uri=get_setting("NEO4J_URI", "neo4j://localhost:7687"),
        neo4j_user=get_setting("NEO4J_USER", "neo4j"),
        neo4j_password=get_setting("NEO4J_PASSWORD", "password123"),
        minio_endpoint=minio_endpoint,
        minio_access_key=get_setting("MINIO_ACCESS_KEY", "minioadmin"),
        minio_secret_key=get_setting("MINIO_SECRET_KEY", "minioadmin"),
        minio_secure=minio_secure,
        minio_bucket=get_setting("MINIO_BUCKET", "law-documents"),
        minio_prefix=minio_prefix,
        minio_staging_prefix=get_setting("MINIO_STAGING_PREFIX", f"{minio_prefix}/staging") or f"{minio_prefix}/staging",
        minio_published_prefix=get_setting("MINIO_PUBLISHED_PREFIX", f"{minio_prefix}/published") or f"{minio_prefix}/published",
        minio_exports_prefix=get_setting("MINIO_EXPORTS_PREFIX", f"{minio_prefix}/exports") or f"{minio_prefix}/exports",
        minio_public_endpoint=get_setting(
            "MINIO_PUBLIC_ENDPOINT",
            _derive_minio_public_endpoint(minio_endpoint, secure=minio_secure),
        ),
        qdrant_url=get_setting("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=get_setting("QDRANT_COLLECTION", "law_chunks"),
        embedding_model_name=get_setting("EMBEDDING_MODEL_NAME", "BAAI/bge-m3"),
        vector_indexing_enabled=_get_bool("VECTOR_INDEXING_ENABLED", False),
        celery_broker_url=get_setting(
            "CELERY_BROKER_URL",
            get_setting("REDIS_URL", "redis://localhost:6379/0"),
        ),
        celery_backend_url=get_setting(
            "CELERY_BACKEND_URL",
            get_setting("REDIS_URL", "redis://localhost:6379/0"),
        ),
    )
