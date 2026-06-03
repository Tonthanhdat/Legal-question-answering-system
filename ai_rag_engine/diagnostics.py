from __future__ import annotations

import json
import os
from urllib.parse import urlparse

from ai_rag_engine.config import get_settings


def _extract_host(raw_value: str) -> str:
    if "://" in raw_value:
        return urlparse(raw_value).hostname or ""
    if ":" in raw_value:
        return raw_value.rsplit(":", 1)[0]
    return raw_value


def _is_local_host(host: str) -> bool:
    normalized = host.strip().lower()
    return normalized in {"localhost", "127.0.0.1", "::1"}


def _running_in_container() -> bool:
    return os.path.exists("/.dockerenv")


def build_report() -> dict[str, object]:
    settings = get_settings()
    pipeline = settings.pipeline

    report = {
        "running_in_container": _running_in_container(),
        "mongo_uri": pipeline.mongo_uri,
        "neo4j_uri": pipeline.neo4j_uri,
        "qdrant_url": pipeline.qdrant_url,
        "minio_endpoint": pipeline.minio_endpoint,
        "celery_broker_url": pipeline.celery_broker_url,
        "vector_search_enabled": settings.vector_search_enabled,
        "vector_indexing_enabled": pipeline.vector_indexing_enabled,
        "warnings": [],
    }

    if report["running_in_container"]:
        checks = {
            "mongo_uri": pipeline.mongo_uri,
            "neo4j_uri": pipeline.neo4j_uri,
            "qdrant_url": pipeline.qdrant_url,
            "minio_endpoint": pipeline.minio_endpoint,
            "celery_broker_url": pipeline.celery_broker_url,
        }
        for name, value in checks.items():
            host = _extract_host(value)
            if _is_local_host(host):
                report["warnings"].append(
                    f"{name} is pointing to {host} inside a container. This usually means the container is using fallback localhost config instead of Docker service names."
                )

    return report


def main() -> None:
    print(json.dumps(build_report(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
