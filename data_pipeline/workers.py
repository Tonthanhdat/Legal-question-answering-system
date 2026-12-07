# FILE MAP — data_pipeline/workers.py
#
# Vai trò: Celery worker chạy task ingestion trong container `worker`.
# `celery_app` dùng Redis broker/backend; task tên `data_pipeline.ingest_document`
# phải khớp với `send_task()` trong backend_api/routers/ingestion.py.
#
# State transition của job MongoDB:
# queued/confirmed (backend ghi trước khi gửi/nhận task) -> processing/stage
# ingesting -> ready/stage review_pending khi thành công; hoặc failed/stage failed
# khi exception. Celery `STARTED`, `SUCCESS`, `FAILURE` được ghi song song để API
# ghép `AsyncResult` với ingestion_jobs.
#
# Task nhận file_path, law_type, metadata_overrides; gọi `process_law_document()`
# rồi luôn đóng MongoHandler trong finally.

from __future__ import annotations

from datetime import datetime, timezone

from celery import Celery

from data_pipeline.config import get_settings
from data_pipeline.db_handlers import MongoHandler
from data_pipeline.main_pipeline import process_law_document


settings = get_settings()

celery_app = Celery(
    "law_data_pipeline",
    broker=settings.celery_broker_url,
    backend=settings.celery_backend_url,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@celery_app.task(bind=True, name="data_pipeline.ingest_document")
def ingest_document(
    self,
    file_path: str,
    law_type: str = "general",
    metadata_overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    task_id = str(self.request.id)
    mongo_handler = MongoHandler(settings)
    try:
        mongo_handler.update_ingestion_job(
            task_id,
            {
                "job_status": "processing",
                "stage": "ingesting",
                "started_at": _utc_now_iso(),
                "worker_task_state": "STARTED",
            },
        )
        result = process_law_document(file_path, law_type=law_type, metadata_overrides=metadata_overrides)
        mongo_handler.update_ingestion_job(
            task_id,
            {
                "job_status": "ready",
                "stage": "review_pending",
                "completed_at": _utc_now_iso(),
                "worker_task_state": "SUCCESS",
                "doc_id": result.get("doc_id"),
                "publication_status": result.get("publication_status") or "review_pending",
                "result": result,
                "error": None,
            },
        )
        return result
    except Exception as exc:
        mongo_handler.update_ingestion_job(
            task_id,
            {
                "job_status": "failed",
                "stage": "failed",
                "completed_at": _utc_now_iso(),
                "worker_task_state": "FAILURE",
                "error": str(exc),
            },
        )
        raise
    finally:
        mongo_handler.close()
