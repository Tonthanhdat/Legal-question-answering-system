# FILE MAP — backend_api/services/ocr_llamaparse.py
#
# Vai trò: adapter tùy chọn cho LlamaParse trong bước preview, không phải bước
# ingestion chính. Chỉ được gọi khi `BackendSettings.llamaparse_enabled=True`.
#
# Luồng: upload preview tạm -> gửi file cloud -> lấy job id -> poll status ->
# lấy markdown. `OCRPreviewResult` chứa markdown_text, status, preview_source và
# detail để ingestion router có thể fallback sang extract local khi disabled,
# timeout hoặc API lỗi.
#
# Trạng thái OCR: disabled (không có key), submitted/processing (đang poll),
# success (có markdown), failed (lỗi/timeout); failed không chặn preview vì
# parser vẫn dùng structural/local text.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import time

import requests

from backend_api.config import BackendSettings


@dataclass(frozen=True, slots=True)
class OCRPreviewResult:
    markdown_text: str | None
    status: str
    provider: str = "llamaparse"
    preview_source: str = "local_extract"
    job_id: str | None = None
    detail: str | None = None


def _extract_job_id(payload: object) -> str | None:
    if isinstance(payload, dict):
        for key in ("id", "job_id", "jobId"):
            value = payload.get(key)
            if value:
                return str(value)
        for key in ("job", "data", "result"):
            nested = payload.get(key)
            nested_job_id = _extract_job_id(nested)
            if nested_job_id:
                return nested_job_id
    return None


def _extract_markdown(payload: object) -> str | None:
    if isinstance(payload, str):
        cleaned = payload.strip()
        return cleaned or None
    if isinstance(payload, dict):
        pages = payload.get("pages")
        if isinstance(pages, list):
            page_chunks: list[str] = []
            for page in pages:
                if not isinstance(page, dict):
                    continue
                page_markdown = page.get("markdown")
                if isinstance(page_markdown, str) and page_markdown.strip():
                    page_chunks.append(page_markdown.strip())
            if page_chunks:
                return "\n\n".join(page_chunks)
        for key in ("markdown", "md", "content", "text"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            nested_markdown = _extract_markdown(value)
            if nested_markdown:
                return nested_markdown
        for key in ("result", "data", "output"):
            nested = payload.get(key)
            nested_markdown = _extract_markdown(nested)
            if nested_markdown:
                return nested_markdown
    return None


def _safe_json(response: requests.Response) -> object | None:
    try:
        return response.json()
    except Exception:
        return None


def _fetch_markdown(session: requests.Session, base_url: str, job_id: str, *, timeout: int) -> str | None:
    candidate_paths = (
        f"/api/v2/parse/{job_id}?expand=markdown",
        f"/api/v2/parse/{job_id}/result/markdown",
        f"/api/v2/parse/{job_id}/result/text",
        f"/api/v1/parsing/job/{job_id}/result/markdown",
    )
    for path in candidate_paths:
        response = session.get(f"{base_url}{path}", timeout=timeout)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            return _extract_markdown(_safe_json(response))
        return response.text.strip() or None
    return None


def _fetch_status(session: requests.Session, base_url: str, job_id: str, *, timeout: int) -> tuple[str | None, str | None]:
    candidate_paths = (
        f"/api/v2/parse/{job_id}",
        f"/api/v1/parsing/job/{job_id}",
    )
    for path in candidate_paths:
        response = session.get(f"{base_url}{path}", timeout=timeout)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        payload = _safe_json(response)
        if not isinstance(payload, dict):
            continue
        status = str(payload.get("status") or payload.get("job_status") or "").strip() or None
        detail = str(payload.get("detail") or payload.get("message") or "").strip() or None
        return status, detail
    return None, None


def parse_file_to_markdown(file_path: Path, *, settings: BackendSettings) -> OCRPreviewResult:
    if not settings.llamaparse_enabled:
        return OCRPreviewResult(
            markdown_text=None,
            status="disabled",
            preview_source="local_extract",
            detail="LLAMAPARSE_API_KEY is not configured.",
        )

    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/json",
                "Authorization": f"Bearer {settings.llamaparse_api_key}",
            }
        )
        with file_path.open("rb") as file_handle:
            upload_response = session.post(
                f"{settings.llamaparse_base_url}/api/v2/parse/upload",
                data={
                    "configuration": json.dumps(
                        {
                            "tier": "agentic",
                            "version": "latest",
                        }
                    )
                },
                files={"file": (file_path.name, file_handle, "application/octet-stream")},
                timeout=settings.llamaparse_timeout_seconds,
            )
        upload_response.raise_for_status()
        upload_payload = _safe_json(upload_response)

        inline_markdown = _extract_markdown(upload_payload)
        if inline_markdown:
            return OCRPreviewResult(
                markdown_text=inline_markdown,
                status="completed",
                preview_source="llamaparse_markdown",
                detail="Markdown returned directly from upload response.",
            )

        job_id = _extract_job_id(upload_payload)
        if not job_id:
            return OCRPreviewResult(
                markdown_text=None,
                status="unavailable",
                preview_source="local_extract",
                detail="LlamaParse did not return a job id.",
            )

        deadline = time.monotonic() + settings.llamaparse_timeout_seconds
        last_status = "queued"
        last_detail: str | None = None
        while time.monotonic() < deadline:
            markdown_text = _fetch_markdown(
                session,
                settings.llamaparse_base_url,
                job_id,
                timeout=settings.llamaparse_timeout_seconds,
            )
            if markdown_text:
                return OCRPreviewResult(
                    markdown_text=markdown_text,
                    status="completed",
                    preview_source="llamaparse_markdown",
                    job_id=job_id,
                    detail=last_detail,
                )

            try:
                status_value, detail = _fetch_status(
                    session,
                    settings.llamaparse_base_url,
                    job_id,
                    timeout=settings.llamaparse_timeout_seconds,
                )
            except Exception:
                status_value, detail = None, None
            if status_value:
                last_status = status_value.lower()
            if detail:
                last_detail = detail
            if last_status in {"failed", "error", "cancelled"}:
                return OCRPreviewResult(
                    markdown_text=None,
                    status=last_status,
                    preview_source="local_extract",
                    job_id=job_id,
                    detail=last_detail,
                )
            time.sleep(settings.llamaparse_poll_seconds)

    return OCRPreviewResult(
        markdown_text=None,
        status="timeout",
        preview_source="local_extract",
        job_id=job_id,
        detail=last_detail or "Timed out while waiting for markdown result.",
    )
