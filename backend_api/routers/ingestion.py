# FILE MAP — backend_api/routers/ingestion.py
#
# Vai trò: toàn bộ vòng đời tài liệu từ preview/upload đến review, publish,
# lifecycle, viewer và export. Đây là API điều phối; xử lý nặng sau upload chạy
# ở worker Celery, không chạy đồng bộ trong request upload.
#
# Cấu hình/hằng số:
# - `ALLOWED_EXTENSIONS`: chỉ nhận `.docx`, `.pdf`, `.txt`.
# - `PUBLICATION_OPTIONS`: `draft`, `review_pending`, `published`, `rejected`.
# - `PDF_FONT_*`: dùng khi export PDF có tiếng Việt.
# - upload được ghi vào `BackendSettings.upload_staging_dir` bằng UUID filename.
#
# Endpoint và chuyển trạng thái:
# - POST `/preview`: đọc file tạm, OCR LlamaParse nếu có key, extract local,
#   parse và enrich metadata; không ghi document chính, không tạo Celery task.
# - POST `/upload`: kiểm quyền editor, lưu file staging, tạo metadata overrides,
#   gửi task `data_pipeline.ingest_document`, ghi ingestion_job=`queued` /
#   `stage=confirmed`, trả task_id.
# - GET `/tasks/{task_id}`: ghép Celery AsyncResult với ingestion_jobs MongoDB.
# - GET `/review-queue`: lọc document theo publication status để admin/editor review.
# - GET document/status/detail/related: đọc và kiểm visibility.
# - PATCH publication: đổi publication status và cập nhật storage/publication data.
# - PATCH lifecycle: đổi hiệu lực, ngày hết hạn, replaced_by, replaces, version_group.
# - GET export.docx/pdf: dựng bản tải xuống từ document/article/clause.
#
# Pipeline upload thực tế:
# upload -> staging file -> Redis/Celery -> workers.py -> pipeline.py ->
# MinIO + MongoDB + Neo4j + tùy chọn Qdrant -> job ready/review_pending.
# Nếu lỗi: job/document có `failed`, error được ghi lại và task thất bại.

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from uuid import uuid4

from celery.result import AsyncResult
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi import Query
from fastapi.responses import StreamingResponse
from docx import Document as DocxDocument
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from backend_api.dependencies import (
    get_backend_settings,
    get_celery_app,
    get_mongo_handler,
    can_access_unpublished,
    require_editor_access,
)
from backend_api.schemas import (
    ArticleDetailResponse,
    ClauseDetailResponse,
    DocumentDetailResponse,
    DocumentRelatedResponse,
    DocumentPublicationUpdateRequest,
    DocumentPreviewResponse,
    RelatedDocumentSummaryResponse,
    ReviewQueueItemResponse,
    ReviewQueueResponse,
    DocumentLifecycleUpdateRequest,
    DocumentStatusResponse,
    TaskStatusResponse,
    UploadAcceptedResponse,
)
from backend_api.services.ocr_llamaparse import OCRPreviewResult, parse_file_to_markdown
from backend_api.services.preview_graph_candidates import build_preview_graph_candidates
from backend_api.services.preview_metadata_extractor import apply_preview_metadata_overrides
from data_pipeline.document_metadata import enrich_document_metadata
from data_pipeline.parsers import GenericLegalDocumentParser, LaborLegalDocumentParser
from data_pipeline.text_extraction import extract_text
from data_pipeline.db_handlers import MinioHandler, MongoHandler, Neo4jHandler


router = APIRouter(prefix="/ingestion", tags=["ingestion"])

ALLOWED_EXTENSIONS = {".docx", ".pdf", ".txt"}
PUBLICATION_OPTIONS = {"draft", "review_pending", "published", "rejected"}
PDF_FONT_NAME = "DejaVuSans"
PDF_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _normalize_suffix(file_name: str) -> str:
    return Path(file_name).suffix.lower()


def _build_task_status_url(request: Request, task_id: str) -> str:
    return str(request.url_for("get_task_status", task_id=task_id))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_object_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in value.strip())
    return cleaned.strip("._") or "document"


def _select_parser(file_path: str, *, law_type: str):
    stem = Path(file_path).stem.upper()
    if law_type == "labor" or "45_2019_QH14" in stem or "12_2022_ND_CP" in stem or "12_2022_ND-CP" in stem:
        return LaborLegalDocumentParser()
    return GenericLegalDocumentParser()


def _parse_replaces_doc_ids(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _build_metadata_overrides(
    *,
    title: str | None = None,
    official_code: str | None = None,
    doc_type: str | None = None,
    issuing_body: str | None = None,
    issued_date: str | None = None,
    legal_domain: str | None = None,
    collection_title: str | None = None,
    collection_key: str | None = None,
    doc_role: str | None = None,
    lifecycle_status: str | None = None,
    effective_date: str | None = None,
    expiry_date: str | None = None,
    replaced_by_doc_id: str | None = None,
    replaces_doc_ids: str | None = None,
    version_group: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {}
    if title and title.strip():
        payload["title"] = title.strip()
    if official_code and official_code.strip():
        payload["official_code"] = official_code.strip()
    if doc_type and doc_type.strip():
        payload["doc_type"] = doc_type.strip()
    if issuing_body and issuing_body.strip():
        payload["issuing_body"] = issuing_body.strip()
    if issued_date and issued_date.strip():
        payload["issued_date"] = issued_date.strip()
    if legal_domain and legal_domain.strip():
        payload["legal_domain"] = legal_domain.strip()
    if collection_title and collection_title.strip():
        payload["collection_title"] = collection_title.strip()
    if collection_key and collection_key.strip():
        payload["collection_key"] = collection_key.strip()
    if doc_role and doc_role.strip():
        payload["doc_role"] = doc_role.strip()
    if lifecycle_status and lifecycle_status.strip():
        payload["lifecycle_status"] = lifecycle_status.strip()
    if effective_date and effective_date.strip():
        payload["effective_date"] = effective_date.strip()
    if expiry_date and expiry_date.strip():
        payload["expiry_date"] = expiry_date.strip()
    if replaced_by_doc_id and replaced_by_doc_id.strip():
        payload["replaced_by_doc_id"] = replaced_by_doc_id.strip()
    parsed_replaces = _parse_replaces_doc_ids(replaces_doc_ids)
    if parsed_replaces:
        payload["replaces_doc_ids"] = parsed_replaces
    if version_group and version_group.strip():
        payload["version_group"] = version_group.strip()
    return payload


def _build_preview_response(
    *,
    filename: str,
    law_type: str,
    document,
    markdown_preview: str | None = None,
    preview_source: str | None = None,
    ocr_status: str | None = None,
    graph_candidate_summary: dict[str, object] | None = None,
    graph_candidate_payload: dict[str, object] | None = None,
) -> DocumentPreviewResponse:
    raw_preview = str(document.raw_text or "").strip()
    excerpt = " ".join(raw_preview.split())
    if len(excerpt) > 320:
        excerpt = excerpt[:317].rstrip() + "..."
    content_preview = raw_preview[:20000] if raw_preview else None
    return DocumentPreviewResponse(
        filename=filename,
        law_type=law_type,
        doc_id=document.doc_id,
        doc_code=document.doc_code,
        title=document.title,
        doc_type=document.metadata.get("doc_type"),
        issuing_body=document.metadata.get("issuing_body"),
        issued_date=document.metadata.get("issued_date"),
        legal_domain=document.metadata.get("legal_domain"),
        collection_title=document.metadata.get("collection_title"),
        collection_key=document.metadata.get("collection_key"),
        doc_role=document.metadata.get("doc_role"),
        official_code=document.metadata.get("official_code"),
        official_title=document.metadata.get("official_title"),
        lifecycle_status=document.lifecycle_status or document.metadata.get("lifecycle_status") or "active",
        publication_status="draft",
        effective_date=document.effective_date or document.metadata.get("effective_date"),
        expiry_date=document.expiry_date or document.metadata.get("expiry_date"),
        replaced_by_doc_id=document.replaced_by_doc_id or document.metadata.get("replaced_by_doc_id"),
        replaces_doc_ids=document.replaces_doc_ids or document.metadata.get("replaces_doc_ids") or [],
        version_group=document.version_group or document.metadata.get("version_group") or document.metadata.get("official_code") or document.doc_code,
        article_count=len(document.articles),
        clause_count=sum(len(article.clauses) for article in document.articles),
        text_excerpt=excerpt,
        content_preview=content_preview,
        markdown_preview=markdown_preview,
        preview_source=preview_source,
        ocr_status=ocr_status,
        graph_candidate_summary=graph_candidate_summary,
        graph_candidate_payload=graph_candidate_payload,
    )


def _build_document_status_response(document: dict[str, object]) -> DocumentStatusResponse:
    settings = get_backend_settings()
    download_url = None
    try:
        download_url = MinioHandler(settings.pipeline).build_download_url(document.get("minio_url"))
    except Exception:
        download_url = None

    return DocumentStatusResponse(
        doc_id=str(document["doc_id"]),
        status=str(document.get("status", "unknown")),
        doc_code=document.get("doc_code"),
        title=document.get("title"),
        law_type=document.get("law_type"),
        legal_domain=document.get("legal_domain"),
        doc_role=document.get("doc_role"),
        official_code=document.get("official_code"),
        doc_type=document.get("doc_type"),
        issuing_body=document.get("issuing_body"),
        issued_date=document.get("issued_date"),
        collection_title=document.get("collection_title"),
        collection_key=document.get("collection_key"),
        article_count=document.get("article_count"),
        clause_count=document.get("clause_count"),
        minio_url=document.get("minio_url"),
        minio_download_url=download_url,
        effective_date=document.get("effective_date"),
        expiry_date=document.get("expiry_date"),
        lifecycle_status=document.get("lifecycle_status") or "active",
        publication_status=document.get("publication_status") or "review_pending",
        publication_note=document.get("publication_note"),
        publication_updated_at=document.get("publication_updated_at"),
        published_at=document.get("published_at"),
        replaced_by_doc_id=document.get("replaced_by_doc_id"),
        replaces_doc_ids=document.get("replaces_doc_ids") or [],
        version_group=document.get("version_group") or document.get("official_code") or document.get("doc_code"),
        error_message=document.get("error_message"),
        storage_stage=(document.get("metadata") or {}).get("storage_stage"),
        processed_at=(
            document.get("processed_at").isoformat()
            if hasattr(document.get("processed_at"), "isoformat")
            else document.get("processed_at")
        ),
    )


def _build_review_queue_item_response(document: dict[str, object]) -> ReviewQueueItemResponse:
    base_payload = _build_document_status_response(document).model_dump()
    excerpt = " ".join(str(document.get("raw_text") or "").split())
    if len(excerpt) > 220:
        excerpt = excerpt[:217].rstrip() + "..."
    return ReviewQueueItemResponse(
        **base_payload,
        text_excerpt=excerpt or None,
    )


def _related_document_summary(document: dict[str, object], *, relation: str) -> RelatedDocumentSummaryResponse:
    return RelatedDocumentSummaryResponse(
        doc_id=str(document.get("doc_id") or ""),
        title=(str(document.get("title")) if document.get("title") else None),
        official_code=(str(document.get("official_code")) if document.get("official_code") else None),
        doc_code=(str(document.get("doc_code")) if document.get("doc_code") else None),
        lifecycle_status=str(document.get("lifecycle_status") or "active"),
        publication_status=str(document.get("publication_status") or "review_pending"),
        issued_date=(str(document.get("issued_date")) if document.get("issued_date") else None),
        relation=relation,
    )


def _published_object_name(document: dict[str, object]) -> str:
    settings = get_backend_settings().pipeline
    current_minio_url = str(document.get("minio_url") or "").strip()
    parsed = MinioHandler.parse_minio_url(current_minio_url)
    suffix = Path(parsed[1]).suffix.lower() if parsed else ".txt"
    base_name = _safe_object_name(str(document.get("doc_id") or document.get("doc_code") or "document"))
    law_type = _safe_object_name(str(document.get("law_type") or "general"))
    return f"{settings.minio_published_prefix}/{law_type}/{base_name}{suffix}"


def _is_public_document(document: dict[str, object]) -> bool:
    publication_status = str(document.get("publication_status") or "").strip().lower()
    if publication_status == "published":
        return True
    return not publication_status and str(document.get("status") or "").strip().lower() == "ready"


def _ensure_document_visibility(document: dict[str, object], *, is_admin: bool) -> None:
    if _is_public_document(document) or is_admin:
        return
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {document.get('doc_id')}")


def _build_document_detail_response(
    document: dict[str, object],
    *,
    article_documents: list[dict[str, object]],
    include_raw_text: bool,
) -> DocumentDetailResponse:
    status_payload = _build_document_status_response(document).model_dump()
    articles: list[ArticleDetailResponse] = []
    for article in article_documents:
        clauses = [
            ClauseDetailResponse(
                clause_id=str(clause.get("clause_id")),
                clause_number=str(clause.get("clause_number", "")),
                text=str(clause.get("text", "")),
                order=int(clause.get("order", 0)),
            )
            for clause in article.get("clauses", [])
        ]
        articles.append(
            ArticleDetailResponse(
                article_id=str(article.get("article_id")),
                article_number=str(article.get("article_number", "")),
                title=str(article.get("title", "")),
                content=str(article.get("content", "")),
                order=int(article.get("order", 0)),
                clauses=clauses,
            )
        )

    return DocumentDetailResponse(
        **status_payload,
        source_path=document.get("source_path"),
        raw_text=document.get("raw_text") if include_raw_text else None,
        articles=articles,
    )


def _safe_export_name(document: dict[str, object]) -> str:
    candidate = (
        document.get("official_code")
        or document.get("doc_code")
        or document.get("doc_id")
        or "document"
    )
    raw_name = str(candidate or "document")
    return (
        raw_name.replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("*", "_")
        .replace("?", "_")
        .replace("\"", "_")
        .replace("<", "_")
        .replace(">", "_")
        .replace("|", "_")
        .strip()
        or "document"
    )


def _ensure_pdf_font() -> str:
    try:
        pdfmetrics.getFont(PDF_FONT_NAME)
        return PDF_FONT_NAME
    except KeyError:
        pass
    if Path(PDF_FONT_PATH).exists():
        pdfmetrics.registerFont(TTFont(PDF_FONT_NAME, PDF_FONT_PATH))
        return PDF_FONT_NAME
    return "Helvetica"


def _build_docx_bytes(
    document: dict[str, object],
    *,
    article_documents: list[dict[str, object]],
) -> bytes:
    docx = DocxDocument()
    docx.add_heading(str(document.get("title") or document.get("doc_id") or "Văn bản pháp luật"), level=0)

    meta_lines = [
        ("Mã văn bản", document.get("official_code") or document.get("doc_code")),
        ("Loại văn bản", document.get("doc_type")),
        ("Cơ quan ban hành", document.get("issuing_body")),
        ("Ngày ban hành", document.get("issued_date")),
        ("Kho / bộ sưu tập", document.get("collection_title")),
        ("Hiệu lực", document.get("lifecycle_status") or "active"),
        ("Xuất bản", document.get("publication_status") or "review_pending"),
        ("Nhóm phiên bản", document.get("version_group")),
    ]
    for label, value in meta_lines:
        cleaned = str(value or "").strip()
        if not cleaned:
            continue
        paragraph = docx.add_paragraph()
        paragraph.add_run(f"{label}: ").bold = True
        paragraph.add_run(cleaned)

    if article_documents:
        docx.add_heading("Nội dung", level=1)
        for article in article_documents:
            article_title = str(article.get("title") or "").strip()
            article_number = str(article.get("article_number") or "").strip()
            if article_number or article_title:
                heading = "Điều"
                if article_number:
                    heading += f" {article_number}"
                if article_title:
                    heading += f". {article_title}" if article_number else f" {article_title}"
                docx.add_heading(heading.strip(), level=2)
            content = str(article.get("content") or "").strip()
            if content:
                docx.add_paragraph(content)
            for clause in article.get("clauses", []):
                clause_number = str(clause.get("clause_number") or "").strip()
                clause_text = str(clause.get("text") or "").strip()
                if clause_number:
                    clause_paragraph = docx.add_paragraph()
                    clause_paragraph.add_run(f"Khoản {clause_number}: ").bold = True
                    clause_paragraph.add_run(clause_text)
                elif clause_text:
                    docx.add_paragraph(clause_text)
    else:
        raw_text = str(document.get("raw_text") or "").strip()
        if raw_text:
            docx.add_heading("Nội dung", level=1)
            docx.add_paragraph(raw_text)

    buffer = BytesIO()
    docx.save(buffer)
    return buffer.getvalue()


def _wrap_pdf_text(value: str, *, max_chars: int = 92) -> list[str]:
    words = value.replace("\r", "").split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _build_pdf_bytes(
    document: dict[str, object],
    *,
    article_documents: list[dict[str, object]],
) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    font_name = _ensure_pdf_font()
    left = 18 * mm
    top = height - 20 * mm
    y = top

    def ensure_room(min_y: float = 22 * mm) -> None:
        nonlocal y
        if y < min_y:
            pdf.showPage()
            pdf.setFont(font_name, 11)
            y = top

    def draw_line(text: str, *, size: int = 11, gap: float = 6.5) -> None:
        nonlocal y
        ensure_room()
        pdf.setFont(font_name, size)
        pdf.drawString(left, y, text)
        y -= gap * mm

    title = str(document.get("title") or document.get("doc_id") or "Văn bản pháp luật")
    for line in _wrap_pdf_text(title, max_chars=70):
        draw_line(line, size=15, gap=7)
    y -= 2 * mm

    meta_lines = [
        ("Mã văn bản", document.get("official_code") or document.get("doc_code")),
        ("Loại văn bản", document.get("doc_type")),
        ("Cơ quan ban hành", document.get("issuing_body")),
        ("Ngày ban hành", document.get("issued_date")),
        ("Kho / bộ sưu tập", document.get("collection_title")),
        ("Hiệu lực", document.get("lifecycle_status") or "active"),
        ("Xuất bản", document.get("publication_status") or "review_pending"),
        ("Nhóm phiên bản", document.get("version_group")),
    ]
    for label, value in meta_lines:
        cleaned = str(value or "").strip()
        if not cleaned:
            continue
        for index, line in enumerate(_wrap_pdf_text(f"{label}: {cleaned}", max_chars=88)):
            draw_line(line, size=10 if index == 0 else 9, gap=5.5)
    y -= 2 * mm
    draw_line("Nội dung", size=13, gap=6)

    if article_documents:
        for article in article_documents:
            article_number = str(article.get("article_number") or "").strip()
            article_title = str(article.get("title") or "").strip()
            heading = "Điều"
            if article_number:
                heading += f" {article_number}"
            if article_title:
                heading += f". {article_title}" if article_number else f" {article_title}"
            for line in _wrap_pdf_text(heading.strip(), max_chars=78):
                draw_line(line, size=11, gap=5.5)
            content = str(article.get("content") or "").strip()
            for line in _wrap_pdf_text(content, max_chars=92):
                draw_line(line, size=9, gap=5)
            for clause in article.get("clauses", []):
                clause_number = str(clause.get("clause_number") or "").strip()
                clause_text = str(clause.get("text") or "").strip()
                clause_prefix = f"Khoản {clause_number}: " if clause_number else ""
                for line in _wrap_pdf_text(f"{clause_prefix}{clause_text}", max_chars=90):
                    draw_line(line, size=9, gap=5)
            y -= 1 * mm
    else:
        raw_text = str(document.get("raw_text") or "").strip()
        for line in _wrap_pdf_text(raw_text, max_chars=92):
            draw_line(line, size=9, gap=5)

    pdf.save()
    return buffer.getvalue()


@router.post("/upload", response_model=UploadAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    _: object = Depends(require_editor_access),
    file: UploadFile = File(...),
    law_type: str = Form("general"),
    title: str | None = Form(default=None),
    official_code: str | None = Form(default=None),
    doc_type: str | None = Form(default=None),
    issuing_body: str | None = Form(default=None),
    issued_date: str | None = Form(default=None),
    legal_domain: str | None = Form(default=None),
    collection_title: str | None = Form(default=None),
    collection_key: str | None = Form(default=None),
    doc_role: str | None = Form(default=None),
    lifecycle_status: str | None = Form(default=None),
    effective_date: str | None = Form(default=None),
    expiry_date: str | None = Form(default=None),
    replaced_by_doc_id: str | None = Form(default=None),
    replaces_doc_ids: str | None = Form(default=None),
    version_group: str | None = Form(default=None),
    graph_candidate_payload_json: str | None = Form(default=None),
):
    suffix = _normalize_suffix(file.filename or "")
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {suffix or 'unknown'}",
        )

    settings = get_backend_settings()
    file_token = uuid4().hex
    stored_name = f"{file_token}_{Path(file.filename or 'upload').name}"
    stored_path = settings.upload_staging_dir / stored_name

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    stored_path.write_bytes(payload)
    metadata_overrides = _build_metadata_overrides(
        title=title,
        official_code=official_code,
        doc_type=doc_type,
        issuing_body=issuing_body,
        issued_date=issued_date,
        legal_domain=legal_domain,
        collection_title=collection_title,
        collection_key=collection_key,
        doc_role=doc_role,
        lifecycle_status=lifecycle_status,
        effective_date=effective_date,
        expiry_date=expiry_date,
        replaced_by_doc_id=replaced_by_doc_id,
        replaces_doc_ids=replaces_doc_ids,
        version_group=version_group,
    )
    if graph_candidate_payload_json and graph_candidate_payload_json.strip():
        try:
            import json

            parsed_graph_payload = json.loads(graph_candidate_payload_json)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid graph candidate payload: {exc}",
            ) from exc
        metadata_overrides["graph_candidate_payload"] = parsed_graph_payload

    celery_app = get_celery_app()
    task = celery_app.send_task("data_pipeline.ingest_document", args=[str(stored_path), law_type, metadata_overrides])
    mongo_handler = MongoHandler(get_backend_settings().pipeline)
    try:
        mongo_handler.upsert_ingestion_job(
            task.id,
            {
                "task_id": task.id,
                "filename": file.filename or stored_name,
                "stored_path": str(stored_path),
                "law_type": law_type,
                "requested_overrides": metadata_overrides,
                "job_status": "queued",
                "stage": "confirmed",
                "publication_status": "review_pending",
                "created_at": _utc_now_iso(),
                "queued_at": _utc_now_iso(),
                "worker_task_state": task.status,
            },
        )
    finally:
        mongo_handler.close()

    return UploadAcceptedResponse(
        task_id=task.id,
        filename=file.filename or stored_name,
        stored_path=str(stored_path),
        law_type=law_type,
        task_status_url=_build_task_status_url(request, task.id),
        initial_publication_status="review_pending",
        requested_overrides=metadata_overrides or None,
    )


@router.post("/preview", response_model=DocumentPreviewResponse)
async def preview_document(
    _: object = Depends(require_editor_access),
    file: UploadFile = File(...),
    law_type: str = Form("general"),
):
    settings = get_backend_settings()
    suffix = _normalize_suffix(file.filename or "")
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {suffix or 'unknown'}",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    with TemporaryDirectory(prefix="preview-") as temp_dir:
        temp_path = Path(temp_dir) / (file.filename or "upload")
        temp_path.write_bytes(payload)
        ocr_result = OCRPreviewResult(
            markdown_text=None,
            status="disabled",
            preview_source="local_extract",
            detail="OCR is disabled.",
        )
        if settings.llamaparse_enabled:
            try:
                ocr_result = parse_file_to_markdown(temp_path, settings=settings)
            except Exception as exc:
                ocr_result = OCRPreviewResult(
                    markdown_text=None,
                    status="failed",
                    preview_source="local_extract",
                    detail=str(exc),
                )

        ocr_markdown = (ocr_result.markdown_text or "").strip()
        extracted_text = extract_text(str(temp_path))
        structural_text = extracted_text.strip() or ocr_markdown
        parser = _select_parser(str(temp_path), law_type=law_type)
        document = parser.parse(str(temp_path), structural_text, law_type=law_type)
        apply_preview_metadata_overrides(
            document,
            source_text=ocr_markdown or structural_text,
        )
        enrich_document_metadata(document)
        graph_candidates = build_preview_graph_candidates(document)
        return _build_preview_response(
            filename=file.filename or temp_path.name,
            law_type=law_type,
            document=document,
            markdown_preview=ocr_result.markdown_text,
            preview_source=ocr_result.preview_source,
            ocr_status=ocr_result.status,
            graph_candidate_summary=graph_candidates.get("summary"),
            graph_candidate_payload=graph_candidates,
        )


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse, name="get_task_status")
def get_task_status(task_id: str, _: object = Depends(require_editor_access)):
    celery_app = get_celery_app()
    task_result = AsyncResult(task_id, app=celery_app)
    mongo_handler = MongoHandler(get_backend_settings().pipeline)
    try:
        job_document = mongo_handler.ingestion_job_collection.find_one({"task_id": task_id}, {"_id": 0})
    finally:
        mongo_handler.close()
    response = TaskStatusResponse(task_id=task_id, status=task_result.status)
    if job_document:
        response.job_status = str(job_document.get("job_status") or "")
        response.stage = str(job_document.get("stage") or "")
        response.doc_id = str(job_document.get("doc_id") or "") or None
        response.filename = str(job_document.get("filename") or "") or None
        response.stored_path = str(job_document.get("stored_path") or "") or None
        response.law_type = str(job_document.get("law_type") or "") or None
        response.publication_status = str(job_document.get("publication_status") or "") or None
        response.created_at = str(job_document.get("created_at") or "") or None
        response.queued_at = str(job_document.get("queued_at") or "") or None
        response.started_at = str(job_document.get("started_at") or "") or None
        response.completed_at = str(job_document.get("completed_at") or "") or None
        if isinstance(job_document.get("result"), dict):
            response.result = dict(job_document.get("result") or {})
        if job_document.get("error"):
            response.error = str(job_document.get("error"))

    if task_result.successful():
        response.result = task_result.result
    elif task_result.failed():
        response.error = str(task_result.result)

    return response


@router.get("/review-queue", response_model=ReviewQueueResponse)
def get_review_queue(
    publication_status: str = Query(default="review_pending"),
    q: str = Query(default=""),
    law_type: str | None = Query(default=None),
    collection_title: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
    mongo_handler=Depends(get_mongo_handler),
    _: object = Depends(require_editor_access),
):
    normalized_status = publication_status.strip().lower()
    if normalized_status not in PUBLICATION_OPTIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported publication status: {publication_status}",
        )

    filters: list[dict[str, object]] = [{"publication_status": normalized_status}]
    if law_type and law_type.strip():
        filters.append({"law_type": law_type.strip()})
    if collection_title and collection_title.strip():
        filters.append({"collection_title": collection_title.strip()})

    normalized_query = " ".join(q.split()).strip().lower()
    if normalized_query:
        filters.append(
            {
                "$or": [
                    {"normalized_title": {"$regex": normalized_query}},
                    {"normalized_raw_text": {"$regex": normalized_query}},
                    {"official_code": {"$regex": q.strip(), "$options": "i"}},
                    {"doc_code": {"$regex": q.strip(), "$options": "i"}},
                ]
            }
        )

    mongo_filter: dict[str, object] = {"$and": filters} if len(filters) > 1 else filters[0]
    projection = {
        "_id": 0,
        "doc_id": 1,
        "status": 1,
        "doc_code": 1,
        "title": 1,
        "law_type": 1,
        "legal_domain": 1,
        "doc_role": 1,
        "official_code": 1,
        "doc_type": 1,
        "issuing_body": 1,
        "issued_date": 1,
        "collection_title": 1,
        "collection_key": 1,
        "article_count": 1,
        "clause_count": 1,
        "minio_url": 1,
        "effective_date": 1,
        "expiry_date": 1,
        "lifecycle_status": 1,
        "publication_status": 1,
        "publication_note": 1,
        "publication_updated_at": 1,
        "published_at": 1,
        "replaced_by_doc_id": 1,
        "replaces_doc_ids": 1,
        "version_group": 1,
        "error_message": 1,
        "metadata.storage_stage": 1,
        "processed_at": 1,
        "raw_text": 1,
    }
    cursor = (
        mongo_handler.doc_collection.find(mongo_filter, projection)
        .sort([("processed_at", -1), ("publication_updated_at", -1), ("doc_id", 1)])
        .limit(limit)
    )
    items = [_build_review_queue_item_response(document) for document in cursor]
    total = mongo_handler.doc_collection.count_documents(mongo_filter)
    return ReviewQueueResponse(
        publication_status=normalized_status,
        query=q,
        total=total,
        items=items,
    )


@router.get("/documents/{doc_id}", response_model=DocumentStatusResponse)
def get_document_status(
    doc_id: str,
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})

    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
    _ensure_document_visibility(document, is_admin=is_admin)

    return _build_document_status_response(document)


@router.get("/documents/{doc_id}/detail", response_model=DocumentDetailResponse)
def get_document_detail(
    doc_id: str,
    include_raw_text: bool = True,
    include_articles: bool = True,
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
    _ensure_document_visibility(document, is_admin=is_admin)

    article_documents: list[dict[str, object]] = []
    if include_articles:
        cursor = mongo_handler.article_collection.find({"doc_id": doc_id}, {"_id": 0}).sort("order", 1)
        article_documents = list(cursor)

    return _build_document_detail_response(
        document,
        article_documents=article_documents,
        include_raw_text=include_raw_text,
    )


@router.get("/documents/{doc_id}/related", response_model=DocumentRelatedResponse)
def get_document_related(
    doc_id: str,
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
    _ensure_document_visibility(document, is_admin=is_admin)

    version_group = str(document.get("version_group") or "").strip() or None
    replaced_by = None
    replaced_by_doc_id = str(document.get("replaced_by_doc_id") or "").strip()
    if replaced_by_doc_id:
        target = mongo_handler.doc_collection.find_one({"doc_id": replaced_by_doc_id}, {"_id": 0})
        if target and (_is_public_document(target) or is_admin):
            replaced_by = _related_document_summary(target, relation="replaced_by")

    replaces: list[RelatedDocumentSummaryResponse] = []
    replaces_doc_ids = [str(item).strip() for item in (document.get("replaces_doc_ids") or []) if str(item).strip()]
    if replaces_doc_ids:
        cursor = mongo_handler.doc_collection.find({"doc_id": {"$in": replaces_doc_ids}}, {"_id": 0})
        by_id = {str(item.get("doc_id") or ""): item for item in cursor}
        for target_id in replaces_doc_ids:
            target = by_id.get(target_id)
            if not target:
                continue
            if _is_public_document(target) or is_admin:
                replaces.append(_related_document_summary(target, relation="replaces"))

    versions: list[RelatedDocumentSummaryResponse] = []
    if version_group:
        version_filters: list[dict[str, object]] = [
            {"version_group": version_group},
            {"doc_id": {"$ne": doc_id}},
        ]
        if not is_admin:
            version_filters.append({"publication_status": "published"})
        cursor = (
            mongo_handler.doc_collection.find({"$and": version_filters}, {"_id": 0})
            .sort([("issued_date", -1), ("processed_at", -1), ("doc_id", 1)])
            .limit(12)
        )
        versions = [_related_document_summary(item, relation="same_version_group") for item in cursor]

    return DocumentRelatedResponse(
        doc_id=doc_id,
        version_group=version_group,
        replaced_by=replaced_by,
        replaces=replaces,
        versions=versions,
    )


@router.get("/documents/{doc_id}/export.docx")
def export_document_docx(
    doc_id: str,
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
    _ensure_document_visibility(document, is_admin=is_admin)

    article_documents = list(
        mongo_handler.article_collection.find({"doc_id": doc_id}, {"_id": 0}).sort("order", 1)
    )
    payload = _build_docx_bytes(document, article_documents=article_documents)
    filename = f"{_safe_export_name(document)}.docx"
    settings = get_backend_settings()
    object_name = (
        f"{settings.pipeline.minio_exports_prefix}/docx/"
        f"{_safe_object_name(str(document.get('doc_id') or document.get('doc_code') or 'document'))}/"
        f"{filename}"
    )
    export_minio_url = None
    try:
        export_minio_url = MinioHandler(settings.pipeline).upload_bytes(
            payload,
            object_name,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        mongo_handler.update_document_lifecycle(
            doc_id,
            {
                "metadata.export_docx_minio_url": export_minio_url,
                "metadata.export_docx_generated_at": _utc_now_iso(),
            },
        )
    except Exception:
        export_minio_url = None
    return StreamingResponse(
        BytesIO(payload),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename=\"{filename}\""},
    )


@router.get("/documents/{doc_id}/export.pdf")
def export_document_pdf(
    doc_id: str,
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
    _ensure_document_visibility(document, is_admin=is_admin)

    article_documents = list(
        mongo_handler.article_collection.find({"doc_id": doc_id}, {"_id": 0}).sort("order", 1)
    )
    payload = _build_pdf_bytes(document, article_documents=article_documents)
    filename = f"{_safe_export_name(document)}.pdf"
    settings = get_backend_settings()
    object_name = (
        f"{settings.pipeline.minio_exports_prefix}/pdf/"
        f"{_safe_object_name(str(document.get('doc_id') or document.get('doc_code') or 'document'))}/"
        f"{filename}"
    )
    try:
        export_minio_url = MinioHandler(settings.pipeline).upload_bytes(
            payload,
            object_name,
            content_type="application/pdf",
        )
        mongo_handler.update_document_lifecycle(
            doc_id,
            {
                "metadata.export_pdf_minio_url": export_minio_url,
                "metadata.export_pdf_generated_at": _utc_now_iso(),
            },
        )
    except Exception:
        pass
    return StreamingResponse(
        BytesIO(payload),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=\"{filename}\""},
    )


@router.patch("/documents/{doc_id}/publication", response_model=DocumentStatusResponse)
def update_document_publication(
    doc_id: str,
    payload: DocumentPublicationUpdateRequest,
    _: object = Depends(require_editor_access),
    mongo_handler=Depends(get_mongo_handler),
):
    document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")

    publication_status = payload.publication_status.strip().lower()
    if publication_status not in PUBLICATION_OPTIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported publication status: {payload.publication_status}",
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    published_at = document.get("published_at")
    minio_url = document.get("minio_url")
    storage_stage = str((document.get("metadata") or {}).get("storage_stage") or "")
    published_minio_url = (document.get("metadata") or {}).get("published_minio_url")
    staging_minio_url = (document.get("metadata") or {}).get("staging_minio_url")
    if publication_status == "published":
        published_at = str(published_at or now_iso)
        if not published_minio_url and minio_url:
            parsed_minio = MinioHandler.parse_minio_url(str(minio_url))
            current_object_name = parsed_minio[1] if parsed_minio else ""
            target_object_name = _published_object_name(document)
            if current_object_name == target_object_name or current_object_name.startswith(
                f"{get_backend_settings().pipeline.minio_published_prefix}/"
            ):
                published_minio_url = str(minio_url)
            else:
                minio_handler = MinioHandler(get_backend_settings().pipeline)
                published_minio_url = minio_handler.copy_object(minio_url, target_object_name)
        minio_url = published_minio_url or minio_url
        storage_stage = "published"
    else:
        published_at = None
        if staging_minio_url:
            minio_url = staging_minio_url
            storage_stage = "staging"

    mongo_payload: dict[str, object] = {
        "publication_status": publication_status,
        "publication_note": payload.publication_note,
        "publication_updated_at": now_iso,
        "published_at": published_at,
        "minio_url": minio_url,
        "metadata.publication_status": publication_status,
        "metadata.publication_note": payload.publication_note,
        "metadata.publication_updated_at": now_iso,
        "metadata.published_at": published_at,
        "metadata.storage_stage": storage_stage,
        "metadata.published_minio_url": published_minio_url,
        "metadata.staging_minio_url": staging_minio_url,
    }

    neo4j_handler = Neo4jHandler(get_backend_settings().pipeline)
    try:
        neo4j_handler.update_document_publication(
            doc_id,
            {
                "publication_status": publication_status,
                "publication_note": payload.publication_note,
                "publication_updated_at": now_iso,
                "published_at": published_at,
                "minio_url": minio_url,
            },
        )
    finally:
        neo4j_handler.close()

    mongo_handler.update_document_lifecycle(doc_id, mongo_payload)
    updated_document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not updated_document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found after update: {doc_id}")

    return _build_document_status_response(updated_document)


@router.patch("/documents/{doc_id}/lifecycle", response_model=DocumentStatusResponse)
def update_document_lifecycle(
    doc_id: str,
    payload: DocumentLifecycleUpdateRequest,
    _: object = Depends(require_editor_access),
    mongo_handler=Depends(get_mongo_handler),
):
    document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")

    patch_data = payload.model_dump(exclude_unset=True)
    update_reason = patch_data.pop("update_reason", None)
    lifecycle_updates = {
        "effective_date": patch_data.get("effective_date", document.get("effective_date")),
        "expiry_date": patch_data.get("expiry_date", document.get("expiry_date")),
        "lifecycle_status": patch_data.get("lifecycle_status", document.get("lifecycle_status") or "active"),
        "replaced_by_doc_id": patch_data.get("replaced_by_doc_id", document.get("replaced_by_doc_id")),
        "replaces_doc_ids": patch_data.get("replaces_doc_ids", document.get("replaces_doc_ids") or []),
        "version_group": patch_data.get("version_group", document.get("version_group") or document.get("official_code") or document.get("doc_code")),
    }

    mongo_payload: dict[str, object] = {
        **lifecycle_updates,
        "metadata.lifecycle_last_updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if update_reason is not None:
        mongo_payload["metadata.lifecycle_update_reason"] = update_reason

    neo4j_handler = Neo4jHandler(get_backend_settings().pipeline)
    try:
        neo4j_handler.update_document_lifecycle(doc_id, lifecycle_updates)
    finally:
        neo4j_handler.close()

    mongo_handler.update_document_lifecycle(doc_id, mongo_payload)
    updated_document = mongo_handler.doc_collection.find_one({"doc_id": doc_id}, {"_id": 0})
    if not updated_document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found after update: {doc_id}")

    return _build_document_status_response(updated_document)
