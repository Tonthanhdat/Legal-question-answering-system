# FILE MAP — data_pipeline/models.py
#
# Vai trò: mô hình dữ liệu trung tâm chạy xuyên suốt parser -> persistence ->
# graph/vector -> response/citation. Đọc file này để hiểu shape của tài liệu.
#
# Cấu trúc chính:
# - `ParsedDocument`: doc_id/doc_code/title/law_type, publication/lifecycle/date,
#   metadata, raw text và danh sách ArticleChunk.
# - `ArticleChunk`: article_id, number/title/content, metadata và ClauseChunk.
# - `ClauseChunk`: clause_id, article_id, clause_number/text/metadata.
# - `IngestionResult`: document sau persist và số vector point được index.
#
# Identity: parser tạo doc/article/clause ID ổn định từ doc code; pipeline có thể
# reassign khi metadata override official_code. `to_mongo_document()` của các
# model là cầu nối sang collection legal_documents/articles/clauses.
#
# Metadata có thể chứa doc_role, is_penalty_rule, subject_scope, penalty_type,
# fine_min/fine_max, collection và graph candidates; đây là dữ liệu hỗ trợ search
# và ranking chứ không thay thế field chuẩn.

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from data_pipeline.text_normalization import normalize_search_text


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _first_non_empty(*values: object) -> object:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


@dataclass(slots=True)
class ClauseChunk:
    clause_id: str
    article_id: str
    clause_number: str
    text: str
    order: int
    law_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_mongo_document(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["normalized_text"] = normalize_search_text(self.text)
        payload["is_penalty_rule"] = bool(self.metadata.get("is_penalty_rule", False))
        payload["penalty_type"] = self.metadata.get("penalty_type")
        payload["violator_scope"] = self.metadata.get("violator_scope")
        payload["subject_scope"] = self.metadata.get("subject_scope")
        payload["mentioned_parties"] = self.metadata.get("mentioned_parties")
        payload["fine_min"] = self.metadata.get("fine_min")
        payload["fine_max"] = self.metadata.get("fine_max")
        payload["fine_conditions"] = self.metadata.get("fine_conditions")
        payload["remedy_measure"] = self.metadata.get("remedy_measure")
        return payload


@dataclass(slots=True)
class ArticleChunk:
    article_id: str
    doc_id: str
    article_number: str
    title: str
    content: str
    order: int
    law_type: str
    clauses: list[ClauseChunk] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_mongo_document(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["clauses"] = [clause.to_mongo_document() for clause in self.clauses]
        payload["normalized_title"] = normalize_search_text(self.title)
        payload["normalized_content"] = normalize_search_text(self.content)
        payload["is_penalty_rule"] = bool(self.metadata.get("is_penalty_rule", False))
        payload["penalty_type"] = self.metadata.get("penalty_type")
        payload["violator_scope"] = self.metadata.get("violator_scope")
        payload["subject_scope"] = self.metadata.get("subject_scope")
        payload["mentioned_parties"] = self.metadata.get("mentioned_parties")
        payload["fine_min"] = self.metadata.get("fine_min")
        payload["fine_max"] = self.metadata.get("fine_max")
        payload["fine_conditions"] = self.metadata.get("fine_conditions")
        payload["remedy_measure"] = self.metadata.get("remedy_measure")
        return payload


@dataclass(slots=True)
class ParsedDocument:
    doc_id: str
    doc_code: str
    title: str
    source_path: str
    law_type: str
    raw_text: str
    status: str = "processing"
    minio_url: str | None = None
    effective_date: str | None = None
    expiry_date: str | None = None
    lifecycle_status: str = "active"
    publication_status: str = "review_pending"
    publication_note: str | None = None
    publication_updated_at: str | None = None
    published_at: str | None = None
    replaced_by_doc_id: str | None = None
    replaces_doc_ids: list[str] = field(default_factory=list)
    version_group: str | None = None
    processed_at: datetime = field(default_factory=utc_now)
    articles: list[ArticleChunk] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_mongo_document(self) -> dict[str, Any]:
        effective_date = _first_non_empty(self.effective_date, self.metadata.get("effective_date"))
        expiry_date = _first_non_empty(self.expiry_date, self.metadata.get("expiry_date"))
        lifecycle_status = _first_non_empty(self.lifecycle_status, self.metadata.get("lifecycle_status"), "active")
        publication_status = _first_non_empty(
            self.publication_status,
            self.metadata.get("publication_status"),
            "review_pending",
        )
        publication_note = _first_non_empty(self.publication_note, self.metadata.get("publication_note"))
        publication_updated_at = _first_non_empty(
            self.publication_updated_at,
            self.metadata.get("publication_updated_at"),
        )
        published_at = _first_non_empty(self.published_at, self.metadata.get("published_at"))
        replaced_by_doc_id = _first_non_empty(self.replaced_by_doc_id, self.metadata.get("replaced_by_doc_id"))
        replaces_doc_ids = self.replaces_doc_ids or self.metadata.get("replaces_doc_ids") or []
        version_group = _first_non_empty(
            self.version_group,
            self.metadata.get("version_group"),
            self.metadata.get("official_code"),
            self.doc_code,
        )
        return {
            "doc_id": self.doc_id,
            "doc_code": self.doc_code,
            "title": self.title,
            "normalized_title": normalize_search_text(self.title),
            "source_path": self.source_path,
            "law_type": self.law_type,
            "raw_text": self.raw_text,
            "normalized_raw_text": normalize_search_text(self.raw_text),
            "status": self.status,
            "minio_url": self.minio_url,
            "effective_date": effective_date,
            "expiry_date": expiry_date,
            "lifecycle_status": lifecycle_status,
            "publication_status": publication_status,
            "publication_note": publication_note,
            "publication_updated_at": publication_updated_at,
            "published_at": published_at,
            "replaced_by_doc_id": replaced_by_doc_id,
            "replaces_doc_ids": replaces_doc_ids,
            "version_group": version_group,
            "processed_at": self.processed_at,
            "article_count": len(self.articles),
            "clause_count": sum(len(article.clauses) for article in self.articles),
            "metadata": self.metadata,
            "doc_role": self.metadata.get("doc_role"),
            "official_code": self.metadata.get("official_code"),
            "official_title": self.metadata.get("official_title"),
            "doc_type": self.metadata.get("doc_type"),
            "issuing_body": self.metadata.get("issuing_body"),
            "issued_date": self.metadata.get("issued_date"),
            "legal_domain": self.metadata.get("legal_domain"),
            "collection_title": self.metadata.get("collection_title"),
            "collection_key": self.metadata.get("collection_key"),
        }

    def summary(self) -> dict[str, Any]:
        effective_date = _first_non_empty(self.effective_date, self.metadata.get("effective_date"))
        expiry_date = _first_non_empty(self.expiry_date, self.metadata.get("expiry_date"))
        lifecycle_status = _first_non_empty(self.lifecycle_status, self.metadata.get("lifecycle_status"), "active")
        publication_status = _first_non_empty(
            self.publication_status,
            self.metadata.get("publication_status"),
            "review_pending",
        )
        publication_note = _first_non_empty(self.publication_note, self.metadata.get("publication_note"))
        publication_updated_at = _first_non_empty(
            self.publication_updated_at,
            self.metadata.get("publication_updated_at"),
        )
        published_at = _first_non_empty(self.published_at, self.metadata.get("published_at"))
        replaced_by_doc_id = _first_non_empty(self.replaced_by_doc_id, self.metadata.get("replaced_by_doc_id"))
        replaces_doc_ids = self.replaces_doc_ids or self.metadata.get("replaces_doc_ids") or []
        version_group = _first_non_empty(
            self.version_group,
            self.metadata.get("version_group"),
            self.metadata.get("official_code"),
            self.doc_code,
        )
        return {
            "doc_id": self.doc_id,
            "doc_code": self.doc_code,
            "title": self.title,
            "law_type": self.law_type,
            "status": self.status,
            "effective_date": effective_date,
            "expiry_date": expiry_date,
            "lifecycle_status": lifecycle_status,
            "publication_status": publication_status,
            "publication_note": publication_note,
            "publication_updated_at": publication_updated_at,
            "published_at": published_at,
            "replaced_by_doc_id": replaced_by_doc_id,
            "replaces_doc_ids": replaces_doc_ids,
            "version_group": version_group,
            "article_count": len(self.articles),
            "clause_count": sum(len(article.clauses) for article in self.articles),
            "minio_url": self.minio_url,
            "doc_role": self.metadata.get("doc_role"),
            "official_code": self.metadata.get("official_code"),
            "doc_type": self.metadata.get("doc_type"),
            "issuing_body": self.metadata.get("issuing_body"),
            "issued_date": self.metadata.get("issued_date"),
            "legal_domain": self.metadata.get("legal_domain"),
            "collection_title": self.metadata.get("collection_title"),
            "collection_key": self.metadata.get("collection_key"),
        }


@dataclass(slots=True)
class IngestionResult:
    document: ParsedDocument
    vector_points_indexed: int = 0

    def as_dict(self) -> dict[str, Any]:
        payload = self.document.summary()
        payload["vector_points_indexed"] = self.vector_points_indexed
        return payload
