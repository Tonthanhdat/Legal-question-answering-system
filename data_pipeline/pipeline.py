# FILE MAP — data_pipeline/pipeline.py
#
# Vai trò: orchestration trung tâm của ingestion. `IngestionPipeline` khởi tạo
# MinIO/MongoDB/Neo4j/vector indexer, chọn parser và biến một file/raw text thành
# document đã đồng bộ trên các storage.
#
# Hàm đầu mối:
# - `__init__()`: tạo handlers; nếu vector indexing tắt thì QdrantVectorIndexer
#   không load embedding model.
# - `_select_parser()`: law_type=`labor` hoặc filename labor -> labor parser,
#   còn lại generic parser.
# - `_apply_metadata_overrides()`: áp title/code/role/date/publication/lifecycle,
#   có thể reassign toàn bộ document/article/clause ID khi official_code đổi.
# - `process_file()` / `process_raw_text()`: extract/parse/enrich rồi persist.
# - `_persist_document()`: upload MinIO -> Mongo document/articles/clauses ->
#   Neo4j graph -> Qdrant vector -> status ready.
#
# Trạng thái document:
# - trước persist: publication draft/review_pending/published tùy override;
#   storage_stage được tính là staging hoặc published.
# - thành công: `status=ready`, ingestion job do worker cập nhật ready và thường
#   `publication_status=review_pending`, cần review trước khi public.
# - lỗi bất kỳ storage: `status=failed`, ghi error_message và raise để Celery
#   đánh dấu FAILURE; các storage trước đó có thể đã được ghi nên cần kiểm tra.

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import logging

from data_pipeline.config import Settings, get_settings
from data_pipeline.db_handlers import MinioHandler, MongoHandler, Neo4jHandler
from data_pipeline.document_metadata import enrich_document_metadata
from data_pipeline.kg_builder import KnowledgeGraphBuilder
from data_pipeline.models import IngestionResult
from data_pipeline.parsers.legal_text import build_article_id, build_clause_id, build_doc_id, build_doc_code
from data_pipeline.parsers.labor_legal import canonical_doc_code
from data_pipeline.parsers import BaseParser, GenericLegalDocumentParser, LaborLegalDocumentParser
from data_pipeline.text_extraction import extract_text
from data_pipeline.vector_indexer import QdrantVectorIndexer


LOGGER = logging.getLogger(__name__)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class IngestionPipeline:
    def __init__(self, parser: BaseParser | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.parser = parser
        self.minio_handler = MinioHandler(self.settings)
        self.mongo_handler = MongoHandler(self.settings)
        self.neo4j_handler = Neo4jHandler(self.settings)
        self.graph_builder = KnowledgeGraphBuilder(self.neo4j_handler)
        self.vector_indexer = QdrantVectorIndexer(self.settings)

    @staticmethod
    def _safe_storage_name(value: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in value.strip())
        return cleaned.strip("._") or "document"

    def _minio_prefix_for_publication_status(self, publication_status: str | None) -> str:
        if str(publication_status or "").strip().lower() == "published":
            return self.settings.minio_published_prefix
        return self.settings.minio_staging_prefix

    def _build_object_name(
        self,
        *,
        source_name: str,
        document,
    ) -> str:
        suffix = Path(source_name).suffix.lower() or ".txt"
        base_name = self._safe_storage_name(document.doc_id or document.doc_code or Path(source_name).stem)
        prefix = self._minio_prefix_for_publication_status(document.publication_status)
        law_type = self._safe_storage_name(document.law_type or "general")
        return f"{prefix}/{law_type}/{base_name}{suffix}"

    def _select_parser(self, file_path: str, *, law_type: str) -> BaseParser:
        if self.parser is not None:
            return self.parser

        stem = Path(file_path).stem.upper()
        if law_type == "labor" or "45_2019_QH14" in stem or "12_2022_ND_CP" in stem or "12_2022_ND-CP" in stem:
            return LaborLegalDocumentParser()
        return GenericLegalDocumentParser()

    def _reassign_document_identity(self, document, *, doc_code: str) -> None:
        document.doc_code = doc_code
        document.doc_id = build_doc_id(doc_code)
        number_counts: dict[str, int] = {}
        for article in document.articles:
            number_counts[article.article_number] = number_counts.get(article.article_number, 0) + 1
        number_occurrences: dict[str, int] = {}
        for article in document.articles:
            article.doc_id = document.doc_id
            number_occurrences[article.article_number] = number_occurrences.get(article.article_number, 0) + 1
            occurrence = number_occurrences[article.article_number]
            article_identity = (
                f"{article.article_number}_{occurrence}"
                if number_counts[article.article_number] > 1 and occurrence > 1
                else article.article_number
            )
            article.article_id = build_article_id(article_identity, doc_code)
            clause_number_counts: dict[str, int] = {}
            for clause in article.clauses:
                clause_number_counts[clause.clause_number] = clause_number_counts.get(clause.clause_number, 0) + 1
            clause_number_occurrences: dict[str, int] = {}
            for clause in article.clauses:
                clause.article_id = article.article_id
                clause_number_occurrences[clause.clause_number] = clause_number_occurrences.get(clause.clause_number, 0) + 1
                clause_occurrence = clause_number_occurrences[clause.clause_number]
                clause_identity = (
                    f"{clause.clause_number}_{clause_occurrence}"
                    if clause_number_counts[clause.clause_number] > 1 and clause_occurrence > 1
                    else clause.clause_number
                )
                clause.clause_id = build_clause_id(article_identity, clause_identity, doc_code)

    def _apply_metadata_overrides(self, document, *, metadata_overrides: dict[str, object] | None) -> None:
        if not metadata_overrides:
            return

        handled_keys = {
            "title",
            "doc_role",
            "official_code",
            "effective_date",
            "expiry_date",
            "lifecycle_status",
            "publication_status",
            "publication_note",
            "replaced_by_doc_id",
            "replaces_doc_ids",
            "version_group",
        }

        title = str(metadata_overrides.get("title") or "").strip()
        if title:
            document.title = title
            document.metadata["official_title"] = title

        doc_role = str(metadata_overrides.get("doc_role") or "").strip()
        if doc_role:
            document.metadata["doc_role"] = doc_role
            document.metadata["is_penalty_rule"] = doc_role == "sanction_decree"
            for article in document.articles:
                article.metadata["doc_role"] = doc_role
                article.metadata["is_penalty_rule"] = doc_role == "sanction_decree"
                for clause in article.clauses:
                    clause.metadata["doc_role"] = doc_role
                    clause.metadata["is_penalty_rule"] = doc_role == "sanction_decree"

        official_code = str(metadata_overrides.get("official_code") or "").strip()
        if official_code:
            document.metadata["official_code"] = official_code
            new_doc_code = canonical_doc_code(official_code) if document.law_type == "labor" else build_doc_code(official_code)
            if new_doc_code:
                self._reassign_document_identity(document, doc_code=new_doc_code)

        effective_date = str(metadata_overrides.get("effective_date") or "").strip()
        if effective_date:
            document.effective_date = effective_date
            document.metadata["effective_date"] = effective_date

        expiry_date = str(metadata_overrides.get("expiry_date") or "").strip()
        if expiry_date:
            document.expiry_date = expiry_date
            document.metadata["expiry_date"] = expiry_date

        lifecycle_status = str(metadata_overrides.get("lifecycle_status") or "").strip()
        if lifecycle_status:
            document.lifecycle_status = lifecycle_status
            document.metadata["lifecycle_status"] = lifecycle_status

        publication_status = str(metadata_overrides.get("publication_status") or "").strip()
        if publication_status:
            document.publication_status = publication_status
            document.metadata["publication_status"] = publication_status

        publication_note = str(metadata_overrides.get("publication_note") or "").strip()
        if publication_note:
            document.publication_note = publication_note
            document.metadata["publication_note"] = publication_note

        replaced_by_doc_id = str(metadata_overrides.get("replaced_by_doc_id") or "").strip()
        if replaced_by_doc_id:
            document.replaced_by_doc_id = replaced_by_doc_id
            document.metadata["replaced_by_doc_id"] = replaced_by_doc_id

        replaces_doc_ids = metadata_overrides.get("replaces_doc_ids") or []
        if isinstance(replaces_doc_ids, list):
            cleaned = [str(item).strip() for item in replaces_doc_ids if str(item).strip()]
            if cleaned:
                document.replaces_doc_ids = cleaned
                document.metadata["replaces_doc_ids"] = cleaned

        version_group = str(metadata_overrides.get("version_group") or "").strip()
        if version_group:
            document.version_group = version_group
            document.metadata["version_group"] = version_group
        elif official_code and not document.version_group:
            document.version_group = official_code
            document.metadata["version_group"] = official_code

        for key, value in metadata_overrides.items():
            if key in handled_keys or value is None:
                continue
            if isinstance(value, str):
                cleaned = value.strip()
                if cleaned:
                    document.metadata[key] = cleaned
            elif isinstance(value, list):
                if value:
                    document.metadata[key] = value
            elif isinstance(value, dict):
                if value:
                    document.metadata[key] = value
            else:
                document.metadata[key] = value

    def process_file(
        self,
        file_path: str,
        *,
        law_type: str = "general",
        metadata_overrides: dict[str, object] | None = None,
    ) -> IngestionResult:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Input file does not exist: {file_path}")

        raw_text = extract_text(str(path))
        parser = self._select_parser(str(path), law_type=law_type)
        document = parser.parse(str(path), raw_text, law_type=law_type)
        self._apply_metadata_overrides(document, metadata_overrides=metadata_overrides)
        enrich_document_metadata(document)
        object_name = self._build_object_name(source_name=str(path), document=document)
        return self._persist_document(
            document,
            object_name=object_name,
            upload_bytes=path.read_bytes(),
        )

    def process_raw_text(
        self,
        source_name: str,
        raw_text: str,
        *,
        law_type: str = "general",
        metadata_overrides: dict[str, object] | None = None,
    ) -> IngestionResult:
        parser = self._select_parser(source_name, law_type=law_type)
        document = parser.parse(source_name, raw_text, law_type=law_type)
        self._apply_metadata_overrides(document, metadata_overrides=metadata_overrides)
        enrich_document_metadata(document)
        object_name = self._build_object_name(source_name=source_name, document=document)
        return self._persist_document(
            document,
            object_name=object_name,
            upload_bytes=raw_text.encode("utf-8"),
        )

    def _persist_document(
        self,
        document,
        *,
        object_name: str,
        upload_bytes: bytes,
    ) -> IngestionResult:
        document.publication_updated_at = utc_now_iso()
        document.metadata["publication_updated_at"] = document.publication_updated_at
        document.metadata.setdefault("publication_status", document.publication_status)
        document.metadata["storage_stage"] = (
            "published"
            if str(document.publication_status or "").strip().lower() == "published"
            else "staging"
        )

        try:
            document.minio_url = self.minio_handler.upload_bytes(upload_bytes, object_name)
            if document.metadata["storage_stage"] == "published":
                document.metadata["published_minio_url"] = document.minio_url
            else:
                document.metadata["staging_minio_url"] = document.minio_url
            self.mongo_handler.upsert_document(document)
            self.mongo_handler.upsert_articles(document)
            self.graph_builder.sync_document(document)
            vector_points_indexed = self.vector_indexer.upsert_document(document)

            document.status = "ready"
            self.mongo_handler.upsert_document(document)
            self.neo4j_handler.upsert_document(document)
            return IngestionResult(document=document, vector_points_indexed=vector_points_indexed)
        except Exception as exc:
            document.status = "failed"
            self.mongo_handler.upsert_document(document)
            self.mongo_handler.update_document_status(document.doc_id, "failed", str(exc))
            LOGGER.exception("Ingestion failed for %s", object_name)
            raise

    def close(self) -> None:
        self.mongo_handler.close()
        self.neo4j_handler.close()

    def __enter__(self) -> "IngestionPipeline":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
