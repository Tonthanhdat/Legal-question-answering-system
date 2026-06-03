from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

from data_pipeline.html_cleaner import clean_legal_text
from data_pipeline.models import ArticleChunk, ClauseChunk, ParsedDocument
from data_pipeline.parsers.legal_text import GenericLegalDocumentParser, build_article_id, build_clause_id, build_doc_id


def _clean_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _build_parser_filename(metadata: dict[str, Any], source_id: str) -> str:
    official_code = _clean_str(metadata.get("so_ky_hieu"))
    title = _clean_str(metadata.get("title"))
    if official_code:
        safe_code = "".join(ch if ch.isalnum() else "_" for ch in official_code).strip("_")
        return f"{safe_code or source_id}.txt"
    if title:
        safe_title = "".join(ch if ch.isalnum() else "_" for ch in title[:80]).strip("_")
        return f"{safe_title or source_id}.txt"
    return f"{source_id}.txt"


def _iter_parquet_rows(path: Path, columns: list[str] | None = None, batch_size: int = 256) -> Iterable[dict[str, Any]]:
    parquet_files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    for parquet_path in parquet_files:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def _get_content_text(row: dict[str, Any]) -> str | None:
    for key in ("content", "content_html", "text", "raw_text"):
        value = _clean_str(row.get(key))
        if value:
            return value
    return None


def _load_metadata_map(metadata_path: Path) -> dict[str, dict[str, Any]]:
    metadata_map: dict[str, dict[str, Any]] = {}
    for row in _iter_parquet_rows(metadata_path):
        row_id = _clean_str(row.get("id"))
        if row_id:
            metadata_map[row_id] = row
    return metadata_map


def _derive_field(metadata: dict[str, Any]) -> str | None:
    return _clean_str(metadata.get("linh_vuc")) or _clean_str(metadata.get("nganh"))


def _derive_status(metadata: dict[str, Any]) -> str | None:
    raw_status = _clean_str(metadata.get("tinh_trang_hieu_luc"))
    if not raw_status:
        return None
    lowered = raw_status.lower()
    if "còn hiệu lực" in lowered:
        return "active"
    if "hết hiệu lực" in lowered:
        return "expired"
    if "ngưng hiệu lực" in lowered or "tạm ngưng" in lowered:
        return "suspended"
    return raw_status


def _document_metadata(metadata: dict[str, Any], source_id: str) -> dict[str, Any]:
    return {
        "dataset_doc_id": source_id,
        "official_code": _clean_str(metadata.get("so_ky_hieu")),
        "official_title": _clean_str(metadata.get("title")),
        "doc_type": _clean_str(metadata.get("loai_van_ban")),
        "issued_date": _clean_str(metadata.get("ngay_ban_hanh")),
        "effective_date": _clean_str(metadata.get("ngay_co_hieu_luc")),
        "expiry_date": _clean_str(metadata.get("ngay_het_hieu_luc")),
        "source_url": _clean_str(metadata.get("nguon_thu_thap")),
        "field": _derive_field(metadata),
        "category": _clean_str(metadata.get("nganh")),
        "agency": _clean_str(metadata.get("co_quan_ban_hanh")),
        "signer": _clean_str(metadata.get("nguoi_ky")),
        "status": _derive_status(metadata),
        "scope": _clean_str(metadata.get("pham_vi")),
        "application_info": _clean_str(metadata.get("thong_tin_ap_dung")),
        "gazette_date": _clean_str(metadata.get("ngay_dang_cong_bao")),
        "raw_metadata": metadata,
    }


def _reassign_document_identity(document: ParsedDocument, source_id: str) -> None:
    unique_doc_code = f"{document.doc_code}_{source_id}"
    document.doc_code = unique_doc_code
    document.doc_id = build_doc_id(unique_doc_code)
    for article in document.articles:
        article.doc_id = document.doc_id
        article.article_id = build_article_id(article.article_number, unique_doc_code)
        for clause in article.clauses:
            clause.article_id = article.article_id
            clause.clause_id = build_clause_id(article.article_number, clause.clause_number, unique_doc_code)


def _make_chunk_record(
    document: ParsedDocument,
    metadata: dict[str, Any],
    *,
    article: ArticleChunk,
    clause: ClauseChunk | None,
) -> dict[str, Any]:
    chunk_text = clause.text if clause is not None else article.content
    if not (chunk_text or "").strip():
        chunk_text = article.title or document.title
    chunk_suffix = clause.clause_number if clause is not None else "article"
    chunk_id = f"{article.article_id}:{chunk_suffix}"

    return {
        "chunk_id": chunk_id,
        "doc_id": document.doc_id,
        "title": document.title,
        "doc_type": _clean_str(metadata.get("loai_van_ban")),
        "doc_number": _clean_str(metadata.get("so_ky_hieu")),
        "issued_date": _clean_str(metadata.get("ngay_ban_hanh")),
        "effective_date": _clean_str(metadata.get("ngay_co_hieu_luc")),
        "expired_date": _clean_str(metadata.get("ngay_het_hieu_luc")),
        "status": _derive_status(metadata),
        "agency": _clean_str(metadata.get("co_quan_ban_hanh")),
        "signer": _clean_str(metadata.get("nguoi_ky")),
        "field": _derive_field(metadata),
        "category": _clean_str(metadata.get("nganh")),
        "article_id": article.article_id,
        "article_title": article.title or None,
        "clause_id": clause.clause_id if clause is not None else None,
        "point_id": None,
        "text": chunk_text,
        "source_url": _clean_str(metadata.get("nguon_thu_thap")),
        "metadata": {
            "dataset_doc_id": _clean_str(metadata.get("id")),
            "doc_code": document.doc_code,
            "law_type": document.law_type,
            "article_number": article.article_number,
            "clause_number": clause.clause_number if clause is not None else None,
            "scope": _clean_str(metadata.get("pham_vi")),
            "application_info": _clean_str(metadata.get("thong_tin_ap_dung")),
            "gazette_date": _clean_str(metadata.get("ngay_dang_cong_bao")),
            "source_path": document.source_path,
        },
    }


@dataclass(slots=True)
class ChunkBuildStats:
    documents_seen: int = 0
    documents_chunked: int = 0
    documents_missing_metadata: int = 0
    chunks_written: int = 0
    articles_written: int = 0
    clauses_written: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "documents_seen": self.documents_seen,
            "documents_chunked": self.documents_chunked,
            "documents_missing_metadata": self.documents_missing_metadata,
            "chunks_written": self.chunks_written,
            "articles_written": self.articles_written,
            "clauses_written": self.clauses_written,
        }


class LegalChunkBuilder:
    """Build normalized legal chunks from the downloaded legal corpus."""

    def __init__(self) -> None:
        self.parser = GenericLegalDocumentParser()

    def build_chunks(
        self,
        *,
        content_path: str,
        metadata_path: str,
        output_path: str,
        limit_docs: int | None = None,
    ) -> ChunkBuildStats:
        content_source = Path(content_path)
        metadata_source = Path(metadata_path)
        output_target = Path(output_path)
        output_target.parent.mkdir(parents=True, exist_ok=True)

        metadata_map = _load_metadata_map(metadata_source)
        stats = ChunkBuildStats()

        with output_target.open("w", encoding="utf-8") as handle:
            for row in _iter_parquet_rows(content_source):
                if limit_docs is not None and stats.documents_seen >= limit_docs:
                    break

                stats.documents_seen += 1
                source_id = _clean_str(row.get("id"))
                if not source_id:
                    continue

                metadata = metadata_map.get(source_id)
                if metadata is None:
                    stats.documents_missing_metadata += 1
                    continue

                raw_text = clean_legal_text(_get_content_text(row) or "")
                if not raw_text:
                    continue

                pseudo_file = _build_parser_filename(metadata, source_id)
                document = self.parser.parse(pseudo_file, raw_text, law_type="general")
                _reassign_document_identity(document, source_id)
                document.title = _clean_str(metadata.get("title")) or document.title
                document.source_path = f"hf://th1nhng0/vietnamese-legal-documents/content/{source_id}"
                document.metadata.update(_document_metadata(metadata, source_id))
                document.effective_date = _clean_str(metadata.get("ngay_co_hieu_luc"))
                document.expiry_date = _clean_str(metadata.get("ngay_het_hieu_luc"))
                document.lifecycle_status = _derive_status(metadata) or "unknown"

                wrote_any_chunk = False
                for article in document.articles:
                    if article.clauses:
                        for clause in article.clauses:
                            record = _make_chunk_record(document, metadata, article=article, clause=clause)
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stats.chunks_written += 1
                            stats.clauses_written += 1
                            wrote_any_chunk = True
                    else:
                        record = _make_chunk_record(document, metadata, article=article, clause=None)
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stats.chunks_written += 1
                        stats.articles_written += 1
                        wrote_any_chunk = True

                if wrote_any_chunk:
                    stats.documents_chunked += 1

        stats_path = output_target.with_suffix(output_target.suffix + ".stats.json")
        stats_path.write_text(json.dumps(stats.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return stats
