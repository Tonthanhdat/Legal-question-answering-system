from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from data_pipeline.config import get_settings
from data_pipeline.db_handlers import MongoHandler, Neo4jHandler
from data_pipeline.document_metadata import enrich_document_metadata
from data_pipeline.html_cleaner import clean_legal_text
from data_pipeline.legal_graph_builder import _normalize_relation_label
from data_pipeline.pipeline import IngestionPipeline
from data_pipeline.text_normalization import normalize_search_text


LOGGER = logging.getLogger(__name__)
DATASET_KEY = "th1nhng0_vietnamese_legal_documents"
REPO_ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_ROOT = REPO_ROOT / "data_pipeline" / "download_data"
CONTENT_PATH = DOWNLOAD_ROOT / "corpus_knowledge_base" / DATASET_KEY / "content" / "data.shards" / "content.parquet"
METADATA_PATH = DOWNLOAD_ROOT / "corpus_knowledge_base" / DATASET_KEY / "metadata" / "data.parquet"
RELATIONSHIPS_PATH = DOWNLOAD_ROOT / "knowledge_graph" / DATASET_KEY / "relationships" / "data.parquet"


@dataclass(slots=True)
class ImportStats:
    content_rows_seen: int = 0
    documents_imported: int = 0
    documents_skipped_existing: int = 0
    documents_skipped_empty: int = 0
    import_failures: int = 0
    relationships_seen: int = 0
    relationships_imported: int = 0
    relationships_skipped_unmapped: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "content_rows_seen": self.content_rows_seen,
            "documents_imported": self.documents_imported,
            "documents_skipped_existing": self.documents_skipped_existing,
            "documents_skipped_empty": self.documents_skipped_empty,
            "import_failures": self.import_failures,
            "relationships_seen": self.relationships_seen,
            "relationships_imported": self.relationships_imported,
            "relationships_skipped_unmapped": self.relationships_skipped_unmapped,
        }


def _slugify(value: str) -> str:
    return normalize_search_text(value).replace(" ", "_") or "unknown"


def _read_metadata_map(path: Path) -> dict[str, dict[str, Any]]:
    parquet_file = pq.ParquetFile(path)
    metadata_map: dict[str, dict[str, Any]] = {}
    for batch in parquet_file.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            row_id = str(row.get("id") or "").strip()
            if row_id:
                metadata_map[row_id] = row
    return metadata_map


def _iter_content_rows(path: Path, *, batch_size: int = 256):
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def _iter_relationship_rows(path: Path, *, batch_size: int = 10000):
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def _map_lifecycle_status(raw_value: object) -> str:
    normalized = normalize_search_text(str(raw_value or ""))
    if not normalized:
        return "active"
    if "het hieu luc" in normalized:
        return "expired"
    if "bi thay the" in normalized or "duoc thay the" in normalized:
        return "superseded"
    if "du thao" in normalized:
        return "draft"
    return "active"


def _infer_law_type(metadata_row: dict[str, Any], title: str, raw_text: str, mode: str) -> str:
    if mode in {"general", "labor"}:
        return mode
    haystack = normalize_search_text(
        "\n".join(
            [
                str(title or ""),
                str(metadata_row.get("nganh") or ""),
                str(metadata_row.get("linh_vuc") or ""),
                raw_text[:1500],
            ]
        )
    )
    if any(token in haystack for token in ("lao dong", "bao hiem xa hoi", "an toan ve sinh lao dong", "viec lam")):
        return "labor"
    return "general"


def _build_metadata_overrides(
    *,
    dataset_id: str,
    metadata_row: dict[str, Any],
    title: str,
    law_type: str,
    publication_status: str,
) -> dict[str, object]:
    official_code = str(metadata_row.get("so_ky_hieu") or "").strip()
    collection_title = str(metadata_row.get("nganh") or metadata_row.get("linh_vuc") or "").strip() or None
    legal_domain = str(metadata_row.get("linh_vuc") or metadata_row.get("nganh") or "").strip() or None
    version_group = official_code or dataset_id
    overrides: dict[str, object] = {
        "title": title,
        "official_code": official_code,
        "doc_type": str(metadata_row.get("loai_van_ban") or "").strip() or None,
        "issuing_body": str(metadata_row.get("co_quan_ban_hanh") or "").strip() or None,
        "issued_date": str(metadata_row.get("ngay_ban_hanh") or "").strip() or None,
        "legal_domain": legal_domain,
        "collection_title": collection_title,
        "collection_key": (_slugify(collection_title) if collection_title else None),
        "doc_role": ("labor_related" if law_type == "labor" else "general"),
        "lifecycle_status": _map_lifecycle_status(metadata_row.get("tinh_trang_hieu_luc")),
        "effective_date": str(metadata_row.get("ngay_co_hieu_luc") or "").strip() or None,
        "expiry_date": str(metadata_row.get("ngay_het_hieu_luc") or "").strip() or None,
        "version_group": version_group,
        "publication_status": publication_status,
    }
    return {key: value for key, value in overrides.items() if value not in (None, "", [])}


def _build_source_name(dataset_id: str, title: str, official_code: str | None) -> str:
    preferred = str(official_code or "").strip() or str(title or "").strip() or dataset_id
    return f"corpus_import/{_slugify(preferred)[:120]}.txt"


def _load_existing_dataset_mapping(mongo_handler: MongoHandler) -> dict[str, str]:
    mapping: dict[str, str] = {}
    cursor = mongo_handler.doc_collection.find(
        {"metadata.source_dataset_key": DATASET_KEY},
        {"_id": 0, "doc_id": 1, "metadata.source_dataset_id": 1},
    )
    for row in cursor:
        metadata = dict(row.get("metadata") or {})
        dataset_id = str(metadata.get("source_dataset_id") or "").strip()
        doc_id = str(row.get("doc_id") or "").strip()
        if dataset_id and doc_id:
            mapping[dataset_id] = doc_id
    return mapping


def import_corpus(
    *,
    limit: int | None,
    offset: int,
    publication_status: str,
    law_type_mode: str,
    import_relationships: bool,
) -> ImportStats:
    stats = ImportStats()
    settings = get_settings()
    metadata_map = _read_metadata_map(METADATA_PATH)
    LOGGER.info("Loaded %s metadata rows.", len(metadata_map))

    with IngestionPipeline(settings=settings) as pipeline:
        existing_mongo = MongoHandler(settings)
        try:
            dataset_to_doc_id = _load_existing_dataset_mapping(existing_mongo)
        finally:
            existing_mongo.close()

        for index, row in enumerate(_iter_content_rows(CONTENT_PATH), start=0):
            if index < offset:
                continue
            if limit is not None and stats.documents_imported >= limit:
                break

            stats.content_rows_seen += 1
            dataset_id = str(row.get("id") or "").strip()
            if not dataset_id:
                continue
            if dataset_id in dataset_to_doc_id:
                stats.documents_skipped_existing += 1
                continue

            raw_text = clean_legal_text(str(row.get("content_html") or ""))
            if not raw_text.strip():
                stats.documents_skipped_empty += 1
                continue

            metadata_row = metadata_map.get(dataset_id, {})
            title = str(metadata_row.get("title") or dataset_id).strip()
            law_type = _infer_law_type(metadata_row, title, raw_text, law_type_mode)
            overrides = _build_metadata_overrides(
                dataset_id=dataset_id,
                metadata_row=metadata_row,
                title=title,
                law_type=law_type,
                publication_status=publication_status,
            )
            source_name = _build_source_name(dataset_id, title, str(overrides.get("official_code") or ""))

            try:
                result = pipeline.process_raw_text(
                    source_name,
                    raw_text,
                    law_type=law_type,
                    metadata_overrides=overrides,
                )
                document = result.document
                document.title = title
                document.source_path = f"corpus://{DATASET_KEY}/{dataset_id}"
                document.metadata["source_dataset_key"] = DATASET_KEY
                document.metadata["source_dataset_id"] = dataset_id
                document.metadata["source_format"] = "parquet_html"
                enrich_document_metadata(document)
                pipeline.mongo_handler.upsert_document(document)
                pipeline.neo4j_handler.upsert_document(document)
                dataset_to_doc_id[dataset_id] = document.doc_id
                stats.documents_imported += 1
                if stats.documents_imported % 50 == 0:
                    LOGGER.info("Imported %s documents...", stats.documents_imported)
            except Exception:
                stats.import_failures += 1
                LOGGER.exception("Failed to import dataset row id=%s", dataset_id)

        if import_relationships:
            LOGGER.info("Importing document relationships...")
            for row in _iter_relationship_rows(RELATIONSHIPS_PATH):
                stats.relationships_seen += 1
                source_dataset_id = str(row.get("doc_id") or "").strip()
                target_dataset_id = str(row.get("other_doc_id") or "").strip()
                raw_relation = str(row.get("relationship") or "").strip()
                source_doc_id = dataset_to_doc_id.get(source_dataset_id)
                target_doc_id = dataset_to_doc_id.get(target_dataset_id)
                if not source_doc_id or not target_doc_id:
                    stats.relationships_skipped_unmapped += 1
                    continue
                relation_type, direction = _normalize_relation_label(raw_relation)
                if direction == "reverse":
                    source_doc_id, target_doc_id = target_doc_id, source_doc_id
                pipeline.neo4j_handler.upsert_document_relation(
                    source_doc_id,
                    target_doc_id,
                    relation_type.upper(),
                    metadata={
                        "source_dataset_key": DATASET_KEY,
                        "source_dataset_doc_id": source_dataset_id,
                        "target_dataset_doc_id": target_dataset_id,
                        "original_relationship": raw_relation,
                        "direction_assumption": direction,
                    },
                )
                stats.relationships_imported += 1

    return stats


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import the full legal corpus into the system-mode production schema.")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of documents to import.")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N content rows before importing.")
    parser.add_argument(
        "--publication-status",
        default="published",
        choices=("draft", "review_pending", "published", "rejected"),
        help="Publication state to assign to imported corpus documents.",
    )
    parser.add_argument(
        "--law-type-mode",
        default="auto",
        choices=("auto", "general", "labor"),
        help="How to assign law_type during import.",
    )
    parser.add_argument(
        "--skip-relationships",
        action="store_true",
        help="Skip importing document-level relationships into Neo4j.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity.",
    )
    return parser


def main() -> None:
    args = build_cli().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(name)s: %(message)s")
    stats = import_corpus(
        limit=args.limit,
        offset=args.offset,
        publication_status=args.publication_status,
        law_type_mode=args.law_type_mode,
        import_relationships=not args.skip_relationships,
    )
    print(json.dumps(stats.as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
