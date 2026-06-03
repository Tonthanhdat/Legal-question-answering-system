from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from data_pipeline.document_metadata import enrich_document_metadata
from data_pipeline.pipeline import IngestionPipeline


LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "benchmark_artifacts"
SUPPORTED_RELATIONS = {"CITES", "IMPLEMENTS", "AMENDS_SUPPLEMENTS", "REPEALS", "RELATED_TO", "UNKNOWN"}
DATASET_LABELS = {
    "greennode_tvpl_retrieval_vn": "TVPL seed corpus",
    "greennode_zalo_ai_legal_text_retrieval_vn": "Zalo legal seed corpus",
}


@dataclass(slots=True)
class ArtifactDocumentGroup:
    artifact_doc_id: str
    doc_number: str | None = None
    title: str | None = None
    issued_date: str | None = None
    effective_date: str | None = None
    expiry_date: str | None = None
    lifecycle_status: str | None = None
    chunks: list[dict[str, Any]] = field(default_factory=list)

    def build_raw_text(self) -> str:
        parts: list[str] = []
        seen_articles: set[str] = set()
        for row in self.chunks:
            article_id = str(row.get("article_id") or row.get("chunk_id") or "")
            article_title = str(row.get("article_title") or row.get("title") or "").strip()
            text = str(row.get("text") or "").strip()
            if article_id and article_id not in seen_articles:
                seen_articles.add(article_id)
                if article_title:
                    parts.append(article_title)
            if text:
                parts.append(text)
        return "\n\n".join(part for part in parts if part).strip()


@dataclass(slots=True)
class ArtifactImportStats:
    chunk_rows_seen: int = 0
    grouped_documents_seen: int = 0
    documents_imported: int = 0
    documents_refreshed: int = 0
    documents_skipped_existing: int = 0
    documents_skipped_empty: int = 0
    relationships_seen: int = 0
    relationships_imported: int = 0
    relationships_skipped_unmapped: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "chunk_rows_seen": self.chunk_rows_seen,
            "grouped_documents_seen": self.grouped_documents_seen,
            "documents_imported": self.documents_imported,
            "documents_refreshed": self.documents_refreshed,
            "documents_skipped_existing": self.documents_skipped_existing,
            "documents_skipped_empty": self.documents_skipped_empty,
            "relationships_seen": self.relationships_seen,
            "relationships_imported": self.relationships_imported,
            "relationships_skipped_unmapped": self.relationships_skipped_unmapped,
        }


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _group_artifact_documents(dataset_key: str) -> dict[str, ArtifactDocumentGroup]:
    chunks_path = ARTIFACT_ROOT / dataset_key / "chunks.jsonl"
    groups: dict[str, ArtifactDocumentGroup] = {}
    for row in _read_jsonl(chunks_path):
        artifact_doc_id = str(row.get("doc_id") or "").strip()
        if not artifact_doc_id:
            continue
        group = groups.setdefault(
            artifact_doc_id,
            ArtifactDocumentGroup(
                artifact_doc_id=artifact_doc_id,
                doc_number=(str(row.get("doc_number")) if row.get("doc_number") else None),
                title=(str(row.get("title")) if row.get("title") else None),
                issued_date=(str(row.get("issued_date")) if row.get("issued_date") else None),
                effective_date=(str(row.get("effective_date")) if row.get("effective_date") else None),
                expiry_date=(str(row.get("expired_date")) if row.get("expired_date") else None),
                lifecycle_status=(str(row.get("status")) if row.get("status") else None),
            ),
        )
        group.chunks.append(row)
    return groups


def _build_metadata_overrides(
    *,
    dataset_key: str,
    group: ArtifactDocumentGroup,
    publication_status: str,
) -> dict[str, object]:
    collection_title = DATASET_LABELS.get(dataset_key, dataset_key)
    metadata: dict[str, object] = {
        "title": group.title or group.artifact_doc_id,
        "official_code": group.doc_number or group.artifact_doc_id,
        "issued_date": group.issued_date,
        "effective_date": group.effective_date,
        "expiry_date": group.expiry_date,
        "lifecycle_status": group.lifecycle_status or "active",
        "publication_status": publication_status,
        "collection_title": collection_title,
        "collection_key": collection_title.lower().replace(" ", "_"),
        "legal_domain": "general",
        "doc_role": "general",
        "version_group": group.doc_number or group.artifact_doc_id,
    }
    return {key: value for key, value in metadata.items() if value not in (None, "", [])}


def _source_name(dataset_key: str, artifact_doc_id: str) -> str:
    return f"artifact_import/{dataset_key}/{artifact_doc_id}.txt"


def _load_existing_mapping(pipeline: IngestionPipeline, dataset_key: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    cursor = pipeline.mongo_handler.doc_collection.find(
        {"metadata.source_benchmark_dataset": dataset_key},
        {"_id": 0, "doc_id": 1, "metadata.source_benchmark_doc_id": 1},
    )
    for row in cursor:
        metadata = dict(row.get("metadata") or {})
        artifact_doc_id = str(metadata.get("source_benchmark_doc_id") or "").strip()
        doc_id = str(row.get("doc_id") or "").strip()
        if artifact_doc_id and doc_id:
            mapping[artifact_doc_id] = doc_id
    return mapping


def import_artifact_dataset(
    *,
    dataset_key: str,
    limit_documents: int | None,
    offset_documents: int,
    publication_status: str,
    import_relationships: bool,
    refresh_existing: bool,
) -> ArtifactImportStats:
    stats = ArtifactImportStats()
    groups = _group_artifact_documents(dataset_key)
    stats.grouped_documents_seen = len(groups)

    with IngestionPipeline() as pipeline:
        artifact_to_system_doc_id = _load_existing_mapping(pipeline, dataset_key)

        for index, group in enumerate(groups.values(), start=0):
            if index < offset_documents:
                continue
            if limit_documents is not None and stats.documents_imported >= limit_documents:
                break

            stats.chunk_rows_seen += len(group.chunks)
            was_existing = group.artifact_doc_id in artifact_to_system_doc_id
            if was_existing and not refresh_existing:
                stats.documents_skipped_existing += 1
                continue

            raw_text = group.build_raw_text()
            if not raw_text.strip():
                stats.documents_skipped_empty += 1
                continue

            overrides = _build_metadata_overrides(
                dataset_key=dataset_key,
                group=group,
                publication_status=publication_status,
            )
            result = pipeline.process_raw_text(
                _source_name(dataset_key, group.artifact_doc_id),
                raw_text,
                law_type="general",
                metadata_overrides=overrides,
            )
            document = result.document
            document.title = group.title or document.title
            document.source_path = f"artifact://{dataset_key}/{group.artifact_doc_id}"
            document.metadata["source_benchmark_dataset"] = dataset_key
            document.metadata["source_benchmark_doc_id"] = group.artifact_doc_id
            document.metadata["source_benchmark_doc_number"] = group.doc_number or group.artifact_doc_id
            document.metadata["seed_role"] = "product_demo_seed"
            enrich_document_metadata(document)
            pipeline.mongo_handler.upsert_document(document)
            pipeline.neo4j_handler.upsert_document(document)
            artifact_to_system_doc_id[group.artifact_doc_id] = document.doc_id
            if was_existing:
                stats.documents_refreshed += 1
            else:
                stats.documents_imported += 1

        if import_relationships:
            edges_path = ARTIFACT_ROOT / dataset_key / "edges.jsonl"
            for row in _read_jsonl(edges_path):
                stats.relationships_seen += 1
                relation_type = str(row.get("relation_type") or "").strip().upper()
                if relation_type not in SUPPORTED_RELATIONS:
                    continue
                source_artifact_doc_id = str(row.get("source_id") or "").strip()
                target_artifact_doc_id = str(row.get("target_id") or "").strip()
                source_doc_id = artifact_to_system_doc_id.get(source_artifact_doc_id)
                target_doc_id = artifact_to_system_doc_id.get(target_artifact_doc_id)
                if not source_doc_id or not target_doc_id:
                    stats.relationships_skipped_unmapped += 1
                    continue
                pipeline.neo4j_handler.upsert_document_relation(
                    source_doc_id,
                    target_doc_id,
                    relation_type,
                    metadata={
                        "source": "artifact_seed_import",
                        "artifact_dataset": dataset_key,
                        "artifact_source_id": source_artifact_doc_id,
                        "artifact_target_id": target_artifact_doc_id,
                        "artifact_relation_type": relation_type,
                    },
                )
                stats.relationships_imported += 1

    return stats


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import benchmark artifact corpora into the system-mode production schema.")
    parser.add_argument(
        "--dataset",
        default="greennode_tvpl_retrieval_vn",
        choices=("greennode_tvpl_retrieval_vn", "greennode_zalo_ai_legal_text_retrieval_vn"),
        help="Artifact dataset to import into system mode.",
    )
    parser.add_argument("--limit-documents", type=int, default=None, help="Optional number of grouped documents to import.")
    parser.add_argument("--offset-documents", type=int, default=0, help="Skip the first N grouped documents before importing.")
    parser.add_argument(
        "--publication-status",
        default="published",
        choices=("draft", "review_pending", "published", "rejected"),
        help="Publication state assigned to imported documents.",
    )
    parser.add_argument(
        "--skip-relationships",
        action="store_true",
        help="Skip importing document-level artifact relationships into Neo4j.",
    )
    parser.add_argument(
        "--refresh-existing",
        action="store_true",
        help="Re-import and overwrite existing seed documents instead of skipping them.",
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
    stats = import_artifact_dataset(
        dataset_key=args.dataset,
        limit_documents=args.limit_documents,
        offset_documents=args.offset_documents,
        publication_status=args.publication_status,
        import_relationships=not args.skip_relationships,
        refresh_existing=args.refresh_existing,
    )
    print(json.dumps(stats.as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
