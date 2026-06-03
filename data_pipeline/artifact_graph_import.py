from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_pipeline.db_handlers import MongoHandler, Neo4jHandler


REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "benchmark_artifacts"
SUPPORTED_DATASETS = (
    "greennode_tvpl_retrieval_vn",
    "greennode_zalo_ai_legal_text_retrieval_vn",
)
SUPPORTED_NODE_TYPES = {"LegalDocument", "Article"}
SUPPORTED_RELATIONS = {
    "HAS_ARTICLE",
    "HAS_CLAUSE",
    "BELONGS_TO",
    "CITES",
    "IMPLEMENTS",
    "AMENDS_SUPPLEMENTS",
    "REPEALS",
    "RELATED_TO",
    "UNKNOWN",
}
BATCH_SIZE = 500


@dataclass(slots=True)
class ArtifactGraphImportStats:
    node_rows_seen: int = 0
    node_bindings_applied: int = 0
    node_bindings_missing: int = 0
    relation_rows_seen: int = 0
    relations_imported: int = 0
    relations_skipped_unmapped: int = 0
    relations_skipped_unsupported: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "node_rows_seen": self.node_rows_seen,
            "node_bindings_applied": self.node_bindings_applied,
            "node_bindings_missing": self.node_bindings_missing,
            "relation_rows_seen": self.relation_rows_seen,
            "relations_imported": self.relations_imported,
            "relations_skipped_unmapped": self.relations_skipped_unmapped,
            "relations_skipped_unsupported": self.relations_skipped_unsupported,
        }


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _normalize_graph_id(value: str | None) -> str:
    return str(value or "").strip().upper()


def _artifact_doc_id_from_article_id(artifact_article_id: str) -> str | None:
    normalized = _normalize_graph_id(artifact_article_id)
    if not normalized.startswith("ART_"):
        return None
    return "DOC_" + normalized[len("ART_") :]


def _resolve_artifact_root(dataset_key: str) -> Path:
    root = (ARTIFACT_ROOT / dataset_key).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Artifact dataset root not found: {root}")
    return root


def _load_document_mapping(mongo_handler: MongoHandler, dataset_key: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    cursor = mongo_handler.doc_collection.find(
        {"metadata.source_benchmark_dataset": dataset_key},
        {"_id": 0, "doc_id": 1, "metadata.source_benchmark_doc_id": 1},
    )
    for row in cursor:
        metadata = dict(row.get("metadata") or {})
        artifact_doc_id = _normalize_graph_id(metadata.get("source_benchmark_doc_id"))
        system_doc_id = str(row.get("doc_id") or "").strip()
        if artifact_doc_id and system_doc_id:
            mapping[artifact_doc_id] = system_doc_id
    return mapping


def _load_article_mapping(
    mongo_handler: MongoHandler,
    document_mapping: dict[str, str],
) -> dict[str, str]:
    system_doc_ids = [doc_id for doc_id in document_mapping.values() if doc_id]
    if not system_doc_ids:
        return {}

    system_doc_to_article: dict[str, str] = {}
    batch_size = 500
    for start in range(0, len(system_doc_ids), batch_size):
        batch = system_doc_ids[start : start + batch_size]
        cursor = mongo_handler.article_collection.find(
            {"doc_id": {"$in": batch}},
            {"_id": 0, "doc_id": 1, "article_id": 1, "order": 1},
        ).sort([("doc_id", 1), ("order", 1)])
        for row in cursor:
            doc_id = str(row.get("doc_id") or "").strip()
            article_id = str(row.get("article_id") or "").strip()
            if doc_id and article_id and doc_id not in system_doc_to_article:
                system_doc_to_article[doc_id] = article_id

    artifact_article_to_system: dict[str, str] = {}
    for artifact_doc_id, system_doc_id in document_mapping.items():
        system_article_id = system_doc_to_article.get(system_doc_id)
        if not system_article_id:
            continue
        artifact_article_id = artifact_doc_id.replace("DOC_", "ART_", 1)
        artifact_article_to_system[artifact_article_id] = system_article_id
    return artifact_article_to_system


def _resolve_system_node_id(
    artifact_node_id: str,
    *,
    node_type: str | None,
    document_mapping: dict[str, str],
    article_mapping: dict[str, str],
) -> str | None:
    normalized_node_id = _normalize_graph_id(artifact_node_id)
    normalized_node_type = str(node_type or "").strip()

    if normalized_node_type == "LegalDocument" or normalized_node_id.startswith("DOC_"):
        return document_mapping.get(normalized_node_id)
    if normalized_node_type == "Article" or normalized_node_id.startswith("ART_"):
        return article_mapping.get(normalized_node_id)
    return None


def import_artifact_graph(
    *,
    dataset_key: str,
    skip_nodes: bool,
    skip_relations: bool,
    limit_nodes: int | None,
    offset_nodes: int,
    limit_relations: int | None,
    offset_relations: int,
    relation_types: set[str] | None,
) -> dict[str, Any]:
    dataset_root = _resolve_artifact_root(dataset_key)
    stats = ArtifactGraphImportStats()
    relation_counter: Counter[str] = Counter()

    mongo_handler = MongoHandler()
    neo4j_handler = Neo4jHandler()
    try:
        document_mapping = _load_document_mapping(mongo_handler, dataset_key)
        article_mapping = _load_article_mapping(mongo_handler, document_mapping)

        if not skip_nodes:
            pending_bindings: list[dict[str, object]] = []
            eligible_node_index = 0
            for row in _read_jsonl(dataset_root / "nodes.jsonl"):
                stats.node_rows_seen += 1
                node_id = str(row.get("node_id") or "").strip()
                node_type = str(row.get("node_type") or "").strip()
                if not node_id or node_type not in SUPPORTED_NODE_TYPES:
                    stats.node_bindings_missing += 1
                    continue
                if eligible_node_index < offset_nodes:
                    eligible_node_index += 1
                    continue
                if limit_nodes is not None and stats.node_bindings_applied >= limit_nodes:
                    break
                eligible_node_index += 1
                system_node_id = _resolve_system_node_id(
                    node_id,
                    node_type=node_type,
                    document_mapping=document_mapping,
                    article_mapping=article_mapping,
                )
                if not system_node_id:
                    stats.node_bindings_missing += 1
                    continue
                pending_bindings.append(
                    {
                        "system_node_id": system_node_id,
                        "dataset_key": dataset_key,
                        "artifact_node_id": node_id,
                        "artifact_node_type": node_type,
                        "title": (str(row.get("title")) if row.get("title") else None),
                        "metadata_json": json.dumps(dict(row.get("metadata") or {}), ensure_ascii=False),
                    }
                )
                if len(pending_bindings) >= BATCH_SIZE:
                    matched = neo4j_handler.attach_artifact_graph_bindings_batch(pending_bindings)
                    stats.node_bindings_applied += matched
                    stats.node_bindings_missing += max(0, len(pending_bindings) - matched)
                    pending_bindings.clear()
            if pending_bindings:
                matched = neo4j_handler.attach_artifact_graph_bindings_batch(pending_bindings)
                stats.node_bindings_applied += matched
                stats.node_bindings_missing += max(0, len(pending_bindings) - matched)

        if not skip_relations:
            pending_relations_by_type: dict[str, list[dict[str, object]]] = {}
            eligible_relation_index = 0

            def flush_relations(relation_type: str) -> None:
                rows = pending_relations_by_type.get(relation_type) or []
                if not rows:
                    return
                imported = neo4j_handler.upsert_graph_relations_batch(relation_type, rows)
                stats.relations_imported += imported
                stats.relations_skipped_unmapped += max(0, len(rows) - imported)
                pending_relations_by_type[relation_type] = []

            for row in _read_jsonl(dataset_root / "edges.jsonl"):
                stats.relation_rows_seen += 1

                relation_type = str(row.get("relation_type") or "").strip().upper()
                relation_counter[relation_type] += 1
                if relation_type not in SUPPORTED_RELATIONS:
                    stats.relations_skipped_unsupported += 1
                    continue
                if relation_types and relation_type not in relation_types:
                    continue
                if eligible_relation_index < offset_relations:
                    eligible_relation_index += 1
                    continue
                if limit_relations is not None and stats.relations_imported >= limit_relations:
                    break
                eligible_relation_index += 1

                source_id = str(row.get("source_id") or "").strip()
                target_id = str(row.get("target_id") or "").strip()
                source_system_id = _resolve_system_node_id(
                    source_id,
                    node_type=None,
                    document_mapping=document_mapping,
                    article_mapping=article_mapping,
                )
                target_system_id = _resolve_system_node_id(
                    target_id,
                    node_type=None,
                    document_mapping=document_mapping,
                    article_mapping=article_mapping,
                )
                if not source_system_id or not target_system_id:
                    stats.relations_skipped_unmapped += 1
                    continue

                pending_relations_by_type.setdefault(relation_type, []).append(
                    {
                        "source_id": source_system_id,
                        "target_id": target_system_id,
                        "metadata_json": json.dumps(
                            {
                                "source": "artifact_graph_import",
                                "artifact_dataset": dataset_key,
                                "artifact_source_id": source_id,
                                "artifact_target_id": target_id,
                                "artifact_relation_type": relation_type,
                                "artifact_metadata": dict(row.get("metadata") or {}),
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                if len(pending_relations_by_type[relation_type]) >= BATCH_SIZE:
                    flush_relations(relation_type)
            for relation_type in list(pending_relations_by_type):
                flush_relations(relation_type)
    finally:
        mongo_handler.close()
        neo4j_handler.close()

    return {
        **stats.as_dict(),
        "dataset_key": dataset_key,
        "document_bindings": len(document_mapping),
        "article_bindings": len(article_mapping),
        "relation_type_counts": dict(relation_counter),
    }


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import artifact graph nodes and edges into Neo4j using existing system-mode TVPL/Zalo documents.",
    )
    parser.add_argument(
        "--dataset",
        default="greennode_tvpl_retrieval_vn",
        choices=SUPPORTED_DATASETS,
        help="Artifact dataset whose graph should be imported.",
    )
    parser.add_argument("--skip-nodes", action="store_true", help="Skip node binding updates.")
    parser.add_argument("--skip-relations", action="store_true", help="Skip edge import.")
    parser.add_argument("--limit-nodes", type=int, default=None, help="Optional cap on node bindings.")
    parser.add_argument("--offset-nodes", type=int, default=0, help="Skip the first N eligible nodes.")
    parser.add_argument("--limit-relations", type=int, default=None, help="Optional cap on imported relations.")
    parser.add_argument("--offset-relations", type=int, default=0, help="Skip the first N eligible relations.")
    parser.add_argument(
        "--relation-type",
        action="append",
        default=None,
        help="Import only the specified relation type(s), e.g. RELATED_TO or HAS_ARTICLE.",
    )
    return parser


def main() -> None:
    parser = build_cli()
    args = parser.parse_args()
    relation_types = {item.strip().upper() for item in (args.relation_type or []) if str(item).strip()}
    payload = import_artifact_graph(
        dataset_key=args.dataset,
        skip_nodes=bool(args.skip_nodes),
        skip_relations=bool(args.skip_relations),
        limit_nodes=args.limit_nodes,
        offset_nodes=args.offset_nodes,
        limit_relations=args.limit_relations,
        offset_relations=args.offset_relations,
        relation_types=relation_types or None,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
