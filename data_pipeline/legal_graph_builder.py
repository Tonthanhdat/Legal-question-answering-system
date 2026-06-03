from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

import pyarrow.parquet as pq


def _clean_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _slugify(value: str) -> str:
    normalized = value.replace("Đ", "D").replace("đ", "d")
    normalized = "".join(ch for ch in unicodedata.normalize("NFKD", normalized) if not unicodedata.combining(ch))
    normalized = normalized.upper()
    normalized = re.sub(r"[^0-9A-Z]+", "_", normalized).strip("_")
    return normalized or "UNKNOWN"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _iter_relationship_rows(path: Path, batch_size: int = 10000):
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def _normalize_relation_label(raw_label: str) -> tuple[str, str]:
    lowered = raw_label.lower()

    if "căn cứ" in lowered or "dẫn chiếu" in lowered:
        return "cites", "forward"
    if "được hd, qđ chi tiết" in lowered:
        return "implements", "forward"
    if "hd, qđ chi tiết" in lowered:
        return "implements", "reverse"
    if "được sửa đổi" in lowered or "được bổ sung" in lowered:
        return "amends_supplements", "reverse"
    if "sửa đổi" in lowered or "bổ sung" in lowered:
        return "amends_supplements", "forward"
    if "quy định hết hiệu lực" in lowered or "hết hiệu lực" in lowered:
        if "bị" in lowered:
            return "repeals", "reverse"
        return "repeals", "forward"
    if "đình chỉ" in lowered:
        if "bị" in lowered:
            return "related_to", "reverse"
        return "related_to", "forward"
    if "liên quan" in lowered:
        return "related_to", "forward"
    return "unknown", "forward"


def _edge_key(source_id: str, target_id: str, relation_type: str) -> tuple[str, str, str]:
    return source_id, target_id, relation_type


@dataclass(slots=True)
class GraphBuildStats:
    chunk_rows_read: int = 0
    document_nodes: int = 0
    article_nodes: int = 0
    clause_nodes: int = 0
    organization_nodes: int = 0
    person_nodes: int = 0
    hierarchy_edges: int = 0
    document_relation_edges: int = 0
    issue_edges: int = 0
    sign_edges: int = 0
    relationships_seen: int = 0
    relationships_matched: int = 0
    relationships_skipped_unmapped: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "chunk_rows_read": self.chunk_rows_read,
            "document_nodes": self.document_nodes,
            "article_nodes": self.article_nodes,
            "clause_nodes": self.clause_nodes,
            "organization_nodes": self.organization_nodes,
            "person_nodes": self.person_nodes,
            "hierarchy_edges": self.hierarchy_edges,
            "document_relation_edges": self.document_relation_edges,
            "issue_edges": self.issue_edges,
            "sign_edges": self.sign_edges,
            "relationships_seen": self.relationships_seen,
            "relationships_matched": self.relationships_matched,
            "relationships_skipped_unmapped": self.relationships_skipped_unmapped,
        }


class LegalGraphBuilder:
    """Build graph artifacts from chunk JSONL and external relationship parquet."""

    def build_graph(
        self,
        *,
        chunks_path: str,
        relationships_path: str,
        nodes_out: str,
        edges_out: str,
    ) -> GraphBuildStats:
        chunk_rows = _load_jsonl(Path(chunks_path))
        stats = GraphBuildStats(chunk_rows_read=len(chunk_rows))

        document_nodes: dict[str, dict[str, Any]] = {}
        article_nodes: dict[str, dict[str, Any]] = {}
        clause_nodes: dict[str, dict[str, Any]] = {}
        organization_nodes: dict[str, dict[str, Any]] = {}
        person_nodes: dict[str, dict[str, Any]] = {}
        doc_id_by_dataset_id: dict[str, str] = {}
        edge_map: dict[tuple[str, str, str], dict[str, Any]] = {}

        for row in chunk_rows:
            metadata = row.get("metadata", {}) or {}
            doc_id = row["doc_id"]
            doc_node = document_nodes.setdefault(
                doc_id,
                {
                    "node_id": doc_id,
                    "node_type": "LegalDocument",
                    "title": row.get("title"),
                    "metadata": {
                        "doc_number": row.get("doc_number"),
                        "doc_type": row.get("doc_type"),
                        "issued_date": row.get("issued_date"),
                        "effective_date": row.get("effective_date"),
                        "expired_date": row.get("expired_date"),
                        "status": row.get("status"),
                        "agency": row.get("agency"),
                        "signer": row.get("signer"),
                        "field": row.get("field"),
                        "category": row.get("category"),
                        "source_url": row.get("source_url"),
                        "dataset_doc_id": metadata.get("dataset_doc_id"),
                        "doc_code": metadata.get("doc_code"),
                    },
                },
            )
            dataset_doc_id = _clean_str(metadata.get("dataset_doc_id"))
            if dataset_doc_id:
                doc_id_by_dataset_id[dataset_doc_id] = doc_id

            article_id = row.get("article_id")
            if article_id:
                article_nodes.setdefault(
                    article_id,
                    {
                        "node_id": article_id,
                        "node_type": "Article",
                        "title": row.get("article_title"),
                        "text": row.get("text"),
                        "metadata": {
                            "doc_id": doc_id,
                            "article_number": metadata.get("article_number"),
                            "doc_number": row.get("doc_number"),
                        },
                    },
                )
                edge_map.setdefault(
                    _edge_key(doc_id, article_id, "HAS_ARTICLE"),
                    {
                        "source_id": doc_id,
                        "target_id": article_id,
                        "relation_type": "HAS_ARTICLE",
                        "metadata": {"source": "chunks"},
                    },
                )

            clause_id = row.get("clause_id")
            if clause_id:
                clause_nodes.setdefault(
                    clause_id,
                    {
                        "node_id": clause_id,
                        "node_type": "Clause",
                        "text": row.get("text"),
                        "metadata": {
                            "article_id": article_id,
                            "clause_number": metadata.get("clause_number"),
                            "doc_id": doc_id,
                        },
                    },
                )
                if article_id:
                    edge_map.setdefault(
                        _edge_key(article_id, clause_id, "HAS_CLAUSE"),
                        {
                            "source_id": article_id,
                            "target_id": clause_id,
                            "relation_type": "HAS_CLAUSE",
                            "metadata": {"source": "chunks"},
                        },
                    )

            agency = _clean_str(row.get("agency"))
            if agency:
                org_id = f"ORG_{_slugify(agency)}"
                organization_nodes.setdefault(
                    org_id,
                    {
                        "node_id": org_id,
                        "node_type": "Organization",
                        "name": agency,
                        "metadata": {},
                    },
                )
                edge_map.setdefault(
                    _edge_key(org_id, doc_id, "ISSUES"),
                    {
                        "source_id": org_id,
                        "target_id": doc_id,
                        "relation_type": "ISSUES",
                        "metadata": {"source": "chunks"},
                    },
                )

            signer = _clean_str(row.get("signer"))
            if signer:
                person_id = f"PERSON_{_slugify(signer)}"
                person_nodes.setdefault(
                    person_id,
                    {
                        "node_id": person_id,
                        "node_type": "Person",
                        "name": signer,
                        "metadata": {},
                    },
                )
                edge_map.setdefault(
                    _edge_key(person_id, doc_id, "SIGNS"),
                    {
                        "source_id": person_id,
                        "target_id": doc_id,
                        "relation_type": "SIGNS",
                        "metadata": {"source": "chunks"},
                    },
                )

        for relation_row in _iter_relationship_rows(Path(relationships_path)):
            stats.relationships_seen += 1
            source_dataset_id = _clean_str(relation_row.get("doc_id"))
            target_dataset_id = _clean_str(relation_row.get("other_doc_id"))
            relation_label = _clean_str(relation_row.get("relationship")) or "unknown"

            if not source_dataset_id or not target_dataset_id:
                stats.relationships_skipped_unmapped += 1
                continue

            source_doc_id = doc_id_by_dataset_id.get(source_dataset_id)
            target_doc_id = doc_id_by_dataset_id.get(target_dataset_id)
            if source_doc_id is None or target_doc_id is None:
                stats.relationships_skipped_unmapped += 1
                continue

            relation_type, direction = _normalize_relation_label(relation_label)
            if direction == "reverse":
                source_doc_id, target_doc_id = target_doc_id, source_doc_id

            edge_map.setdefault(
                _edge_key(source_doc_id, target_doc_id, relation_type.upper()),
                {
                    "source_id": source_doc_id,
                    "target_id": target_doc_id,
                    "relation_type": relation_type.upper(),
                    "metadata": {
                        "source": "relationships_parquet",
                        "original_relationship": relation_label,
                        "dataset_source_doc_id": source_dataset_id,
                        "dataset_target_doc_id": target_dataset_id,
                        "direction_assumption": direction,
                    },
                },
            )
            stats.relationships_matched += 1

        nodes = [
            *document_nodes.values(),
            *article_nodes.values(),
            *clause_nodes.values(),
            *organization_nodes.values(),
            *person_nodes.values(),
        ]
        edges = list(edge_map.values())

        stats.document_nodes = len(document_nodes)
        stats.article_nodes = len(article_nodes)
        stats.clause_nodes = len(clause_nodes)
        stats.organization_nodes = len(organization_nodes)
        stats.person_nodes = len(person_nodes)
        stats.hierarchy_edges = sum(1 for edge in edges if edge["relation_type"] in {"HAS_ARTICLE", "HAS_CLAUSE"})
        stats.document_relation_edges = sum(
            1 for edge in edges if edge["relation_type"] in {"CITES", "AMENDS_SUPPLEMENTS", "REPEALS", "IMPLEMENTS", "RELATED_TO", "UNKNOWN"}
        )
        stats.issue_edges = sum(1 for edge in edges if edge["relation_type"] == "ISSUES")
        stats.sign_edges = sum(1 for edge in edges if edge["relation_type"] == "SIGNS")

        nodes_path = Path(nodes_out)
        edges_path = Path(edges_out)
        nodes_path.parent.mkdir(parents=True, exist_ok=True)
        edges_path.parent.mkdir(parents=True, exist_ok=True)

        with nodes_path.open("w", encoding="utf-8") as handle:
            for row in nodes:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        with edges_path.open("w", encoding="utf-8") as handle:
            for row in edges:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        nodes_path.with_suffix(nodes_path.suffix + ".stats.json").write_text(
            json.dumps(stats.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return stats
