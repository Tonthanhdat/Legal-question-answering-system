# FILE MAP — backend_api/services/preview_graph_candidates.py
#
# Vai trò: tạo candidate quan hệ graph ở bước preview để người dùng/admin xem
# trước khi publish. Hàm `build_preview_graph_candidates(document)` chỉ đọc
# ParsedDocument, không ghi Neo4j và không làm thay đổi dữ liệu runtime.
#
# Output gồm summary và payload candidate dựa trên metadata/topic/article; payload
# được gửi lại trong `graph_candidate_payload_json` khi upload và lưu vào metadata.
# Đây là đề xuất quan hệ, khác với graph relation đã sync bởi `KnowledgeGraphBuilder`.

from __future__ import annotations

from collections import Counter

from data_pipeline.models import ParsedDocument


def _short_text(value: str, limit: int = 240) -> str:
    normalized = " ".join(str(value or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


def build_preview_graph_candidates(document: ParsedDocument) -> dict[str, object]:
    nodes: list[dict[str, object]] = []
    edges: list[dict[str, object]] = []

    nodes.append(
        {
            "node_id": document.doc_id,
            "node_type": "LegalDocument",
            "title": document.title,
            "official_code": document.metadata.get("official_code"),
            "doc_type": document.metadata.get("doc_type"),
            "issued_date": document.metadata.get("issued_date"),
            "version_group": document.version_group or document.metadata.get("version_group"),
        }
    )

    for article in document.articles:
        nodes.append(
            {
                "node_id": article.article_id,
                "node_type": "Article",
                "article_number": article.article_number,
                "title": article.title,
                "text_preview": _short_text(article.content),
                "order": article.order,
            }
        )
        edges.append(
            {
                "source_id": document.doc_id,
                "target_id": article.article_id,
                "relation_type": "HAS_ARTICLE",
            }
        )
        for clause in article.clauses:
            nodes.append(
                {
                    "node_id": clause.clause_id,
                    "node_type": "Clause",
                    "clause_number": clause.clause_number,
                    "text_preview": _short_text(clause.text),
                    "order": clause.order,
                }
            )
            edges.append(
                {
                    "source_id": article.article_id,
                    "target_id": clause.clause_id,
                    "relation_type": "HAS_CLAUSE",
                }
            )

    replaced_by_doc_id = document.replaced_by_doc_id or document.metadata.get("replaced_by_doc_id")
    if replaced_by_doc_id:
        edges.append(
            {
                "source_id": document.doc_id,
                "target_id": str(replaced_by_doc_id),
                "relation_type": "REPLACED_BY",
            }
        )
    for replaced_id in document.replaces_doc_ids or document.metadata.get("replaces_doc_ids") or []:
        if str(replaced_id).strip():
            edges.append(
                {
                    "source_id": document.doc_id,
                    "target_id": str(replaced_id).strip(),
                    "relation_type": "REPLACES",
                }
            )

    node_type_counts = Counter(str(node.get("node_type") or "Unknown") for node in nodes)
    edge_type_counts = Counter(str(edge.get("relation_type") or "RELATED_TO") for edge in edges)

    return {
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "node_type_counts": dict(node_type_counts),
            "edge_type_counts": dict(edge_type_counts),
        },
        "nodes": nodes,
        "edges": edges,
    }
