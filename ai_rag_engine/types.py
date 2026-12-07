# FILE MAP — ai_rag_engine/types.py
#
# Vai trò: dataclass output/input dùng chung giữa retriever, graph expansion,
# artifact answer và API adapter. Các kiểu quan trọng: `RetrievalHit` cho một
# kết quả chunk/article/clause; `GraphNeighbor`/`GraphExpansion` cho hàng xóm;
# `RagAnswer` cho answer cuối gồm citations, context, warnings, trace và synthesis.
#
# `to_dict()`/asdict giúp debug response serializable. Thay đổi field ở đây có thể
# ảnh hưởng trực tiếp schema adapter trong backend_api/routers/query.py.

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class RetrievalHit:
    source: str
    score: float
    level: str
    doc_id: str
    article_id: str | None
    clause_id: str | None
    title: str | None
    text: str
    law_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GraphNeighbor:
    source_id: str
    source_label: str
    target_id: str
    target_label: str
    relationship: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GraphExpansion:
    article_documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    neighbors: list[GraphNeighbor] = field(default_factory=list)
    penalty_relations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_documents": self.article_documents,
            "neighbors": [neighbor.to_dict() for neighbor in self.neighbors],
            "penalty_relations": self.penalty_relations,
        }


@dataclass(slots=True)
class RagAnswer:
    query: str
    law_type: str
    answer: str
    retrieval_trace: str = ""
    vector_hits: list[RetrievalHit] = field(default_factory=list)
    graph_expansion: GraphExpansion = field(default_factory=GraphExpansion)
    citations: list[dict[str, Any]] = field(default_factory=list)
    grounding_context: dict[str, Any] = field(default_factory=dict)
    synthesis: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "law_type": self.law_type,
            "answer": self.answer,
            "retrieval_trace": self.retrieval_trace,
            "vector_hits": [hit.to_dict() for hit in self.vector_hits],
            "graph_expansion": self.graph_expansion.to_dict(),
            "citations": self.citations,
            "grounding_context": self.grounding_context,
            "synthesis": self.synthesis,
            "warnings": self.warnings,
        }
