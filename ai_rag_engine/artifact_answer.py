# FILE MAP — ai_rag_engine/artifact_answer.py
#
# Vai trò: facade `ArtifactGraphRAG` cho benchmark/artifact RAG. Nó nối
# `ArtifactGraphRetriever` với `GroundedAnswerSynthesizer`, không phải pipeline
# product Mongo/Neo4j mặc định khi `TVPL_DEMO_MODE=True`.
#
# `answer()` nhận query và các option top_k, retrieval_mode (bm25/dense/hybrid),
# graph on/off/hops/limit/profile, rerank và synthesize; gọi retriever, dựng
# citations/vector_hits/graph_expansion/grounding_context, tạo fallback answer,
# rồi synthesis nếu bật. Không tìm thấy citation -> warning grounded context.
#
# Branch này được dùng khi backend tắt demo mode và cung cấp artifact dataset.

from __future__ import annotations

from typing import Any

from ai_rag_engine.artifact_retriever import ArtifactGraphRetriever
from ai_rag_engine.config import RagSettings, get_settings
from ai_rag_engine.query_router import infer_law_type
from ai_rag_engine.synthesis import GroundedAnswerSynthesizer
from ai_rag_engine.types import GraphExpansion, GraphNeighbor, RagAnswer, RetrievalHit


def _shorten(text: str | None, limit: int = 280) -> str:
    normalized = " ".join((text or "").split()).strip()
    if not normalized:
        return ""
    if len(normalized) <= limit:
        return normalized
    truncated = normalized[: limit - 3].rstrip()
    if " " in truncated:
        truncated = truncated.rsplit(" ", 1)[0]
    return truncated.rstrip(" ,;:.") + "..."


def _citation_reference(citation: dict[str, Any]) -> str:
    article_number = citation.get("article_number")
    clause_number = citation.get("clause_number")
    title = citation.get("title") or citation.get("doc_title") or citation.get("doc_id") or "khong ro van ban"
    if article_number and clause_number:
        return f"Điều {article_number}, khoản {clause_number} của {title}"
    if article_number:
        return f"Điều {article_number} của {title}"
    return str(title)


def _question_style_intro(query: str) -> str | None:
    normalized = " ".join((query or "").lower().split())
    if "co duoc" in normalized or "duoc khong" in normalized or "được không" in normalized:
        return "Kết luận ngắn: cần đối chiếu trực tiếp điều kiện trong các căn cứ dưới đây để xác định có được phép hay không."
    if "muc phat" in normalized or "xu phat" in normalized or "mức phạt" in normalized:
        return "Kết luận ngắn: mức xử lý phụ thuộc đúng hành vi, đối tượng và khung áp dụng trong căn cứ dưới đây."
    if "la gi" in normalized or "là gì" in normalized or "duoc hieu" in normalized or "được hiểu" in normalized:
        return "Kết luận ngắn: định nghĩa hoặc cách hiểu gần nhất được nêu ngay trong căn cứ dưới đây."
    return None


class ArtifactGraphRAG:
    def __init__(
        self,
        *,
        chunks_path: str,
        nodes_path: str,
        edges_path: str,
        dense_index_path: str | None = None,
        settings: RagSettings | None = None,
    ):
        self.settings = settings or get_settings()
        self.retriever = ArtifactGraphRetriever(
            chunks_path=chunks_path,
            nodes_path=nodes_path,
            edges_path=edges_path,
            dense_index_path=dense_index_path,
        )
        self.answer_synthesizer = GroundedAnswerSynthesizer(self.settings)

    def close(self) -> None:
        return None

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str = "bm25",
        use_graph: bool = False,
        graph_hops: int = 1,
        graph_limit: int = 10,
        graph_profile: str = "balanced",
        rerank: bool = False,
        rerank_depth: int = 20,
        synthesize: bool | None = None,
        filters: dict[str, str | None] | None = None,
    ) -> RagAnswer:
        result = self.retriever.retrieve(
            query,
            top_k=top_k or self.settings.top_k,
            retrieval_mode=retrieval_mode,
            use_graph=use_graph,
            graph_hops=graph_hops,
            graph_limit=graph_limit,
            graph_profile=graph_profile,
            rerank=rerank,
            rerank_depth=rerank_depth,
            filters=filters,
        )

        citations = self._build_citations(result.get("results") or [])
        graph_expansion = self._build_graph_expansion(result.get("graph_expansions") or [])
        vector_hits = self._build_vector_hits(result.get("results") or [])
        law_type = infer_law_type(query)
        warnings: list[str] = []
        if not citations:
            warnings.append("No grounded context was found in artifact chunks.")

        grounding_context = self._build_grounding_context(
            query=query,
            law_type=law_type,
            retrieval_mode=retrieval_mode,
            use_graph=use_graph,
            graph_profile=graph_profile,
            citations=citations,
            graph_expansions=result.get("graph_expansions") or [],
        )
        retrieval_trace = self._build_retrieval_trace(
            query=query,
            law_type=law_type,
            citations=citations,
            graph_expansions=result.get("graph_expansions") or [],
            mode=str(result.get("mode") or retrieval_mode),
        )
        answer_text = self._build_fallback_answer_v2(
            query=query,
            citations=citations,
            graph_profile=graph_profile,
            use_graph=use_graph,
        )

        synthesis_result = self.answer_synthesizer.synthesize(
            query=query,
            law_type=law_type,
            grounding_context=grounding_context,
            warnings=warnings,
            enabled=synthesize,
        )
        warnings.extend(warning for warning in synthesis_result.warnings if warning not in warnings)
        synthesis_metadata = dict(synthesis_result.metadata)
        if synthesis_result.answer:
            answer_text = synthesis_result.answer
        elif synthesis_metadata and synthesis_metadata.get("enabled"):
            synthesis_metadata["status"] = "fallback"

        return RagAnswer(
            query=query,
            law_type=law_type,
            answer=answer_text,
            retrieval_trace=retrieval_trace,
            vector_hits=vector_hits,
            graph_expansion=graph_expansion,
            citations=citations,
            grounding_context=grounding_context,
            synthesis=synthesis_metadata,
            warnings=warnings,
        )

    @staticmethod
    def _build_vector_hits(rows: list[dict[str, Any]]) -> list[RetrievalHit]:
        hits: list[RetrievalHit] = []
        for row in rows:
            clause_id = row.get("clause_id")
            article_id = row.get("article_id")
            level = "clause" if clause_id else "article" if article_id else "document"
            hits.append(
                RetrievalHit(
                    source=str(row.get("retriever") or "artifact"),
                    score=float(row.get("score") or 0.0),
                    level=level,
                    doc_id=str(row.get("doc_id") or ""),
                    article_id=str(article_id) if article_id else None,
                    clause_id=str(clause_id) if clause_id else None,
                    title=str(row.get("title") or row.get("article_title") or ""),
                    text=str(row.get("text") or ""),
                    law_type=str((row.get("metadata") or {}).get("law_type") or "general"),
                )
            )
        return hits

    @staticmethod
    def _build_graph_expansion(expansions: list[dict[str, Any]]) -> GraphExpansion:
        neighbors = [
            GraphNeighbor(
                source_id=str(item.get("source_node_id") or ""),
                source_label=str(item.get("source_node_id") or ""),
                target_id=str(item.get("target_node_id") or ""),
                target_label=str(item.get("target_node_type") or ""),
                relationship=str(item.get("relation_type") or ""),
            )
            for item in expansions
        ]
        return GraphExpansion(neighbors=neighbors)

    @staticmethod
    def _build_citations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        for row in rows:
            metadata = dict(row.get("metadata") or {})
            citations.append(
                {
                    "citation_type": "artifact_chunk",
                    "chunk_id": row.get("chunk_id"),
                    "score": round(float(row.get("score") or 0.0), 4),
                    "graph_boost": round(float(row.get("graph_boost") or 0.0), 4),
                    "retriever": row.get("retriever"),
                    "doc_id": row.get("doc_id"),
                    "doc_title": row.get("title"),
                    "doc_number": row.get("doc_number"),
                    "article_id": row.get("article_id"),
                    "article_title": row.get("article_title"),
                    "article_number": metadata.get("article_number"),
                    "clause_id": row.get("clause_id"),
                    "clause_number": metadata.get("clause_number"),
                    "source_url": row.get("source_url"),
                    "snippet": _shorten(str(row.get("text") or ""), limit=320),
                    "graph_path": row.get("graph_path") or {},
                }
            )
        return citations

    @staticmethod
    def _build_grounding_context(
        *,
        query: str,
        law_type: str,
        retrieval_mode: str,
        use_graph: bool,
        graph_profile: str,
        citations: list[dict[str, Any]],
        graph_expansions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "query": query,
            "law_type": law_type,
            "retrieval_mode": retrieval_mode,
            "use_graph": use_graph,
            "graph_profile": graph_profile,
            "top_citations": citations[:5],
            "graph_expansion_count": len(graph_expansions),
            "graph_expansion_preview": graph_expansions[:10],
        }

    @staticmethod
    def _build_retrieval_trace(
        *,
        query: str,
        law_type: str,
        citations: list[dict[str, Any]],
        graph_expansions: list[dict[str, Any]],
        mode: str,
    ) -> str:
        if not citations:
            return f"Khong tim thay ngu canh grounded cho cau hoi '{query}' trong artifact pipeline."

        lines = [
            f"Ket qua artifact retrieval cho cau hoi: {query}",
            f"Nganh luat du doan: {law_type}",
            f"Che do retrieval: {mode}",
            f"So graph expansion: {len(graph_expansions)}",
            "",
            "Top can cu:",
        ]
        for index, citation in enumerate(citations[:3], start=1):
            lines.append(
                f"{index}. {_citation_reference(citation)} | score={citation.get('score')} | "
                f"graph_boost={citation.get('graph_boost')} | {citation.get('snippet')}"
            )
        return "\n".join(lines)

    @staticmethod
    def _build_fallback_answer_v2(
        *,
        query: str,
        citations: list[dict[str, Any]],
        graph_profile: str,
        use_graph: bool,
    ) -> str:
        if not citations:
            return (
                f"Tóm tắt kết luận:\nHiện chưa đủ ngữ cảnh truy xuất được để trả lời dứt điểm cho câu hỏi: {query}\n\n"
                "Trả lời trực tiếp:\nHệ thống chưa truy ra được căn cứ pháp lý phù hợp từ kho artifact hiện tại, nên chưa thể kết luận chính xác.\n\n"
                "Lưu ý:\n- Cần kiểm tra thêm nguồn văn bản khác hoặc đổi tập dữ liệu truy xuất.\n\n"
                "Hướng xử lý tiếp theo:\n- Thử lại với tập TVPL hoặc Zalo phù hợp hơn, hoặc mở rộng từ khóa truy vấn."
            )

        primary = citations[0]
        lines: list[str] = []
        intro = _question_style_intro(query)
        if intro:
            lines.append(f"Tóm tắt kết luận:\n{intro}")
        lines.append(f"Trả lời trực tiếp:\nCăn cứ gần nhất mà hệ thống truy xuất được nằm ở {_citation_reference(primary)}.")
        lines.append(f"Căn cứ pháp lý chính:\n- {_citation_reference(primary)}.")
        snippet = str(primary.get('snippet') or '').strip()
        if snippet:
            lines.append(f"Phân tích áp dụng:\n- Nội dung gần nhất được truy xuất: {snippet}")

        if len(citations) > 1:
            supporting_refs = [_citation_reference(item) for item in citations[1:3]]
            supporting_refs = [item for item in supporting_refs if item.strip()]
            if supporting_refs:
                lines.append("Căn cứ hỗ trợ:\n" + "\n".join(f"- {item}" for item in supporting_refs))

        if use_graph:
            lines.append(
                f"Lưu ý:\n- Truy xuất lần này có bật graph profile '{graph_profile}', nên thứ tự căn cứ đã được điều chỉnh thêm theo quan hệ đồ thị."
            )
        else:
            lines.append("Lưu ý:\n- Truy xuất lần này chỉ dựa trên retrieval nền, chưa bật graph expansion.")

        lines.append("Hướng xử lý tiếp theo:\n- Đọc trực tiếp các căn cứ trích dẫn để chốt câu trả lời pháp lý cuối cùng nếu câu hỏi cần độ chính xác cao.")
        return "\n\n".join(lines)

    @staticmethod
    def _build_fallback_answer(
        *,
        query: str,
        citations: list[dict[str, Any]],
        graph_profile: str,
        use_graph: bool,
    ) -> str:
        if not citations:
            return (
                f"Chưa đủ ngữ cảnh để trả lời dứt điểm cho câu hỏi '{query}'. "
                "Hệ thống chưa truy ra được đoạn căn cứ phù hợp từ artifact hiện tại."
            )

        primary = citations[0]
        lines: list[str] = []
        intro = _question_style_intro(query)
        if intro:
            lines.append(intro)
        lines.append(f"Căn cứ chính:\n- {_citation_reference(primary)}.")
        snippet = primary.get("snippet")
        if snippet:
            lines.append(f"Nội dung gần nhất:\n{snippet}")

        if len(citations) > 1:
            supporting_refs = "; ".join(_citation_reference(item) for item in citations[1:3])
            if supporting_refs:
                lines.append("Căn cứ hỗ trợ:\n" + "\n".join(f"- {item}" for item in supporting_refs.split("; ")))

        if use_graph:
            lines.append(
                f"Lưu ý:\n- Truy xuất lần này có bật graph profile '{graph_profile}', nên thứ tự căn cứ đã được điều chỉnh thêm theo quan hệ đồ thị."
            )
        else:
            lines.append("Lưu ý:\n- Truy xuất lần này chỉ dựa trên retrieval nền, chưa bật graph expansion.")

        lines.append("Khuyến nghị:\n- Đọc trực tiếp các căn cứ trích dẫn để chốt câu trả lời pháp lý cuối cùng nếu câu hỏi cần độ chính xác cao.")
        return "\n\n".join(lines)
