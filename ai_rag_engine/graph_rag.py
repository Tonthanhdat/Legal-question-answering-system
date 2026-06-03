from __future__ import annotations

import argparse
import json
import re
from typing import Iterable

from ai_rag_engine.config import RagSettings, get_settings
from ai_rag_engine.query_router import infer_law_type
from ai_rag_engine.synthesis import GroundedAnswerSynthesizer
from ai_rag_engine.types import RagAnswer, RetrievalHit
from data_pipeline.text_normalization import normalize_search_text


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
LOW_SIGNAL_QUERY_TOKENS = {
    "bao",
    "bi",
    "boi",
    "cac",
    "cho",
    "co",
    "cua",
    "duoc",
    "gi",
    "hay",
    "khi",
    "la",
    "luat",
    "nao",
    "neu",
    "nhu",
    "quy",
    "sao",
    "su",
    "dung",
    "tai",
    "the",
    "theo",
    "thi",
    "tren",
    "nguoi",
    "lao",
    "dong",
    "khong",
    "ve",
    "voi",
    "xu",
}
GENERIC_LEGAL_TITLE_PHRASES = (
    "giai thich tu ngu",
    "pham vi dieu chinh",
    "doi tuong ap dung",
    "nguyen tac",
    "chinh sach cua nha nuoc",
    "trach nhiem",
    "hieu luc thi hanh",
    "dieu khoan chuyen tiep",
)


def _unique_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _is_generic_legal_title(title: str | None) -> bool:
    normalized_title = normalize_search_text(title or "").lower().strip()
    if not normalized_title:
        return False
    return any(
        normalized_title == phrase or normalized_title.startswith(f"{phrase} ")
        for phrase in GENERIC_LEGAL_TITLE_PHRASES
    )


def _tokenize_for_rank(text: str) -> list[str]:
    normalized = normalize_search_text(text)
    return [token.lower() for token in TOKEN_PATTERN.findall(normalized) if len(token) >= 3]


def _significant_query_tokens(query: str) -> list[str]:
    tokens = _tokenize_for_rank(query)
    significant = [token for token in tokens if token not in LOW_SIGNAL_QUERY_TOKENS]
    return significant or tokens


def _query_phrases(query: str) -> list[str]:
    tokens = _significant_query_tokens(query)
    if len(tokens) < 2:
        return []

    phrases: list[str] = []
    seen: set[str] = set()
    max_size = min(4, len(tokens))
    for size in range(max_size, 1, -1):
        for index in range(0, len(tokens) - size + 1):
            phrase = " ".join(tokens[index : index + size])
            if phrase in seen:
                continue
            seen.add(phrase)
            phrases.append(phrase)
    return phrases


def _query_overlap_score(query: str, *texts: str | None) -> float:
    query_tokens = set(_significant_query_tokens(query))
    if not query_tokens:
        return 0.0

    haystacks = " ".join(text for text in texts if text)
    text_tokens = set(_tokenize_for_rank(haystacks))
    if not text_tokens:
        return 0.0

    overlap = len(query_tokens & text_tokens)
    return overlap / max(len(query_tokens), 1)


def _query_phrase_score(query: str, *texts: str | None) -> float:
    phrases = _query_phrases(query)
    if not phrases:
        return 0.0

    haystack = normalize_search_text(" ".join(text for text in texts if text)).lower()
    score = 0.0
    for phrase in phrases:
        if phrase in haystack:
            score += max(len(phrase.split()) - 1, 1)
    return score


def _looks_like_penalty_query(query: str) -> bool:
    normalized = normalize_search_text(query).lower()
    penalty_markers = (
        "xu phat",
        "muc phat",
        "phat tien",
        "che tai",
        "bi phat",
    )
    return any(marker in normalized for marker in penalty_markers)


class HybridGraphRAG:
    def __init__(self, settings: RagSettings | None = None):
        from ai_rag_engine.graph_retriever import LawGraphRetriever
        from ai_rag_engine.vector_retriever import HybridVectorRetriever
        from data_pipeline.db_handlers import MongoHandler

        self.settings = settings or get_settings()
        self.vector_retriever = HybridVectorRetriever(self.settings)
        self.graph_retriever = LawGraphRetriever(self.settings)
        self.mongo_handler = MongoHandler(self.settings.pipeline)
        self.answer_synthesizer = GroundedAnswerSynthesizer(self.settings)

    def close(self) -> None:
        self.vector_retriever.close()
        self.graph_retriever.close()
        self.mongo_handler.close()

    def answer(
        self,
        query: str,
        *,
        law_type: str | None = None,
        top_k: int | None = None,
        synthesize: bool | None = None,
    ) -> RagAnswer:
        resolved_law_type = law_type or infer_law_type(query)
        retrieval_limit = top_k or self.settings.top_k
        vector_hits = self.vector_retriever.retrieve(query, law_type=resolved_law_type, top_k=retrieval_limit)
        penalty_seed_relations = self._rank_seed_penalty_relations(
            query,
            self.graph_retriever.list_penalty_relations(),
        )[: max(retrieval_limit, 8)]
        penalty_seed_article_ids = _unique_preserve_order(
            str(relation.get("target_article_id") or "")
            for relation in penalty_seed_relations
            if relation.get("target_article_id")
        )
        article_ids = _unique_preserve_order(
            [*(hit.article_id for hit in vector_hits if hit.article_id), *penalty_seed_article_ids]
        )
        graph_expansion = self.graph_retriever.expand_from_article_ids(article_ids)
        citations = self._build_citations(
            vector_hits=vector_hits,
            graph_expansion=graph_expansion,
            prioritized_article_ids=penalty_seed_article_ids,
        )
        citations = self._order_citations_for_output(query, citations)
        retrieval_trace = self._build_retrieval_trace(query, resolved_law_type, vector_hits, citations)
        grounding_context = self._build_grounding_context(query, citations)
        answer_text = self._build_fallback_answer(query, resolved_law_type, grounding_context)
        warnings = list(self.vector_retriever.warnings)
        if not citations:
            warnings.append("No grounded context was found in VectorDB or MongoDB/Neo4j.")

        synthesis_result = self.answer_synthesizer.synthesize(
            query=query,
            law_type=resolved_law_type,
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
            law_type=resolved_law_type,
            answer=answer_text,
            retrieval_trace=retrieval_trace,
            vector_hits=vector_hits,
            graph_expansion=graph_expansion,
            citations=citations,
            grounding_context=grounding_context,
            synthesis=synthesis_metadata,
            warnings=warnings,
        )

    def _build_citations(
        self,
        *,
        vector_hits: list[RetrievalHit],
        graph_expansion,
        prioritized_article_ids: list[str],
    ) -> list[dict[str, object]]:
        citations: list[dict[str, object]] = []
        for hit in vector_hits:
            article_payload = self.mongo_handler.article_collection.find_one(
                {"article_id": hit.article_id},
                {"_id": 0, "title": 1, "article_number": 1, "doc_id": 1},
            ) if hit.article_id else None
            graph_payload = graph_expansion.article_documents.get(hit.article_id or "", {})
            doc_id = hit.doc_id or graph_payload.get("doc_id")
            document_payload = self.mongo_handler.doc_collection.find_one(
                {"doc_id": doc_id},
                {"_id": 0, "title": 1, "minio_url": 1, "source_path": 1},
            ) if doc_id else None
            citations.append(
                {
                    "citation_type": "obligation",
                    "source": hit.source,
                    "score": round(hit.score, 4),
                    "level": hit.level,
                    "doc_id": doc_id,
                    "doc_title": graph_payload.get("doc_title") or (document_payload or {}).get("title"),
                    "doc_minio_url": (document_payload or {}).get("minio_url"),
                    "doc_source_path": (document_payload or {}).get("source_path"),
                    "article_id": hit.article_id,
                    "article_number": (article_payload or {}).get("article_number") or graph_payload.get("article_number"),
                    "article_title": (article_payload or {}).get("title") or graph_payload.get("article_title") or hit.title,
                    "clause_id": hit.clause_id,
                    "snippet": self._shorten(hit.text),
                }
            )
        citations.extend(
            self._build_seed_obligation_citations(
                prioritized_article_ids,
                existing_article_ids={
                    str(citation.get("article_id") or "")
                    for citation in citations
                    if citation.get("citation_type") == "obligation" and citation.get("article_id")
                },
            )
        )

        for relation in graph_expansion.penalty_relations:
            source_doc_id = relation.get("source_doc_id")
            document_payload = self.mongo_handler.doc_collection.find_one(
                {"doc_id": source_doc_id},
                {"_id": 0, "title": 1, "minio_url": 1, "source_path": 1},
            ) if source_doc_id else None
            citations.append(
                {
                    "citation_type": "penalty",
                    "source": "graph_penalty",
                    "score": round(float(relation.get("match_score") or 0.0), 4),
                    "level": str(relation.get("source_label") or "unknown").lower(),
                    "doc_id": source_doc_id,
                    "doc_title": relation.get("source_doc_title") or (document_payload or {}).get("title"),
                    "doc_minio_url": (document_payload or {}).get("minio_url"),
                    "doc_source_path": (document_payload or {}).get("source_path"),
                    "article_id": relation.get("source_article_id"),
                    "article_number": relation.get("source_article_number"),
                    "article_title": relation.get("source_article_title"),
                    "clause_id": relation.get("source_id") if relation.get("source_label") == "Clause" else None,
                    "snippet": self._shorten(str(relation.get("evidence_text") or "")),
                    "penalty_type": relation.get("penalty_type"),
                    "violator_scope": relation.get("violator_scope"),
                    "subject_scope": relation.get("subject_scope"),
                    "mentioned_parties": relation.get("mentioned_parties"),
                    "fine_min": relation.get("fine_min"),
                    "fine_max": relation.get("fine_max"),
                    "fine_conditions": relation.get("fine_conditions"),
                    "remedy_measure": relation.get("remedy_measure"),
                    "rule_id": relation.get("rule_id"),
                    "confidence": relation.get("confidence"),
                    "review_required": relation.get("review_required"),
                    "target_article_id": relation.get("target_article_id"),
                    "target_article_number": relation.get("target_article_number"),
                    "target_article_title": relation.get("target_article_title"),
                }
            )
        obligation_citations = self._deduplicate_obligation_citations(
            [citation for citation in citations if citation.get("citation_type") == "obligation"]
        )
        penalty_citations = self._deduplicate_penalty_citations(
            [citation for citation in citations if citation.get("citation_type") == "penalty"]
        )
        return obligation_citations + penalty_citations

    def _build_seed_obligation_citations(
        self,
        prioritized_article_ids: list[str],
        *,
        existing_article_ids: set[str],
    ) -> list[dict[str, object]]:
        citations: list[dict[str, object]] = []
        for article_id in prioritized_article_ids:
            if not article_id or article_id in existing_article_ids:
                continue

            article_payload = self.mongo_handler.article_collection.find_one(
                {"article_id": article_id},
                {"_id": 0, "title": 1, "article_number": 1, "content": 1, "doc_id": 1},
            )
            if not article_payload:
                continue

            doc_id = str(article_payload.get("doc_id") or "")
            document_payload = self.mongo_handler.doc_collection.find_one(
                {"doc_id": doc_id},
                {"_id": 0, "title": 1, "minio_url": 1, "source_path": 1},
            ) if doc_id else None
            citations.append(
                {
                    "citation_type": "obligation",
                    "source": "graph_penalty_target",
                    "score": 0.0,
                    "level": "article",
                    "doc_id": doc_id,
                    "doc_title": (document_payload or {}).get("title"),
                    "doc_minio_url": (document_payload or {}).get("minio_url"),
                    "doc_source_path": (document_payload or {}).get("source_path"),
                    "article_id": article_id,
                    "article_number": article_payload.get("article_number"),
                    "article_title": article_payload.get("title"),
                    "clause_id": None,
                    "snippet": self._shorten(str(article_payload.get("content") or "")),
                }
            )
        return citations

    def _build_retrieval_trace(
        self,
        query: str,
        law_type: str,
        vector_hits: list[RetrievalHit],
        citations: list[dict[str, object]],
    ) -> str:
        if not vector_hits:
            return (
                f"Chua tim duoc ngu canh phu hop cho cau hoi '{query}'. "
                "Hay kiem tra lai du lieu da ingest, hoac bat vector indexing roi ingest lai de co truy xuat hybrid day du."
            )

        penalty_citations = self._rank_penalty_citations(
            [citation for citation in citations if citation.get("citation_type") == "penalty"],
            query=query,
        )
        penalty_groups = self._group_penalty_citations(penalty_citations, query=query)
        ranked_obligation_citations = self._rank_obligation_citations(
            [citation for citation in citations if citation.get("citation_type") == "obligation"],
            prioritized_article_ids=_unique_preserve_order(
                str(group["target_article_id"] or "")
                for group in penalty_groups[:5]
                if group.get("target_article_id")
            ),
            query=query,
        )
        obligation_citations = self._select_obligation_citations(
            ranked_obligation_citations,
            penalty_groups=penalty_groups,
        )

        lines = [
            f"Ket qua truy xuat cho cau hoi: {query}",
            f"Nganh luat du doan: {law_type}",
            "",
            "Nghia vu/quy dinh goc lien quan:",
        ]

        for index, citation in enumerate(obligation_citations[: min(3, len(obligation_citations))], start=1):
            title = citation.get("article_title") or "Khong ro tieu de"
            article_number = citation.get("article_number") or "?"
            doc_title = citation.get("doc_title") or citation.get("doc_id") or "Khong ro van ban"
            snippet = citation.get("snippet") or ""
            lines.append(
                f"{index}. Dieu {article_number} - {title} | Van ban: {doc_title} | Trich doan: {snippet}"
            )

        if penalty_groups:
            lines.extend(["", "Che tai/khac phuc lien quan qua do thi:"])
            for index, group in enumerate(penalty_groups[: min(3, len(penalty_groups))], start=1):
                citation = group["primary"]
                title = citation.get("article_title") or "Khong ro tieu de"
                article_number = citation.get("article_number") or "?"
                doc_title = citation.get("doc_title") or citation.get("doc_id") or "Khong ro van ban"
                snippet = citation.get("snippet") or ""
                summary = self._build_penalty_group_summary(group)
                lines.append(
                    f"{index}. Dieu {article_number} - {title} | Van ban: {doc_title} | {summary} | Trich doan: {snippet}"
                )
        else:
            lines.extend(["", "Che tai/khac phuc lien quan qua do thi:", "Chua tim thay edge PENALIZES phu hop trong Neo4j."])

        lines.extend(
            [
                "",
                "Luu y: buoc nay da dung xong dual retrieval layer (vector/keyword fallback + graph expansion + PENALIZES lookup), "
                "nhung chua gan LLM de viet cau tra loi tu nhien cuoi cung.",
            ]
        )
        return "\n".join(lines)

    def _build_fallback_answer(
        self,
        query: str,
        law_type: str,
        grounding_context: dict[str, object],
    ) -> str:
        obligations = list(grounding_context.get("top_obligations") or [])
        penalty_groups = list(grounding_context.get("top_penalty_groups") or [])
        if not obligations:
            return (
                f"Chưa đủ ngữ cảnh để trả lời dứt điểm cho câu hỏi '{query}'. "
                "Hệ thống chưa truy ra được điều khoản gốc phù hợp từ kho dữ liệu hiện tại."
            )

        primary_obligation = obligations[0]
        obligation_ref = self._format_article_reference(primary_obligation)
        obligation_statement = self._extract_statement(primary_obligation.get("snippet"))
        lines = [f"Theo {obligation_ref}, {obligation_statement}."]

        if penalty_groups:
            primary_group = penalty_groups[0]
            primary_penalty = primary_group["primary"]
            penalty_ref = self._format_article_reference(primary_penalty)
            scope_text = self._format_scope_label(
                primary_penalty.get("violator_scope") or primary_penalty.get("subject_scope")
            )
            penalty_statement = self._extract_statement(primary_penalty.get("snippet"))
            fine_sentence = self._format_fine_sentence(primary_penalty)

            sentence_parts = [f"Về chế tài, {penalty_ref}"]
            if fine_sentence:
                sentence_parts.append(f"quy định {fine_sentence}")
            else:
                sentence_parts.append("là căn cứ xử phạt cho hành vi vi phạm tương ứng")
            if scope_text:
                sentence_parts.append(f"áp dụng đối với {scope_text}")
            if penalty_statement:
                sentence_parts.append(f"cho hành vi {penalty_statement}")
            lines.append(" ".join(sentence_parts).rstrip(".") + ".")

            remedy_measure = primary_penalty.get("remedy_measure")
            if not remedy_measure:
                remedies = primary_group.get("remedies") or []
                remedy_measure = remedies[0] if remedies else None
            if remedy_measure:
                lines.append(f"Biện pháp khắc phục được truy ra là: {self._extract_statement(remedy_measure)}.")

            special_group = next(
                (
                    group
                    for group in penalty_groups[1:]
                    if group.get("target_article_id") != primary_group.get("target_article_id")
                ),
                None,
            )
            if special_group is not None:
                special_penalty = special_group["primary"]
                special_ref = self._format_article_reference(special_penalty)
                special_statement = self._extract_statement(special_penalty.get("snippet"))
                lines.append(
                    f"Hệ thống cũng truy ra một nhánh liên quan khác tại {special_ref}: {special_statement}."
                )
        else:
            lines.append(
                f"Hiện hệ thống mới truy ra quy định gốc thuộc nhóm {law_type}, nhưng chưa thấy quan hệ PENALIZES đủ rõ để kết luận chế tài."
            )

        basis = [self._format_article_reference(primary_obligation)]
        for group in penalty_groups[:2]:
            penalty_ref = self._format_article_reference(group["primary"])
            if penalty_ref not in basis:
                basis.append(penalty_ref)
        lines.append("Căn cứ chính: " + "; ".join(basis) + ".")
        return "\n\n".join(lines)

    def _order_citations_for_output(self, query: str, citations: list[dict[str, object]]) -> list[dict[str, object]]:
        penalty_citations = self._rank_penalty_citations(
            [citation for citation in citations if citation.get("citation_type") == "penalty"],
            query=query,
        )
        penalty_groups = self._group_penalty_citations(penalty_citations, query=query)
        obligation_citations = self._rank_obligation_citations(
            [citation for citation in citations if citation.get("citation_type") == "obligation"],
            prioritized_article_ids=_unique_preserve_order(
                str(group["target_article_id"] or "")
                for group in penalty_groups[:5]
                if group.get("target_article_id")
            ),
            query=query,
        )
        selected_obligations = self._select_obligation_citations(
            obligation_citations,
            penalty_groups=penalty_groups,
        )
        if _looks_like_penalty_query(query):
            return penalty_citations + selected_obligations
        return selected_obligations + penalty_citations

    def _build_grounding_context(self, query: str, citations: list[dict[str, object]]) -> dict[str, object]:
        penalty_citations = self._rank_penalty_citations(
            [citation for citation in citations if citation.get("citation_type") == "penalty"],
            query=query,
        )
        penalty_groups = self._group_penalty_citations(penalty_citations, query=query)
        obligation_citations = self._rank_obligation_citations(
            [citation for citation in citations if citation.get("citation_type") == "obligation"],
            prioritized_article_ids=_unique_preserve_order(
                str(group["target_article_id"] or "")
                for group in penalty_groups[:5]
                if group.get("target_article_id")
            ),
            query=query,
        )
        selected_obligations = self._select_obligation_citations(
            obligation_citations,
            penalty_groups=penalty_groups,
        )
        return {
            "query": query,
            "top_obligations": selected_obligations[:5],
            "top_penalty_groups": penalty_groups[:5],
        }

    @staticmethod
    def _deduplicate_obligation_citations(citations: list[dict[str, object]]) -> list[dict[str, object]]:
        best_by_key: dict[tuple[object, object], dict[str, object]] = {}
        for citation in citations:
            key = (citation.get("article_id"), citation.get("clause_id"))
            existing = best_by_key.get(key)
            if existing is None or float(citation.get("score") or 0.0) > float(existing.get("score") or 0.0):
                best_by_key[key] = citation
        return list(best_by_key.values())

    @staticmethod
    def _deduplicate_penalty_citations(citations: list[dict[str, object]]) -> list[dict[str, object]]:
        best_by_key: dict[tuple[object, object, object], dict[str, object]] = {}
        for citation in citations:
            key = (
                citation.get("rule_id") or citation.get("clause_id"),
                citation.get("target_article_id"),
                citation.get("article_id"),
            )
            existing = best_by_key.get(key)
            if existing is None or HybridGraphRAG._penalty_dedup_sort_key(citation) > HybridGraphRAG._penalty_dedup_sort_key(existing):
                best_by_key[key] = citation
        return list(best_by_key.values())

    @staticmethod
    def _rank_obligation_citations(
        citations: list[dict[str, object]],
        *,
        prioritized_article_ids: list[str],
        query: str,
    ) -> list[dict[str, object]]:
        return sorted(
            citations,
            key=lambda citation: HybridGraphRAG._obligation_sort_key(
                citation,
                prioritized_article_ids=prioritized_article_ids,
                query=query,
            ),
            reverse=True,
        )

    @staticmethod
    def _rank_penalty_citations(citations: list[dict[str, object]], *, query: str) -> list[dict[str, object]]:
        return sorted(
            citations,
            key=lambda citation: HybridGraphRAG._penalty_sort_key(citation, query=query),
            reverse=True,
        )

    @staticmethod
    def _group_penalty_citations(citations: list[dict[str, object]], *, query: str) -> list[dict[str, object]]:
        grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
        for citation in citations:
            key = (
                str(citation.get("article_id") or ""),
                str(citation.get("target_article_id") or ""),
            )
            grouped.setdefault(key, []).append(citation)

        results: list[dict[str, object]] = []
        for items in grouped.values():
            ranked_items = sorted(
                items,
                key=lambda citation: HybridGraphRAG._penalty_sort_key(citation, query=query),
                reverse=True,
            )
            primary = HybridGraphRAG._hydrate_penalty_group_primary(ranked_items[0], ranked_items)
            remedies = _unique_preserve_order(
                str(item.get("remedy_measure") or "")
                for item in ranked_items
                if item.get("remedy_measure")
            )
            results.append(
                {
                    "primary": primary,
                    "target_article_id": primary.get("target_article_id"),
                    "target_article_number": primary.get("target_article_number"),
                    "target_article_title": primary.get("target_article_title"),
                    "citation_count": len(items),
                    "remedies": remedies,
                }
            )

        return sorted(
            results,
            key=lambda group: HybridGraphRAG._penalty_sort_key(group["primary"], query=query),
            reverse=True,
        )

    @staticmethod
    def _hydrate_penalty_group_primary(
        primary: dict[str, object],
        items: list[dict[str, object]],
    ) -> dict[str, object]:
        hydrated = dict(primary)

        richest_fine = max(items, key=HybridGraphRAG._fine_detail_key, default=primary)
        if HybridGraphRAG._fine_detail_key(richest_fine) > HybridGraphRAG._fine_detail_key(hydrated):
            hydrated["fine_min"] = richest_fine.get("fine_min")
            hydrated["fine_max"] = richest_fine.get("fine_max")
            hydrated["fine_conditions"] = list(richest_fine.get("fine_conditions") or [])

        if not hydrated.get("violator_scope"):
            for item in items:
                if item.get("violator_scope") or item.get("subject_scope"):
                    hydrated["violator_scope"] = item.get("violator_scope") or item.get("subject_scope")
                    break

        if not hydrated.get("mentioned_parties"):
            for item in items:
                if item.get("mentioned_parties"):
                    hydrated["mentioned_parties"] = list(item.get("mentioned_parties") or [])
                    break

        if not hydrated.get("remedy_measure"):
            for item in items:
                if item.get("remedy_measure"):
                    hydrated["remedy_measure"] = item.get("remedy_measure")
                    break

        return hydrated

    @staticmethod
    def _fine_detail_key(citation: dict[str, object]) -> tuple[int, int, int]:
        fine_conditions = citation.get("fine_conditions") or []
        return (
            int(citation.get("fine_min") is not None or citation.get("fine_max") is not None),
            len(fine_conditions) if isinstance(fine_conditions, list) else 0,
            int(bool(citation.get("penalty_type"))),
        )

    @staticmethod
    def _select_obligation_citations(
        obligation_citations: list[dict[str, object]],
        *,
        penalty_groups: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        citations_by_article_id = {
            str(citation.get("article_id") or ""): citation
            for citation in obligation_citations
            if citation.get("article_id")
        }

        selected: list[dict[str, object]] = []
        seen_article_ids: set[str] = set()

        for group in penalty_groups:
            article_id = str(group.get("target_article_id") or "")
            citation = citations_by_article_id.get(article_id)
            if not article_id or citation is None or article_id in seen_article_ids:
                continue
            selected.append(citation)
            seen_article_ids.add(article_id)

        for citation in obligation_citations:
            article_id = str(citation.get("article_id") or "")
            if article_id and article_id in seen_article_ids:
                continue
            selected.append(citation)
            if article_id:
                seen_article_ids.add(article_id)

        return selected

    @staticmethod
    def _obligation_sort_key(
        citation: dict[str, object],
        *,
        prioritized_article_ids: list[str],
        query: str,
    ) -> tuple[float, float, float, float]:
        score = float(citation.get("score") or 0.0)
        generic_penalty = 0.0 if not _is_generic_legal_title(citation.get("article_title")) else -2.0
        priority_boost = 2.5 if str(citation.get("article_id") or "") in prioritized_article_ids else 0.0
        query_boost = _query_overlap_score(
            query,
            str(citation.get("article_title") or ""),
            str(citation.get("snippet") or ""),
        )
        phrase_boost = _query_phrase_score(
            query,
            str(citation.get("article_title") or ""),
            str(citation.get("snippet") or ""),
        )
        return (
            score + generic_penalty + priority_boost + query_boost + (phrase_boost * 1.25),
            phrase_boost,
            priority_boost,
            score,
        )

    @staticmethod
    def _penalty_sort_key(citation: dict[str, object], *, query: str) -> tuple[float, int, float, int, float]:
        has_fine = int(
            citation.get("fine_min") is not None
            or citation.get("fine_max") is not None
            or bool(citation.get("fine_conditions"))
        )
        has_penalty_type = int(bool(citation.get("penalty_type")))
        snippet = str(citation.get("snippet") or "")
        query_match = _query_overlap_score(
            query,
            snippet,
            str(citation.get("target_article_title") or ""),
            str(citation.get("article_title") or ""),
        )
        phrase_match = _query_phrase_score(
            query,
            snippet,
            str(citation.get("target_article_title") or ""),
            str(citation.get("article_title") or ""),
        )
        score = float(citation.get("score") or 0.0)
        remedy_only_penalty = 0 if (citation.get("remedy_measure") and not has_fine and not has_penalty_type) else 1
        snippet_length = len(normalize_search_text(snippet))
        brevity_bonus = 1 / max(snippet_length, 1)
        return (
            phrase_match,
            has_fine + has_penalty_type,
            query_match,
            remedy_only_penalty,
            brevity_bonus,
            score,
        )

    @staticmethod
    def _penalty_dedup_sort_key(citation: dict[str, object]) -> tuple[int, int, float]:
        has_fine = int(
            citation.get("fine_min") is not None
            or citation.get("fine_max") is not None
            or bool(citation.get("fine_conditions"))
        )
        has_penalty_type = int(bool(citation.get("penalty_type")))
        score = float(citation.get("score") or 0.0)
        return (has_fine + has_penalty_type, int(bool(citation.get("remedy_measure"))), score)

    @staticmethod
    def _rank_seed_penalty_relations(query: str, relations: list[dict[str, object]]) -> list[dict[str, object]]:
        return sorted(
            relations,
            key=lambda relation: HybridGraphRAG._seed_penalty_sort_key(relation, query=query),
            reverse=True,
        )

    @staticmethod
    def _seed_penalty_sort_key(relation: dict[str, object], *, query: str) -> tuple[float, float, int, float]:
        phrase_match = _query_phrase_score(
            query,
            str(relation.get("evidence_text") or ""),
            str(relation.get("source_article_title") or ""),
            str(relation.get("target_article_title") or ""),
        )
        query_match = _query_overlap_score(
            query,
            str(relation.get("evidence_text") or ""),
            str(relation.get("source_article_title") or ""),
            str(relation.get("target_article_title") or ""),
        )
        has_fine = int(
            relation.get("fine_min") is not None
            or relation.get("fine_max") is not None
            or bool(relation.get("fine_conditions"))
        )
        match_score = float(relation.get("match_score") or 0.0)
        return (phrase_match, query_match, has_fine, match_score)

    @staticmethod
    def _build_penalty_summary(citation: dict[str, object]) -> str:
        parts: list[str] = []
        fine_summary = HybridGraphRAG._format_fine_summary(citation)
        if fine_summary:
            parts.append(fine_summary)
        if citation.get("violator_scope") or citation.get("subject_scope"):
            parts.append(f"doi tuong: {citation.get('violator_scope') or citation.get('subject_scope')}")
        if citation.get("remedy_measure"):
            parts.append(f"khac phuc: {HybridGraphRAG._shorten(str(citation['remedy_measure']), limit=120)}")
        return " | ".join(parts) if parts else "che tai lien quan"

    @staticmethod
    def _build_penalty_group_summary(group: dict[str, object]) -> str:
        primary = group["primary"]
        parts: list[str] = []
        fine_summary = HybridGraphRAG._format_fine_summary(primary)
        if fine_summary:
            parts.append(fine_summary)
        if primary.get("violator_scope") or primary.get("subject_scope"):
            parts.append(f"doi tuong: {primary.get('violator_scope') or primary.get('subject_scope')}")
        remedies = list(group.get("remedies") or [])
        if remedies:
            parts.append(f"khac phuc: {HybridGraphRAG._shorten(remedies[0], limit=120)}")
        extra_count = max(int(group.get("citation_count") or 1) - 1, 0)
        if extra_count:
            parts.append(f"lien quan: +{extra_count} rule/phap khac phuc")
        return " | ".join(parts) if parts else "che tai lien quan"

    @staticmethod
    def _format_fine_summary(citation: dict[str, object]) -> str | None:
        fine_conditions = citation.get("fine_conditions") or []
        if isinstance(fine_conditions, list) and len(fine_conditions) > 1:
            fine_min = citation.get("fine_min")
            fine_max = citation.get("fine_max")
            return f"muc phat theo tier: {fine_min or '?'} - {fine_max or '?'} ({len(fine_conditions)} moc)"

        fine_min = citation.get("fine_min")
        fine_max = citation.get("fine_max")
        if fine_min is not None or fine_max is not None:
            return f"muc phat: {fine_min or '?'} - {fine_max or '?'}"
        return None

    @staticmethod
    def _format_article_reference(citation: dict[str, object]) -> str:
        article_number = citation.get("article_number") or "?"
        article_title = citation.get("article_title") or "không rõ tiêu đề"
        doc_title = citation.get("doc_title") or citation.get("doc_id") or "không rõ văn bản"
        return f"Điều {article_number} {article_title} của {doc_title}"

    @staticmethod
    def _extract_statement(text: object, *, limit: int = 320) -> str:
        normalized = " ".join(str(text or "").split()).strip()
        if not normalized:
            return "chưa có trích đoạn phù hợp"
        normalized = re.sub(r"^(?:\(?\d+\)?[.:]\s*)+", "", normalized).strip()
        first_sentence = re.split(r"(?<=[.;:])\s+", normalized, maxsplit=1)[0].rstrip(" .;:")
        if len(first_sentence) > limit:
            truncated = first_sentence[: limit - 3].rstrip()
            if " " in truncated:
                truncated = truncated.rsplit(" ", 1)[0]
            first_sentence = truncated.rstrip(" ,;:.") + "..."

        if first_sentence.endswith("..."):
            for marker in (" được quy định tại ", " theo quy định tại ", " quy định tại "):
                marker_index = first_sentence.rfind(marker)
                if marker_index != -1 and len(first_sentence) - marker_index <= 80:
                    first_sentence = first_sentence[:marker_index].rstrip(" ,;:.") + "..."
                    break
            first_sentence = re.sub(r"\b[a-zA-Z]\.\.\.$", "...", first_sentence)
        first_sentence = re.sub(r"\b((?:Điều|điều)\s+\d+)\s+[a-zA-Z]$", r"\1", first_sentence)
        first_sentence = re.sub(r"\b((?:khoản|Khoản)\s+\d+)\s+[a-zA-Z]$", r"\1", first_sentence)
        return first_sentence.rstrip(" ,;:.")

    @staticmethod
    def _format_scope_label(scope: object) -> str | None:
        mapping = {
            "employer": "người sử dụng lao động",
            "employee": "người lao động",
            "organization": "tổ chức",
            "individual": "cá nhân",
        }
        normalized = str(scope or "").strip().lower()
        return mapping.get(normalized) or None

    @staticmethod
    def _format_currency(value: object) -> str:
        if value is None or value == "":
            return "?"
        try:
            return f"{int(value):,}".replace(",", ".")
        except Exception:
            return str(value)

    @staticmethod
    def _format_fine_sentence(citation: dict[str, object]) -> str | None:
        fine_conditions = citation.get("fine_conditions") or []
        fine_min = citation.get("fine_min")
        fine_max = citation.get("fine_max")
        if isinstance(fine_conditions, list) and len(fine_conditions) > 1:
            return (
                "mức phạt theo thang bậc từ "
                f"{HybridGraphRAG._format_currency(fine_min)} đồng đến "
                f"{HybridGraphRAG._format_currency(fine_max)} đồng, tùy điều kiện hoặc quy mô vi phạm"
            )
        if fine_min is not None or fine_max is not None:
            return (
                "mức phạt từ "
                f"{HybridGraphRAG._format_currency(fine_min)} đồng đến "
                f"{HybridGraphRAG._format_currency(fine_max)} đồng"
            )
        return None

    @staticmethod
    def _shorten(text: str, limit: int = 240) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= limit:
            return normalized
        truncated = normalized[: limit - 3].rstrip()
        if " " in truncated:
            truncated = truncated.rsplit(" ", 1)[0]
        return truncated.rstrip(" ,;:.") + "..."


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a hybrid GraphRAG retrieval query.")
    parser.add_argument("query", nargs="?", help="Natural language legal question.")
    parser.add_argument("--law-type", default=None, help="Optional law type hint.")
    parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top-k.")
    parser.add_argument("--synthesize", action="store_true", help="Try LLM synthesis for the final answer.")
    parser.add_argument("--no-synthesize", action="store_true", help="Disable LLM synthesis for the final answer.")
    parser.add_argument("--json", action="store_true", help="Print full JSON response.")
    parser.add_argument("--output-path", default=None, help="Optional file path to save the response.")
    parser.add_argument("--print-config", action="store_true", help="Print effective runtime config and exit.")
    return parser


def main() -> None:
    args = build_cli().parse_args()
    if args.print_config:
        from ai_rag_engine.diagnostics import build_report

        print(json.dumps(build_report(), ensure_ascii=False, indent=2))
        return

    if not args.query:
        raise SystemExit("query is required unless --print-config is used")

    engine = HybridGraphRAG()
    try:
        synthesize = True if args.synthesize else False if args.no_synthesize else None
        answer = engine.answer(args.query, law_type=args.law_type, top_k=args.top_k, synthesize=synthesize)
    finally:
        engine.close()

    serialized_output: str
    if args.json:
        serialized_output = json.dumps(answer.to_dict(), ensure_ascii=False, indent=2)
        print(serialized_output)
    else:
        lines = [answer.answer]
        if answer.warnings:
            lines.append("\nWarnings:")
            for warning in answer.warnings:
                lines.append(f"- {warning}")
        serialized_output = "\n".join(lines)
        print(serialized_output)

    if args.output_path:
        with open(args.output_path, "w", encoding="utf-8") as file_handle:
            file_handle.write(serialized_output)


if __name__ == "__main__":
    main()
