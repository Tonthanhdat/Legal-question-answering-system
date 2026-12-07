# FILE MAP — backend_api/routers/query.py
#
# Vai trò: router trung tâm của product runtime. File này phục vụ bốn nhóm:
# search document, browse library, document/artifact detail và RAG query.
# Frontend chính gọi trực tiếp các endpoint dưới `/api/v1`.
#
# Dependency/runtime:
# - MongoDB qua `get_mongo_handler()` để đọc legal_documents/articles/clauses.
# - Neo4j trực tiếp qua GraphDatabase để mở rộng quan hệ TVPL.
# - `normalize_search_text()` chuẩn hóa tiếng Việt cho search/scoring.
# - `infer_law_type()` đoán domain khi request để `law_type=auto`.
# - `GroundedAnswerSynthesizer` gọi LLM nếu được bật, nếu không trả fallback.
# - `ArtifactGraphRAG` và artifact helpers phục vụ benchmark dataset; chúng được
#   import khi module load nhưng không phải nhánh mặc định khi TVPL_DEMO_MODE=True.
#
# Cờ và hằng số product:
# - `TVPL_DEMO_MODE=True`: RAG mặc định gọi `_product_rag_response()` và ép
#   `resolved_law_type="general"`, giới hạn collection `TVPL seed corpus`.
# - `PRODUCT_*_ANCHORS`: nhận diện chủ đề gia đình, an toàn lao động, giao thông,
#   xử phạt; `PRODUCT_SIGNAL_PHRASE_WEIGHTS` làm tăng điểm tài liệu khớp cụm từ.
# - `TVPL_GRAPH_MAX_SEEDS`, `TVPL_GRAPH_NEIGHBORS_PER_SEED`: giới hạn graph.
# - `TVPL_GRAPH_RELATION_WEIGHTS`: trọng số quan hệ khi tính điểm hàng xóm.
#
# Hàm đầu mối:
# - `_product_rag_response()`: normalize query -> infer domain -> chọn document
#   published -> score/merge -> graph expansion -> citations/grounding -> synthesize.
# - `_tvpl_graph_expand()`: lấy neighbor document/article từ Neo4j.
# - `search_documents()`: search và facet trên MongoDB; có nhánh artifact dataset.
# - `browse_document_libraries()`: dựng collections/sections/library response.
# - `rag_query()`: dispatcher giữa product mode và artifact mode.
#
# RAG request chính (`RagQueryRequest`): query, law_type, top_k, synthesize,
# seed_doc_id/collection_title, artifact_dataset, retrieval_mode, graph hops/limit,
# graph_profile, rerank và include_debug.
#
# RAG output (`RagQueryResponse`): answer, law_type, citations, grounding_context,
# synthesis, warnings; khi `include_debug=True` thêm retrieval_trace, vector_hits
# và graph_expansion.
#
# Trạng thái/nhánh ảnh hưởng kết quả:
# - query rỗng: không có seed/candidate hợp lệ, thường trả cảnh báo/fallback.
# - seed document + yêu cầu tóm tắt/phân tích: ưu tiên đúng document đã chọn.
# - document chỉ được public khi publication=`published` và collection đúng mode.
# - synthesis bật: answer có thể là LLM; synthesis tắt/lỗi: answer fallback có
#   căn cứ và warning/metadata status.
# - `TVPL_DEMO_MODE=False` và có artifact_dataset: chuyển sang ArtifactGraphRAG,
#   dùng chunks/nodes/edges JSONL và tùy chọn BM25/dense/graph/rerank.

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from neo4j import GraphDatabase

from ai_rag_engine.artifact_answer import ArtifactGraphRAG
from ai_rag_engine.config import get_settings as get_rag_settings
from ai_rag_engine.query_router import infer_law_type
from ai_rag_engine.synthesis import GroundedAnswerSynthesizer
from backend_api.dependencies import can_access_unpublished, get_backend_settings, get_mongo_handler
from backend_api.schemas import (
    ArticleDetailResponse,
    ArtifactBenchmarkReportListResponse,
    ArtifactBenchmarkReportResponse,
    ClauseDetailResponse,
    DocumentDetailResponse,
    DocumentFilterOptionsResponse,
    DocumentSearchFacetsResponse,
    DocumentSearchItemResponse,
    DocumentSearchResponse,
    LibraryBrowseResponse,
    LibraryCollectionResponse,
    LibrarySectionResponse,
    RagQueryRequest,
    RagQueryResponse,
    SearchFacetBucketResponse,
)
from data_pipeline.document_metadata import (
    infer_collection_title,
    infer_doc_type,
    infer_issued_date,
    infer_issuing_body,
    infer_legal_domain,
)
from data_pipeline.text_normalization import normalize_search_text


router = APIRouter(tags=["query"])
REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_BENCHMARK_ROOT = REPO_ROOT / "artifacts" / "benchmark_artifacts"
PRODUCT_QUERY_STOPWORDS = {
    "toi",
    "toi.",
    "toi,",
    "muon",
    "can",
    "nen",
    "lam",
    "giup",
    "xin",
    "hoi",
    "tu",
    "van",
    "tuvan",
    "kien",
    "cho",
    "toi",
    "em",
    "anh",
    "chi",
    "chong",
    "vo",
    "bi",
    "vi",
    "khi",
    "neu",
    "thi",
    "duoc",
    "khong",
    "co",
    "phai",
    "se",
    "theo",
    "tren",
    "duoi",
    "cach",
    "nao",
    "nhu",
    "the",
    "hay",
    "la",
    "gi",
    "ve",
    "cua",
    "voi",
    "quy",
    "dinh",
    "noi",
    "dung",
    "chinh",
    "van",
    "ban",
    "tom",
    "tat",
    "phan",
    "tich",
    "nguoi",
    "su",
    "dung",
    "viec",
    "muc",
    "phat",
    "tien",
    "hinh",
    "thuc",
    "thu",
    "tuc",
    "trinh",
    "tu",
    "vanban",
    "van",
    "ban",
}
PRODUCT_SIGNAL_PHRASE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("qua toc do", 5.2),
    ("toc do", 3.6),
    ("giao thong", 3.0),
    ("di sai lan", 4.8),
    ("lan duong", 3.8),
    ("xe may", 2.2),
    ("o to", 1.8),
    ("canh sat giao thong", 2.4),
    ("bien ban", 1.8),
    ("bao luc gia dinh", 5.0),
    ("bao hanh gia dinh", 4.6),
    ("bao hanh", 3.8),
    ("ly hon", 4.8),
    ("hon nhan", 4.0),
    ("vo chong", 2.5),
    ("ket hon", 2.4),
    ("nu nhan", 1.6),
    ("to cao", 2.0),
    ("khoi kien", 2.2),
    ("tai nan lao dong", 5.0),
    ("an toan ve sinh lao dong", 4.8),
    ("so cuu", 4.0),
    ("cap cuu", 4.0),
    ("benh nghe nghiep", 3.6),
    ("xu phat", 3.8),
    ("vi pham hanh chinh", 3.4),
    ("nguoi su dung lao dong", 2.2),
    ("nguoi lao dong", 1.8),
)
PRODUCT_DOC_TYPE_BOOSTS: dict[str, tuple[str, ...]] = {
    "family": ("luat", "bo_luat", "phap_lenh"),
    "penalty": ("nghi_dinh", "thong_tu", "thong_tu_lien_tich", "quyet_dinh"),
}
PRODUCT_FAMILY_ANCHORS = ("ly hon", "hon nhan", "gia dinh", "vo chong", "ket hon", "bao luc gia dinh")
PRODUCT_LABOR_SAFETY_ANCHORS = (
    "tai nan lao dong",
    "an toan ve sinh lao dong",
    "ve sinh lao dong",
    "benh nghe nghiep",
)
PRODUCT_TRAFFIC_PENALTY_ANCHORS = (
    "qua toc do",
    "toc do",
    "giao thong",
    "lan duong",
    "di sai lan",
    "xe may",
    "o to",
    "duong bo",
    "bien ban",
    "canh sat giao thong",
    "csgt",
)
PRODUCT_PENALTY_ANCHORS = (
    "xu phat",
    "phat tien",
    "muc phat",
    "vi pham hanh chinh",
)
# TVPL_DEMO_MODE = True
TVPL_DEMO_MODE = False

TVPL_DEMO_COLLECTION_TITLE = "TVPL seed corpus"
TVPL_GRAPH_RELATION_WEIGHTS = {
    "RELATED_TO": 1.6,
    "HAS_ARTICLE": 0.2,
    "BELONGS_TO": 0.1,
}
TVPL_GRAPH_MAX_SEEDS = 20
TVPL_GRAPH_NEIGHBORS_PER_SEED = 6


@lru_cache(maxsize=1)
def _product_answer_synthesizer() -> GroundedAnswerSynthesizer:
    return GroundedAnswerSynthesizer(get_rag_settings())


def _extract_signal_phrases(normalized_query: str) -> list[tuple[str, float]]:
    matched: list[tuple[str, float]] = []
    for phrase, weight in PRODUCT_SIGNAL_PHRASE_WEIGHTS:
        if phrase in normalized_query:
            matched.append((phrase, weight))
    return matched


def _build_focus_tokens(normalized_query: str, signal_phrases: list[tuple[str, float]]) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for phrase, _weight in signal_phrases:
        for token in phrase.split():
            if len(token) >= 4 and token not in seen:
                seen.add(token)
                tokens.append(token)

    minimum_length = 5 if signal_phrases else 4
    for token in normalized_query.split():
        if token in seen or token in PRODUCT_QUERY_STOPWORDS:
            continue
        if len(token) >= minimum_length:
            seen.add(token)
            tokens.append(token)
    return tokens


def _document_query_score(
    *,
    document: dict[str, Any],
    raw_query: str,
    normalized_query: str,
    focus_tokens: list[str],
    signal_phrases: list[tuple[str, float]],
    resolved_law_type: str,
    require_family_anchor: bool,
    require_labor_safety_anchor: bool,
    require_traffic_anchor: bool,
    require_penalty_anchor: bool,
) -> tuple[float, str]:
    title = str(document.get("title") or "")
    raw_text_value = str(document.get("raw_text") or "")
    official_code = str(document.get("official_code") or document.get("doc_code") or "")
    normalized_title = normalize_search_text(title)
    normalized_blob = normalize_search_text(" ".join([title, official_code, raw_text_value]))
    lifecycle_status = str(document.get("lifecycle_status") or "active")
    doc_type = str(document.get("doc_type") or "")
    doc_law_type = str(document.get("law_type") or "")

    score = 0.0
    if normalized_query:
        if normalized_query == normalized_title:
            score += 8.0
        if normalized_query in normalized_title:
            score += 5.0
        if normalized_query in normalized_blob:
            score += 3.5
    if raw_query and raw_query.lower() in official_code.lower():
        score += 3.2

    matched_signal_count = 0
    for phrase, weight in signal_phrases:
        if phrase in normalized_title:
            matched_signal_count += 1
            score += weight * 2.1
        if phrase in normalized_blob:
            matched_signal_count += 1
            score += weight * 1.35

    title_token_hits = 0
    body_token_hits = 0
    for token in focus_tokens:
        if token in normalized_title:
            title_token_hits += 1
            score += 1.25 if len(token) >= 4 else 0.85
        if token in normalized_blob:
            body_token_hits += 1
            score += 0.62 if len(token) >= 4 else 0.4
    if focus_tokens:
        score += (title_token_hits / len(focus_tokens)) * 2.4
        score += (body_token_hits / len(focus_tokens)) * 1.1
    if signal_phrases and matched_signal_count == 0:
        score -= 4.0

    if lifecycle_status == "active":
        score += 0.75
    elif lifecycle_status == "expired":
        score -= 0.45
    elif lifecycle_status == "superseded":
        score -= 0.25

    if resolved_law_type == "labor" and doc_law_type == "labor":
        score += 0.9

    matched_phrase_names = {phrase for phrase, _weight in signal_phrases}
    if {"ly hon", "hon nhan", "bao luc gia dinh", "bao hanh gia dinh", "bao hanh"} & matched_phrase_names:
        if doc_type in PRODUCT_DOC_TYPE_BOOSTS["family"]:
            score += 1.2
        if "hon nhan" in normalized_blob or "gia dinh" in normalized_blob or "bao luc gia dinh" in normalized_blob:
            score += 1.6
    if {"tai nan lao dong", "so cuu", "cap cuu", "xu phat", "vi pham hanh chinh"} & matched_phrase_names:
        if doc_type in PRODUCT_DOC_TYPE_BOOSTS["penalty"]:
            score += 1.1
        if "tai nan lao dong" in normalized_blob or "so cuu" in normalized_blob or "cap cuu" in normalized_blob:
            score += 1.5
        if "xu phat" in normalized_blob or "vi pham hanh chinh" in normalized_blob:
            score += 1.2
    if {"qua toc do", "toc do", "giao thong", "di sai lan", "lan duong"} & matched_phrase_names:
        if doc_type in PRODUCT_DOC_TYPE_BOOSTS["penalty"]:
            score += 1.6
        if any(anchor in normalized_blob for anchor in PRODUCT_TRAFFIC_PENALTY_ANCHORS):
            score += 2.1
        if any(anchor in normalized_blob for anchor in PRODUCT_PENALTY_ANCHORS):
            score += 1.7

    if require_family_anchor and not any(anchor in normalized_blob for anchor in PRODUCT_FAMILY_ANCHORS):
        score -= 9.0
    if require_labor_safety_anchor and not any(anchor in normalized_blob for anchor in PRODUCT_LABOR_SAFETY_ANCHORS):
        score -= 6.0
    if require_traffic_anchor and not any(anchor in normalized_blob for anchor in PRODUCT_TRAFFIC_PENALTY_ANCHORS):
        score -= 9.0
    if require_penalty_anchor and not any(anchor in normalized_blob for anchor in PRODUCT_PENALTY_ANCHORS):
        score -= 5.5

    return (score, title.lower())


def _shorten(text: str | None, limit: int = 220) -> str | None:
    normalized = " ".join((text or "").split()).strip()
    if not normalized:
        return None
    if len(normalized) <= limit:
        return normalized
    truncated = normalized[: limit - 3].rstrip()
    if " " in truncated:
        truncated = truncated.rsplit(" ", 1)[0]
    return truncated.rstrip(" ,;:.") + "..."


def _highlight_excerpt(text: str | None, raw_query: str, normalized_query: str, limit: int = 260) -> str | None:
    normalized = " ".join((text or "").split()).strip()
    if not normalized:
        return None
    if not raw_query.strip() and not normalized_query:
        return _shorten(normalized, limit=limit)

    lower_text = normalized.lower()
    raw_lower = raw_query.strip().lower()
    start = -1
    match_len = 0
    if raw_lower:
        start = lower_text.find(raw_lower)
        match_len = len(raw_query.strip())
    if start < 0 and normalized_query:
        compact_text = normalize_search_text(normalized)
        compact_query = normalized_query
        compact_start = compact_text.find(compact_query)
        if compact_start >= 0:
            start = compact_start
            match_len = len(compact_query)
    if start < 0:
        return _shorten(normalized, limit=limit)

    prefix = max(0, start - 90)
    suffix = min(len(normalized), start + max(match_len, 1) + 120)
    excerpt = normalized[prefix:suffix].strip()
    if prefix > 0:
        excerpt = "... " + excerpt
    if suffix < len(normalized):
        excerpt = excerpt + " ..."
    return excerpt


def _build_grounding_excerpt(
    text: str | None,
    *,
    raw_query: str,
    normalized_query: str,
    signal_phrases: list[tuple[str, float]],
    focus_tokens: list[str],
    limit: int = 2200,
) -> str | None:
    normalized = " ".join((text or "").split()).strip()
    if not normalized:
        return None

    candidate_phrases: list[str] = []
    raw_lower = raw_query.strip().lower()
    if raw_lower:
        candidate_phrases.append(raw_lower)
    if normalized_query:
        candidate_phrases.append(normalized_query)
    candidate_phrases.extend(phrase for phrase, _weight in signal_phrases[:8])
    candidate_phrases.extend(focus_tokens[:12])

    compact_text = normalize_search_text(normalized)
    windows: list[tuple[int, int]] = []
    for phrase in candidate_phrases:
        phrase = str(phrase or "").strip().lower()
        if not phrase:
            continue
        start = compact_text.find(phrase)
        if start < 0:
            continue
        end = start + max(len(phrase), 1)
        windows.append((max(0, start - 180), min(len(normalized), end + 260)))

    if not windows:
        return _shorten(normalized, limit=limit)

    merged: list[tuple[int, int]] = []
    for start, end in sorted(windows):
        if not merged or start > merged[-1][1] + 40:
            merged.append((start, end))
            continue
        previous_start, previous_end = merged[-1]
        merged[-1] = (previous_start, max(previous_end, end))

    parts: list[str] = []
    used = 0
    for start, end in merged:
        fragment = normalized[start:end].strip()
        if not fragment:
            continue
        if start > 0:
            fragment = "... " + fragment
        if end < len(normalized):
            fragment = fragment + " ..."
        extra = len(fragment) + (4 if parts else 0)
        if used + extra > limit and parts:
            break
        parts.append(fragment)
        used += extra
        if used >= limit:
            break

    combined = "\n\n".join(parts).strip()
    if not combined:
        return _shorten(normalized, limit=limit)
    if len(combined) <= limit:
        return combined
    return _shorten(combined, limit=limit)


def _facet_buckets(documents: list[dict[str, Any]], field_name: str, *, limit: int = 6) -> list[SearchFacetBucketResponse]:
    counts: dict[str, int] = {}
    for document in documents:
        value = str(document.get(field_name) or "").strip()
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0].lower()))
    return [SearchFacetBucketResponse(value=value, count=count) for value, count in ordered[:limit]]


def _merge_candidate_documents(
    existing: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> None:
    for row in rows:
        doc_id = str(row.get("doc_id") or "").strip()
        if doc_id and doc_id not in existing:
            existing[doc_id] = row


def _score_value(score_key: tuple[float, str]) -> float:
    return float(score_key[0])


def _tvpl_demo_collection_title(
    requested_collection_title: str | None,
) -> str | None:
    if TVPL_DEMO_MODE:
        return TVPL_DEMO_COLLECTION_TITLE
    return requested_collection_title


def _fetch_documents_by_ids(
    mongo_handler,
    doc_ids: list[str],
) -> dict[str, dict[str, Any]]:
    if not doc_ids:
        return {}
    projection = {
        "_id": 0,
        "doc_id": 1,
        "doc_code": 1,
        "official_code": 1,
        "title": 1,
        "law_type": 1,
        "doc_type": 1,
        "issuing_body": 1,
        "issued_date": 1,
        "collection_title": 1,
        "lifecycle_status": 1,
        "publication_status": 1,
        "raw_text": 1,
        "processed_at": 1,
        "normalized_raw_text": 1,
        "legal_domain": 1,
        "doc_role": 1,
        "collection_key": 1,
        "effective_date": 1,
        "expiry_date": 1,
        "version_group": 1,
        "status": 1,
    }
    query: dict[str, Any] = {
        "doc_id": {"$in": doc_ids},
        "$or": [
            {"publication_status": "published"},
            {"publication_status": {"$exists": False}, "status": "ready"},
        ],
    }
    if TVPL_DEMO_MODE:
        query["collection_title"] = TVPL_DEMO_COLLECTION_TITLE
    rows = list(mongo_handler.doc_collection.find(query, projection))
    return {str(row.get("doc_id")): row for row in rows if str(row.get("doc_id") or "").strip()}


def _tvpl_graph_expand(
    seed_doc_ids: list[str],
) -> dict[str, Any]:
    if not seed_doc_ids:
        return {"neighbor_scores": {}, "neighbor_relations": {}, "seed_articles": {}}

    settings = get_backend_settings()
    driver = GraphDatabase.driver(
        settings.pipeline.neo4j_uri,
        auth=(settings.pipeline.neo4j_user, settings.pipeline.neo4j_password),
    )
    try:
        relation_query = """
        MATCH (seed:LegalDocument)-[r:RELATED_TO]-(neighbor:LegalDocument)
        WHERE seed.id IN $seed_doc_ids AND neighbor.id <> seed.id
        RETURN seed.id AS seed_doc_id,
               neighbor.id AS neighbor_doc_id,
               type(r) AS relation_type,
               r.metadata_json AS metadata_json
        """
        article_query = """
        MATCH (seed:LegalDocument)-[r:HAS_ARTICLE]->(article:Article)
        WHERE seed.id IN $seed_doc_ids
        RETURN seed.id AS seed_doc_id,
               article.id AS article_id,
               article.title AS article_title
        """
        neighbor_scores: dict[str, float] = {}
        neighbor_relations: dict[str, list[dict[str, Any]]] = {}
        seed_articles: dict[str, list[dict[str, Any]]] = {}
        with driver.session() as session:
            for record in session.run(relation_query, seed_doc_ids=seed_doc_ids).data():
                seed_doc_id = str(record.get("seed_doc_id") or "").strip()
                neighbor_doc_id = str(record.get("neighbor_doc_id") or "").strip()
                relation_type = str(record.get("relation_type") or "").strip().upper() or "RELATED_TO"
                if not seed_doc_id or not neighbor_doc_id:
                    continue
                metadata = json.loads(record.get("metadata_json") or "{}")
                shared_token_count = int(metadata.get("artifact_metadata", {}).get("shared_token_count") or 0)
                relation_weight = TVPL_GRAPH_RELATION_WEIGHTS.get(relation_type, 1.0)
                boost = relation_weight + (shared_token_count * 0.18)
                neighbor_scores[neighbor_doc_id] = neighbor_scores.get(neighbor_doc_id, 0.0) + boost
                neighbor_relations.setdefault(neighbor_doc_id, []).append(
                    {
                        "seed_doc_id": seed_doc_id,
                        "neighbor_doc_id": neighbor_doc_id,
                        "relation_type": relation_type,
                        "shared_topic_tokens": metadata.get("artifact_metadata", {}).get("shared_topic_tokens", []),
                        "shared_token_count": shared_token_count,
                    }
                )
            for record in session.run(article_query, seed_doc_ids=seed_doc_ids).data():
                seed_doc_id = str(record.get("seed_doc_id") or "").strip()
                article_id = str(record.get("article_id") or "").strip()
                if not seed_doc_id or not article_id:
                    continue
                seed_articles.setdefault(seed_doc_id, []).append(
                    {
                        "article_id": article_id,
                        "article_title": str(record.get("article_title") or "").strip() or None,
                    }
                )
        return {
            "neighbor_scores": neighbor_scores,
            "neighbor_relations": neighbor_relations,
            "seed_articles": seed_articles,
        }
    finally:
        driver.close()


def _product_rag_response(
    request: Request,
    *,
    payload: RagQueryRequest,
    mongo_handler,
) -> RagQueryResponse:
    raw_query = (payload.query or "").strip()
    normalized_query = normalize_search_text(raw_query)
    signal_phrases = _extract_signal_phrases(normalized_query)
    focus_tokens = _build_focus_tokens(normalized_query, signal_phrases)
    require_family_anchor = any(anchor in normalized_query for anchor in PRODUCT_FAMILY_ANCHORS)
    require_labor_safety_anchor = any(anchor in normalized_query for anchor in PRODUCT_LABOR_SAFETY_ANCHORS) or (
        "lao dong" in normalized_query and any(term in normalized_query for term in ("so cuu", "cap cuu", "xu phat"))
    )
    require_traffic_anchor = any(anchor in normalized_query for anchor in PRODUCT_TRAFFIC_PENALTY_ANCHORS)
    require_penalty_anchor = any(anchor in normalized_query for anchor in PRODUCT_PENALTY_ANCHORS) or (
        "phat" in normalized_query and require_traffic_anchor
    )
    requested_law_type = str(payload.law_type or "").strip() or None
    inferred_law_type = infer_law_type(raw_query) if raw_query else "general"
    resolved_law_type = requested_law_type or inferred_law_type or "general"
    if TVPL_DEMO_MODE:
        resolved_law_type = "general"
    retrieval_limit = max(int(payload.top_k or 6), 3)
    seed_doc_id = str(payload.seed_doc_id or "").strip() or None
    scoped_collection_title = _tvpl_demo_collection_title(
        str(payload.collection_title or payload.seed_collection_title or "").strip() or None
    )
    seed_action_requested = "tom tat" in normalized_query or "phan tich" in normalized_query

    if seed_doc_id and seed_action_requested:
        seed_projection = {
            "_id": 0,
            "doc_id": 1,
            "doc_code": 1,
            "official_code": 1,
            "title": 1,
            "law_type": 1,
            "doc_type": 1,
            "issuing_body": 1,
            "issued_date": 1,
            "collection_title": 1,
            "lifecycle_status": 1,
            "publication_status": 1,
            "raw_text": 1,
            "processed_at": 1,
        }
        seed_filters: dict[str, object] = {"doc_id": seed_doc_id, "publication_status": "published"}
        if TVPL_DEMO_MODE:
            seed_filters["collection_title"] = TVPL_DEMO_COLLECTION_TITLE
        seed_document = mongo_handler.doc_collection.find_one(seed_filters, seed_projection)
        if seed_document:
            status_url, detail_url = _document_urls(request, str(seed_document["doc_id"]))
            snippet = _shorten(str(seed_document.get("raw_text") or ""), limit=520) or ""
            grounding_excerpt = _build_grounding_excerpt(
                str(seed_document.get("raw_text") or ""),
                raw_query=raw_query,
                normalized_query=normalized_query,
                signal_phrases=signal_phrases,
                focus_tokens=focus_tokens,
                limit=3200,
            ) or snippet
            citation = {
                "citation_type": "document",
                "doc_id": str(seed_document["doc_id"]),
                "doc_title": seed_document.get("title"),
                "official_code": seed_document.get("official_code") or seed_document.get("doc_code"),
                "doc_type": seed_document.get("doc_type"),
                "issued_date": seed_document.get("issued_date"),
                "collection_title": seed_document.get("collection_title"),
                "lifecycle_status": seed_document.get("lifecycle_status") or "active",
                "snippet": snippet,
                "grounding_excerpt": grounding_excerpt,
                "document_status_url": status_url,
                "document_detail_url": detail_url,
            }
            grounding_context = {"top_documents": [citation], "seed_doc_id": seed_doc_id, "citation_count": 1}
            seed_warnings = ["Đang ưu tiên trả lời theo văn bản bạn vừa chọn từ trang tài liệu."]
            synthesis_result = _product_answer_synthesizer().synthesize(
                query=payload.query,
                law_type=resolved_law_type,
                grounding_context=grounding_context,
                warnings=seed_warnings,
                enabled=payload.synthesize,
            )
            synthesis_metadata = dict(synthesis_result.metadata)
            if synthesis_result.answer:
                answer_text = synthesis_result.answer
            elif "tom tat" in normalized_query:
                answer_text = (
                    f"Tóm tắt nhanh từ văn bản `{citation['official_code'] or citation['doc_id']}`"
                    f" - {citation['doc_title']}: {snippet}"
                )
                if synthesis_metadata.get("enabled"):
                    synthesis_metadata["status"] = "fallback"
            else:
                answer_text = (
                    f"Phân tích nhanh theo văn bản đã chọn `{citation['official_code'] or citation['doc_id']}`"
                    f" - {citation['doc_title']}. Nội dung gần nhất với yêu cầu: {snippet}"
                )
                if synthesis_metadata.get("enabled"):
                    synthesis_metadata["status"] = "fallback"
            return RagQueryResponse(
                query=payload.query,
                law_type=resolved_law_type,
                answer=answer_text,
                citations=[citation],
                grounding_context=grounding_context,
                synthesis=synthesis_metadata or {"enabled": False, "status": "seed_document_fallback"},
                warnings=seed_warnings,
                retrieval_trace="product_seed_document_synthesized",
                vector_hits=[],
                graph_expansion={},
            )

    if seed_doc_id:
        seed_projection = {
            "_id": 0,
            "doc_id": 1,
            "doc_code": 1,
            "official_code": 1,
            "title": 1,
            "law_type": 1,
            "doc_type": 1,
            "issuing_body": 1,
            "issued_date": 1,
            "collection_title": 1,
            "lifecycle_status": 1,
            "publication_status": 1,
            "raw_text": 1,
            "processed_at": 1,
        }
        seed_filters: dict[str, object] = {"doc_id": seed_doc_id, "publication_status": "published"}
        if TVPL_DEMO_MODE:
            seed_filters["collection_title"] = TVPL_DEMO_COLLECTION_TITLE
        seed_document = mongo_handler.doc_collection.find_one(seed_filters, seed_projection)
        if seed_document and (
            "tóm tắt" in normalized_query
            or "tom tat" in normalized_query
            or "phân tích" in normalized_query
            or "phan tich" in normalized_query
        ):
            status_url, detail_url = _document_urls(request, str(seed_document["doc_id"]))
            snippet = _shorten(str(seed_document.get("raw_text") or ""), limit=520) or ""
            grounding_excerpt = _build_grounding_excerpt(
                str(seed_document.get("raw_text") or ""),
                raw_query=raw_query,
                normalized_query=normalized_query,
                signal_phrases=signal_phrases,
                focus_tokens=focus_tokens,
                limit=3200,
            ) or snippet
            citation = {
                "citation_type": "document",
                "doc_id": str(seed_document["doc_id"]),
                "doc_title": seed_document.get("title"),
                "official_code": seed_document.get("official_code") or seed_document.get("doc_code"),
                "doc_type": seed_document.get("doc_type"),
                "issued_date": seed_document.get("issued_date"),
                "collection_title": seed_document.get("collection_title"),
                "lifecycle_status": seed_document.get("lifecycle_status") or "active",
                "snippet": snippet,
                "grounding_excerpt": grounding_excerpt,
                "document_status_url": status_url,
                "document_detail_url": detail_url,
            }
            if "tóm tắt" in normalized_query or "tom tat" in normalized_query:
                answer_text = (
                    f"Tóm tắt nhanh từ văn bản `{citation['official_code'] or citation['doc_id']}`"
                    f" - {citation['doc_title']}: {snippet}"
                )
            else:
                answer_text = (
                    f"Phân tích nhanh theo văn bản đã chọn `{citation['official_code'] or citation['doc_id']}`"
                    f" - {citation['doc_title']}. Nội dung gần nhất với yêu cầu: {snippet}"
                )
            return RagQueryResponse(
                query=payload.query,
                law_type=resolved_law_type,
                answer=answer_text,
                citations=[citation],
                grounding_context={"top_documents": [citation], "seed_doc_id": seed_doc_id},
                synthesis={"enabled": False, "status": "seed_document_fallback"},
                warnings=[
                    "Đang ưu tiên trả lời theo văn bản bạn vừa chọn từ trang tài liệu."
                ],
                retrieval_trace="product_seed_document_fallback",
                vector_hits=[],
                graph_expansion={},
            )

    filters: list[dict[str, object]] = [{"publication_status": "published"}]
    # Chỉ khóa law_type khi truy vấn thực sự là nhánh lao động; "general" giữ toàn corpus.
    if resolved_law_type == "labor" and not TVPL_DEMO_MODE:
        filters.append({"law_type": resolved_law_type})
    if scoped_collection_title:
        filters.append({"collection_title": {"$regex": re.escape(scoped_collection_title), "$options": "i"}})
    if raw_query:
        escaped_query = re.escape(raw_query)
        query_conditions: list[dict[str, object]] = [
            {"title": {"$regex": escaped_query, "$options": "i"}},
            {"doc_code": {"$regex": escaped_query, "$options": "i"}},
            {"official_code": {"$regex": escaped_query, "$options": "i"}},
        ]
        if normalized_query:
            escaped_normalized_query = re.escape(normalized_query)
            query_conditions.append({"normalized_title": {"$regex": escaped_normalized_query}})
            query_conditions.append({"normalized_raw_text": {"$regex": escaped_normalized_query}})
        prioritized_phrases = signal_phrases[:8]
        if require_family_anchor:
            prioritized_phrases = [
                (phrase, weight)
                for phrase, weight in prioritized_phrases
                if phrase not in {"bao hanh"}
            ]
            for anchor in PRODUCT_FAMILY_ANCHORS:
                if anchor in normalized_query and all(anchor != phrase for phrase, _weight in prioritized_phrases):
                    prioritized_phrases.append((anchor, 4.0))
        if require_labor_safety_anchor:
            for anchor in PRODUCT_LABOR_SAFETY_ANCHORS:
                if anchor in normalized_query and all(anchor != phrase for phrase, _weight in prioritized_phrases):
                    prioritized_phrases.append((anchor, 4.0))
        if require_traffic_anchor:
            for anchor in PRODUCT_TRAFFIC_PENALTY_ANCHORS:
                if anchor in normalized_query and all(anchor != phrase for phrase, _weight in prioritized_phrases):
                    prioritized_phrases.append((anchor, 4.2))
        if require_penalty_anchor:
            for anchor in PRODUCT_PENALTY_ANCHORS:
                if anchor in normalized_query and all(anchor != phrase for phrase, _weight in prioritized_phrases):
                    prioritized_phrases.append((anchor, 3.8))
        for phrase, _weight in prioritized_phrases:
            escaped_phrase = re.escape(phrase)
            query_conditions.append({"normalized_title": {"$regex": escaped_phrase}})
            query_conditions.append({"normalized_raw_text": {"$regex": escaped_phrase}})
        for token in focus_tokens[:10]:
            escaped_token = re.escape(token)
            query_conditions.append({"normalized_title": {"$regex": escaped_token}})
            query_conditions.append({"normalized_raw_text": {"$regex": escaped_token}})
        filters.append({"$or": query_conditions})

    mongo_query: dict[str, object] = {"$and": filters} if len(filters) > 1 else filters[0]
    projection = {
        "_id": 0,
        "doc_id": 1,
        "doc_code": 1,
        "official_code": 1,
        "title": 1,
        "law_type": 1,
        "doc_type": 1,
        "issuing_body": 1,
        "issued_date": 1,
        "collection_title": 1,
        "lifecycle_status": 1,
        "publication_status": 1,
        "raw_text": 1,
        "processed_at": 1,
        "normalized_raw_text": 1,
    }
    candidate_limit = max(retrieval_limit * 24, 240)
    candidate_map: dict[str, dict[str, Any]] = {}

    anchor_phrases_for_bootstrap: list[str] = []
    if require_family_anchor:
        anchor_phrases_for_bootstrap.extend(
            [anchor for anchor in PRODUCT_FAMILY_ANCHORS if anchor in normalized_query]
        )
    if require_labor_safety_anchor:
        anchor_phrases_for_bootstrap.extend(
            [anchor for anchor in PRODUCT_LABOR_SAFETY_ANCHORS if anchor in normalized_query]
        )
        for extra_phrase in ("so cuu", "cap cuu", "xu phat", "vi pham hanh chinh"):
            if extra_phrase in normalized_query:
                anchor_phrases_for_bootstrap.append(extra_phrase)
    if require_traffic_anchor:
        anchor_phrases_for_bootstrap.extend(
            [anchor for anchor in PRODUCT_TRAFFIC_PENALTY_ANCHORS if anchor in normalized_query]
        )
    if require_penalty_anchor:
        anchor_phrases_for_bootstrap.extend(
            [anchor for anchor in PRODUCT_PENALTY_ANCHORS if anchor in normalized_query]
        )

    bootstrap_filters = [entry for entry in filters if "$or" not in entry]
    for phrase in dict.fromkeys(anchor_phrases_for_bootstrap):
        phrase_filter = {"$or": [{"normalized_title": {"$regex": re.escape(phrase)}}, {"normalized_raw_text": {"$regex": re.escape(phrase)}}]}
        phrase_query = {"$and": [*bootstrap_filters, phrase_filter]} if bootstrap_filters else phrase_filter
        rows = list(mongo_handler.doc_collection.find(phrase_query, projection).limit(max(retrieval_limit * 20, 120)))
        _merge_candidate_documents(candidate_map, rows)

    if len(candidate_map) < retrieval_limit * 6:
        fallback_rows = list(mongo_handler.doc_collection.find(mongo_query, projection).limit(candidate_limit))
        _merge_candidate_documents(candidate_map, fallback_rows)

    candidates = list(candidate_map.values())
    scored_candidates: list[tuple[tuple[float, str], dict[str, Any]]] = []
    for document in candidates:
        scored_candidates.append(
            (
                _document_query_score(
                    document=document,
                    raw_query=raw_query,
                    normalized_query=normalized_query,
                    focus_tokens=focus_tokens,
                    signal_phrases=signal_phrases,
                    resolved_law_type=resolved_law_type,
                    require_family_anchor=require_family_anchor,
                    require_labor_safety_anchor=require_labor_safety_anchor,
                    require_traffic_anchor=require_traffic_anchor,
                    require_penalty_anchor=require_penalty_anchor,
                ),
                document,
            )
        )

    ordered = [item[1] for item in sorted(scored_candidates, key=lambda item: item[0], reverse=True)]
    seed_documents = ordered[: max(retrieval_limit, TVPL_GRAPH_MAX_SEEDS)]
    seed_doc_ids = [str(document.get("doc_id") or "") for document in seed_documents[:TVPL_GRAPH_MAX_SEEDS] if str(document.get("doc_id") or "").strip()]
    score_map = {
        str(document.get("doc_id") or ""): _score_value(score_key)
        for score_key, document in scored_candidates
        if str(document.get("doc_id") or "").strip()
    }

    graph_bundle = _tvpl_graph_expand(seed_doc_ids) if TVPL_DEMO_MODE else {
        "neighbor_scores": {},
        "neighbor_relations": {},
        "seed_articles": {},
    }
    neighbor_scores = dict(graph_bundle.get("neighbor_scores") or {})
    neighbor_relations = dict(graph_bundle.get("neighbor_relations") or {})
    seed_articles = dict(graph_bundle.get("seed_articles") or {})
    graph_documents = _fetch_documents_by_ids(mongo_handler, list(neighbor_scores.keys()))

    final_rank_map: dict[str, tuple[float, str, dict[str, Any]]] = {}
    for document in seed_documents:
        doc_id = str(document.get("doc_id") or "")
        if doc_id:
            final_rank_map[doc_id] = (score_map.get(doc_id, 0.0), "seed", document)
    for doc_id, document in graph_documents.items():
        combined_score = score_map.get(doc_id, 0.0) + neighbor_scores.get(doc_id, 0.0)
        current = final_rank_map.get(doc_id)
        if current is None or combined_score > current[0]:
            final_rank_map[doc_id] = (combined_score, "graph", document)

    ordered = [
        item[2]
        for item in sorted(
            final_rank_map.values(),
            key=lambda item: (item[0], str(item[2].get("title") or "").lower()),
            reverse=True,
        )
    ][:retrieval_limit]
    citations: list[dict[str, Any]] = []
    top_documents: list[dict[str, Any]] = []
    for document in ordered[:5]:
        doc_id = str(document["doc_id"])
        status_url, detail_url = _document_urls(request, doc_id)
        snippet = _highlight_excerpt(document.get("raw_text"), raw_query, normalized_query) or _shorten(document.get("raw_text"))
        grounding_excerpt = _build_grounding_excerpt(
            str(document.get("raw_text") or ""),
            raw_query=raw_query,
            normalized_query=normalized_query,
            signal_phrases=signal_phrases,
            focus_tokens=focus_tokens,
            limit=2800,
        ) or snippet
        citation = {
            "citation_type": "document",
            "doc_id": doc_id,
            "doc_title": document.get("title"),
            "official_code": document.get("official_code") or document.get("doc_code"),
            "doc_type": document.get("doc_type"),
            "issued_date": document.get("issued_date"),
            "collection_title": document.get("collection_title"),
            "lifecycle_status": document.get("lifecycle_status") or "active",
            "snippet": snippet,
            "grounding_excerpt": grounding_excerpt,
            "graph_relation_count": len(neighbor_relations.get(doc_id, [])),
            "graph_relations": list(neighbor_relations.get(doc_id, []))[:3],
            "document_status_url": status_url,
            "document_detail_url": detail_url,
        }
        citations.append(citation)
        top_documents.append(citation)

    if not ordered:
        answer_text = (
            "Tôi chưa tìm thấy văn bản phù hợp trong production corpus hiện tại. "
            "Bạn có thể thử đổi từ khóa, mở rộng tìm kiếm, hoặc chuyển sang artifact benchmark mode."
        )
        warnings = ["Không tìm thấy ngữ cảnh phù hợp trong production corpus."]
    else:
        lead = ordered[0]
        lead_code = str(lead.get("official_code") or lead.get("doc_code") or lead.get("doc_id"))
        lead_title = str(lead.get("title") or lead.get("doc_id"))
        lead_excerpt = _shorten(str(lead.get("raw_text") or ""), limit=380) or ""
        if "tóm tắt" in normalized_query or "tom tat" in normalized_query:
            answer_text = (
                f"Tóm tắt nhanh từ văn bản `{lead_code}` - {lead_title}: "
                f"{lead_excerpt}"
            )
        elif "phân tích" in normalized_query or "phan tich" in normalized_query:
            answer_text = (
                f"Phân tích nhanh theo production corpus: văn bản nổi bật là `{lead_code}` - {lead_title}. "
                f"Nội dung gần nhất với truy vấn: {lead_excerpt}"
            )
        else:
            related_titles = ", ".join(
                str(item.get("official_code") or item.get("doc_id"))
                for item in top_documents[:3]
            )
            answer_text = (
                f"Tôi tìm thấy {len(ordered)} văn bản liên quan. "
                f"Nổi bật nhất là `{lead_code}` - {lead_title}. "
                f"Các nguồn gần nhất: {related_titles}. "
                f"Trích đoạn phù hợp: {lead_excerpt}"
            )
        warnings = [
            "Product QA demo đang dùng TVPL-only retrieval theo BM25 + graph expansion trên Neo4j runtime."
        ]
        if seed_doc_id:
            warnings.append("Kết quả được ưu tiên trong cùng kho/ngữ cảnh với văn bản bạn đã chọn.")
        elif scoped_collection_title:
            warnings.append(f"Kết quả đang được giới hạn trong kho `{scoped_collection_title}`.")

    grounding_context = {
        "top_documents": top_documents,
        "citation_count": len(citations),
        "graph_seed_doc_ids": seed_doc_ids,
        "graph_seed_articles": seed_articles,
        "query_focus": {
            "signal_phrases": [phrase for phrase, _weight in signal_phrases],
            "focus_tokens": focus_tokens[:12],
            "require_family_anchor": require_family_anchor,
            "require_labor_safety_anchor": require_labor_safety_anchor,
            "require_traffic_anchor": require_traffic_anchor,
            "require_penalty_anchor": require_penalty_anchor,
        },
    }
    synthesis_result = _product_answer_synthesizer().synthesize(
        query=payload.query,
        law_type=resolved_law_type,
        grounding_context=grounding_context,
        warnings=warnings,
        enabled=payload.synthesize,
    )
    synthesis_metadata = dict(synthesis_result.metadata)
    if synthesis_result.answer:
        answer_text = synthesis_result.answer
    elif synthesis_metadata and synthesis_metadata.get("enabled"):
        synthesis_metadata["status"] = "fallback"
        warnings.extend(
            warning for warning in synthesis_result.warnings if warning not in warnings
        )

    return RagQueryResponse(
        query=payload.query,
        law_type=resolved_law_type,
        answer=answer_text,
        citations=citations,
        grounding_context=grounding_context,
        synthesis=synthesis_metadata or {"enabled": False, "status": "product_corpus_fallback"},
        warnings=warnings,
        retrieval_trace="product_tvpl_bm25_graph_only_full",
        vector_hits=[],
        graph_expansion={
            "seed_doc_ids": seed_doc_ids,
            "seed_articles": seed_articles,
            "neighbor_scores": neighbor_scores,
            "neighbor_relations": neighbor_relations,
        },
    )


def _document_urls(request: Request, doc_id: str) -> tuple[str, str]:
    status_url = str(request.url_for("get_document_status", doc_id=doc_id))
    detail_url = str(request.url_for("get_document_detail", doc_id=doc_id))
    return status_url, detail_url


def _annotate_citations_with_document_links(request: Request, citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for citation in citations:
        payload = dict(citation)
        doc_id = payload.get("doc_id")
        if doc_id:
            status_url, detail_url = _document_urls(request, str(doc_id))
            payload["document_status_url"] = status_url
            payload["document_detail_url"] = detail_url
        enriched.append(payload)
    return enriched


def _resolve_artifact_bundle(dataset_key: str) -> dict[str, str]:
    bundle_root = (ARTIFACT_BENCHMARK_ROOT / dataset_key).resolve()
    chunks_path = bundle_root / "chunks.jsonl"
    nodes_path = bundle_root / "nodes.jsonl"
    edges_path = bundle_root / "edges.jsonl"
    dense_index_path = bundle_root / "dense_index.npz"

    missing = [path for path in (chunks_path, nodes_path, edges_path) if not path.exists()]
    if missing:
        missing_str = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Artifact bundle is incomplete for '{dataset_key}': {missing_str}")

    payload = {
        "chunks": str(chunks_path),
        "nodes": str(nodes_path),
        "edges": str(edges_path),
    }
    if dense_index_path.exists():
        payload["dense_index"] = str(dense_index_path)
    return payload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@lru_cache(maxsize=8)
def _artifact_dataset_cache(dataset_key: str) -> dict[str, Any]:
    bundle = _resolve_artifact_bundle(dataset_key)
    chunk_rows = _load_jsonl(Path(bundle["chunks"]))

    doc_map: dict[str, dict[str, Any]] = {}
    for row in chunk_rows:
        doc_id = str(row.get("doc_id") or "")
        if not doc_id:
            continue
        document = doc_map.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "doc_code": row.get("doc_number"),
                "title": row.get("title"),
                "law_type": "general",
                "legal_domain": "general",
                "doc_role": "benchmark_artifact",
                "official_code": row.get("doc_number"),
                "doc_type": None,
                "issuing_body": None,
                "issued_date": None,
                "collection_title": None,
                "collection_key": None,
                "lifecycle_status": row.get("status") or "active",
                "version_group": row.get("doc_number") or doc_id,
                "source_path": Path(bundle["chunks"]).as_posix(),
                "raw_text_parts": [],
                "articles": [],
            },
        )
        text = str(row.get("text") or "").strip()
        if text:
            document["raw_text_parts"].append(text)
        document["articles"].append(
            {
                "article_id": str(row.get("article_id") or row.get("chunk_id") or ""),
                "article_number": row.get("metadata", {}).get("article_number"),
                "title": str(row.get("article_title") or row.get("title") or ""),
                "content": text,
                "order": len(document["articles"]) + 1,
                "clauses": [],
            }
        )

    for document in doc_map.values():
        raw_text_parts = list(document.pop("raw_text_parts", []))
        document["raw_text"] = "\n\n".join(part for part in raw_text_parts if part.strip())
        document["article_count"] = len(document["articles"])
        document["clause_count"] = 0
        document["doc_type"] = document.get("doc_type") or infer_doc_type(
            title=str(document.get("title") or ""),
            raw_text=str(document.get("raw_text") or ""),
            official_code=str(document.get("official_code") or ""),
        )
        document["issuing_body"] = document.get("issuing_body") or infer_issuing_body(
            title=str(document.get("title") or ""),
            raw_text=str(document.get("raw_text") or ""),
            official_title=str(document.get("title") or ""),
        )
        document["issued_date"] = document.get("issued_date") or infer_issued_date(str(document.get("raw_text") or ""))
        document["legal_domain"] = document.get("legal_domain") or infer_legal_domain(
            law_type=str(document.get("law_type") or "general"),
            title=str(document.get("title") or ""),
            raw_text=str(document.get("raw_text") or ""),
            doc_role=str(document.get("doc_role") or ""),
        )
        document["collection_title"] = document.get("collection_title") or infer_collection_title(
            title=str(document.get("title") or ""),
            official_title=str(document.get("title") or ""),
            legal_domain=str(document.get("legal_domain") or ""),
            doc_role=str(document.get("doc_role") or ""),
        )
        if document.get("collection_title") and not document.get("collection_key"):
            document["collection_key"] = normalize_search_text(str(document["collection_title"])).replace(" ", "_")
        document["_normalized_title"] = normalize_search_text(str(document.get("title") or ""))
        document["_normalized_doc_code"] = normalize_search_text(str(document.get("doc_code") or ""))
        document["_normalized_raw_text"] = normalize_search_text(str(document.get("raw_text") or "")[:4000])

    return {"bundle": bundle, "documents": doc_map}


def _artifact_document_urls(request: Request, dataset_key: str, doc_id: str) -> tuple[str, str]:
    status_url = str(request.url_for("artifact_get_document_status", dataset_key=dataset_key, doc_id=doc_id))
    detail_url = str(request.url_for("artifact_get_document_detail", dataset_key=dataset_key, doc_id=doc_id))
    return status_url, detail_url


def _document_library_sort_key(document: dict[str, Any]) -> tuple[str, str, str]:
    issued_date = str(document.get("issued_date") or "")
    title = str(document.get("title") or "").lower()
    doc_code = str(document.get("doc_code") or document.get("official_code") or "").lower()
    return (issued_date, title, doc_code)


def _library_item_from_document(
    request: Request,
    document: dict[str, Any],
    *,
    artifact_dataset: str | None = None,
) -> DocumentSearchItemResponse:
    doc_id = str(document["doc_id"])
    if artifact_dataset:
        status_url, detail_url = _artifact_document_urls(request, artifact_dataset, doc_id)
    else:
        status_url, detail_url = _document_urls(request, doc_id)
    return DocumentSearchItemResponse(
        doc_id=doc_id,
        doc_code=(str(document.get("doc_code")) if document.get("doc_code") else None),
        title=(str(document.get("title")) if document.get("title") else None),
        law_type=(str(document.get("law_type")) if document.get("law_type") else None),
        legal_domain=(str(document.get("legal_domain")) if document.get("legal_domain") else None),
        doc_role=(str(document.get("doc_role")) if document.get("doc_role") else None),
        official_code=(str(document.get("official_code")) if document.get("official_code") else None),
        doc_type=(str(document.get("doc_type")) if document.get("doc_type") else None),
        issuing_body=(str(document.get("issuing_body")) if document.get("issuing_body") else None),
        issued_date=(str(document.get("issued_date")) if document.get("issued_date") else None),
        collection_title=(str(document.get("collection_title")) if document.get("collection_title") else None),
        collection_key=(str(document.get("collection_key")) if document.get("collection_key") else None),
        effective_date=(str(document.get("effective_date")) if document.get("effective_date") else None),
        expiry_date=(str(document.get("expiry_date")) if document.get("expiry_date") else None),
        lifecycle_status=str(document.get("lifecycle_status") or "active"),
        publication_status=str(document.get("publication_status") or "review_pending"),
        version_group=(str(document.get("version_group")) if document.get("version_group") else None),
        snippet=_shorten(str(document.get("raw_text") or "")),
        highlight=None,
        document_status_url=status_url,
        document_detail_url=detail_url,
    )


def _build_library_collections(
    request: Request,
    documents: list[dict[str, Any]],
    *,
    artifact_dataset: str | None = None,
    limit_per_group: int = 8,
) -> list[LibraryCollectionResponse]:
    collection_groups: dict[str, dict[str, Any]] = {}
    for document in sorted(documents, key=_document_library_sort_key, reverse=True):
        collection_title = str(document.get("collection_title") or "Kho văn bản khác")
        collection_key = str(document.get("collection_key") or "") or None
        legal_domain = str(document.get("legal_domain") or "") or None
        doc_type = str(document.get("doc_type") or "Khác")
        bucket = collection_groups.setdefault(
            collection_title,
            {
                "collection_key": collection_key,
                "legal_domain": legal_domain,
                "sections": {},
                "total": 0,
            },
        )
        section = bucket["sections"].setdefault(doc_type, [])
        bucket["total"] += 1
        if len(section) < limit_per_group:
            section.append(_library_item_from_document(request, document, artifact_dataset=artifact_dataset))

    collections: list[LibraryCollectionResponse] = []
    for collection_title, payload in sorted(collection_groups.items(), key=lambda item: item[0].lower()):
        sections = [
            LibrarySectionResponse(doc_type=doc_type, total=len(items), items=items)
            for doc_type, items in sorted(payload["sections"].items(), key=lambda item: item[0].lower())
        ]
        collections.append(
            LibraryCollectionResponse(
                collection_title=collection_title,
                collection_key=payload["collection_key"],
                legal_domain=payload["legal_domain"],
                total=int(payload["total"]),
                sections=sections,
            )
        )
    return collections


def _artifact_search_items(
    request: Request,
    *,
    dataset_key: str,
    query_text: str,
    limit: int,
) -> list[DocumentSearchItemResponse]:
    cache = _artifact_dataset_cache(dataset_key)
    normalized_query = normalize_search_text(query_text)
    rows = list(cache["documents"].values())

    def matches(document: dict[str, Any]) -> bool:
        if not normalized_query:
            return True
        title = str(document.get("_normalized_title") or "")
        doc_code = str(document.get("_normalized_doc_code") or "")
        raw_text = str(document.get("_normalized_raw_text") or "")
        return normalized_query in title or normalized_query in doc_code or normalized_query in raw_text

    def sort_key(document: dict[str, Any]) -> tuple[int, int, int, str]:
        title = str(document.get("_normalized_title") or "")
        doc_code = str(document.get("_normalized_doc_code") or "")
        raw_text = str(document.get("_normalized_raw_text") or "")
        exact = int(bool(normalized_query) and normalized_query == title)
        title_match = int(bool(normalized_query) and normalized_query in title)
        code_match = int(bool(normalized_query) and normalized_query in doc_code)
        raw_match = int(bool(normalized_query) and normalized_query in raw_text)
        return (exact, title_match, code_match, raw_match, str(document.get("title") or "").lower())

    ordered = sorted((row for row in rows if matches(row)), key=sort_key, reverse=True)[:limit]
    results: list[DocumentSearchItemResponse] = []
    for row in ordered:
        status_url, detail_url = _artifact_document_urls(request, dataset_key, str(row["doc_id"]))
        results.append(
            DocumentSearchItemResponse(
                doc_id=str(row["doc_id"]),
                doc_code=str(row.get("doc_code") or ""),
                title=str(row.get("title") or ""),
                law_type=str(row.get("law_type") or "general"),
                legal_domain=str(row.get("legal_domain") or "general"),
                doc_role=str(row.get("doc_role") or "benchmark_artifact"),
                official_code=str(row.get("official_code") or row.get("doc_code") or ""),
                doc_type=(str(row.get("doc_type")) if row.get("doc_type") else None),
                issuing_body=(str(row.get("issuing_body")) if row.get("issuing_body") else None),
                issued_date=(str(row.get("issued_date")) if row.get("issued_date") else None),
                collection_title=(str(row.get("collection_title")) if row.get("collection_title") else None),
                collection_key=(str(row.get("collection_key")) if row.get("collection_key") else None),
                effective_date=(str(row.get("effective_date")) if row.get("effective_date") else None),
                expiry_date=(str(row.get("expiry_date")) if row.get("expiry_date") else None),
                lifecycle_status=str(row.get("lifecycle_status") or "active"),
                publication_status="published",
                version_group=str(row.get("version_group") or row.get("doc_code") or row["doc_id"]),
                snippet=_shorten(str(row.get("raw_text") or "")),
                highlight=_highlight_excerpt(str(row.get("raw_text") or ""), query_text, normalize_search_text(query_text)),
                document_status_url=status_url,
                document_detail_url=detail_url,
            )
        )
    return results


def _artifact_document_detail_payload(dataset_key: str, doc_id: str) -> dict[str, Any]:
    cache = _artifact_dataset_cache(dataset_key)
    document = cache["documents"].get(doc_id)
    if not document:
        raise KeyError(doc_id)
    return document


def _artifact_report_root(dataset_key: str) -> Path:
    return (ARTIFACT_BENCHMARK_ROOT / dataset_key).resolve()


def _load_artifact_benchmark_report(dataset_key: str, report_dir: str) -> dict[str, Any]:
    root = _artifact_report_root(dataset_key)
    report_path = (root / report_dir / "report.json").resolve()
    if not str(report_path).startswith(str(root)):
        raise FileNotFoundError(f"Invalid artifact benchmark report path: {report_dir}")
    if not report_path.exists():
        raise FileNotFoundError(f"Artifact benchmark report not found: {report_dir}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def _artifact_benchmark_report_summaries(dataset_key: str) -> list[dict[str, Any]]:
    root = _artifact_report_root(dataset_key)
    if not root.exists():
        raise FileNotFoundError(f"Artifact dataset folder not found: {dataset_key}")

    summaries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not child.name.endswith("_report"):
            continue
        report_path = child / "report.json"
        if not report_path.exists():
            continue
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        benchmark = payload.get("benchmark") or {}
        best = payload.get("best") or {}
        summaries.append(
            {
                "dataset_key": dataset_key,
                "report_dir": child.name,
                "config_name": str(benchmark.get("config_name") or ""),
                "benchmark_size": int(benchmark.get("benchmark_size") or 0),
                "benchmark_path": str(benchmark.get("benchmark_path") or ""),
                "retrieval_best_pipeline": (best.get("retrieval_by_recall@5") or {}).get("pipeline"),
                "retrieval_best_recall_at_5": (best.get("retrieval_by_recall@5") or {}).get("recall@5"),
                "retrieval_best_mrr_pipeline": (best.get("retrieval_by_mrr@10") or {}).get("pipeline"),
                "retrieval_best_mrr_at_10": (best.get("retrieval_by_mrr@10") or {}).get("mrr@10"),
                "answer_best_pipeline": (best.get("answer_by_citation_recall@5") or {}).get("pipeline"),
                "answer_best_citation_recall_at_5": (best.get("answer_by_citation_recall@5") or {}).get(
                    "citation_recall@5"
                ),
                "answer_best_top_hit_pipeline": (best.get("answer_by_top_citation_hit") or {}).get("pipeline"),
                "answer_best_top_citation_hit": (best.get("answer_by_top_citation_hit") or {}).get(
                    "top_citation_hit"
                ),
            }
        )
    summaries.sort(key=lambda item: (item["benchmark_size"], item["report_dir"]), reverse=True)
    return summaries


@router.get("/search/documents", response_model=DocumentSearchResponse)
def search_documents(
    request: Request,
    q: str | None = Query(default=None),
    law_type: str | None = Query(default=None),
    collection_title: str | None = Query(default=None),
    issuing_body: str | None = Query(default=None),
    doc_type: str | None = Query(default=None),
    lifecycle_status: str | None = Query(default=None),
    publication_status: str | None = Query(default=None),
    sort_by: str = Query(default="recent_activity"),
    artifact_dataset: str | None = Query(default=None),
    include_unpublished: bool = Query(default=False),
    limit: int = Query(default=10, ge=1, le=50),
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    if artifact_dataset:
        results = _artifact_search_items(
            request,
            dataset_key=artifact_dataset,
            query_text=(q or "").strip(),
            limit=limit,
        )
        return DocumentSearchResponse(
            query=(q or "").strip(),
            law_type=law_type,
            total=len(results),
            facets=None,
            results=results,
        )

    raw_query = (q or "").strip()
    normalized_query = normalize_search_text(raw_query)
    if TVPL_DEMO_MODE:
        collection_title = TVPL_DEMO_COLLECTION_TITLE
        law_type = None
    filters: list[dict[str, object]] = []
    if include_unpublished and not is_admin:
        raise HTTPException(status_code=403, detail="Admin token is required to include unpublished documents.")
    if not include_unpublished:
        filters.append(
            {
                "$or": [
                    {"publication_status": "published"},
                    {
                        "publication_status": {"$exists": False},
                        "status": "ready",
                    },
                ]
            }
        )
    if law_type:
        filters.append({"law_type": law_type})
    if collection_title:
        filters.append({"collection_title": {"$regex": re.escape(collection_title.strip()), "$options": "i"}})
    if issuing_body:
        filters.append({"issuing_body": {"$regex": re.escape(issuing_body.strip()), "$options": "i"}})
    if doc_type:
        filters.append({"doc_type": {"$regex": re.escape(doc_type.strip()), "$options": "i"}})
    if lifecycle_status:
        filters.append({"lifecycle_status": lifecycle_status.strip()})
    if publication_status:
        if publication_status != "published" and not is_admin:
            raise HTTPException(status_code=403, detail="Admin token is required to filter by unpublished publication status.")
        filters.append({"publication_status": publication_status.strip()})

    if raw_query:
        escaped_query = re.escape(raw_query)
        escaped_normalized_query = re.escape(normalized_query)
        or_conditions: list[dict[str, object]] = [
            {"title": {"$regex": escaped_query, "$options": "i"}},
            {"doc_code": {"$regex": escaped_query, "$options": "i"}},
            {"official_code": {"$regex": escaped_query, "$options": "i"}},
        ]
        if normalized_query:
            or_conditions.append({"normalized_title": {"$regex": escaped_normalized_query, "$options": "i"}})
            or_conditions.append({"normalized_raw_text": {"$regex": escaped_normalized_query, "$options": "i"}})
        filters.append({"$or": or_conditions})

    if not filters:
        mongo_query: dict[str, object] = {}
    elif len(filters) == 1:
        mongo_query = filters[0]
    else:
        mongo_query = {"$and": filters}

    projection = {
        "_id": 0,
        "doc_id": 1,
        "doc_code": 1,
        "title": 1,
        "law_type": 1,
        "legal_domain": 1,
        "doc_role": 1,
        "official_code": 1,
        "doc_type": 1,
        "issuing_body": 1,
        "issued_date": 1,
        "collection_title": 1,
        "collection_key": 1,
        "effective_date": 1,
        "expiry_date": 1,
        "lifecycle_status": 1,
        "publication_status": 1,
        "version_group": 1,
        "raw_text": 1,
        "processed_at": 1,
        "status": 1,
    }
    total_matches = int(mongo_handler.doc_collection.count_documents(mongo_query))
    candidate_limit = min(max(limit * 5 if raw_query else limit * 8, 200), 1000)
    candidates = list(mongo_handler.doc_collection.find(mongo_query, projection).limit(candidate_limit))

    def sort_key(document: dict[str, Any]) -> tuple[int, int, int, str]:
        title = str(document.get("title") or "")
        doc_code = str(document.get("doc_code") or "")
        official_code = str(document.get("official_code") or "")
        normalized_title = normalize_search_text(title)
        title_exact = int(normalized_query == normalized_title or raw_query.lower() == title.lower())
        code_match = int(raw_query.lower() in doc_code.lower() or raw_query.lower() in official_code.lower())
        title_match = int(normalized_query in normalized_title)
        return (title_exact, code_match, title_match, title.lower())

    def sort_with_mode(document: dict[str, Any]) -> tuple[Any, ...]:
        issued_date = str(document.get("issued_date") or "")
        processed_at = str(document.get("processed_at") or "")
        title = str(document.get("title") or "").lower()
        if sort_by == "issued_date_asc":
            return (issued_date or "0000-00-00", title)
        if sort_by == "issued_date_desc":
            return (issued_date or "", title)
        if sort_by == "title_asc":
            return (title, issued_date)
        if raw_query and sort_by == "relevance":
            return sort_key(document)
        return (processed_at or issued_date or "", issued_date, title)

    reverse = sort_by != "issued_date_asc" and sort_by != "title_asc"
    ordered = sorted(candidates, key=sort_with_mode, reverse=reverse)[:limit]
    facets = DocumentSearchFacetsResponse(
        collection_titles=_facet_buckets(candidates, "collection_title"),
        doc_types=_facet_buckets(candidates, "doc_type"),
        lifecycle_statuses=_facet_buckets(candidates, "lifecycle_status"),
        issuing_bodies=_facet_buckets(candidates, "issuing_body"),
    )
    results: list[DocumentSearchItemResponse] = []
    for document in ordered:
        status_url, detail_url = _document_urls(request, str(document["doc_id"]))
        results.append(
            DocumentSearchItemResponse(
                doc_id=str(document["doc_id"]),
                doc_code=document.get("doc_code"),
                title=document.get("title"),
                law_type=document.get("law_type"),
                legal_domain=document.get("legal_domain"),
                doc_role=document.get("doc_role"),
                official_code=document.get("official_code"),
                doc_type=document.get("doc_type"),
                issuing_body=document.get("issuing_body"),
                issued_date=document.get("issued_date"),
                collection_title=document.get("collection_title"),
                collection_key=document.get("collection_key"),
                effective_date=document.get("effective_date"),
                expiry_date=document.get("expiry_date"),
                lifecycle_status=document.get("lifecycle_status") or "active",
                publication_status=document.get("publication_status") or "review_pending",
                version_group=document.get("version_group") or document.get("official_code") or document.get("doc_code"),
                snippet=_shorten(document.get("raw_text")),
                highlight=_highlight_excerpt(document.get("raw_text"), raw_query, normalized_query),
                document_status_url=status_url,
                document_detail_url=detail_url,
            )
        )

    return DocumentSearchResponse(
        query=raw_query,
        law_type=law_type,
        total=total_matches,
        facets=facets,
        results=results,
    )


@router.get("/search/filter-options", response_model=DocumentFilterOptionsResponse)
def search_filter_options(
    law_type: str | None = Query(default=None),
    collection_title: str | None = Query(default=None),
    include_unpublished: bool = Query(default=False),
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    if TVPL_DEMO_MODE:
        collection_title = TVPL_DEMO_COLLECTION_TITLE
        law_type = None
    filters: list[dict[str, object]] = []
    if include_unpublished and not is_admin:
        raise HTTPException(status_code=403, detail="Admin token is required to include unpublished documents.")
    if not include_unpublished:
        filters.append(
            {
                "$or": [
                    {"publication_status": "published"},
                    {
                        "publication_status": {"$exists": False},
                        "status": "ready",
                    },
                ]
            }
        )
    if law_type:
        filters.append({"law_type": law_type})
    if collection_title:
        filters.append({"collection_title": collection_title})
    mongo_query: dict[str, object]
    if not filters:
        mongo_query = {}
    elif len(filters) == 1:
        mongo_query = filters[0]
    else:
        mongo_query = {"$and": filters}

    def sorted_distinct(field: str) -> list[str]:
        values = mongo_handler.doc_collection.distinct(field, mongo_query)
        cleaned = sorted(
            {
                str(value).strip()
                for value in values
                if str(value or "").strip()
            },
            key=lambda item: normalize_search_text(item),
        )
        return cleaned

    return DocumentFilterOptionsResponse(
        collection_titles=sorted_distinct("collection_title"),
        doc_types=sorted_distinct("doc_type"),
        issuing_bodies=sorted_distinct("issuing_body"),
        lifecycle_statuses=sorted_distinct("lifecycle_status"),
    )


@router.get("/libraries/browse", response_model=LibraryBrowseResponse)
def browse_document_libraries(
    request: Request,
    law_type: str | None = Query(default=None),
    collection_title: str | None = Query(default=None),
    issuing_body: str | None = Query(default=None),
    doc_type: str | None = Query(default=None),
    lifecycle_status: str | None = Query(default=None),
    publication_status: str | None = Query(default=None),
    artifact_dataset: str | None = Query(default=None),
    include_unpublished: bool = Query(default=False),
    collection_limit: int = Query(default=12, ge=1, le=50),
    limit_per_group: int = Query(default=8, ge=1, le=20),
    mongo_handler=Depends(get_mongo_handler),
    is_admin: bool = Depends(can_access_unpublished),
):
    if artifact_dataset:
        cache = _artifact_dataset_cache(artifact_dataset)
        documents = list(cache["documents"].values())
        collections = _build_library_collections(
            request,
            documents,
            artifact_dataset=artifact_dataset,
            limit_per_group=limit_per_group,
        )[:collection_limit]
        return LibraryBrowseResponse(
            artifact_dataset=artifact_dataset,
            law_type=law_type,
            total_collections=len(collections),
            collections=collections,
        )

    if TVPL_DEMO_MODE:
        collection_title = TVPL_DEMO_COLLECTION_TITLE
        law_type = None
    filters: list[dict[str, object]] = []
    if include_unpublished and not is_admin:
        raise HTTPException(status_code=403, detail="Admin token is required to include unpublished documents.")
    if not include_unpublished:
        filters.append(
            {
                "$or": [
                    {"publication_status": "published"},
                    {
                        "publication_status": {"$exists": False},
                        "status": "ready",
                    },
                ]
            }
        )
    if law_type:
        filters.append({"law_type": law_type})
    if collection_title:
        filters.append({"collection_title": {"$regex": re.escape(collection_title.strip()), "$options": "i"}})
    if issuing_body:
        filters.append({"issuing_body": {"$regex": re.escape(issuing_body.strip()), "$options": "i"}})
    if doc_type:
        filters.append({"doc_type": {"$regex": re.escape(doc_type.strip()), "$options": "i"}})
    if lifecycle_status:
        filters.append({"lifecycle_status": lifecycle_status.strip()})
    if publication_status:
        if publication_status != "published" and not is_admin:
            raise HTTPException(status_code=403, detail="Admin token is required to filter by unpublished publication status.")
        filters.append({"publication_status": publication_status.strip()})
    if not filters:
        mongo_query: dict[str, object] = {}
    elif len(filters) == 1:
        mongo_query = filters[0]
    else:
        mongo_query = {"$and": filters}
    projection = {
        "_id": 0,
        "doc_id": 1,
        "doc_code": 1,
        "title": 1,
        "law_type": 1,
        "legal_domain": 1,
        "doc_role": 1,
        "official_code": 1,
        "doc_type": 1,
        "issuing_body": 1,
        "issued_date": 1,
        "collection_title": 1,
        "collection_key": 1,
        "effective_date": 1,
        "expiry_date": 1,
        "lifecycle_status": 1,
        "publication_status": 1,
        "version_group": 1,
        "raw_text": 1,
        "status": 1,
    }
    documents = list(mongo_handler.doc_collection.find(mongo_query, projection))
    collections = _build_library_collections(
        request,
        documents,
        artifact_dataset=None,
        limit_per_group=limit_per_group,
    )[:collection_limit]
    return LibraryBrowseResponse(
        artifact_dataset=None,
        law_type=law_type,
        total_collections=len(collections),
        collections=collections,
    )


@router.get(
    "/artifacts/{dataset_key}/benchmark-reports",
    response_model=ArtifactBenchmarkReportListResponse,
)
def list_artifact_benchmark_reports(dataset_key: str):
    try:
        reports = _artifact_benchmark_report_summaries(dataset_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return ArtifactBenchmarkReportListResponse(
        dataset_key=dataset_key,
        total=len(reports),
        reports=reports,
    )


@router.get(
    "/artifacts/{dataset_key}/benchmark-reports/{report_dir}",
    response_model=ArtifactBenchmarkReportResponse,
)
def get_artifact_benchmark_report(dataset_key: str, report_dir: str):
    try:
        report = _load_artifact_benchmark_report(dataset_key, report_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return ArtifactBenchmarkReportResponse(
        dataset_key=dataset_key,
        report_dir=report_dir,
        report=report,
    )


@router.get("/artifacts/{dataset_key}/documents/{doc_id}/status", response_model=DocumentDetailResponse, name="artifact_get_document_status")
def artifact_get_document_status(dataset_key: str, doc_id: str):
    try:
        document = _artifact_document_detail_payload(dataset_key, doc_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Artifact document not found: {doc_id}") from exc

    articles = [
        ArticleDetailResponse(
            article_id=str(article.get("article_id") or ""),
            article_number=str(article.get("article_number") or ""),
            title=str(article.get("title") or ""),
            content=str(article.get("content") or ""),
            order=int(article.get("order") or 0),
            clauses=[],
        )
        for article in document.get("articles", [])
    ]
    return DocumentDetailResponse(
        doc_id=str(document["doc_id"]),
        status="artifact_ready",
        doc_code=str(document.get("doc_code") or ""),
        title=str(document.get("title") or ""),
        law_type=str(document.get("law_type") or "general"),
        legal_domain=str(document.get("legal_domain") or "general"),
        doc_role=str(document.get("doc_role") or "benchmark_artifact"),
        official_code=str(document.get("official_code") or ""),
        doc_type=(str(document.get("doc_type")) if document.get("doc_type") else None),
        issuing_body=(str(document.get("issuing_body")) if document.get("issuing_body") else None),
        issued_date=(str(document.get("issued_date")) if document.get("issued_date") else None),
        collection_title=(str(document.get("collection_title")) if document.get("collection_title") else None),
        collection_key=(str(document.get("collection_key")) if document.get("collection_key") else None),
        article_count=int(document.get("article_count") or len(articles)),
        clause_count=int(document.get("clause_count") or 0),
        minio_url=None,
        minio_download_url=None,
        effective_date=None,
        expiry_date=None,
        lifecycle_status=str(document.get("lifecycle_status") or "active"),
        publication_status="published",
        publication_note=None,
        publication_updated_at=None,
        published_at=None,
        replaced_by_doc_id=None,
        replaces_doc_ids=[],
        version_group=str(document.get("version_group") or ""),
        error_message=None,
        source_path=str(document.get("source_path") or ""),
        raw_text=str(document.get("raw_text") or ""),
        articles=articles,
    )


@router.get("/artifacts/{dataset_key}/documents/{doc_id}/detail", response_model=DocumentDetailResponse, name="artifact_get_document_detail")
def artifact_get_document_detail(dataset_key: str, doc_id: str):
    return artifact_get_document_status(dataset_key, doc_id)


@router.post("/rag/query", response_model=RagQueryResponse)
def rag_query(request: Request, payload: RagQueryRequest, mongo_handler=Depends(get_mongo_handler)):
    if TVPL_DEMO_MODE:
        return _product_rag_response(
            request,
            payload=payload,
            mongo_handler=mongo_handler,
        )
    if payload.artifact_dataset:
        try:
            artifact_bundle = _resolve_artifact_bundle(payload.artifact_dataset)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        engine = ArtifactGraphRAG(
            chunks_path=artifact_bundle["chunks"],
            nodes_path=artifact_bundle["nodes"],
            edges_path=artifact_bundle["edges"],
            dense_index_path=artifact_bundle.get("dense_index"),
        )
        answer_kwargs = {
            "top_k": payload.top_k,
            "retrieval_mode": payload.artifact_retrieval_mode,
            "use_graph": payload.artifact_use_graph,
            "graph_hops": payload.artifact_graph_hops,
            "graph_limit": payload.artifact_graph_limit,
            "graph_profile": payload.artifact_graph_profile,
            "rerank": payload.artifact_rerank,
            "rerank_depth": payload.artifact_rerank_depth,
            "synthesize": payload.synthesize,
        }
    else:
        return _product_rag_response(
            request,
            payload=payload,
            mongo_handler=mongo_handler,
        )
    try:
        answer = engine.answer(payload.query, **answer_kwargs)
    finally:
        engine.close()

    annotated_citations = _annotate_citations_with_document_links(request, answer.citations)
    response = RagQueryResponse(
        query=answer.query,
        law_type=answer.law_type,
        answer=answer.answer,
        citations=annotated_citations,
        grounding_context=answer.grounding_context,
        synthesis=answer.synthesis,
        warnings=answer.warnings,
    )
    if payload.include_debug:
        response.retrieval_trace = answer.retrieval_trace
        response.vector_hits = [hit.to_dict() for hit in answer.vector_hits]
        response.graph_expansion = answer.graph_expansion.to_dict()
    return response
