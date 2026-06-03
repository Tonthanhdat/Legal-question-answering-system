from __future__ import annotations

from collections import Counter
import re

from ai_rag_engine.config import RagSettings, get_settings
from ai_rag_engine.types import RetrievalHit
from data_pipeline.db_handlers import MongoHandler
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


def _tokenize(text: str) -> list[str]:
    normalized = normalize_search_text(text)
    return [token.lower() for token in TOKEN_PATTERN.findall(normalized) if len(token) >= 3]


def _significant_query_tokens(query_tokens: list[str]) -> list[str]:
    significant = [token for token in query_tokens if token not in LOW_SIGNAL_QUERY_TOKENS]
    return significant or query_tokens


def _query_phrases(query_tokens: list[str]) -> list[str]:
    source_tokens = _significant_query_tokens(query_tokens)
    if len(source_tokens) < 2:
        return []

    phrases: list[str] = []
    seen: set[str] = set()
    max_size = min(4, len(source_tokens))
    for size in range(max_size, 1, -1):
        for index in range(0, len(source_tokens) - size + 1):
            phrase = " ".join(source_tokens[index : index + size])
            if phrase in seen:
                continue
            seen.add(phrase)
            phrases.append(phrase)
    return phrases


def _is_generic_legal_title(title: str) -> bool:
    normalized_title = normalize_search_text(title).lower().strip()
    if not normalized_title:
        return False
    return any(
        normalized_title == phrase or normalized_title.startswith(f"{phrase} ")
        for phrase in GENERIC_LEGAL_TITLE_PHRASES
    )


class HybridVectorRetriever:
    def __init__(self, settings: RagSettings | None = None):
        self.settings = settings or get_settings()
        self.mongo_handler = MongoHandler(self.settings.pipeline)
        self.client = None
        self.model = None
        self.qdrant_models = None
        self.warnings: list[str] = []

        if self.settings.vector_search_enabled:
            try:
                from qdrant_client import QdrantClient
                from qdrant_client import models as qdrant_models
                from sentence_transformers import SentenceTransformer

                self.client = QdrantClient(url=self.settings.pipeline.qdrant_url)
                self.model = SentenceTransformer(self.settings.pipeline.embedding_model_name)
                self.qdrant_models = qdrant_models
            except Exception as exc:  # pragma: no cover - runtime dependency/path issue
                self.warnings.append(f"Vector retriever fallback to keyword search: {exc}")

    def close(self) -> None:
        self.mongo_handler.close()

    def retrieve(self, query: str, *, law_type: str, top_k: int | None = None) -> list[RetrievalHit]:
        limit = top_k or self.settings.top_k

        if self.client is not None and self.model is not None:
            try:
                hits = self._retrieve_from_qdrant(query=query, law_type=law_type, top_k=limit)
                if hits:
                    return hits
                self.warnings.append("Vector search returned no hits. Falling back to keyword retrieval.")
            except Exception as exc:
                self.warnings.append(f"Vector search failed. Falling back to keyword retrieval: {exc}")

        try:
            return self._retrieve_from_mongo_keyword(query=query, law_type=law_type, top_k=limit)
        except Exception as exc:
            self.warnings.append(f"Mongo keyword retrieval unavailable: {exc}")
            return []

    def _retrieve_from_qdrant(self, *, query: str, law_type: str, top_k: int) -> list[RetrievalHit]:
        assert self.client is not None
        assert self.model is not None

        embedding = self.model.encode(query, normalize_embeddings=True).tolist()
        filter_object = None
        if law_type != "general" and self.qdrant_models is not None:
            filter_object = self.qdrant_models.Filter(
                must=[
                    self.qdrant_models.FieldCondition(
                        key="law_type",
                        match=self.qdrant_models.MatchValue(value=law_type),
                    )
                ]
            )

        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.settings.pipeline.qdrant_collection,
                query=embedding,
                limit=top_k,
                query_filter=filter_object,
            )
            points = getattr(response, "points", response)
        else:  # pragma: no cover - compatibility branch
            points = self.client.search(
                collection_name=self.settings.pipeline.qdrant_collection,
                query_vector=embedding,
                limit=top_k,
                query_filter=filter_object,
            )

        results: list[RetrievalHit] = []
        for point in points:
            payload = getattr(point, "payload", {}) or {}
            results.append(
                RetrievalHit(
                    source="vector",
                    score=float(getattr(point, "score", 0.0) or 0.0),
                    level=str(payload.get("level", "unknown")),
                    doc_id=str(payload.get("doc_id", "")),
                    article_id=str(payload["article_id"]) if payload.get("article_id") else None,
                    clause_id=str(payload["clause_id"]) if payload.get("clause_id") else None,
                    title=str(payload["title"]) if payload.get("title") else None,
                    text=str(payload.get("text", "")),
                    law_type=str(payload["law_type"]) if payload.get("law_type") else None,
                )
            )
        return results

    def _retrieve_from_mongo_keyword(self, *, query: str, law_type: str, top_k: int) -> list[RetrievalHit]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        pattern = "|".join(re.escape(token) for token in query_tokens)
        article_hits = self._merge_keyword_hits(
            self._keyword_hits_from_articles(query_tokens, pattern, law_type),
            self._scan_keyword_hits_from_articles(query_tokens, law_type),
        )
        clause_hits = self._merge_keyword_hits(
            self._keyword_hits_from_clauses(query_tokens, pattern, law_type),
            self._scan_keyword_hits_from_clauses(query_tokens, law_type),
        )

        merged = sorted(article_hits + clause_hits, key=lambda item: item.score, reverse=True)
        return merged[:top_k]

    @staticmethod
    def _merge_keyword_hits(*hit_groups: list[RetrievalHit]) -> list[RetrievalHit]:
        best_by_key: dict[tuple[str | None, str | None, str], RetrievalHit] = {}
        for group in hit_groups:
            for hit in group:
                key = (hit.article_id, hit.clause_id, hit.level)
                existing = best_by_key.get(key)
                if existing is None or hit.score > existing.score:
                    best_by_key[key] = hit
        return list(best_by_key.values())

    def _keyword_hits_from_articles(self, query_tokens: list[str], pattern: str, law_type: str) -> list[RetrievalHit]:
        filters: dict[str, object] = {"normalized_content": {"$regex": pattern, "$options": "i"}}
        if law_type != "general":
            filters["law_type"] = law_type

        documents = self.mongo_handler.article_collection.find(filters, {"_id": 0}).limit(max(self.settings.top_k * 5, 20))
        return [self._build_keyword_hit_from_article(query_tokens, document) for document in documents]

    def _keyword_hits_from_clauses(self, query_tokens: list[str], pattern: str, law_type: str) -> list[RetrievalHit]:
        filters: dict[str, object] = {"normalized_text": {"$regex": pattern, "$options": "i"}}
        if law_type != "general":
            filters["law_type"] = law_type

        documents = self.mongo_handler.clause_collection.find(filters, {"_id": 0}).limit(max(self.settings.top_k * 5, 20))
        return [self._build_keyword_hit_from_clause(query_tokens, document) for document in documents]

    def _scan_keyword_hits_from_articles(self, query_tokens: list[str], law_type: str) -> list[RetrievalHit]:
        filters: dict[str, object] = {}
        if law_type != "general":
            filters["law_type"] = law_type

        documents = self.mongo_handler.article_collection.find(filters, {"_id": 0})
        hits = [self._build_keyword_hit_from_article(query_tokens, document) for document in documents]
        return [hit for hit in hits if hit.score > 0]

    def _scan_keyword_hits_from_clauses(self, query_tokens: list[str], law_type: str) -> list[RetrievalHit]:
        filters: dict[str, object] = {}
        if law_type != "general":
            filters["law_type"] = law_type

        documents = self.mongo_handler.clause_collection.find(filters, {"_id": 0})
        hits = [self._build_keyword_hit_from_clause(query_tokens, document) for document in documents]
        return [hit for hit in hits if hit.score > 0]

    def _build_keyword_hit_from_article(self, query_tokens: list[str], document: dict[str, object]) -> RetrievalHit:
        text = str(document.get("content", ""))
        title = str(document.get("title", ""))
        score = self._keyword_score(query_tokens, title=title, text=text, level="article")
        return RetrievalHit(
            source="keyword_fallback",
            score=score,
            level="article",
            doc_id=str(document.get("doc_id", "")),
            article_id=str(document.get("article_id", "")),
            clause_id=None,
            title=title,
            text=text,
            law_type=str(document["law_type"]) if document.get("law_type") else None,
        )

    def _build_keyword_hit_from_clause(self, query_tokens: list[str], document: dict[str, object]) -> RetrievalHit:
        text = str(document.get("text", ""))
        article_id = str(document.get("article_id", ""))
        parent_article = self.mongo_handler.article_collection.find_one({"article_id": article_id}, {"_id": 0, "doc_id": 1, "title": 1})
        title = str((parent_article or {}).get("title", ""))
        score = self._keyword_score(query_tokens, title=title, text=text, level="clause")
        return RetrievalHit(
            source="keyword_fallback",
            score=score,
            level="clause",
            doc_id=str((parent_article or {}).get("doc_id", "")),
            article_id=article_id or None,
            clause_id=str(document.get("clause_id", "")),
            title=title,
            text=text,
            law_type=str(document["law_type"]) if document.get("law_type") else None,
        )

    @staticmethod
    def _keyword_score(query_tokens: list[str], *, title: str, text: str, level: str) -> float:
        significant_tokens = _significant_query_tokens(query_tokens)
        title_tokens = Counter(_tokenize(title))
        text_tokens = Counter(_tokenize(text))
        if not text_tokens:
            return 0.0

        unique_significant = list(dict.fromkeys(significant_tokens))
        denominator = max(len(unique_significant), 1)
        title_overlap = sum(1 for token in unique_significant if token in title_tokens)
        text_overlap = sum(1 for token in unique_significant if token in text_tokens)

        phrase_boost = 0.0
        normalized_title = normalize_search_text(title).lower()
        normalized_text = normalize_search_text(text).lower()
        for phrase in _query_phrases(query_tokens):
            if phrase in normalized_title:
                phrase_boost += 1.0
            elif phrase in normalized_text:
                phrase_boost += 0.45

        score = (text_overlap / denominator) + ((title_overlap / denominator) * 1.8) + phrase_boost

        if title_overlap == 0 and text_overlap <= 1:
            score *= 0.6
        if level == "article" and _is_generic_legal_title(title):
            score *= 0.35 if title_overlap == 0 else 0.55

        return score
