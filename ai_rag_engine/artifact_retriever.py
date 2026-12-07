# FILE MAP — ai_rag_engine/artifact_retriever.py
#
# Vai trò: retrieval offline trên các file artifact JSONL/optional dense index.
# `ArtifactGraphRetriever` load chunks, graph nodes/edges và chọn BM25, dense hoặc
# hybrid; sau đó có thể graph-expand theo profile/hops/limit và rerank.
#
# Thành phần:
# - `ArtifactChunk`: record chunk/citation metadata.
# - `BM25Index`: lexical retrieval.
# - `DenseArtifactIndex`: dense embedding/index nếu có.
# - `ArtifactGraph`: node/edge adjacency và graph expansion.
# - graph gate/profile helpers: kiểm soát relation nào được phép mở rộng.
#
# Đây là code reachable qua benchmark artifact endpoint nhưng không phải nhánh
# product mặc định hiện tại; đọc sau product query để tránh nhầm hai data path.

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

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
    "ve",
    "voi",
}

GRAPH_DISABLE_QUERY_PHRASES = {
    "la gi",
    "la bao nhieu",
    "bao nhieu",
    "muc phat",
    "co duoc khong",
    "co duoc",
    "co bi",
    "duoc bao nhieu",
    "thoi han",
    "thoi gian",
    "tuoi nghi huu",
}

GRAPH_ENABLE_QUERY_PHRASES = {
    "trach nhiem",
    "dieu kien",
    "ho so",
    "thu tuc",
    "tham quyen",
    "doi tuong",
    "truong hop",
    "quyen va nghia vu",
    "nghia vu",
    "quyen",
    "noi dung",
    "quy trinh",
    "tieu chuan",
    "yeu cau",
    "ap dung",
}

GRAPH_ALLOWED_RELATIONS = {
    "HAS_ARTICLE",
    "HAS_CLAUSE",
    "REGULATES",
    "BELONGS_TO",
    "ISSUES",
    "IS_ISSUED_BY",
    "SIGNS",
    "IS_SIGNED_BY",
    "DEFINES",
    "IS_DEFINED_BY",
    "CITES",
    "IS_CITED_BY",
    "AMENDS_SUPPLEMENTS",
    "IS_AMENDED_SUPPLEMENTED_BY",
    "REPEALS",
    "IS_REPEALED_BY",
    "IMPLEMENTS",
    "IS_IMPLEMENTED_BY",
    "RELATED_TO",
    "UNKNOWN",
}

GRAPH_PROFILE_RELATIONS = {
    "balanced": GRAPH_ALLOWED_RELATIONS,
    "query_aware_safe": {
        "HAS_ARTICLE",
        "HAS_CLAUSE",
        "DEFINES",
        "IS_DEFINED_BY",
        "CITES",
        "AMENDS_SUPPLEMENTS",
        "REPEALS",
        "IMPLEMENTS",
        "RELATED_TO",
    },
    "safe": {
        "HAS_ARTICLE",
        "HAS_CLAUSE",
        "DEFINES",
        "IS_DEFINED_BY",
        "CITES",
        "AMENDS_SUPPLEMENTS",
        "REPEALS",
        "IMPLEMENTS",
        "RELATED_TO",
    },
    "interdoc": {
        "CITES",
        "AMENDS_SUPPLEMENTS",
        "REPEALS",
        "IMPLEMENTS",
        "RELATED_TO",
    },
    "structure": {
        "HAS_ARTICLE",
        "HAS_CLAUSE",
    },
    "moe_strict": {
        "DEFINES",
        "IS_DEFINED_BY",
        "CITES",
        "AMENDS_SUPPLEMENTS",
        "REPEALS",
        "IMPLEMENTS",
        "RELATED_TO",
    },
}

GRAPH_RELATION_WEIGHTS = {
    "CITES": 1.35,
    "IS_CITED_BY": 1.25,
    "AMENDS_SUPPLEMENTS": 1.3,
    "IS_AMENDED_SUPPLEMENTED_BY": 1.2,
    "REPEALS": 1.25,
    "IS_REPEALED_BY": 1.15,
    "IMPLEMENTS": 1.2,
    "IS_IMPLEMENTED_BY": 1.15,
    "RELATED_TO": 1.0,
    "DEFINES": 1.05,
    "IS_DEFINED_BY": 0.95,
    "BELONGS_TO": 0.9,
    "HAS_CLAUSE": 0.8,
    "HAS_ARTICLE": 0.7,
    "REGULATES": 0.7,
    "ISSUES": 0.2,
    "IS_ISSUED_BY": 0.12,
    "SIGNS": 0.08,
    "IS_SIGNED_BY": 0.04,
    "UNKNOWN": 0.05,
}

GRAPH_EDGE_SOURCE_WEIGHTS = {
    "selective_moe": 1.45,
    "benchmark_builder": 1.0,
}

GRAPH_NODE_TYPE_WEIGHTS = {
    "Clause": 1.0,
    "Article": 0.9,
    "Term": 0.85,
    "LegalDocument": 0.55,
    "Organization": 0.08,
    "Person": 0.04,
    None: 0.25,
}

GRAPH_PROFILE_BOOST_CAP = {
    "balanced": None,
    "query_aware_safe": 3.5,
    "safe": 4.0,
    "interdoc": 6.0,
    "structure": 2.5,
    "moe_strict": 3.5,
}

GRAPH_PROFILE_SEED_DEPTH = {
    "balanced": 12,
    "query_aware_safe": 8,
    "safe": 10,
    "interdoc": 10,
    "structure": 8,
    "moe_strict": 8,
}

GRAPH_PROFILE_RERANK_SEED_DEPTH = {
    "balanced": 8,
    "query_aware_safe": 6,
    "safe": 6,
    "interdoc": 6,
    "structure": 6,
    "moe_strict": 6,
}

GRAPH_PROFILE_NEIGHBOR_LIMIT = {
    "balanced": None,
    "query_aware_safe": 6,
    "safe": 8,
    "interdoc": 6,
    "structure": 8,
    "moe_strict": 4,
}

GRAPH_PROFILE_RERANK_NEIGHBOR_LIMIT = {
    "balanced": 6,
    "query_aware_safe": 3,
    "safe": 4,
    "interdoc": 4,
    "structure": 6,
    "moe_strict": 3,
}


def _resolve_embedding_device() -> str:
    requested = str(
        os.getenv(
            "ARTIFACT_EMBEDDING_DEVICE",
            os.getenv("EMBEDDING_DEVICE", "auto"),
        )
    ).strip().lower()
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        if requested == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _resolve_graph_profile(profile: str | None) -> str:
    candidate = str(profile or "balanced").strip().lower()
    return candidate if candidate in GRAPH_PROFILE_RELATIONS else "balanced"


def _resolve_graph_neighbor_limit(profile: str, requested_limit: int, *, rerank: bool) -> int:
    profile_cap = (
        GRAPH_PROFILE_RERANK_NEIGHBOR_LIMIT.get(profile)
        if rerank
        else GRAPH_PROFILE_NEIGHBOR_LIMIT.get(profile)
    )
    if profile_cap is None:
        return max(1, requested_limit)
    return max(1, min(requested_limit, int(profile_cap)))


def _resolve_graph_seed_depth(profile: str, requested_limit: int, top_k: int, *, rerank: bool) -> int:
    default_depth = (
        GRAPH_PROFILE_RERANK_SEED_DEPTH.get(profile)
        if rerank
        else GRAPH_PROFILE_SEED_DEPTH.get(profile)
    )
    return max(top_k, int(default_depth or requested_limit), requested_limit)


def _graph_edge_allowed_for_profile(
    profile: str,
    *,
    relation_type: str,
    edge_metadata: dict[str, Any] | None,
) -> bool:
    if profile != "moe_strict":
        return True
    edge_source = str((edge_metadata or {}).get("source") or "").strip().lower()
    if edge_source == "selective_moe":
        return relation_type in {
            "IMPLEMENTS",
            "IS_IMPLEMENTED_BY",
            "AMENDS_SUPPLEMENTS",
            "IS_AMENDED_SUPPLEMENTED_BY",
            "REPEALS",
            "IS_REPEALED_BY",
            "CITES",
            "IS_CITED_BY",
            "RELATED_TO",
        }
    return relation_type in {
        "CITES",
        "IS_CITED_BY",
        "AMENDS_SUPPLEMENTS",
        "IS_AMENDED_SUPPLEMENTED_BY",
        "REPEALS",
        "IS_REPEALED_BY",
        "IMPLEMENTS",
        "IS_IMPLEMENTED_BY",
    }


def _query_graph_gate_decision(
    query: str,
    *,
    graph_profile: str,
    rerank: bool,
    seed_hits: list[dict[str, Any]],
    term_seed_count: int = 0,
) -> tuple[bool, str]:
    if graph_profile != "query_aware_safe":
        return True, "profile_not_query_aware"

    normalized_query = normalize_search_text(query or "")
    query_terms = _query_tokens(query)
    has_enable_phrase = any(phrase in normalized_query for phrase in GRAPH_ENABLE_QUERY_PHRASES)
    has_disable_phrase = any(phrase in normalized_query for phrase in GRAPH_DISABLE_QUERY_PHRASES)

    top_doc_ids = [str(hit.get("doc_id") or "") for hit in seed_hits[:5] if hit.get("doc_id")]
    distinct_top_docs = len(set(top_doc_ids))

    if has_enable_phrase:
        return True, "legal_relation_cue"
    if has_disable_phrase and term_seed_count > 0:
        return True, "definition_query_with_term_seed"
    if has_disable_phrase and len(query_terms) <= 8:
        return False, "definition_or_amount_query"
    if len(query_terms) <= 4 and distinct_top_docs <= 2:
        return False, "short_query_stable_seed"
    if rerank and len(query_terms) <= 6 and distinct_top_docs <= 2:
        return False, "rerank_already_sufficient"
    return True, "query_complexity_or_doc_ambiguity"


def _tokenize(text: str) -> list[str]:
    normalized = normalize_search_text(text or "")
    return [token.lower() for token in TOKEN_PATTERN.findall(normalized) if len(token) >= 2]


def _query_tokens(query: str) -> list[str]:
    tokens = _tokenize(query)
    filtered = [token for token in tokens if token not in LOW_SIGNAL_QUERY_TOKENS]
    return filtered or tokens


def _query_bigrams(tokens: list[str]) -> set[str]:
    return {f"{left}_{right}" for left, right in zip(tokens, tokens[1:])}


def _query_match_features(query: str, *, title: str, article_title: str, text: str) -> dict[str, float]:
    query_text = normalize_search_text(query)
    query_terms = _query_tokens(query)
    query_term_set = set(query_terms)
    query_bigrams = _query_bigrams(query_terms)

    combined_text = " ".join(part for part in (title, article_title, text) if part)
    normalized_text = normalize_search_text(combined_text)
    candidate_terms = set(_tokenize(combined_text))
    candidate_bigrams = _query_bigrams(_tokenize(combined_text))

    term_overlap = len(query_term_set & candidate_terms) / max(len(query_term_set), 1)
    bigram_overlap = len(query_bigrams & candidate_bigrams) / max(len(query_bigrams), 1) if query_bigrams else 0.0
    exact_phrase = 1.0 if query_text and query_text in normalized_text else 0.0
    title_phrase = 1.0 if query_text and query_text in normalize_search_text(title) else 0.0
    article_phrase = 1.0 if query_text and query_text in normalize_search_text(article_title) else 0.0
    return {
        "term_overlap": term_overlap,
        "bigram_overlap": bigram_overlap,
        "exact_phrase": exact_phrase,
        "title_phrase": title_phrase,
        "article_phrase": article_phrase,
    }


@dataclass(slots=True)
class ArtifactChunk:
    row: dict[str, Any]
    tokens: list[str]
    token_counts: Counter[str]
    weighted_length: float


class BM25Index:
    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks: list[ArtifactChunk] = []
        self.doc_freqs: Counter[str] = Counter()
        self.avg_doc_len = 0.0
        self._build(chunks)

    def _build(self, chunks: list[dict[str, Any]]) -> None:
        total_len = 0.0
        for row in chunks:
            title_tokens = _tokenize(str(row.get("title") or ""))
            article_title_tokens = _tokenize(str(row.get("article_title") or ""))
            text_tokens = _tokenize(str(row.get("text") or ""))
            tokens = [*title_tokens, *title_tokens, *article_title_tokens, *text_tokens]
            token_counts = Counter(tokens)
            total_len += len(tokens)
            self.chunks.append(
                ArtifactChunk(
                    row=row,
                    tokens=tokens,
                    token_counts=token_counts,
                    weighted_length=float(len(tokens) or 1),
                )
            )
            for token in token_counts:
                self.doc_freqs[token] += 1
        self.avg_doc_len = total_len / max(len(self.chunks), 1)

    def search(self, query: str, *, top_k: int, filters: dict[str, str | None] | None = None) -> list[dict[str, Any]]:
        query_terms = _query_tokens(query)
        if not query_terms:
            return []

        scored: list[tuple[float, ArtifactChunk]] = []
        total_docs = max(len(self.chunks), 1)
        k1 = 1.5
        b = 0.75

        for chunk in self.chunks:
            row = chunk.row
            if filters:
                if filters.get("field") and row.get("field") != filters["field"]:
                    continue
                if filters.get("doc_type") and row.get("doc_type") != filters["doc_type"]:
                    continue
                if filters.get("status") and row.get("status") != filters["status"]:
                    continue
                if filters.get("agency") and row.get("agency") != filters["agency"]:
                    continue

            score = 0.0
            for term in query_terms:
                tf = chunk.token_counts.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1 - b + b * (chunk.weighted_length / max(self.avg_doc_len, 1e-6)))
                score += idf * ((tf * (k1 + 1)) / denom)
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, chunk in scored[:top_k]:
            payload = dict(chunk.row)
            payload["score"] = score
            payload["retriever"] = "bm25"
            results.append(payload)
        return results


class DenseArtifactIndex:
    def __init__(self, *, chunks: list[dict[str, Any]], index_path: str):
        payload = np.load(index_path, allow_pickle=False)
        self.embeddings = payload["embeddings"].astype(np.float32)
        self.chunk_ids = payload["chunk_ids"].astype(str).tolist()
        self.model_name = str(payload["model_name"][0]) if "model_name" in payload.files else ""
        self.chunk_by_id = {str(row["chunk_id"]): row for row in chunks}
        self.rows: list[dict[str, Any]] = []
        self.device = _resolve_embedding_device()
        for chunk_id in self.chunk_ids:
            row = self.chunk_by_id.get(chunk_id)
            if row is not None:
                self.rows.append(row)
        if len(self.rows) != len(self.chunk_ids):
            raise ValueError("Dense index chunk ids do not align with current chunks.jsonl")

        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model_name = self.model_name or os.getenv(
                "ARTIFACT_EMBEDDING_MODEL",
                os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
            )
            # Dense evaluation should reuse the local cached model and stay runnable offline.
            self._model = SentenceTransformer(model_name, local_files_only=True, device=self.device)
        return self._model

    def search(self, query: str, *, top_k: int, filters: dict[str, str | None] | None = None) -> list[dict[str, Any]]:
        model = self._get_model()
        query_embedding = model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        scores = self.embeddings @ np.asarray(query_embedding, dtype=np.float32)

        ranked_indices = np.argsort(-scores)
        results: list[dict[str, Any]] = []
        for index in ranked_indices:
            row = self.rows[int(index)]
            if filters:
                if filters.get("field") and row.get("field") != filters["field"]:
                    continue
                if filters.get("doc_type") and row.get("doc_type") != filters["doc_type"]:
                    continue
                if filters.get("status") and row.get("status") != filters["status"]:
                    continue
                if filters.get("agency") and row.get("agency") != filters["agency"]:
                    continue

            payload = dict(row)
            payload["score"] = float(scores[int(index)])
            payload["retriever"] = "dense"
            results.append(payload)
            if len(results) >= top_k:
                break
        return results


class ArtifactGraph:
    def __init__(self, nodes_path: str, edges_path: str):
        self.nodes = _load_jsonl(nodes_path)
        self.edges = _load_jsonl(edges_path)
        self.adjacency: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.node_by_id: dict[str, dict[str, Any]] = {node["node_id"]: node for node in self.nodes}
        self._build()

    def _build(self) -> None:
        for edge in self.edges:
            self.adjacency[edge["source_id"]].append(edge)
            reversed_edge = {
                "source_id": edge["target_id"],
                "target_id": edge["source_id"],
                "relation_type": edge["relation_type"],
                "metadata": {**(edge.get("metadata") or {}), "reverse_traversal": True},
            }
            self.adjacency[edge["target_id"]].append(reversed_edge)

    def expand(
        self,
        seed_node_ids: list[str],
        *,
        max_hops: int,
        graph_profile: str = "balanced",
        allowed_relations: set[str] | None = None,
        max_neighbors_per_seed: int = 20,
    ) -> list[dict[str, Any]]:
        visited: set[str] = set(seed_node_ids)
        frontier: list[tuple[str, int, str]] = [(node_id, 0, node_id) for node_id in seed_node_ids if node_id]
        expansions: list[dict[str, Any]] = []
        per_seed_count: Counter[str] = Counter()

        while frontier:
            current_id, depth, root_seed = frontier.pop(0)
            if depth >= max_hops:
                continue
            for edge in self.adjacency.get(current_id, []):
                relation_type = str(edge["relation_type"])
                if allowed_relations and relation_type not in allowed_relations:
                    continue
                edge_metadata = dict(edge.get("metadata") or {})
                if not _graph_edge_allowed_for_profile(
                    graph_profile,
                    relation_type=relation_type,
                    edge_metadata=edge_metadata,
                ):
                    continue
                target_id = str(edge["target_id"])
                if target_id in visited:
                    continue
                if per_seed_count[root_seed] >= max_neighbors_per_seed:
                    continue
                visited.add(target_id)
                per_seed_count[root_seed] += 1
                target_node = self.node_by_id.get(target_id, {})
                expansions.append(
                    {
                        "seed_node_id": root_seed,
                        "source_node_id": current_id,
                        "target_node_id": target_id,
                        "target_node_type": target_node.get("node_type"),
                        "relation_type": relation_type,
                        "metadata": edge_metadata,
                        "hop": depth + 1,
                    }
                )
                frontier.append((target_id, depth + 1, root_seed))
        return expansions


class ArtifactGraphRetriever:
    """Chunk retrieval with optional graph expansion from JSONL artifacts."""

    def __init__(self, *, chunks_path: str, nodes_path: str, edges_path: str, dense_index_path: str | None = None):
        self.chunk_rows = _load_jsonl(chunks_path)
        self.bm25 = BM25Index(self.chunk_rows)
        self.dense = DenseArtifactIndex(chunks=self.chunk_rows, index_path=dense_index_path) if dense_index_path else None
        self.graph = ArtifactGraph(nodes_path, edges_path)
        self.chunk_by_article_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.chunk_by_clause_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.chunk_by_doc_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.term_node_by_id: dict[str, dict[str, Any]] = {}
        self._index_chunks()
        self._index_terms()

    def _index_chunks(self) -> None:
        for row in self.chunk_rows:
            if row.get("article_id"):
                self.chunk_by_article_id[str(row["article_id"])].append(row)
            if row.get("clause_id"):
                self.chunk_by_clause_id[str(row["clause_id"])].append(row)
            if row.get("doc_id"):
                self.chunk_by_doc_id[str(row["doc_id"])].append(row)

    def _index_terms(self) -> None:
        for node in self.graph.nodes:
            if str(node.get("node_type") or "") != "Term":
                continue
            self.term_node_by_id[str(node["node_id"])] = node

    def _term_seed_candidates(self, query: str, *, limit: int = 5) -> list[tuple[str, float]]:
        query_tokens = set(_query_tokens(query))
        if not query_tokens:
            return []

        scored: list[tuple[str, float]] = []
        for node_id, node in self.term_node_by_id.items():
            name = str(node.get("name") or node.get("title") or "")
            term_tokens = set(_query_tokens(name))
            if not term_tokens:
                continue
            overlap = len(query_tokens & term_tokens)
            if overlap <= 0:
                continue
            coverage = overlap / max(1, len(term_tokens))
            query_coverage = overlap / max(1, len(query_tokens))
            score = coverage * 0.7 + query_coverage * 0.3
            scored.append((node_id, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def _rerank_results(
        self,
        query: str,
        result_rows: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        reranked: list[dict[str, Any]] = []
        for rank, row in enumerate(result_rows, start=1):
            title = str(row.get("title") or "")
            article_title = str(row.get("article_title") or "")
            text = str(row.get("text") or "")
            features = _query_match_features(query, title=title, article_title=article_title, text=text)
            bm25_score = float(row.get("score") or 0.0)
            graph_boost = float(row.get("graph_boost") or 0.0)

            rerank_score = (
                bm25_score * 0.15
                + graph_boost * 0.10
                + features["term_overlap"] * 3.0
                + features["bigram_overlap"] * 2.0
                + features["exact_phrase"] * 2.5
                + features["title_phrase"] * 1.25
                + features["article_phrase"] * 1.0
                + (1.0 / rank) * 0.05
            )

            payload = dict(row)
            payload["rerank_score"] = rerank_score
            reranked.append(payload)

        reranked.sort(key=lambda item: (float(item["rerank_score"]), float(item.get("score") or 0.0)), reverse=True)
        return reranked[:top_k]

    @staticmethod
    def _graph_relation_weight(
        *,
        relation_type: str,
        target_node_type: str | None,
        hop: int,
        reverse_traversal: bool,
        edge_metadata: dict[str, Any] | None = None,
    ) -> float:
        relation_weight = GRAPH_RELATION_WEIGHTS.get(relation_type, 0.05)
        edge_source = str((edge_metadata or {}).get("source") or "").strip().lower()
        relation_weight *= GRAPH_EDGE_SOURCE_WEIGHTS.get(edge_source, 1.0)
        if relation_type == "RELATED_TO" and edge_metadata:
            shared_count = int(edge_metadata.get("shared_token_count") or 0)
            relation_weight *= min(1.5, 0.9 + 0.12 * shared_count)
        elif edge_source == "selective_moe":
            confidence = float(edge_metadata.get("confidence") or 0.0)
            relation_weight *= min(1.35, 0.9 + confidence * 0.4)
        node_type_weight = GRAPH_NODE_TYPE_WEIGHTS.get(target_node_type, GRAPH_NODE_TYPE_WEIGHTS[None])
        hop_decay = 1.0 if hop == 1 else 0.7 if hop == 2 else 0.45
        reverse_penalty = 0.85 if reverse_traversal else 1.0
        return relation_weight * node_type_weight * hop_decay * reverse_penalty

    def _graph_chunk_boost(
        self,
        *,
        query: str,
        seed_score: float,
        graph_profile: str,
        relation_type: str,
        target_node_type: str | None,
        hop: int,
        reverse_traversal: bool,
        edge_metadata: dict[str, Any] | None,
        chunk: dict[str, Any],
    ) -> tuple[float, dict[str, float]]:
        features = _query_match_features(
            query,
            title=str(chunk.get("title") or ""),
            article_title=str(chunk.get("article_title") or ""),
            text=str(chunk.get("text") or ""),
        )
        relation_weight = self._graph_relation_weight(
            relation_type=relation_type,
            target_node_type=target_node_type,
            hop=hop,
            reverse_traversal=reverse_traversal,
            edge_metadata=edge_metadata,
        )
        shared_query_bonus = 0.0
        edge_source = str((edge_metadata or {}).get("source") or "").strip().lower()
        if relation_type == "RELATED_TO" and edge_metadata:
            shared_topic_tokens = [str(token) for token in edge_metadata.get("shared_topic_tokens") or []]
            if shared_topic_tokens:
                query_terms = set(_query_tokens(query))
                shared_overlap = len(query_terms & set(shared_topic_tokens))
                shared_query_bonus = min(0.4, shared_overlap * 0.15)
        elif edge_source == "selective_moe":
            evidence = [normalize_search_text(str(item)) for item in edge_metadata.get("evidence") or []]
            query_terms = set(_query_tokens(query))
            evidence_terms: set[str] = set()
            for item in evidence:
                evidence_terms.update(_tokenize(item))
            evidence_overlap = len(query_terms & evidence_terms)
            shared_query_bonus = min(0.45, evidence_overlap * 0.12)
        relevance_weight = (
            0.35
            + features["term_overlap"] * 0.95
            + features["bigram_overlap"] * 0.55
            + features["exact_phrase"] * 0.50
            + features["title_phrase"] * 0.25
            + features["article_phrase"] * 0.20
            + shared_query_bonus
        )
        boost = seed_score * relation_weight * relevance_weight
        profile_cap = GRAPH_PROFILE_BOOST_CAP.get(graph_profile)
        if profile_cap is not None:
            boost = min(boost, profile_cap)
        return boost, features

    @staticmethod
    def _rrf_merge(
        result_groups: list[list[dict[str, Any]]],
        *,
        top_k: int,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}
        scores: defaultdict[str, float] = defaultdict(float)
        sources: defaultdict[str, set[str]] = defaultdict(set)

        for result_group in result_groups:
            for rank, row in enumerate(result_group, start=1):
                chunk_id = str(row["chunk_id"])
                scores[chunk_id] += 1.0 / (rrf_k + rank)
                sources[chunk_id].add(str(row.get("retriever") or "unknown"))
                if chunk_id not in fused:
                    fused[chunk_id] = dict(row)

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for chunk_id, fused_score in ordered:
            payload = dict(fused[chunk_id])
            payload["score"] = float(fused_score)
            payload["retriever"] = "+".join(sorted(sources[chunk_id]))
            payload["fusion"] = "rrf"
            results.append(payload)
        return results

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        retrieval_mode: str = "bm25",
        use_graph: bool = False,
        graph_hops: int = 1,
        graph_limit: int = 10,
        graph_profile: str = "balanced",
        rerank: bool = False,
        rerank_depth: int = 20,
        filters: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        graph_profile = _resolve_graph_profile(graph_profile)
        initial_depth = max(top_k, graph_limit, rerank_depth if rerank else 0)
        if retrieval_mode == "dense":
            if self.dense is None:
                raise RuntimeError("Dense retrieval requested but no dense_index_path was provided.")
            seed_hits = self.dense.search(query, top_k=initial_depth, filters=filters)
        elif retrieval_mode == "hybrid":
            if self.dense is None:
                raise RuntimeError("Hybrid retrieval requested but no dense_index_path was provided.")
            bm25_hits = self.bm25.search(query, top_k=initial_depth, filters=filters)
            dense_hits = self.dense.search(query, top_k=initial_depth, filters=filters)
            seed_hits = self._rrf_merge([bm25_hits, dense_hits], top_k=initial_depth)
        else:
            seed_hits = self.bm25.search(query, top_k=initial_depth, filters=filters)
        if not use_graph:
            final_results = self._rerank_results(query, seed_hits[:rerank_depth], top_k=top_k) if rerank else seed_hits[:top_k]
            return {
                "query": query,
                "mode": f"{retrieval_mode}_rerank_only" if rerank else retrieval_mode,
                "seed_hits": seed_hits[:top_k],
                "graph_expansions": [],
                "results": final_results,
            }

        graph_enabled, graph_gate_reason = _query_graph_gate_decision(
            query,
            graph_profile=graph_profile,
            rerank=rerank,
            seed_hits=seed_hits,
            term_seed_count=0,
        )
        if not graph_enabled:
            final_results = self._rerank_results(query, seed_hits[:rerank_depth], top_k=top_k) if rerank else seed_hits[:top_k]
            return {
                "query": query,
                "mode": f"{retrieval_mode}_{graph_profile}_gated_off_rerank" if rerank else f"{retrieval_mode}_{graph_profile}_gated_off",
                "seed_hits": seed_hits[:top_k],
                "graph_expansions": [],
                "graph_gate": {
                    "enabled": False,
                    "reason": graph_gate_reason,
                },
                "results": final_results,
            }

        seed_node_ids: list[str] = []
        seed_scores: dict[str, float] = {}
        term_seed_candidates = self._term_seed_candidates(query, limit=5)
        if graph_profile == "query_aware_safe":
            graph_enabled, graph_gate_reason = _query_graph_gate_decision(
                query,
                graph_profile=graph_profile,
                rerank=rerank,
                seed_hits=seed_hits,
                term_seed_count=len(term_seed_candidates),
            )
            if not graph_enabled:
                final_results = self._rerank_results(query, seed_hits[:rerank_depth], top_k=top_k) if rerank else seed_hits[:top_k]
                return {
                    "query": query,
                    "mode": f"{retrieval_mode}_{graph_profile}_gated_off_rerank" if rerank else f"{retrieval_mode}_{graph_profile}_gated_off",
                    "seed_hits": seed_hits[:top_k],
                    "graph_expansions": [],
                    "graph_gate": {
                        "enabled": False,
                        "reason": graph_gate_reason,
                    },
                    "results": final_results,
                }
        seed_depth = min(
            len(seed_hits),
            _resolve_graph_seed_depth(graph_profile, graph_limit, top_k, rerank=rerank),
        )
        graph_neighbor_limit = _resolve_graph_neighbor_limit(graph_profile, graph_limit, rerank=rerank)
        for hit in seed_hits[:seed_depth]:
            candidate_seed_ids = [
                hit.get("clause_id"),
                hit.get("article_id"),
                hit.get("doc_id"),
            ]
            for node_id in candidate_seed_ids:
                if not node_id:
                    continue
                normalized_id = str(node_id)
                seed_node_ids.append(normalized_id)
                seed_scores[normalized_id] = max(float(hit["score"]), seed_scores.get(normalized_id, 0.0))

        if term_seed_candidates:
            fallback_seed_score = max((float(hit["score"]) for hit in seed_hits[:max(1, top_k)]), default=1.0)
            for node_id, score in term_seed_candidates:
                seed_node_ids.append(node_id)
                seed_scores[node_id] = max(seed_scores.get(node_id, 0.0), fallback_seed_score * max(0.35, score))

        expansions = self.graph.expand(
            seed_node_ids,
            max_hops=graph_hops,
            graph_profile=graph_profile,
            allowed_relations=GRAPH_PROFILE_RELATIONS[graph_profile],
            max_neighbors_per_seed=graph_neighbor_limit,
        )

        combined: dict[str, dict[str, Any]] = {}
        for hit in seed_hits[:top_k]:
            payload = dict(hit)
            payload["retriever"] = str(hit.get("retriever") or retrieval_mode)
            payload["graph_boost"] = 0.0
            combined[str(hit["chunk_id"])] = payload

        for expansion in expansions:
            target_id = expansion["target_node_id"]
            hop = int(expansion["hop"])
            seed_node_id = expansion["seed_node_id"]
            relation_type = str(expansion["relation_type"])
            target_node_type = expansion.get("target_node_type")
            edge_metadata = dict(expansion.get("metadata") or {})
            reverse_traversal = bool(edge_metadata.get("reverse_traversal", False))

            candidate_chunks: list[dict[str, Any]] = []
            candidate_chunks.extend(self.chunk_by_clause_id.get(target_id, []))
            candidate_chunks.extend(self.chunk_by_article_id.get(target_id, []))
            candidate_chunks.extend(self.chunk_by_doc_id.get(target_id, []))

            for chunk in candidate_chunks[:graph_limit]:
                boost, match_features = self._graph_chunk_boost(
                    query=query,
                    seed_score=seed_scores.get(seed_node_id, 0.0),
                    graph_profile=graph_profile,
                    relation_type=relation_type,
                    target_node_type=target_node_type,
                    hop=hop,
                    reverse_traversal=reverse_traversal,
                    edge_metadata=edge_metadata,
                    chunk=chunk,
                )
                if boost <= 0:
                    continue
                chunk_id = str(chunk["chunk_id"])
                existing = combined.get(chunk_id)
                if existing is None:
                    payload = dict(chunk)
                    payload["score"] = boost
                    payload["graph_boost"] = boost
                    payload["retriever"] = "graph_expand"
                    payload["graph_path"] = {
                        "seed_node_id": seed_node_id,
                        "target_node_id": target_id,
                        "relation_type": relation_type,
                        "hop": hop,
                        "graph_profile": graph_profile,
                        "edge_source": str(edge_metadata.get("source") or ""),
                        "edge_confidence": float(edge_metadata.get("confidence") or 0.0),
                        "match_features": match_features,
                    }
                    combined[chunk_id] = payload
                else:
                    existing["score"] = float(existing["score"]) + boost
                    existing["graph_boost"] = float(existing.get("graph_boost", 0.0)) + boost
                    existing["retriever"] = f"{existing.get('retriever', retrieval_mode)}+graph"

        ordered = sorted(combined.values(), key=lambda item: float(item["score"]), reverse=True)
        final_results = self._rerank_results(query, ordered[:rerank_depth], top_k=top_k) if rerank else ordered[:top_k]
        return {
            "query": query,
            "mode": f"{retrieval_mode}_{graph_profile}_graph_rerank" if rerank else f"{retrieval_mode}_{graph_profile}_with_graph",
            "seed_hits": seed_hits[:top_k],
            "graph_expansions": expansions,
            "graph_gate": {
                "enabled": True,
                "reason": graph_gate_reason,
            },
            "results": final_results,
        }
