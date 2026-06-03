from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.download_data.registry import DOWNLOAD_ROOT, get_spec
from data_pipeline.text_normalization import normalize_search_text


TOKEN_PATTERN = re.compile(r"[a-z0-9]{3,}")
TOPIC_STOPWORDS = {
    "the",
    "and",
    "cua",
    "cho",
    "voi",
    "theo",
    "mot",
    "nhung",
    "cac",
    "tai",
    "tren",
    "trong",
    "khoan",
    "dieu",
    "luat",
    "nghi",
    "dinh",
    "thong",
    "tu",
    "quy",
    "dinh",
    "ve",
    "cac",
    "doi",
    "voi",
    "nguoi",
    "doanh",
    "nghiep",
    "quan",
    "ly",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build artifact-retrieval benchmark assets from locally downloaded retrieval datasets."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=(
            "greennode_tvpl_retrieval_vn",
            "greennode_zalo_ai_legal_text_retrieval_vn",
        ),
        help="Dataset key from the local download registry.",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split to use. Defaults to test.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Where to write chunks/nodes/edges/benchmark/config outputs.",
    )
    parser.add_argument(
        "--sample-queries",
        type=int,
        default=100,
        help="Also write a first-N-query benchmark sample and sample eval config.",
    )
    parser.add_argument(
        "--extra-samples",
        nargs="*",
        type=int,
        default=(),
        help="Optional extra sample sizes, e.g. --extra-samples 250 500 1000.",
    )
    return parser.parse_args()


def _slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = normalized.replace("đ", "d").replace("Đ", "D")
    normalized = normalized.lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or "unknown"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _load_local_rows(dataset_key: str, config: str, split: str) -> list[dict[str, Any]]:
    spec = get_spec(dataset_key)
    dataset_dir = spec.dataset_dir(DOWNLOAD_ROOT, config) / config
    parquet_path = dataset_dir / f"{split}.parquet"
    jsonl_path = dataset_dir / f"{split}.jsonl"
    shards_path = dataset_dir / f"{split}.shards"

    if parquet_path.exists():
        return _read_parquet(parquet_path)
    if jsonl_path.exists():
        return _read_jsonl(jsonl_path)
    if shards_path.exists():
        import pyarrow.parquet as pq

        rows: list[dict[str, Any]] = []
        for part in sorted(shards_path.glob("*.parquet")):
            rows.extend(pq.read_table(part).to_pylist())
        return rows
    raise FileNotFoundError(
        f"Could not find local export for dataset={dataset_key} config={config} split={split}"
    )


def _derive_structure(dataset_key: str, corpus_id: str, title: str, text: str) -> dict[str, str]:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")

    if dataset_key == "greennode_zalo_ai_legal_text_retrieval_vn" and "+" in corpus_id:
        raw_doc_key, article_part = corpus_id.split("+", 1)
        doc_key = _slugify(raw_doc_key)
        return {
            "doc_key": raw_doc_key,
            "doc_id": f"DOC_{doc_key}",
            "article_id": f"ART_{_slugify(corpus_id)}",
            "article_number": article_part,
            "doc_title": title or raw_doc_key,
            "article_title": title or first_line or raw_doc_key,
        }

    normalized_id = _slugify(corpus_id)
    fallback_title = title or first_line or corpus_id
    return {
        "doc_key": corpus_id,
        "doc_id": f"DOC_{normalized_id}",
        "article_id": f"ART_{normalized_id}",
        "article_number": None,
        "doc_title": fallback_title,
        "article_title": fallback_title,
    }


def _topic_tokens(text: str) -> list[str]:
    normalized = normalize_search_text(text or "")
    tokens: list[str] = []
    seen: set[str] = set()
    for token in TOKEN_PATTERN.findall(normalized):
        if token in TOPIC_STOPWORDS:
            continue
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _build_related_document_edges(
    *,
    dataset_key: str,
    corpus_rows: list[dict[str, Any]],
    max_neighbors: int = 4,
    min_shared_tokens: int = 2,
    max_docs_per_token: int = 80,
) -> tuple[list[dict[str, Any]], int]:
    doc_topics: dict[str, dict[str, Any]] = {}
    for corpus_row in corpus_rows:
        corpus_id = str(corpus_row["id"])
        title = str(corpus_row.get("title") or "")
        text = str(corpus_row.get("text") or "")
        structure = _derive_structure(dataset_key, corpus_id, title, text)
        doc_id = structure["doc_id"]
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        topic = doc_topics.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "doc_title": structure["doc_title"],
                "article_titles": [],
            },
        )
        article_title = structure["article_title"] or first_line
        if article_title and article_title not in topic["article_titles"]:
            topic["article_titles"].append(article_title)

    doc_tokens: dict[str, list[str]] = {}
    token_to_docs: defaultdict[str, list[str]] = defaultdict(list)
    for doc_id, topic in doc_topics.items():
        article_titles = list(topic["article_titles"])[:5]
        topic_text = " | ".join([str(topic["doc_title"] or ""), *article_titles])
        tokens = _topic_tokens(topic_text)
        if not tokens:
            continue
        doc_tokens[doc_id] = tokens
        for token in tokens:
            token_to_docs[token].append(doc_id)

    usable_token_to_docs: dict[str, list[str]] = {
        token: doc_ids
        for token, doc_ids in token_to_docs.items()
        if 1 < len(doc_ids) <= max_docs_per_token
    }

    edge_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    candidate_pairs = 0
    for doc_id, tokens in doc_tokens.items():
        overlap_counts: Counter[str] = Counter()
        shared_by_neighbor: defaultdict[str, list[str]] = defaultdict(list)
        for token in tokens:
            for neighbor_id in usable_token_to_docs.get(token, []):
                if neighbor_id == doc_id:
                    continue
                overlap_counts[neighbor_id] += 1
                if len(shared_by_neighbor[neighbor_id]) < 6:
                    shared_by_neighbor[neighbor_id].append(token)

        ranked_neighbors = sorted(
            (
                (neighbor_id, count)
                for neighbor_id, count in overlap_counts.items()
                if count >= min_shared_tokens
            ),
            key=lambda item: (-item[1], item[0]),
        )[:max_neighbors]

        for neighbor_id, shared_count in ranked_neighbors:
            pair = tuple(sorted((doc_id, neighbor_id)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            candidate_pairs += 1
            edge_rows.append(
                {
                    "source_id": doc_id,
                    "target_id": neighbor_id,
                    "relation_type": "RELATED_TO",
                    "metadata": {
                        "source": "benchmark_topic_overlap",
                        "shared_topic_tokens": shared_by_neighbor[neighbor_id],
                        "shared_token_count": shared_count,
                    },
                }
            )

    return edge_rows, candidate_pairs


def _build_artifacts(
    dataset_key: str,
    corpus_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, str], dict[str, int]]:
    chunks: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    doc_nodes_seen: set[str] = set()
    article_nodes_seen: set[str] = set()
    structure_by_corpus_id: dict[str, str] = {}

    for corpus_row in corpus_rows:
        corpus_id = str(corpus_row["id"])
        title = str(corpus_row.get("title") or "")
        text = str(corpus_row.get("text") or "")
        structure = _derive_structure(dataset_key, corpus_id, title, text)
        structure_by_corpus_id[corpus_id] = structure["doc_id"]

        chunk_row = {
            "chunk_id": corpus_id,
            "doc_id": structure["doc_id"],
            "title": structure["doc_title"],
            "doc_type": "benchmark_corpus",
            "doc_number": structure["doc_key"],
            "issued_date": None,
            "effective_date": None,
            "expired_date": None,
            "status": None,
            "agency": None,
            "signer": None,
            "field": None,
            "category": None,
            "article_id": structure["article_id"],
            "article_title": structure["article_title"],
            "clause_id": None,
            "point_id": None,
            "text": text,
            "source_url": None,
            "metadata": {
                "benchmark_dataset": dataset_key,
                "source_corpus_id": corpus_id,
                "source_doc_key": structure["doc_key"],
                "article_number": structure["article_number"],
            },
        }
        chunks.append(chunk_row)

        if structure["doc_id"] not in doc_nodes_seen:
            doc_nodes_seen.add(structure["doc_id"])
            nodes.append(
                {
                    "node_id": structure["doc_id"],
                    "node_type": "LegalDocument",
                    "title": structure["doc_title"],
                    "metadata": {
                        "benchmark_dataset": dataset_key,
                        "doc_number": structure["doc_key"],
                        "doc_type": "benchmark_corpus",
                    },
                }
            )

        if structure["article_id"] not in article_nodes_seen:
            article_nodes_seen.add(structure["article_id"])
            nodes.append(
                {
                    "node_id": structure["article_id"],
                    "node_type": "Article",
                    "title": structure["article_title"],
                    "metadata": {
                        "benchmark_dataset": dataset_key,
                        "source_corpus_id": corpus_id,
                        "article_number": structure["article_number"],
                    },
                }
            )
            edges.append(
                {
                    "source_id": structure["doc_id"],
                    "target_id": structure["article_id"],
                    "relation_type": "HAS_ARTICLE",
                    "metadata": {"source": "benchmark_builder"},
                }
            )

    related_edges, related_edge_count = _build_related_document_edges(
        dataset_key=dataset_key,
        corpus_rows=corpus_rows,
    )
    edges.extend(related_edges)

    graph_stats = {
        "related_document_edges": related_edge_count,
    }
    return chunks, nodes, edges, structure_by_corpus_id, graph_stats


def _build_benchmark_rows(
    query_rows: list[dict[str, Any]],
    qrel_rows: list[dict[str, Any]],
    corpus_rows: list[dict[str, Any]],
    structure_by_corpus_id: dict[str, str],
) -> list[dict[str, Any]]:
    query_text_by_id = {str(row["id"]): str(row["text"]) for row in query_rows}
    corpus_ids = {str(row["id"]) for row in corpus_rows}
    qrels_by_query: dict[str, list[str]] = defaultdict(list)

    for row in qrel_rows:
        query_id = str(row["query-id"])
        corpus_id = str(row["corpus-id"])
        score = float(row.get("score") or 0.0)
        if score <= 0 or query_id not in query_text_by_id or corpus_id not in corpus_ids:
            continue
        qrels_by_query[query_id].append(corpus_id)

    benchmark_rows: list[dict[str, Any]] = []
    for query_id, relevant_ids in qrels_by_query.items():
        dedup_relevant_ids = list(dict.fromkeys(relevant_ids))
        related_doc_ids = sorted({structure_by_corpus_id[corpus_id] for corpus_id in dedup_relevant_ids})
        benchmark_rows.append(
            {
                "query_id": query_id,
                "query": query_text_by_id[query_id],
                "target_identifier": "chunk_id",
                "relevant_ids": dedup_relevant_ids,
                "expected_related_doc_ids": related_doc_ids,
            }
        )

    benchmark_rows.sort(key=lambda row: row["query_id"])
    return benchmark_rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _write_sample_bundle(output_dir: Path, benchmark_rows: list[dict[str, Any]], size: int) -> tuple[Path, Path]:
    sample_rows = benchmark_rows[:size]
    sample_benchmark_path = output_dir / f"benchmark.first_{size}.jsonl"
    sample_config_path = output_dir / f"experiment.first_{size}.yaml"
    _write_jsonl(sample_benchmark_path, sample_rows)
    sample_config = _experiment_config(sample_benchmark_path.name)
    sample_config["output_dir"] = f"evaluation_first_{size}"
    _write_yaml(sample_config_path, sample_config)
    return sample_benchmark_path, sample_config_path


def _experiment_config(benchmark_name: str) -> dict[str, Any]:
    return {
        "artifacts": {
            "chunks": "chunks.jsonl",
            "nodes": "nodes.jsonl",
            "edges": "edges.jsonl",
            "dense_index": "dense_index.npz",
        },
        "benchmark": benchmark_name,
        "output_dir": "evaluation",
        "pipelines": [
            {
                "name": "bm25_no_graph",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": False,
                "graph_hops": 1,
                "graph_limit": 8,
            },
            {
                "name": "bm25_graph_h1",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 1,
                "graph_limit": 8,
                "graph_profile": "balanced",
            },
            {
                "name": "bm25_graph_h2",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 2,
                "graph_limit": 12,
                "graph_profile": "balanced",
            },
            {
                "name": "bm25_graph_safe_h1",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 1,
                "graph_limit": 8,
                "graph_profile": "safe",
            },
            {
                "name": "bm25_graph_interdoc_h2",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 2,
                "graph_limit": 12,
                "graph_profile": "interdoc",
            },
            {
                "name": "bm25_rerank_only",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": False,
                "graph_hops": 1,
                "graph_limit": 8,
                "rerank": True,
                "rerank_depth": 30,
            },
            {
                "name": "bm25_graph_rerank_h1",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 1,
                "graph_limit": 8,
                "graph_profile": "balanced",
                "rerank": True,
                "rerank_depth": 30,
            },
            {
                "name": "bm25_graph_rerank_h2",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 2,
                "graph_limit": 12,
                "graph_profile": "balanced",
                "rerank": True,
                "rerank_depth": 30,
            },
            {
                "name": "bm25_graph_rerank_safe_h1",
                "retrieval_mode": "bm25",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 1,
                "graph_limit": 8,
                "graph_profile": "safe",
                "rerank": True,
                "rerank_depth": 30,
            },
            {
                "name": "dense_no_graph",
                "retrieval_mode": "dense",
                "top_k": 10,
                "use_graph": False,
                "graph_hops": 1,
                "graph_limit": 8,
            },
            {
                "name": "dense_graph_h1",
                "retrieval_mode": "dense",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 1,
                "graph_limit": 8,
                "graph_profile": "balanced",
            },
            {
                "name": "hybrid_no_graph",
                "retrieval_mode": "hybrid",
                "top_k": 10,
                "use_graph": False,
                "graph_hops": 1,
                "graph_limit": 8,
            },
            {
                "name": "hybrid_graph_h1",
                "retrieval_mode": "hybrid",
                "top_k": 10,
                "use_graph": True,
                "graph_hops": 1,
                "graph_limit": 8,
                "graph_profile": "balanced",
            },
        ],
    }


def main() -> int:
    args = parse_args()
    dataset_key = args.dataset
    split = args.split
    output_dir = args.output_dir or (REPO_ROOT / "artifacts" / "benchmark_artifacts" / dataset_key)
    output_dir.mkdir(parents=True, exist_ok=True)

    query_rows = _load_local_rows(dataset_key, "queries", split)
    corpus_rows = _load_local_rows(dataset_key, "corpus", split)
    try:
        qrel_rows = _load_local_rows(dataset_key, "qrels", split)
    except FileNotFoundError:
        qrel_rows = _load_local_rows(dataset_key, "default", split)

    chunks, nodes, edges, structure_by_corpus_id, graph_stats = _build_artifacts(dataset_key, corpus_rows)
    benchmark_rows = _build_benchmark_rows(query_rows, qrel_rows, corpus_rows, structure_by_corpus_id)

    chunks_path = output_dir / "chunks.jsonl"
    nodes_path = output_dir / "nodes.jsonl"
    edges_path = output_dir / "edges.jsonl"
    benchmark_path = output_dir / "benchmark.full.jsonl"
    stats_path = output_dir / "stats.json"
    full_config_path = output_dir / "experiment.full.yaml"

    _write_jsonl(chunks_path, chunks)
    _write_jsonl(nodes_path, nodes)
    _write_jsonl(edges_path, edges)
    _write_jsonl(benchmark_path, benchmark_rows)
    _write_yaml(full_config_path, _experiment_config(benchmark_path.name))

    sample_benchmark_path: Path | None = None
    sample_config_path: Path | None = None
    extra_samples_written: list[dict[str, str | int]] = []
    sample_sizes = [size for size in [args.sample_queries, *args.extra_samples] if size and size > 0]
    sample_sizes = list(dict.fromkeys(sample_sizes))
    if sample_sizes:
        primary_size = sample_sizes[0]
        sample_benchmark_path, sample_config_path = _write_sample_bundle(output_dir, benchmark_rows, primary_size)
        for size in sample_sizes[1:]:
            benchmark_slice_path, config_slice_path = _write_sample_bundle(output_dir, benchmark_rows, size)
            extra_samples_written.append(
                {
                    "size": size,
                    "benchmark": str(benchmark_slice_path),
                    "config": str(config_slice_path),
                }
            )

    stats = {
        "dataset_key": dataset_key,
        "split": split,
        "queries_loaded": len(query_rows),
        "corpus_loaded": len(corpus_rows),
        "qrels_loaded": len(qrel_rows),
        "benchmark_queries_written": len(benchmark_rows),
        "chunks_written": len(chunks),
        "nodes_written": len(nodes),
        "edges_written": len(edges),
        "document_nodes": sum(1 for node in nodes if node["node_type"] == "LegalDocument"),
        "article_nodes": sum(1 for node in nodes if node["node_type"] == "Article"),
        "related_document_edges": int(graph_stats.get("related_document_edges") or 0),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "dataset_key": dataset_key,
                "output_dir": str(output_dir),
                "chunks": str(chunks_path),
                "nodes": str(nodes_path),
                "edges": str(edges_path),
                "benchmark": str(benchmark_path),
                "experiment_config": str(full_config_path),
                "sample_benchmark": None if sample_benchmark_path is None else str(sample_benchmark_path),
                "sample_config": None if sample_config_path is None else str(sample_config_path),
                "extra_samples": extra_samples_written,
                "stats": stats,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
