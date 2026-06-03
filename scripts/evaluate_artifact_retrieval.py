from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import yaml
from tqdm.auto import tqdm


sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_rag_engine.artifact_retriever import ArtifactGraphRetriever
from evaluation.retrieval_metrics import hit_at_k, mean, ndcg_at_k, recall_at_k, reciprocal_rank_at_k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate artifact retrieval pipelines from YAML config.")
    parser.add_argument("--config", required=True, help="YAML config path.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _resolve_from_config(config_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (config_path.parent / candidate).resolve()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _identifier_list(result_rows: list[dict[str, Any]], identifier: str) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for row in result_rows:
        value = str(row.get(identifier) or "")
        if not value or value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, leaderboard: list[dict[str, Any]]) -> None:
    lines = [
        "# Artifact Retrieval Evaluation Summary",
        "",
        "| pipeline | recall@1 | recall@5 | recall@10 | hit@5 | mrr@10 | ndcg@10 | latency_ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in leaderboard:
        lines.append(
            f"| {row['pipeline']} | {row['recall@1']:.4f} | {row['recall@5']:.4f} | {row['recall@10']:.4f} | "
            f"{row['hit@5']:.4f} | {row['mrr@10']:.4f} | {row['ndcg@10']:.4f} | {row['latency_ms']:.2f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_pipeline(
    retriever: ArtifactGraphRetriever,
    benchmark_rows: list[dict[str, Any]],
    pipeline_cfg: dict[str, Any],
    *,
    show_progress: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    per_sample: list[dict[str, Any]] = []

    iterator = tqdm(
        benchmark_rows,
        desc=f"[retrieval] {pipeline_cfg['name']}",
        unit="query",
        leave=False,
        disable=not show_progress,
    )
    for sample in iterator:
        query = str(sample["query"])
        identifier = str(sample.get("target_identifier", "doc_id"))
        relevant = {str(item) for item in sample.get("relevant_ids", [])}
        expected_related = {str(item) for item in sample.get("expected_related_doc_ids", [])}
        filters = sample.get("filters") or {}

        start = time.perf_counter()
        result = retriever.retrieve(
            query,
            top_k=int(pipeline_cfg.get("top_k", 10)),
            retrieval_mode=str(pipeline_cfg.get("retrieval_mode", "bm25")),
            use_graph=bool(pipeline_cfg.get("use_graph", False)),
            graph_hops=int(pipeline_cfg.get("graph_hops", 1)),
            graph_limit=int(pipeline_cfg.get("graph_limit", 10)),
            graph_profile=str(pipeline_cfg.get("graph_profile", "balanced")),
            rerank=bool(pipeline_cfg.get("rerank", False)),
            rerank_depth=int(pipeline_cfg.get("rerank_depth", 20)),
            filters={
                "field": filters.get("field"),
                "doc_type": filters.get("doc_type"),
                "status": filters.get("status"),
                "agency": filters.get("agency"),
            },
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        retrieved_ids = _identifier_list(result["results"], identifier)
        graph_expansion_doc_ids = {
            str(expansion["target_node_id"])
            for expansion in result.get("graph_expansions", [])
            if expansion.get("target_node_type") == "LegalDocument"
        }
        relation_hit = 0.0
        if expected_related:
            relation_hit = 1.0 if (expected_related & graph_expansion_doc_ids) else 0.0

        row = {
            "pipeline": pipeline_cfg["name"],
            "query_id": sample.get("query_id"),
            "query": query,
            "target_identifier": identifier,
            "relevant_ids": sorted(relevant),
            "retrieved_ids": retrieved_ids,
            "recall@1": recall_at_k(retrieved_ids, relevant, 1),
            "recall@5": recall_at_k(retrieved_ids, relevant, 5),
            "recall@10": recall_at_k(retrieved_ids, relevant, 10),
            "hit@5": hit_at_k(retrieved_ids, relevant, 5),
            "mrr@10": reciprocal_rank_at_k(retrieved_ids, relevant, 10),
            "ndcg@10": ndcg_at_k(retrieved_ids, relevant, 10),
            "relation_hit@k": relation_hit,
            "latency_ms": latency_ms,
            "graph_expansion_count": len(result.get("graph_expansions", [])),
            "graph_expansion_doc_ids": sorted(graph_expansion_doc_ids),
        }
        per_sample.append(row)

    leaderboard_row = {
        "pipeline": pipeline_cfg["name"],
        "recall@1": mean(row["recall@1"] for row in per_sample),
        "recall@5": mean(row["recall@5"] for row in per_sample),
        "recall@10": mean(row["recall@10"] for row in per_sample),
        "hit@5": mean(row["hit@5"] for row in per_sample),
        "mrr@10": mean(row["mrr@10"] for row in per_sample),
        "ndcg@10": mean(row["ndcg@10"] for row in per_sample),
        "relation_hit@k": mean(row["relation_hit@k"] for row in per_sample),
        "latency_ms": mean(row["latency_ms"] for row in per_sample),
        "samples": len(per_sample),
    }
    return per_sample, leaderboard_row


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = _load_yaml(config_path)

    artifacts = config["artifacts"]
    benchmark_rows = _load_jsonl(_resolve_from_config(config_path, str(config["benchmark"])))
    output_dir = _resolve_from_config(config_path, str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    retriever = ArtifactGraphRetriever(
        chunks_path=str(_resolve_from_config(config_path, str(artifacts["chunks"]))),
        nodes_path=str(_resolve_from_config(config_path, str(artifacts["nodes"]))),
        edges_path=str(_resolve_from_config(config_path, str(artifacts["edges"]))),
        dense_index_path=(
            str(_resolve_from_config(config_path, str(artifacts["dense_index"])))
            if artifacts.get("dense_index")
            else None
        ),
    )

    leaderboard_rows: list[dict[str, Any]] = []
    pipeline_iter = tqdm(
        config["pipelines"],
        desc="Retrieval pipelines",
        unit="pipeline",
        disable=args.no_progress,
    )
    for pipeline_cfg in pipeline_iter:
        per_sample, leaderboard = evaluate_pipeline(
            retriever,
            benchmark_rows,
            pipeline_cfg,
            show_progress=not args.no_progress,
        )
        _write_jsonl(output_dir / f"{pipeline_cfg['name']}.jsonl", per_sample)
        leaderboard_rows.append(leaderboard)

    leaderboard_rows.sort(key=lambda row: (row["recall@5"], row["mrr@10"], -row["latency_ms"]), reverse=True)
    _write_csv(output_dir / "leaderboard.csv", leaderboard_rows)
    _write_markdown(output_dir / "summary.md", leaderboard_rows)

    print(
        json.dumps(
            {
                "config": str(config_path.resolve()),
                "benchmark_size": len(benchmark_rows),
                "output_dir": str(output_dir.resolve()),
                "leaderboard": leaderboard_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
