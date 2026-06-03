from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import yaml
from tqdm.auto import tqdm

sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_rag_engine.artifact_answer import ArtifactGraphRAG
from evaluation.retrieval_metrics import mean, recall_at_k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate grounded answers over artifact benchmarks from YAML config.")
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
        "# Artifact Answer Evaluation Summary",
        "",
        "| pipeline | answer_nonempty_rate | citation_presence_rate | citation_recall@5 | top_citation_hit | graph_used_rate | avg_citations | avg_graph_expansions | synthesis_success_rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in leaderboard:
        lines.append(
            f"| {row['pipeline']} | {row['answer_nonempty_rate']:.4f} | {row['citation_presence_rate']:.4f} | "
            f"{row['citation_recall@5']:.4f} | {row['top_citation_hit']:.4f} | {row['graph_used_rate']:.4f} | "
            f"{row['avg_citations']:.2f} | {row['avg_graph_expansions']:.2f} | {row['synthesis_success_rate']:.4f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _citation_ids(citations: list[dict[str, Any]], identifier: str, *, top_k: int = 5) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for citation in citations[:top_k]:
        value = str(citation.get(identifier) or "")
        if not value or value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values


def evaluate_pipeline(
    engine: ArtifactGraphRAG,
    benchmark_rows: list[dict[str, Any]],
    pipeline_cfg: dict[str, Any],
    *,
    show_progress: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    per_sample: list[dict[str, Any]] = []

    iterator = tqdm(
        benchmark_rows,
        desc=f"[answers] {pipeline_cfg['name']}",
        unit="query",
        leave=False,
        disable=not show_progress,
    )
    for sample in iterator:
        query = str(sample["query"])
        identifier = str(sample.get("target_identifier", "doc_id"))
        relevant = {str(item) for item in sample.get("relevant_ids", [])}

        answer = engine.answer(
            query,
            top_k=int(pipeline_cfg.get("top_k", 5)),
            retrieval_mode=str(pipeline_cfg.get("retrieval_mode", "bm25")),
            use_graph=bool(pipeline_cfg.get("use_graph", False)),
            graph_hops=int(pipeline_cfg.get("graph_hops", 1)),
            graph_limit=int(pipeline_cfg.get("graph_limit", 10)),
            graph_profile=str(pipeline_cfg.get("graph_profile", "balanced")),
            rerank=bool(pipeline_cfg.get("rerank", False)),
            rerank_depth=int(pipeline_cfg.get("rerank_depth", 20)),
            synthesize=bool(pipeline_cfg.get("synthesize", False)),
            filters=(sample.get("filters") or None),
        )

        citations = list(answer.citations or [])
        citation_ids = _citation_ids(citations, identifier, top_k=5)
        graph_expansion_count = len((answer.graph_expansion.neighbors if answer.graph_expansion else []) or [])
        synthesis_status = str((answer.synthesis or {}).get("status") or "")

        row = {
            "pipeline": pipeline_cfg["name"],
            "query_id": sample.get("query_id"),
            "query": query,
            "target_identifier": identifier,
            "relevant_ids": sorted(relevant),
            "citation_ids": citation_ids,
            "answer": answer.answer,
            "answer_nonempty": 1.0 if str(answer.answer or "").strip() else 0.0,
            "citation_presence": 1.0 if citations else 0.0,
            "citation_recall@5": recall_at_k(citation_ids, relevant, 5),
            "top_citation_hit": 1.0 if citation_ids and citation_ids[0] in relevant else 0.0,
            "graph_used": 1.0 if graph_expansion_count > 0 else 0.0,
            "citation_count": len(citations),
            "graph_expansion_count": graph_expansion_count,
            "synthesis_success": 1.0 if synthesis_status == "synthesized" else 0.0,
            "synthesis_status": synthesis_status or "disabled",
            "warnings": answer.warnings,
        }
        per_sample.append(row)

    leaderboard = {
        "pipeline": pipeline_cfg["name"],
        "answer_nonempty_rate": mean(row["answer_nonempty"] for row in per_sample),
        "citation_presence_rate": mean(row["citation_presence"] for row in per_sample),
        "citation_recall@5": mean(row["citation_recall@5"] for row in per_sample),
        "top_citation_hit": mean(row["top_citation_hit"] for row in per_sample),
        "graph_used_rate": mean(row["graph_used"] for row in per_sample),
        "avg_citations": mean(row["citation_count"] for row in per_sample),
        "avg_graph_expansions": mean(row["graph_expansion_count"] for row in per_sample),
        "synthesis_success_rate": mean(row["synthesis_success"] for row in per_sample),
        "samples": len(per_sample),
    }
    return per_sample, leaderboard


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = _load_yaml(config_path)
    artifacts = config["artifacts"]
    benchmark_rows = _load_jsonl(_resolve_from_config(config_path, str(config["benchmark"])))

    output_dir_value = str(config.get("answer_output_dir") or str(config["output_dir"]) + "_answers")
    output_dir = _resolve_from_config(config_path, output_dir_value)
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = ArtifactGraphRAG(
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
        desc="Answer pipelines",
        unit="pipeline",
        disable=args.no_progress,
    )
    for pipeline_cfg in pipeline_iter:
        per_sample, leaderboard = evaluate_pipeline(
            engine,
            benchmark_rows,
            pipeline_cfg,
            show_progress=not args.no_progress,
        )
        _write_jsonl(output_dir / f"{pipeline_cfg['name']}.jsonl", per_sample)
        leaderboard_rows.append(leaderboard)

    leaderboard_rows.sort(
        key=lambda row: (
            row["citation_recall@5"],
            row["top_citation_hit"],
            row["citation_presence_rate"],
            row["answer_nonempty_rate"],
        ),
        reverse=True,
    )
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
