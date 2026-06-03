from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import yaml


sys.stdout.reconfigure(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge retrieval and answer evaluation outputs into one benchmark report."
    )
    parser.add_argument("--config", required=True, help="Experiment YAML config path.")
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _resolve_from_config(config_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (config_path.parent / candidate).resolve()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float_value(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return 0.0
    return float(value)


def _int_value(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        return 0
    return int(float(value))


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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def _pipeline_table_row(row: dict[str, Any]) -> str:
    return (
        f"| {row['pipeline']} | {row['retrieval_recall@5']:.4f} | {row['retrieval_mrr@10']:.4f} | "
        f"{row['retrieval_ndcg@10']:.4f} | {row['answer_citation_recall@5']:.4f} | "
        f"{row['answer_top_citation_hit']:.4f} | {row['answer_graph_used_rate']:.4f} | "
        f"{row['retrieval_latency_ms']:.2f} |"
    )


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    benchmark = payload["benchmark"]
    best = payload["best"]
    merged_rows = payload["pipelines"]
    lines = [
        "# Artifact Benchmark Report",
        "",
        "## Benchmark",
        "",
        f"- dataset: `{benchmark['dataset_key']}`",
        f"- config: `{benchmark['config_name']}`",
        f"- queries: `{benchmark['benchmark_size']}`",
        f"- benchmark file: `{benchmark['benchmark_path']}`",
        "",
        "## Best Pipelines",
        "",
        f"- retrieval by `recall@5`: `{best['retrieval_by_recall@5']['pipeline']}` = {_format_metric(best['retrieval_by_recall@5']['recall@5'])}",
        f"- retrieval by `mrr@10`: `{best['retrieval_by_mrr@10']['pipeline']}` = {_format_metric(best['retrieval_by_mrr@10']['mrr@10'])}",
        f"- answer by `citation_recall@5`: `{best['answer_by_citation_recall@5']['pipeline']}` = {_format_metric(best['answer_by_citation_recall@5']['citation_recall@5'])}",
        f"- answer by `top_citation_hit`: `{best['answer_by_top_citation_hit']['pipeline']}` = {_format_metric(best['answer_by_top_citation_hit']['top_citation_hit'])}",
        "",
        "## Unified Leaderboard",
        "",
        "| pipeline | retrieval_recall@5 | retrieval_mrr@10 | retrieval_ndcg@10 | answer_citation_recall@5 | answer_top_citation_hit | answer_graph_used_rate | retrieval_latency_ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in merged_rows:
        lines.append(_pipeline_table_row(row))
    lines.extend(
        [
            "",
            "## Output Artifacts",
            "",
            f"- retrieval summary: `{payload['artifacts']['retrieval_summary']}`",
            f"- answer summary: `{payload['artifacts']['answer_summary']}`",
            f"- unified csv: `{payload['artifacts']['combined_csv']}`",
            f"- unified json: `{payload['artifacts']['combined_json']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = _load_yaml(config_path)

    benchmark_path = _resolve_from_config(config_path, str(config["benchmark"]))
    output_dir = _resolve_from_config(config_path, str(config["output_dir"]))
    answer_output_dir_value = str(config.get("answer_output_dir") or str(config["output_dir"]) + "_answers")
    answer_output_dir = _resolve_from_config(config_path, answer_output_dir_value)
    report_dir = _resolve_from_config(
        config_path,
        str(config.get("report_output_dir") or str(config["output_dir"]) + "_report"),
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    retrieval_rows = _read_csv(output_dir / "leaderboard.csv")
    answer_rows = _read_csv(answer_output_dir / "leaderboard.csv")
    retrieval_by_name = {row["pipeline"]: row for row in retrieval_rows}
    answer_by_name = {row["pipeline"]: row for row in answer_rows}

    merged_rows: list[dict[str, Any]] = []
    for pipeline_cfg in config["pipelines"]:
        name = str(pipeline_cfg["name"])
        retrieval = retrieval_by_name.get(name, {})
        answer = answer_by_name.get(name, {})
        merged_rows.append(
            {
                "pipeline": name,
                "retrieval_mode": str(pipeline_cfg.get("retrieval_mode", "bm25")),
                "use_graph": bool(pipeline_cfg.get("use_graph", False)),
                "graph_profile": str(pipeline_cfg.get("graph_profile", "none"))
                if pipeline_cfg.get("use_graph", False)
                else "none",
                "rerank": bool(pipeline_cfg.get("rerank", False)),
                "retrieval_recall@5": _float_value(retrieval, "recall@5"),
                "retrieval_mrr@10": _float_value(retrieval, "mrr@10"),
                "retrieval_ndcg@10": _float_value(retrieval, "ndcg@10"),
                "retrieval_relation_hit@k": _float_value(retrieval, "relation_hit@k"),
                "retrieval_latency_ms": _float_value(retrieval, "latency_ms"),
                "answer_nonempty_rate": _float_value(answer, "answer_nonempty_rate"),
                "answer_citation_presence_rate": _float_value(answer, "citation_presence_rate"),
                "answer_citation_recall@5": _float_value(answer, "citation_recall@5"),
                "answer_top_citation_hit": _float_value(answer, "top_citation_hit"),
                "answer_graph_used_rate": _float_value(answer, "graph_used_rate"),
                "answer_avg_graph_expansions": _float_value(answer, "avg_graph_expansions"),
                "samples": max(_int_value(retrieval, "samples"), _int_value(answer, "samples")),
            }
        )

    merged_rows.sort(
        key=lambda row: (
            row["answer_citation_recall@5"],
            row["retrieval_recall@5"],
            row["answer_top_citation_hit"],
            row["retrieval_mrr@10"],
        ),
        reverse=True,
    )

    best_retrieval_by_recall = max(retrieval_rows, key=lambda row: _float_value(row, "recall@5")) if retrieval_rows else {}
    best_retrieval_by_mrr = max(retrieval_rows, key=lambda row: _float_value(row, "mrr@10")) if retrieval_rows else {}
    best_answer_by_citation = max(answer_rows, key=lambda row: _float_value(row, "citation_recall@5")) if answer_rows else {}
    best_answer_by_top_hit = max(answer_rows, key=lambda row: _float_value(row, "top_citation_hit")) if answer_rows else {}

    payload = {
        "benchmark": {
            "dataset_key": config_path.parent.name,
            "config_name": config_path.name,
            "benchmark_size": sum(1 for line in benchmark_path.read_text(encoding="utf-8").splitlines() if line.strip()),
            "benchmark_path": str(benchmark_path.resolve()),
        },
        "best": {
            "retrieval_by_recall@5": {
                "pipeline": best_retrieval_by_recall.get("pipeline", ""),
                "recall@5": _float_value(best_retrieval_by_recall, "recall@5"),
            },
            "retrieval_by_mrr@10": {
                "pipeline": best_retrieval_by_mrr.get("pipeline", ""),
                "mrr@10": _float_value(best_retrieval_by_mrr, "mrr@10"),
            },
            "answer_by_citation_recall@5": {
                "pipeline": best_answer_by_citation.get("pipeline", ""),
                "citation_recall@5": _float_value(best_answer_by_citation, "citation_recall@5"),
            },
            "answer_by_top_citation_hit": {
                "pipeline": best_answer_by_top_hit.get("pipeline", ""),
                "top_citation_hit": _float_value(best_answer_by_top_hit, "top_citation_hit"),
            },
        },
        "pipelines": merged_rows,
        "artifacts": {
            "retrieval_summary": str((output_dir / "summary.md").resolve()),
            "answer_summary": str((answer_output_dir / "summary.md").resolve()),
            "combined_csv": str((report_dir / "combined_leaderboard.csv").resolve()),
            "combined_json": str((report_dir / "report.json").resolve()),
        },
    }

    _write_csv(report_dir / "combined_leaderboard.csv", merged_rows)
    _write_json(report_dir / "report.json", payload)
    _write_markdown(report_dir / "report.md", payload)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
