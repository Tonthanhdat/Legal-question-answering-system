from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two artifact benchmark pipelines and highlight graph wins/losses."
    )
    parser.add_argument("--dataset-dir", required=True, help="Artifact benchmark dataset directory.")
    parser.add_argument(
        "--retrieval-dir",
        default="evaluation",
        help="Retrieval evaluation directory name relative to dataset dir.",
    )
    parser.add_argument(
        "--answer-dir",
        default="evaluation_answers",
        help="Answer evaluation directory name relative to dataset dir.",
    )
    parser.add_argument("--baseline", required=True, help="Baseline pipeline name.")
    parser.add_argument("--challenger", required=True, help="Challenger pipeline name.")
    parser.add_argument("--top-n", type=int, default=20, help="Number of top examples per bucket.")
    parser.add_argument(
        "--output-dir",
        default="failure_analysis",
        help="Output directory name relative to dataset dir.",
    )
    return parser.parse_args()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _index_by_query_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["query_id"]): row for row in rows}


def _safe_float(row: dict[str, Any], key: str) -> float:
    value = row.get(key, 0.0)
    return float(value or 0.0)


def _compare_rows(
    base_retrieval: dict[str, Any],
    challenger_retrieval: dict[str, Any],
    base_answer: dict[str, Any],
    challenger_answer: dict[str, Any],
) -> dict[str, Any]:
    return {
        "query_id": str(base_retrieval["query_id"]),
        "query": str(base_retrieval.get("query") or challenger_retrieval.get("query") or ""),
        "base_mrr@10": _safe_float(base_retrieval, "mrr@10"),
        "challenger_mrr@10": _safe_float(challenger_retrieval, "mrr@10"),
        "delta_mrr@10": _safe_float(challenger_retrieval, "mrr@10") - _safe_float(base_retrieval, "mrr@10"),
        "base_recall@5": _safe_float(base_retrieval, "recall@5"),
        "challenger_recall@5": _safe_float(challenger_retrieval, "recall@5"),
        "delta_recall@5": _safe_float(challenger_retrieval, "recall@5") - _safe_float(base_retrieval, "recall@5"),
        "base_top_citation_hit": _safe_float(base_answer, "top_citation_hit"),
        "challenger_top_citation_hit": _safe_float(challenger_answer, "top_citation_hit"),
        "delta_top_citation_hit": _safe_float(challenger_answer, "top_citation_hit") - _safe_float(base_answer, "top_citation_hit"),
        "challenger_graph_used": _safe_float(challenger_answer, "graph_used"),
        "challenger_graph_expansion_count": _safe_float(challenger_answer, "graph_expansion_count"),
        "relevant_ids": list(base_retrieval.get("relevant_ids") or []),
        "baseline_retrieved_ids": list(base_retrieval.get("retrieved_ids") or []),
        "challenger_retrieved_ids": list(challenger_retrieval.get("retrieved_ids") or []),
        "baseline_citation_ids": list(base_answer.get("citation_ids") or []),
        "challenger_citation_ids": list(challenger_answer.get("citation_ids") or []),
    }


def _top_rows(rows: list[dict[str, Any]], key: str, limit: int, *, reverse: bool = True) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: float(row.get(key, 0.0)), reverse=reverse)[:limit]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _format_example(row: dict[str, Any]) -> list[str]:
    return [
        f"- query_id: `{row['query_id']}`",
        f"  query: {row['query']}",
        f"  delta_mrr@10: {row['delta_mrr@10']:.4f}",
        f"  delta_recall@5: {row['delta_recall@5']:.4f}",
        f"  delta_top_citation_hit: {row['delta_top_citation_hit']:.4f}",
        f"  challenger_graph_expansion_count: {row['challenger_graph_expansion_count']:.2f}",
    ]


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload["summary"]
    lines = [
        "# Artifact Failure Analysis",
        "",
        "## Setup",
        "",
        f"- dataset_dir: `{payload['dataset_dir']}`",
        f"- baseline: `{payload['baseline']}`",
        f"- challenger: `{payload['challenger']}`",
        f"- compared_queries: `{summary['compared_queries']}`",
        "",
        "## Summary",
        "",
        f"- challenger better on `mrr@10`: `{summary['challenger_better_mrr_count']}`",
        f"- baseline better on `mrr@10`: `{summary['baseline_better_mrr_count']}`",
        f"- ties on `mrr@10`: `{summary['mrr_tie_count']}`",
        f"- challenger better on `top_citation_hit`: `{summary['challenger_better_top_hit_count']}`",
        f"- baseline better on `top_citation_hit`: `{summary['baseline_better_top_hit_count']}`",
        f"- challenger avg graph expansions: `{summary['challenger_avg_graph_expansions']:.4f}`",
        "",
        "## Biggest Challenger Wins",
        "",
    ]
    for row in payload["top_challenger_wins"]:
        lines.extend(_format_example(row))
    lines.extend(["", "## Biggest Challenger Losses", ""])
    for row in payload["top_challenger_losses"]:
        lines.extend(_format_example(row))
    lines.extend(["", "## High Expansion, No Gain Cases", ""])
    for row in payload["high_expansion_no_gain"]:
        lines.extend(_format_example(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    retrieval_dir = dataset_dir / args.retrieval_dir
    answer_dir = dataset_dir / args.answer_dir
    output_dir = dataset_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    base_retrieval_rows = _load_jsonl(retrieval_dir / f"{args.baseline}.jsonl")
    challenger_retrieval_rows = _load_jsonl(retrieval_dir / f"{args.challenger}.jsonl")
    base_answer_rows = _load_jsonl(answer_dir / f"{args.baseline}.jsonl")
    challenger_answer_rows = _load_jsonl(answer_dir / f"{args.challenger}.jsonl")

    base_retrieval_by_id = _index_by_query_id(base_retrieval_rows)
    challenger_retrieval_by_id = _index_by_query_id(challenger_retrieval_rows)
    base_answer_by_id = _index_by_query_id(base_answer_rows)
    challenger_answer_by_id = _index_by_query_id(challenger_answer_rows)

    query_ids = sorted(
        set(base_retrieval_by_id)
        & set(challenger_retrieval_by_id)
        & set(base_answer_by_id)
        & set(challenger_answer_by_id)
    )

    comparisons = [
        _compare_rows(
            base_retrieval_by_id[query_id],
            challenger_retrieval_by_id[query_id],
            base_answer_by_id[query_id],
            challenger_answer_by_id[query_id],
        )
        for query_id in query_ids
    ]

    challenger_wins = [row for row in comparisons if row["delta_mrr@10"] > 0]
    challenger_losses = [row for row in comparisons if row["delta_mrr@10"] < 0]
    mrr_ties = [row for row in comparisons if row["delta_mrr@10"] == 0]
    challenger_top_hit_wins = [row for row in comparisons if row["delta_top_citation_hit"] > 0]
    baseline_top_hit_wins = [row for row in comparisons if row["delta_top_citation_hit"] < 0]
    high_expansion_no_gain = [
        row
        for row in comparisons
        if row["challenger_graph_expansion_count"] >= 10 and row["delta_mrr@10"] <= 0 and row["delta_top_citation_hit"] <= 0
    ]

    payload = {
        "dataset_dir": str(dataset_dir),
        "baseline": args.baseline,
        "challenger": args.challenger,
        "summary": {
            "compared_queries": len(comparisons),
            "challenger_better_mrr_count": len(challenger_wins),
            "baseline_better_mrr_count": len(challenger_losses),
            "mrr_tie_count": len(mrr_ties),
            "challenger_better_top_hit_count": len(challenger_top_hit_wins),
            "baseline_better_top_hit_count": len(baseline_top_hit_wins),
            "challenger_avg_graph_expansions": sum(row["challenger_graph_expansion_count"] for row in comparisons)
            / max(len(comparisons), 1),
        },
        "top_challenger_wins": _top_rows(challenger_wins, "delta_mrr@10", args.top_n, reverse=True),
        "top_challenger_losses": _top_rows(challenger_losses, "delta_mrr@10", args.top_n, reverse=False),
        "high_expansion_no_gain": _top_rows(high_expansion_no_gain, "challenger_graph_expansion_count", args.top_n, reverse=True),
    }

    stem = f"{args.challenger}_vs_{args.baseline}"
    _write_json(output_dir / f"{stem}.json", payload)
    _write_markdown(output_dir / f"{stem}.md", payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
