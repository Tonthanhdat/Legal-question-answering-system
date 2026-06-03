from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export targeted candidate document pairs for selective MoE edge extraction."
    )
    parser.add_argument("--failure-json", required=True, help="Failure analysis JSON path.")
    parser.add_argument(
        "--mode",
        default="high_expansion_no_gain",
        choices=["high_expansion_no_gain", "top_challenger_losses", "top_challenger_wins"],
        help="Which bucket from the failure analysis to export.",
    )
    parser.add_argument("--top-n", type=int, default=50, help="Maximum rows from the selected bucket.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _doc_code(identifier: str) -> str:
    return str(identifier).split("+", 1)[0].strip()


def _first_nonrelevant_doc(retrieved_ids: list[str], relevant_doc_codes: set[str]) -> str:
    for identifier in retrieved_ids:
        code = _doc_code(identifier)
        if code and code not in relevant_doc_codes:
            return code
    return ""


def _build_rows(payload: dict[str, Any], mode: str, top_n: int) -> list[dict[str, Any]]:
    source_rows = list(payload.get(mode) or [])[:top_n]
    rows: list[dict[str, Any]] = []
    for item in source_rows:
        relevant_ids = [str(value) for value in item.get("relevant_ids") or []]
        relevant_doc_codes = {_doc_code(value) for value in relevant_ids if _doc_code(value)}
        challenger_retrieved = [str(value) for value in item.get("challenger_retrieved_ids") or []]
        baseline_retrieved = [str(value) for value in item.get("baseline_retrieved_ids") or []]
        rows.append(
            {
                "query_id": str(item.get("query_id") or ""),
                "query": str(item.get("query") or ""),
                "mode": mode,
                "delta_mrr@10": float(item.get("delta_mrr@10") or 0.0),
                "delta_recall@5": float(item.get("delta_recall@5") or 0.0),
                "delta_top_citation_hit": float(item.get("delta_top_citation_hit") or 0.0),
                "challenger_graph_expansion_count": float(item.get("challenger_graph_expansion_count") or 0.0),
                "relevant_doc_codes": ";".join(sorted(relevant_doc_codes)),
                "challenger_top_doc": _doc_code(challenger_retrieved[0]) if challenger_retrieved else "",
                "baseline_top_doc": _doc_code(baseline_retrieved[0]) if baseline_retrieved else "",
                "challenger_first_nonrelevant_doc": _first_nonrelevant_doc(challenger_retrieved, relevant_doc_codes),
                "baseline_first_nonrelevant_doc": _first_nonrelevant_doc(baseline_retrieved, relevant_doc_codes),
            }
        )
    return rows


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


def main() -> int:
    args = parse_args()
    payload = _load_json(Path(args.failure_json).resolve())
    rows = _build_rows(payload, args.mode, args.top_n)
    _write_csv(Path(args.output).resolve(), rows)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "rows_exported": len(rows),
                "output": str(Path(args.output).resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
