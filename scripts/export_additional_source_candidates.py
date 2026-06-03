from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


CORE_SOURCE_PRIORITY: dict[str, dict[str, Any]] = {
    "occupational_safety_and_hygiene_law": {
        "exact_codes": {"84/2015/QH13"},
        "title_keywords": (
            "an toàn, vệ sinh lao động",
            "an toan, ve sinh lao dong",
        ),
        "preferred_doc_types": {"Luật", "Bộ luật"},
    },
}


def candidate_priority(row: dict[str, Any], *, source_hint: str) -> tuple[int, int]:
    config = CORE_SOURCE_PRIORITY.get(source_hint, {})
    code = str(row.get("code") or "")
    title = str(row.get("title") or "").lower()
    doc_type = str(row.get("doc_type") or "")

    score = 0
    if code in set(config.get("exact_codes", set())):
        score += 1000
    if any(keyword in title for keyword in config.get("title_keywords", ())):
        score += 200
    if doc_type in set(config.get("preferred_doc_types", set())):
        score += 100

    return score, int(row.get("score") or 0)


def select_candidates(
    registry: dict[str, Any],
    discovery_report: dict[str, Any],
    *,
    source_hint: str,
    top_n: int,
) -> list[dict[str, Any]]:
    groups = {
        str(group.get("hint")): group
        for group in registry.get("groups", [])
    }
    target_group = groups.get(source_hint)
    if not target_group:
        return []

    allowed_buckets = set(str(value) for value in target_group.get("suggested_buckets", []))
    title_keywords = [str(value) for value in target_group.get("suggested_title_keywords", [])]

    selected: list[dict[str, Any]] = []
    for row in discovery_report.get("top_candidates", []):
        bucket = str(row.get("predicted_bucket") or "")
        title = str(row.get("title") or "").lower()
        reasons = [str(item) for item in row.get("reasons", [])]

        if allowed_buckets and bucket in allowed_buckets:
            matched = True
        else:
            matched = any(keyword in title for keyword in title_keywords)

        if not matched:
            continue

        selected.append(
            {
                "source_hint": source_hint,
                "code": row.get("code"),
                "title": row.get("title"),
                "doc_type": row.get("doc_type"),
                "issued_date": row.get("issued_date"),
                "authority": row.get("authority"),
                "sector": row.get("sector"),
                "field": row.get("field"),
                "url": row.get("url"),
                "predicted_bucket": bucket,
                "score": row.get("score"),
                "reasons": reasons,
            }
        )

    selected.sort(
        key=lambda row: (
            -candidate_priority(row, source_hint=source_hint)[0],
            -candidate_priority(row, source_hint=source_hint)[1],
            str(row.get("code") or ""),
        )
    )
    return selected[:top_n]


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_hint",
        "code",
        "title",
        "doc_type",
        "issued_date",
        "authority",
        "sector",
        "field",
        "url",
        "predicted_bucket",
        "score",
        "reasons",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            normalized = dict(row)
            normalized["reasons"] = "; ".join(str(value) for value in row.get("reasons", []))
            writer.writerow(normalized)


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export prioritized candidate documents for a missing legal-source group."
    )
    parser.add_argument(
        "--registry-json",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "additional_legal_source_registry.json"),
        help="Path to additional legal source registry JSON",
    )
    parser.add_argument(
        "--discovery-report",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "labor_domain_candidates_report.json"),
        help="Path to discovery JSON report",
    )
    parser.add_argument(
        "--source-hint",
        default="occupational_safety_and_hygiene_law",
        help="Source hint to export candidates for",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=25,
        help="Maximum number of candidate documents to export",
    )
    parser.add_argument(
        "--output-json",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "additional_legal_source_candidates.json"),
        help="Path to prioritized candidate JSON",
    )
    parser.add_argument(
        "--output-csv",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "additional_legal_source_candidates.csv"),
        help="Path to prioritized candidate CSV",
    )
    return parser


def main() -> None:
    args = build_cli().parse_args()
    registry = load_json(Path(args.registry_json))
    discovery_report = load_json(Path(args.discovery_report))
    rows = select_candidates(
        registry,
        discovery_report,
        source_hint=args.source_hint,
        top_n=args.top_n,
    )

    output_json = Path(args.output_json)
    output_csv = Path(args.output_csv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(rows, output_csv)

    print(
        json.dumps(
            {
                "source_hint": args.source_hint,
                "candidate_count": len(rows),
                "output_json": str(output_json),
                "output_csv": str(output_csv),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
