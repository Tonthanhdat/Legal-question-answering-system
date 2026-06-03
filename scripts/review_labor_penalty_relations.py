from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_relations(relations: list[dict[str, Any]]) -> dict[str, Any]:
    review_required = [row for row in relations if row.get("review_required")]
    out_of_scope = [
        row
        for row in relations
        if "out_of_scope_labor_code_mapping" in (row.get("match_reasons") or [])
    ]
    needs_additional_source = [
        row
        for row in relations
        if row.get("needs_additional_legal_source")
        or (
            not row.get("target_doc_id")
            and any(
                str(reason).startswith("needs_additional_legal_source:")
                for reason in (row.get("match_reasons") or [])
            )
        )
    ]

    review_by_article: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in review_required:
        review_by_article[str(row.get("source_article_id") or "UNKNOWN")].append(row)

    additional_source_reason_counts = Counter(
        str(reason)
        for row in needs_additional_source
        for reason in (row.get("match_reasons") or [])
        if str(reason).startswith("needs_additional_legal_source:")
    )

    return {
        "total_relations": len(relations),
        "confidence_counts": Counter(str(row.get("confidence") or "unknown") for row in relations),
        "review_required_count": len(review_required),
        "out_of_scope_count": len(out_of_scope),
        "needs_additional_source_count": len(needs_additional_source),
        "additional_source_reason_counts": additional_source_reason_counts,
        "review_by_article": review_by_article,
    }


def build_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Labor Penalty Review Report")
    lines.append("")
    lines.append("## Snapshot")
    lines.append(f"- Total relations: `{summary['total_relations']}`")
    confidence = summary["confidence_counts"]
    lines.append(
        "- Confidence counts: "
        f"`high={confidence.get('high', 0)}` "
        f"`medium={confidence.get('medium', 0)}` "
        f"`low={confidence.get('low', 0)}`"
    )
    lines.append(f"- Review required: `{summary['review_required_count']}`")
    lines.append(f"- Out of scope (not queued for review): `{summary['out_of_scope_count']}`")
    lines.append(f"- Needs additional legal source: `{summary['needs_additional_source_count']}`")
    additional_source_reasons = summary["additional_source_reason_counts"]
    if additional_source_reasons:
        lines.append(
            "- Additional source groups: "
            + ", ".join(
                f"`{reason}`={count}" for reason, count in sorted(additional_source_reasons.items())
            )
        )
    lines.append("")

    lines.append("## Review Required Groups")
    if not summary["review_by_article"]:
        lines.append("- No `review_required` relations.")
        return "\n".join(lines) + "\n"

    for source_article_id, rows in sorted(
        summary["review_by_article"].items(),
        key=lambda item: (-len(item[1]), item[0]),
    ):
        first = rows[0]
        article_number = first.get("source_article_number") or "?"
        article_title = first.get("source_article_title") or "(missing title)"
        lines.append(
            f"### Article {article_number} - {article_title} (`{source_article_id}`)"
        )
        lines.append(f"- Review items: `{len(rows)}`")
        reason_counter = Counter(
            ",".join(row.get("match_reasons") or ["(none)"]) for row in rows
        )
        lines.append(
            "- Reason counts: "
            + ", ".join(f"`{reason}`={count}" for reason, count in reason_counter.items())
        )
        for row in rows[:10]:
            evidence = str(row.get("evidence_text") or "").strip().replace("\n", " ")
            if len(evidence) > 260:
                evidence = evidence[:257].rstrip() + "..."
            reasons = ", ".join(row.get("match_reasons") or ["(none)"])
            lines.append(
                f"- `{row.get('source_rule_id')}` reasons=`{reasons}` sample=`{evidence}`"
            )
        if len(rows) > 10:
            lines.append(f"- ... `{len(rows) - 10}` more items")
        lines.append("")

    return "\n".join(lines) + "\n"


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review low/review-required labor penalty relations.")
    parser.add_argument(
        "--input-json",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "labor_penalty_relations.json"),
        help="Path to labor_penalty_relations.json",
    )
    parser.add_argument(
        "--output-md",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "labor_penalty_review_report.md"),
        help="Path to generated markdown report",
    )
    return parser


def main() -> None:
    args = build_cli().parse_args()
    input_path = Path(args.input_json)
    output_path = Path(args.output_md)

    payload = load_payload(input_path)
    summary = summarize_relations(payload.get("relations", []))
    markdown = build_markdown(payload, summary)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print(json.dumps({
        "input_json": str(input_path),
        "output_md": str(output_path),
        "review_required_count": summary["review_required_count"],
        "out_of_scope_count": summary["out_of_scope_count"],
        "needs_additional_source_count": summary["needs_additional_source_count"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
