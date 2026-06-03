from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SOURCE_HINT_METADATA: dict[str, dict[str, Any]] = {
    "occupational_safety_and_hygiene_law": {
        "label": "Occupational Safety And Hygiene Law",
        "description": (
            "Sanction rules that point beyond the Labor Code core and need additional legal sources "
            "about occupational safety, hygiene, work accidents, and occupational diseases."
        ),
        "suggested_buckets": [
            "occupational_safety",
            "labor_general",
        ],
        "suggested_title_keywords": [
            "an toan, ve sinh lao dong",
            "tai nan lao dong",
            "benh nghe nghiep",
            "kiem dinh ky thuat an toan",
            "quan trac moi truong lao dong",
        ],
        "suggested_search_queries": [
            "luat an toan ve sinh lao dong",
            "tai nan lao dong benh nghe nghiep",
            "an toan ve sinh lao dong nghi dinh thong tu",
        ],
        "suggested_document_families": [
            "Luật An toàn, vệ sinh lao động",
            "Nghị định hướng dẫn về tai nạn lao động, bệnh nghề nghiệp",
            "Thông tư hướng dẫn quan trắc môi trường lao động và kiểm định kỹ thuật an toàn",
        ],
        "admin_follow_up": [
            "Discover candidate documents from the VBPL shards using safety-oriented title keywords.",
            "Export chosen source documents to TXT fixtures and ingest them.",
            "Set lifecycle/version_group metadata if the new source supersedes an older one.",
            "Rerun penalty extraction/import so the sanction articles stop falling into missing-source mode.",
        ],
    },
}


def load_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_additional_source_relations(relations: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    rows: list[tuple[dict[str, Any], str]] = []
    for relation in relations:
        if not relation.get("needs_additional_legal_source") and relation.get("target_doc_id"):
            continue
        for reason in relation.get("match_reasons") or []:
            reason_text = str(reason)
            if reason_text.startswith("needs_additional_legal_source:"):
                rows.append((relation, reason_text.split(":", 1)[1]))
    return rows


def build_registry(relations: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for relation, hint in iter_additional_source_relations(relations):
        grouped[hint].append(relation)

    groups: list[dict[str, Any]] = []
    for hint, rows in sorted(grouped.items()):
        metadata = SOURCE_HINT_METADATA.get(hint, {})
        by_article: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        by_rule: Counter[str] = Counter()
        by_confidence: Counter[str] = Counter()
        for row in rows:
            key = (
                str(row.get("source_article_number") or "?"),
                str(row.get("source_article_title") or "(missing title)"),
            )
            by_article[key].append(row)
            by_rule[str(row.get("source_rule_id") or "UNKNOWN_RULE")] += 1
            by_confidence[str(row.get("confidence") or "unknown")] += 1

        article_entries: list[dict[str, Any]] = []
        for (article_number, article_title), article_rows in sorted(
            by_article.items(),
            key=lambda item: (-len(item[1]), item[0][0], item[0][1]),
        ):
            article_entries.append(
                {
                    "source_article_number": article_number,
                    "source_article_title": article_title,
                    "relation_count": len(article_rows),
                    "sample_rule_ids": [str(row.get("source_rule_id") or "") for row in article_rows[:5]],
                    "sample_evidence_texts": [
                        str(row.get("evidence_text") or "").strip().replace("\n", " ")
                        for row in article_rows[:3]
                    ],
                }
            )

        groups.append(
            {
                "hint": hint,
                "label": metadata.get("label", hint),
                "description": metadata.get("description"),
                "relation_count": len(rows),
                "confidence_counts": dict(by_confidence),
                "source_article_count": len(article_entries),
                "source_articles": article_entries,
                "top_rule_ids": [rule_id for rule_id, _ in by_rule.most_common(10)],
                "suggested_buckets": metadata.get("suggested_buckets", []),
                "suggested_title_keywords": metadata.get("suggested_title_keywords", []),
                "suggested_search_queries": metadata.get("suggested_search_queries", []),
                "suggested_document_families": metadata.get("suggested_document_families", []),
                "admin_follow_up": metadata.get("admin_follow_up", []),
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_relations_with_missing_source": sum(group["relation_count"] for group in groups),
        "group_count": len(groups),
        "groups": groups,
    }


def build_markdown(registry: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Additional Legal Source Registry")
    lines.append("")
    lines.append("## Snapshot")
    lines.append(f"- Generated at: `{registry['generated_at']}`")
    lines.append(f"- Missing-source relations: `{registry['total_relations_with_missing_source']}`")
    lines.append(f"- Source groups: `{registry['group_count']}`")
    lines.append("")

    if not registry["groups"]:
        lines.append("- No additional legal source groups detected.")
        lines.append("")
        return "\n".join(lines) + "\n"

    lines.append("## Source Groups")
    for group in registry["groups"]:
        lines.append(f"### {group['label']} (`{group['hint']}`)")
        if group.get("description"):
            lines.append(f"- Description: {group['description']}")
        lines.append(f"- Relation count: `{group['relation_count']}`")
        lines.append(
            "- Confidence counts: "
            + ", ".join(f"`{key}`={value}" for key, value in sorted(group["confidence_counts"].items()))
        )
        lines.append(f"- Source article count: `{group['source_article_count']}`")
        if group["suggested_document_families"]:
            lines.append(
                "- Suggested document families: "
                + "; ".join(group["suggested_document_families"])
            )
        if group["suggested_title_keywords"]:
            lines.append(
                "- Suggested title keywords: "
                + ", ".join(f"`{item}`" for item in group["suggested_title_keywords"])
            )
        if group["suggested_search_queries"]:
            lines.append(
                "- Suggested search queries: "
                + ", ".join(f"`{item}`" for item in group["suggested_search_queries"])
            )
        if group["suggested_buckets"]:
            lines.append(
                "- Suggested discovery buckets: "
                + ", ".join(f"`{item}`" for item in group["suggested_buckets"])
            )
        lines.append("- Triggering sanction articles:")
        for article in group["source_articles"]:
            lines.append(
                f"  - Article {article['source_article_number']} - {article['source_article_title']} "
                f"(`{article['relation_count']}` relations)"
            )
        if group["admin_follow_up"]:
            lines.append("- Admin follow-up:")
            for step in group["admin_follow_up"]:
                lines.append(f"  - {step}")
        lines.append("")

    return "\n".join(lines) + "\n"


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a registry of sanction relations that need additional legal sources."
    )
    parser.add_argument(
        "--input-json",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "labor_penalty_relations.json"),
        help="Path to labor_penalty_relations.json",
    )
    parser.add_argument(
        "--output-json",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "additional_legal_source_registry.json"),
        help="Path to the generated registry JSON",
    )
    parser.add_argument(
        "--output-md",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "additional_legal_source_registry.md"),
        help="Path to the generated registry markdown report",
    )
    return parser


def main() -> None:
    args = build_cli().parse_args()
    input_path = Path(args.input_json)
    output_json_path = Path(args.output_json)
    output_md_path = Path(args.output_md)

    payload = load_payload(input_path)
    registry = build_registry(payload.get("relations", []))
    markdown = build_markdown(registry)

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text(markdown, encoding="utf-8")

    print(
        json.dumps(
            {
                "input_json": str(input_path),
                "output_json": str(output_json_path),
                "output_md": str(output_md_path),
                "group_count": registry["group_count"],
                "total_relations_with_missing_source": registry["total_relations_with_missing_source"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
