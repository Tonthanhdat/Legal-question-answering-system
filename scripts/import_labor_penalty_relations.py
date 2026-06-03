from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.db_handlers import Neo4jHandler  # noqa: E402


CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import heuristic PENALIZES relations into Neo4j.")
    parser.add_argument(
        "--input-json",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\labor_penalty_relations.json",
        help="Path to labor_penalty_relations.json.",
    )
    parser.add_argument(
        "--min-confidence",
        default="medium",
        choices=("low", "medium", "high"),
        help="Minimum confidence level required for import.",
    )
    parser.add_argument(
        "--skip-review-required",
        action="store_true",
        help="If set, only import relations where review_required=false.",
    )
    parser.add_argument(
        "--reset-existing",
        action="store_true",
        help="Delete all existing PENALIZES relations before importing the new set.",
    )
    return parser


def should_import(relation: dict[str, object], *, min_confidence: str, skip_review_required: bool) -> bool:
    target_node = relation.get("target_node")
    if not target_node:
        return False

    confidence = str(relation.get("confidence") or "low")
    if CONFIDENCE_RANK.get(confidence, 0) < CONFIDENCE_RANK[min_confidence]:
        return False

    if skip_review_required and relation.get("review_required", True):
        return False

    return True


def main() -> None:
    args = build_cli().parse_args()
    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    relations = payload.get("relations", [])
    selected = [
        relation
        for relation in relations
        if should_import(
            relation,
            min_confidence=args.min_confidence,
            skip_review_required=args.skip_review_required,
        )
    ]

    handler = Neo4jHandler()
    try:
        if args.reset_existing:
            handler.delete_all_penalizes_relations()
        for relation in selected:
            handler.upsert_penalizes_relation(relation)
    finally:
        handler.close()

    print(
        json.dumps(
            {
                "input_relation_count": len(relations),
                "imported_relation_count": len(selected),
                "min_confidence": args.min_confidence,
                "skip_review_required": args.skip_review_required,
                "reset_existing": args.reset_existing,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
