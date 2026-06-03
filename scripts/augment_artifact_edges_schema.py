from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys
from typing import Any


sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


INVERSE_RELATIONS = {
    "CITES": "IS_CITED_BY",
    "ISSUES": "IS_ISSUED_BY",
    "SIGNS": "IS_SIGNED_BY",
    "DEFINES": "IS_DEFINED_BY",
    "IMPLEMENTS": "IS_IMPLEMENTED_BY",
    "REPEALS": "IS_REPEALED_BY",
    "AMENDS_SUPPLEMENTS": "IS_AMENDED_SUPPLEMENTED_BY",
}

STRUCTURAL_RELATIONS = {
    "HAS_ARTICLE": ("REGULATES", "BELONGS_TO"),
    "HAS_CLAUSE": ("REGULATES", "BELONGS_TO"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment artifact edges with schema-aligned inverse and structural aliases.")
    parser.add_argument("--input-edges", required=True, help="Base edges JSONL.")
    parser.add_argument("--output-edges", required=True, help="Augmented edges JSONL.")
    parser.add_argument("--output-summary", help="Optional markdown summary path.")
    return parser.parse_args()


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


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _edge_key(edge: dict[str, Any]) -> tuple[str, str, str]:
    return str(edge["source_id"]), str(edge["target_id"]), str(edge["relation_type"])


def _augment_edge(edge: dict[str, Any]) -> list[dict[str, Any]]:
    relation = str(edge["relation_type"])
    metadata = dict(edge.get("metadata") or {})
    augmented: list[dict[str, Any]] = []

    if relation in STRUCTURAL_RELATIONS:
        forward_alias, reverse_alias = STRUCTURAL_RELATIONS[relation]
        augmented.append(
            {
                "source_id": edge["source_id"],
                "target_id": edge["target_id"],
                "relation_type": forward_alias,
                "metadata": {
                    **metadata,
                    "source": "schema_alias",
                    "derived_from": relation,
                },
            }
        )
        augmented.append(
            {
                "source_id": edge["target_id"],
                "target_id": edge["source_id"],
                "relation_type": reverse_alias,
                "metadata": {
                    **metadata,
                    "source": "schema_alias",
                    "derived_from": relation,
                },
            }
        )

    inverse_relation = INVERSE_RELATIONS.get(relation)
    if inverse_relation:
        augmented.append(
            {
                "source_id": edge["target_id"],
                "target_id": edge["source_id"],
                "relation_type": inverse_relation,
                "metadata": {
                    **metadata,
                    "source": "schema_inverse",
                    "derived_from": relation,
                },
            }
        )

    return augmented


def main() -> int:
    args = parse_args()
    input_edges = Path(args.input_edges).resolve()
    output_edges = Path(args.output_edges).resolve()

    base_rows = _load_jsonl(input_edges)
    all_rows = list(base_rows)
    added_rows: list[dict[str, Any]] = []
    for row in base_rows:
        added_rows.extend(_augment_edge(row))
    all_rows.extend(added_rows)

    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in all_rows:
        deduped[_edge_key(row)] = row

    merged_rows = list(deduped.values())
    _write_jsonl(output_edges, merged_rows)

    relation_counts = Counter(str(row["relation_type"]) for row in merged_rows)
    added_counts = Counter(str(row["relation_type"]) for row in added_rows)

    if args.output_summary:
        lines = [
            "# Schema Augmented Artifact Edges",
            "",
            f"- input_edges: `{input_edges}`",
            f"- base_edges: `{len(base_rows)}`",
            f"- added_edges_before_dedup: `{len(added_rows)}`",
            f"- merged_edges: `{len(merged_rows)}`",
            f"- output_edges: `{output_edges}`",
            "",
            "## Added Relation Counts",
            "",
        ]
        for relation, count in sorted(added_counts.items()):
            lines.append(f"- `{relation}`: `{count}`")
        lines.extend(["", "## Final Relation Counts", ""])
        for relation, count in sorted(relation_counts.items()):
            lines.append(f"- `{relation}`: `{count}`")
        _write_markdown(Path(args.output_summary).resolve(), lines)

    print(
        json.dumps(
            {
                "input_edges": str(input_edges),
                "base_edges": len(base_rows),
                "added_edges_before_dedup": len(added_rows),
                "merged_edges": len(merged_rows),
                "output_edges": str(output_edges),
                "added_relation_counts": dict(sorted(added_counts.items())),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
