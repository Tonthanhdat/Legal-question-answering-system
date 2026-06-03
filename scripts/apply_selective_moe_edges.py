from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml


sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


GRAPH_RELATIONS = {
    "CITES",
    "AMENDS_SUPPLEMENTS",
    "REPEALS",
    "IMPLEMENTS",
    "RELATED_TO",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply selective MoE edge proposals into artifact edges.jsonl and optionally clone an experiment config."
    )
    parser.add_argument("--dataset-dir", required=True, help="Artifact benchmark dataset directory.")
    parser.add_argument(
        "--base-edges",
        help="Optional base edges JSONL path. Defaults to <dataset-dir>/edges.jsonl.",
    )
    parser.add_argument(
        "--proposal-jsonl",
        action="append",
        required=True,
        help="One or more proposal JSONL files produced by extract_selective_moe_edges.py.",
    )
    parser.add_argument("--output-edges", required=True, help="Path for merged edges JSONL.")
    parser.add_argument("--min-confidence", type=float, default=0.8, help="Minimum proposal confidence.")
    parser.add_argument(
        "--output-summary",
        help="Optional markdown summary path.",
    )
    parser.add_argument(
        "--base-config",
        help="Optional base experiment YAML to clone.",
    )
    parser.add_argument(
        "--output-config",
        help="Optional output experiment YAML path for the cloned config.",
    )
    parser.add_argument(
        "--output-dir-name",
        default="evaluation_moe",
        help="Output directory name to set in the cloned config.",
    )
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


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_doc_code(row: dict[str, Any]) -> str:
    return str(row.get("doc_number") or row.get("metadata", {}).get("source_doc_key") or "").strip()


def _build_doc_code_to_id(dataset_dir: Path) -> dict[str, str]:
    chunks = _load_jsonl(dataset_dir / "chunks.jsonl")
    mapping: dict[str, str] = {}
    for row in chunks:
        doc_code = _resolve_doc_code(row)
        doc_id = str(row.get("doc_id") or "").strip()
        if doc_code and doc_id:
            mapping.setdefault(doc_code, doc_id)
    return mapping


def _proposal_to_edges(
    proposal: dict[str, Any],
    *,
    doc_code_to_id: dict[str, str],
    known_node_ids: set[str],
) -> list[dict[str, Any]]:
    relation_type = str(proposal.get("relation_type") or "").strip()
    if relation_type not in GRAPH_RELATIONS:
        return []
    if not bool(proposal.get("use_for_graph")):
        return []

    source_code = str(proposal.get("source_doc_code") or "").strip()
    target_code = str(proposal.get("target_doc_code") or "").strip()
    source_id = str(proposal.get("source_node_id") or "").strip() or doc_code_to_id.get(source_code)
    target_id = str(proposal.get("target_node_id") or "").strip() or doc_code_to_id.get(target_code)
    if source_id and source_id not in known_node_ids:
        source_id = ""
    if target_id and target_id not in known_node_ids:
        target_id = ""
    if not source_id or not target_id or source_id == target_id:
        return []

    metadata = {
        "source": "selective_moe",
        "confidence": float(proposal.get("confidence") or 0.0),
        "direction": str(proposal.get("direction") or "none"),
        "rationale": str(proposal.get("rationale") or ""),
        "evidence": [str(item) for item in (proposal.get("evidence") or [])],
        "query_id": str(proposal.get("query_id") or ""),
        "query": str(proposal.get("query") or ""),
        "target_role": str(proposal.get("target_role") or ""),
    }

    direction = str(proposal.get("direction") or "none").strip()
    if direction == "source_to_target":
        return [
            {
                "source_id": source_id,
                "target_id": target_id,
                "relation_type": relation_type,
                "metadata": metadata,
            }
        ]
    if direction == "target_to_source":
        return [
            {
                "source_id": target_id,
                "target_id": source_id,
                "relation_type": relation_type,
                "metadata": metadata,
            }
        ]
    if direction == "undirected":
        forward = {
            "source_id": source_id,
            "target_id": target_id,
            "relation_type": relation_type,
            "metadata": metadata,
        }
        reverse = {
            "source_id": target_id,
            "target_id": source_id,
            "relation_type": relation_type,
            "metadata": metadata,
        }
        return [forward, reverse]
    return []


def _clone_config(
    *,
    base_config_path: Path,
    output_config_path: Path,
    output_edges_path: Path,
    output_dir_name: str,
) -> None:
    config = _load_yaml(base_config_path)
    output_dir_name = output_dir_name.strip()

    relative_edges = Path(
        os.path.relpath(
            str(Path(output_edges_path).resolve()),
            start=str(output_config_path.parent.resolve()),
        )
    )
    config.setdefault("artifacts", {})
    config["artifacts"]["edges"] = relative_edges.as_posix()
    config["output_dir"] = output_dir_name
    config["answer_output_dir"] = f"{output_dir_name}_answers"
    config["report_output_dir"] = f"{output_dir_name}_report"
    _write_yaml(output_config_path, config)


def main() -> int:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    output_edges_path = Path(args.output_edges).resolve()

    base_edges_path = Path(args.base_edges).resolve() if args.base_edges else (dataset_dir / "edges.jsonl")
    base_edges = _load_jsonl(base_edges_path)
    doc_code_to_id = _build_doc_code_to_id(dataset_dir)
    known_node_ids = {str(row.get("node_id") or "") for row in _load_jsonl(dataset_dir / "nodes.jsonl")}

    selected_proposals: list[dict[str, Any]] = []
    for proposal_path_text in args.proposal_jsonl:
        proposal_path = Path(proposal_path_text).resolve()
        for row in _load_jsonl(proposal_path):
            confidence = float(row.get("confidence") or 0.0)
            if confidence < args.min_confidence:
                continue
            if not bool(row.get("use_for_graph")):
                continue
            selected_proposals.append(row)

    moe_edges: list[dict[str, Any]] = []
    skipped = 0
    for proposal in selected_proposals:
        edges = _proposal_to_edges(proposal, doc_code_to_id=doc_code_to_id, known_node_ids=known_node_ids)
        if not edges:
            skipped += 1
            continue
        moe_edges.extend(edges)

    deduped_edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for edge in [*base_edges, *moe_edges]:
        key = (str(edge["source_id"]), str(edge["target_id"]), str(edge["relation_type"]))
        existing = deduped_edges.get(key)
        if existing is None:
            deduped_edges[key] = edge
            continue
        existing_source = str((existing.get("metadata") or {}).get("source") or "")
        candidate_source = str((edge.get("metadata") or {}).get("source") or "")
        if existing_source != "selective_moe" and candidate_source == "selective_moe":
            deduped_edges[key] = edge

    merged_edges = list(deduped_edges.values())
    _write_jsonl(output_edges_path, merged_edges)

    if args.base_config and args.output_config:
        _clone_config(
            base_config_path=Path(args.base_config).resolve(),
            output_config_path=Path(args.output_config).resolve(),
            output_edges_path=output_edges_path,
            output_dir_name=args.output_dir_name,
        )

    relation_counts: dict[str, int] = {}
    for edge in moe_edges:
        relation = str(edge["relation_type"])
        relation_counts[relation] = relation_counts.get(relation, 0) + 1

    summary_lines = [
        "# Applied Selective MoE Edges",
        "",
        f"- dataset_dir: `{dataset_dir}`",
        f"- base_edges_path: `{base_edges_path}`",
        f"- base_edges: `{len(base_edges)}`",
        f"- selected_proposals: `{len(selected_proposals)}`",
        f"- skipped_proposals: `{skipped}`",
        f"- added_edges_before_dedup: `{len(moe_edges)}`",
        f"- merged_edges: `{len(merged_edges)}`",
        f"- output_edges: `{output_edges_path}`",
    ]
    if args.base_config and args.output_config:
        summary_lines.extend(
            [
                f"- base_config: `{Path(args.base_config).resolve()}`",
                f"- output_config: `{Path(args.output_config).resolve()}`",
                f"- output_dir_name: `{args.output_dir_name}`",
            ]
        )
    summary_lines.extend(["", "## Relation Counts", ""])
    for relation, count in sorted(relation_counts.items()):
        summary_lines.append(f"- `{relation}`: `{count}`")

    if args.output_summary:
        _write_markdown(Path(args.output_summary).resolve(), summary_lines)

    print(
        json.dumps(
            {
                "dataset_dir": str(dataset_dir),
                "base_edges_path": str(base_edges_path),
                "base_edges": len(base_edges),
                "selected_proposals": len(selected_proposals),
                "skipped_proposals": skipped,
                "added_edges_before_dedup": len(moe_edges),
                "merged_edges": len(merged_edges),
                "output_edges": str(output_edges_path),
                "output_config": str(Path(args.output_config).resolve()) if args.output_config else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
