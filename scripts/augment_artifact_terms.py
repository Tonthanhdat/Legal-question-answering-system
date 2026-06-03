from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import re
import sys
from typing import Any


sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.text_normalization import normalize_search_text


TERM_ARTICLE_TITLE_MARKERS = (
    "giai thich tu ngu",
    "giai thich mot so tu ngu",
)

TERM_TEXT_MARKERS = (
    "cac tu ngu duoi day duoc hieu nhu sau",
    "duoc hieu nhu sau",
)

NUMBERED_DEFINITION_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:\d+|[a-z])[\.\)]\s*(?P<term>[^:\n]{2,160}?)\s+là\s+(?P<definition>.+?)(?=(?:\n\s*(?:\d+|[a-z])[\.\)])|\Z)",
    re.IGNORECASE | re.DOTALL,
)

QUOTED_DEFINITION_PATTERN = re.compile(
    r"[“\"](?P<term>[^”\"\n]{2,160})[”\"]\s+là\s+(?P<definition>.+?)(?=(?:\n\s*(?:\d+|[a-z])[\.\)])|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment artifact graph with rule-based Term nodes and DEFINES edges.")
    parser.add_argument("--chunks", required=True, help="Artifact chunks JSONL.")
    parser.add_argument("--input-nodes", required=True, help="Base nodes JSONL.")
    parser.add_argument("--input-edges", required=True, help="Base edges JSONL.")
    parser.add_argument("--output-nodes", required=True, help="Augmented nodes JSONL.")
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


def _node_key(node: dict[str, Any]) -> str:
    return str(node["node_id"])


def _edge_key(edge: dict[str, Any]) -> tuple[str, str, str]:
    return str(edge["source_id"]), str(edge["target_id"]), str(edge["relation_type"])


def _clean_term_name(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value.replace("\u00a0", " ")).strip(" \t\r\n;:,.\"'“”")
    cleaned = re.sub(r"^(và|hoặc)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _definition_articles(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    for row in chunks:
        article_id = str(row.get("article_id") or "")
        if not article_id:
            continue
        article_title = normalize_search_text(str(row.get("article_title") or row.get("title") or ""))
        text = normalize_search_text(str(row.get("text") or ""))
        if any(marker in article_title for marker in TERM_ARTICLE_TITLE_MARKERS) or any(marker in text for marker in TERM_TEXT_MARKERS):
            articles.append(row)
    return articles


def _extract_term_pairs(text: str) -> list[tuple[str, str]]:
    extracted: list[tuple[str, str]] = []
    for match in NUMBERED_DEFINITION_PATTERN.finditer(text):
        term = _clean_term_name(match.group("term"))
        definition = re.sub(r"\s+", " ", match.group("definition")).strip()
        if term and definition and len(term) <= 120:
            extracted.append((term, definition))
    for match in QUOTED_DEFINITION_PATTERN.finditer(text):
        term = _clean_term_name(match.group("term"))
        definition = re.sub(r"\s+", " ", match.group("definition")).strip()
        if term and definition and len(term) <= 120:
            extracted.append((term, definition))
    deduped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for term, definition in extracted:
        key = normalize_search_text(term)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append((term, definition))
    return deduped


def main() -> int:
    args = parse_args()
    chunks_path = Path(args.chunks).resolve()
    input_nodes = Path(args.input_nodes).resolve()
    input_edges = Path(args.input_edges).resolve()
    output_nodes = Path(args.output_nodes).resolve()
    output_edges = Path(args.output_edges).resolve()

    chunk_rows = _load_jsonl(chunks_path)
    base_nodes = _load_jsonl(input_nodes)
    base_edges = _load_jsonl(input_edges)

    nodes_by_id = {_node_key(node): node for node in base_nodes}
    edges_by_key = {_edge_key(edge): edge for edge in base_edges}

    candidate_articles = _definition_articles(chunk_rows)
    added_nodes: list[dict[str, Any]] = []
    added_edges: list[dict[str, Any]] = []
    term_counts_by_article: Counter[str] = Counter()

    for row in candidate_articles:
        article_id = str(row.get("article_id") or "")
        doc_id = str(row.get("doc_id") or "")
        chunk_id = str(row.get("chunk_id") or "")
        article_title = str(row.get("article_title") or row.get("title") or "")
        text = str(row.get("text") or "")
        term_pairs = _extract_term_pairs(text)
        if not term_pairs:
            continue

        for index, (term_name, definition) in enumerate(term_pairs, start=1):
            term_node_id = f"TERM_{article_id}_{index}"
            term_counts_by_article[article_id] += 1
            term_node = {
                "node_id": term_node_id,
                "node_type": "Term",
                "title": term_name,
                "name": term_name,
                "metadata": {
                    "benchmark_dataset": row.get("metadata", {}).get("benchmark_dataset"),
                    "source_doc_id": doc_id,
                    "source_article_id": article_id,
                    "source_chunk_id": chunk_id,
                    "source_article_title": article_title,
                    "definition": definition,
                    "source": "rule_term_extractor",
                },
            }
            if term_node_id not in nodes_by_id:
                nodes_by_id[term_node_id] = term_node
                added_nodes.append(term_node)

            for edge in (
                {
                    "source_id": article_id,
                    "target_id": term_node_id,
                    "relation_type": "DEFINES",
                    "metadata": {
                        "source": "rule_term_extractor",
                        "definition": definition,
                        "term_name": term_name,
                    },
                },
                {
                    "source_id": term_node_id,
                    "target_id": article_id,
                    "relation_type": "IS_DEFINED_BY",
                    "metadata": {
                        "source": "rule_term_extractor",
                        "definition": definition,
                        "term_name": term_name,
                    },
                },
            ):
                key = _edge_key(edge)
                if key not in edges_by_key:
                    edges_by_key[key] = edge
                    added_edges.append(edge)

    merged_nodes = list(nodes_by_id.values())
    merged_edges = list(edges_by_key.values())

    _write_jsonl(output_nodes, merged_nodes)
    _write_jsonl(output_edges, merged_edges)

    relation_counts = Counter(str(edge["relation_type"]) for edge in added_edges)
    if args.output_summary:
        lines = [
            "# Term Augmented Artifact Graph",
            "",
            f"- chunks: `{chunks_path}`",
            f"- input_nodes: `{input_nodes}`",
            f"- input_edges: `{input_edges}`",
            f"- candidate_definition_articles: `{len(candidate_articles)}`",
            f"- added_term_nodes: `{len(added_nodes)}`",
            f"- added_edges: `{len(added_edges)}`",
            f"- output_nodes: `{output_nodes}`",
            f"- output_edges: `{output_edges}`",
            "",
            "## Added Relation Counts",
            "",
        ]
        for relation, count in sorted(relation_counts.items()):
            lines.append(f"- `{relation}`: `{count}`")
        lines.extend(["", "## Top Definition Articles", ""])
        for article_id, count in term_counts_by_article.most_common(15):
            lines.append(f"- `{article_id}`: `{count}` terms")
        _write_markdown(Path(args.output_summary).resolve(), lines)

    print(
        json.dumps(
            {
                "chunks": str(chunks_path),
                "input_nodes": str(input_nodes),
                "input_edges": str(input_edges),
                "candidate_definition_articles": len(candidate_articles),
                "added_term_nodes": len(added_nodes),
                "added_edges": len(added_edges),
                "output_nodes": str(output_nodes),
                "output_edges": str(output_edges),
                "added_relation_counts": dict(sorted(relation_counts.items())),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
