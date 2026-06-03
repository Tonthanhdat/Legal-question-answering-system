from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any
from urllib import error, request

from tqdm import tqdm

sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_rag_engine.config import get_settings
from data_pipeline.text_normalization import normalize_search_text
from shared_config.secrets import get_setting


RELATION_SCHEMA = {
    "name": "selective_moe_article_edge_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "source_doc_code": {"type": "string"},
            "target_doc_code": {"type": "string"},
            "source_node_id": {"type": "string"},
            "target_node_id": {"type": "string"},
            "relation_type": {
                "type": "string",
                "enum": [
                    "CITES",
                    "AMENDS_SUPPLEMENTS",
                    "REPEALS",
                    "IMPLEMENTS",
                    "RELATED_TO",
                    "NO_RELATION",
                ],
            },
            "direction": {
                "type": "string",
                "enum": ["source_to_target", "target_to_source", "undirected", "none"],
            },
            "use_for_graph": {"type": "boolean"},
            "confidence": {"type": "number"},
            "rationale": {"type": "string"},
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "source_doc_code",
            "target_doc_code",
            "source_node_id",
            "target_node_id",
            "relation_type",
            "direction",
            "use_for_graph",
            "confidence",
            "rationale",
            "evidence",
        ],
    },
}


SYSTEM_PROMPT = (
    "Ban la bo trich xuat quan he phap ly giua hai dieu/quy dinh phap luat. "
    "Chi duoc dua tren query va ngu canh article duoc cung cap. "
    "Khong duoc gan RELATED_TO chi vi cung chu de hoac nhac cung mot linh vuc. "
    "Chi dung CITES khi co trich dan/tham chieu ro. "
    "Chi dung IMPLEMENTS khi mot ben huong dan, cu the hoa, quy dinh thi hanh cho ben kia. "
    "Chi dung AMENDS_SUPPLEMENTS khi mot ben sua doi, bo sung ben kia. "
    "Chi dung REPEALS khi mot ben bai bo hieu luc ben kia. "
    "Neu khong co bang chung manh thi tra ve NO_RELATION. "
    "Chi danh dau use_for_graph=true khi quan he co gia tri retrieval. "
    "Tra ve JSON dung schema."
)


@dataclass(slots=True)
class ArticleProfile:
    doc_code: str
    doc_id: str
    article_id: str
    article_title: str
    title: str
    text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selective MoE article-level edge extraction over benchmark failure candidates.")
    parser.add_argument("--dataset-dir", required=True, help="Artifact benchmark dataset directory.")
    parser.add_argument("--candidates-csv", required=True, help="Candidate CSV exported from failure analysis.")
    parser.add_argument("--output-jsonl", required=True, help="Output JSONL path.")
    parser.add_argument("--output-summary", required=True, help="Output Markdown summary path.")
    parser.add_argument("--top-n", type=int, default=50, help="Maximum candidate rows to process.")
    parser.add_argument("--max-text-chars", type=int, default=1200, help="Max characters per article text.")
    parser.add_argument("--top-source-articles", type=int, default=2, help="Number of top source articles to evaluate per document.")
    parser.add_argument("--top-target-articles", type=int, default=2, help="Number of top target articles to evaluate per document.")
    parser.add_argument("--dry-run", action="store_true", help="Write payload-ready rows without calling the API.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_chunks(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_candidate_pairs(rows: list[dict[str, str]], top_n: int) -> list[dict[str, str]]:
    selected = rows[:top_n]
    pairs: list[dict[str, str]] = []
    for row in selected:
        relevant_doc_codes = [item.strip() for item in (row.get("relevant_doc_codes") or "").split(";") if item.strip()]
        challenger_nonrelevant = (row.get("challenger_first_nonrelevant_doc") or "").strip()
        baseline_nonrelevant = (row.get("baseline_first_nonrelevant_doc") or "").strip()
        for source_doc_code in relevant_doc_codes[:1]:
            for target_doc_code, target_role in (
                (challenger_nonrelevant, "challenger_nonrelevant"),
                (baseline_nonrelevant, "baseline_nonrelevant"),
            ):
                if not target_doc_code or target_doc_code == source_doc_code:
                    continue
                pairs.append(
                    {
                        "query_id": row.get("query_id") or "",
                        "query": row.get("query") or "",
                        "mode": row.get("mode") or "",
                        "source_doc_code": source_doc_code,
                        "target_doc_code": target_doc_code,
                        "target_role": target_role,
                        "delta_mrr@10": row.get("delta_mrr@10") or "0",
                        "delta_recall@5": row.get("delta_recall@5") or "0",
                        "delta_top_citation_hit": row.get("delta_top_citation_hit") or "0",
                        "challenger_graph_expansion_count": row.get("challenger_graph_expansion_count") or "0",
                    }
                )
    return pairs


def _tokenize(text: str) -> list[str]:
    return [token for token in normalize_search_text(text).split() if token]


def _article_match_score(query: str, article: ArticleProfile) -> float:
    query_norm = normalize_search_text(query)
    query_terms = set(_tokenize(query))
    text_norm = normalize_search_text(" ".join([article.title, article.article_title, article.text]))
    article_terms = set(_tokenize(text_norm))
    term_overlap = len(query_terms & article_terms) / max(len(query_terms), 1)
    exact_phrase = 1.0 if query_norm and query_norm in text_norm else 0.0
    title_phrase = 1.0 if query_norm and query_norm in normalize_search_text(article.article_title) else 0.0
    return term_overlap * 1.2 + exact_phrase * 1.0 + title_phrase * 0.6


def _build_article_profiles(chunks: list[dict[str, Any]], *, max_text_chars: int) -> dict[str, list[ArticleProfile]]:
    grouped: dict[str, list[ArticleProfile]] = {}
    for row in chunks:
        doc_code = str(row.get("doc_number") or row.get("metadata", {}).get("source_doc_key") or "").strip()
        article_id = str(row.get("article_id") or "").strip()
        if not doc_code or not article_id:
            continue
        grouped.setdefault(doc_code, []).append(
            ArticleProfile(
                doc_code=doc_code,
                doc_id=str(row.get("doc_id") or ""),
                article_id=article_id,
                article_title=str(row.get("article_title") or ""),
                title=str(row.get("title") or ""),
                text=str(row.get("text") or "")[:max_text_chars].strip(),
            )
        )
    return grouped


def _rank_articles(query: str, articles: list[ArticleProfile]) -> list[ArticleProfile]:
    if not articles:
        return []
    return sorted(
        articles,
        key=lambda article: (
            _article_match_score(query, article),
            len(article.text),
        ),
        reverse=True,
    )


def _build_prompt_payload(pair: dict[str, str], source_article: ArticleProfile | None, target_article: ArticleProfile | None) -> dict[str, Any]:
    return {
        "query_id": pair["query_id"],
        "query": pair["query"],
        "mode": pair["mode"],
        "target_role": pair["target_role"],
        "metrics": {
            "delta_mrr@10": float(pair["delta_mrr@10"]),
            "delta_recall@5": float(pair["delta_recall@5"]),
            "delta_top_citation_hit": float(pair["delta_top_citation_hit"]),
            "challenger_graph_expansion_count": float(pair["challenger_graph_expansion_count"]),
        },
        "source_article": {
            "doc_code": pair["source_doc_code"],
            "doc_id": source_article.doc_id if source_article else "",
            "node_id": source_article.article_id if source_article else "",
            "title": source_article.article_title if source_article else "",
            "text": source_article.text if source_article else "",
        },
        "target_article": {
            "doc_code": pair["target_doc_code"],
            "doc_id": target_article.doc_id if target_article else "",
            "node_id": target_article.article_id if target_article else "",
            "title": target_article.article_title if target_article else "",
            "text": target_article.text if target_article else "",
        },
    }


def _extract_responses_text(payload: dict[str, Any]) -> str:
    output_items = payload.get("output") or []
    fragments: list[str] = []
    for item in output_items:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if content.get("type") == "output_text":
                fragments.append(str(content.get("text") or ""))
    return "\n".join(fragment.strip() for fragment in fragments if fragment.strip()).strip()


def _call_openai_responses(body: dict[str, Any], *, api_key: str, base_url: str, timeout_seconds: int) -> dict[str, Any]:
    http_request = request.Request(
        url=f"{base_url}/responses",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with request.urlopen(http_request, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


def _build_response_body(*, model: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}],
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": RELATION_SCHEMA["name"],
                "strict": RELATION_SCHEMA["strict"],
                "schema": RELATION_SCHEMA["schema"],
            }
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_markdown(path: Path, rows: list[dict[str, Any]], *, dry_run: bool) -> None:
    relation_counts: dict[str, int] = {}
    use_for_graph_count = 0
    for row in rows:
        relation = str(row.get("relation_type") or "UNKNOWN")
        relation_counts[relation] = relation_counts.get(relation, 0) + 1
        if row.get("use_for_graph"):
            use_for_graph_count += 1
    lines = [
        "# Selective MoE Article Edge Extraction",
        "",
        f"- rows: `{len(rows)}`",
        f"- dry_run: `{str(dry_run).lower()}`",
        f"- use_for_graph=true: `{use_for_graph_count}`",
        "",
        "## Relation Counts",
        "",
    ]
    for relation, count in sorted(relation_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"- `{relation}`: `{count}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    candidates_csv = Path(args.candidates_csv).resolve()
    output_jsonl = Path(args.output_jsonl).resolve()
    output_summary = Path(args.output_summary).resolve()

    rows = _read_csv(candidates_csv)
    pairs = _build_candidate_pairs(rows, args.top_n)
    chunks = _load_chunks(dataset_dir / "chunks.jsonl")
    article_profiles = _build_article_profiles(chunks, max_text_chars=args.max_text_chars)

    settings = get_settings()
    api_key = (get_setting(settings.synthesis_api_key_name) or "").strip()

    expanded_pairs: list[tuple[dict[str, str], ArticleProfile | None, ArticleProfile | None, int, int]] = []
    for pair in pairs:
        ranked_source = _rank_articles(pair["query"], article_profiles.get(pair["source_doc_code"], []))[: max(1, args.top_source_articles)]
        ranked_target = _rank_articles(pair["query"], article_profiles.get(pair["target_doc_code"], []))[: max(1, args.top_target_articles)]
        if not ranked_source:
            ranked_source = [None]
        if not ranked_target:
            ranked_target = [None]
        for source_rank, source_article in enumerate(ranked_source, start=1):
            for target_rank, target_article in enumerate(ranked_target, start=1):
                expanded_pairs.append((pair, source_article, target_article, source_rank, target_rank))

    outputs: list[dict[str, Any]] = []
    iterator = expanded_pairs
    if not args.no_progress:
        iterator = tqdm(expanded_pairs, desc="Selective MoE article candidates")

    for pair, source_article, target_article, source_rank, target_rank in iterator:
        payload = _build_prompt_payload(pair, source_article, target_article)
        record: dict[str, Any] = {
            "query_id": pair["query_id"],
            "query": pair["query"],
            "source_doc_code": pair["source_doc_code"],
            "target_doc_code": pair["target_doc_code"],
            "source_node_id": source_article.article_id if source_article else "",
            "target_node_id": target_article.article_id if target_article else "",
            "target_role": pair["target_role"],
            "source_rank": source_rank,
            "target_rank": target_rank,
            "prompt_payload": payload,
        }
        if args.dry_run:
            record.update(
                {
                    "relation_type": "NO_RELATION",
                    "direction": "none",
                    "use_for_graph": False,
                    "confidence": 0.0,
                    "rationale": "dry_run",
                    "evidence": [],
                    "status": "dry_run",
                }
            )
            outputs.append(record)
            continue

        if not api_key:
            record.update(
                {
                    "relation_type": "NO_RELATION",
                    "direction": "none",
                    "use_for_graph": False,
                    "confidence": 0.0,
                    "rationale": f"missing_api_key:{settings.synthesis_api_key_name}",
                    "evidence": [],
                    "status": "missing_api_key",
                }
            )
            outputs.append(record)
            continue

        body = _build_response_body(model=settings.synthesis_model, payload=payload)
        try:
            response_payload = _call_openai_responses(
                body,
                api_key=api_key,
                base_url=settings.synthesis_base_url.rstrip("/"),
                timeout_seconds=settings.synthesis_timeout_seconds,
            )
            raw_text = _extract_responses_text(response_payload)
            structured = json.loads(raw_text) if raw_text else {}
            record.update(structured)
            record["status"] = "ok"
        except error.HTTPError as exc:
            record.update(
                {
                    "relation_type": "NO_RELATION",
                    "direction": "none",
                    "use_for_graph": False,
                    "confidence": 0.0,
                    "rationale": f"http_error:{exc.code}",
                    "evidence": [],
                    "status": "http_error",
                }
            )
        except Exception as exc:  # pragma: no cover - network/runtime dependent
            record.update(
                {
                    "relation_type": "NO_RELATION",
                    "direction": "none",
                    "use_for_graph": False,
                    "confidence": 0.0,
                    "rationale": f"request_error:{exc}",
                    "evidence": [],
                    "status": "request_error",
                }
            )
        outputs.append(record)

    _write_jsonl(output_jsonl, outputs)
    _write_markdown(output_summary, outputs, dry_run=args.dry_run)
    print(
        json.dumps(
            {
                "dataset_dir": str(dataset_dir),
                "candidates_csv": str(candidates_csv),
                "document_pairs": len(pairs),
                "article_pairs_processed": len(outputs),
                "output_jsonl": str(output_jsonl),
                "output_summary": str(output_summary),
                "dry_run": args.dry_run,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
