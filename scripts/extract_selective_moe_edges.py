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
from shared_config.secrets import get_setting


RELATION_SCHEMA = {
    "name": "selective_moe_edge_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "source_doc_code": {"type": "string"},
            "target_doc_code": {"type": "string"},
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
    "Ban la bo trich xuat quan he phap ly giua hai van ban quy pham. "
    "Chi duoc dua tren query va ngu canh tai lieu duoc cung cap. "
    "Khong duoc gan RELATED_TO chi vi hai van ban cung chu de. "
    "Chi dung CITES khi co trich dan/tham chieu ro. "
    "Chi dung IMPLEMENTS khi mot van ban huong dan, cu the hoa, quy dinh thi hanh cho van ban kia. "
    "Chi dung AMENDS_SUPPLEMENTS khi mot van ban sua doi, bo sung van ban kia. "
    "Chi dung REPEALS khi mot van ban bai bo hieu luc van ban kia. "
    "Neu khong co bang chung manh thi tra ve NO_RELATION. "
    "Chi danh dau use_for_graph=true khi quan he co gia tri retrieval. "
    "Tra ve JSON dung schema."
)


@dataclass(slots=True)
class DocProfile:
    doc_code: str
    doc_id: str
    titles: list[str]
    article_titles: list[str]
    snippets: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selective MoE edge extraction over targeted benchmark candidates.")
    parser.add_argument("--dataset-dir", required=True, help="Artifact benchmark dataset directory.")
    parser.add_argument("--candidates-csv", required=True, help="Candidate CSV exported from failure analysis.")
    parser.add_argument("--output-jsonl", required=True, help="Output JSONL path.")
    parser.add_argument("--output-summary", required=True, help="Output Markdown summary path.")
    parser.add_argument("--top-n", type=int, default=50, help="Maximum candidate rows to process.")
    parser.add_argument("--max-doc-snippets", type=int, default=3, help="Max snippets per document in prompt.")
    parser.add_argument("--max-doc-titles", type=int, default=3, help="Max titles per document in prompt.")
    parser.add_argument("--max-evidence-chars", type=int, default=1400, help="Max characters per document context.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Reserved for compatible providers.")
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
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        candidate = value.strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result


def _truncate_blocks(values: list[str], *, max_items: int, max_chars: int) -> list[str]:
    selected = _unique_keep_order(values)[:max_items]
    truncated: list[str] = []
    remaining = max_chars
    for value in selected:
        if remaining <= 0:
            break
        piece = value[:remaining].strip()
        if not piece:
            continue
        truncated.append(piece)
        remaining -= len(piece)
    return truncated


def _build_doc_profiles(
    chunks: list[dict[str, Any]],
    *,
    max_titles: int,
    max_snippets: int,
    max_chars: int,
) -> dict[str, DocProfile]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in chunks:
        doc_code = str(row.get("doc_number") or row.get("metadata", {}).get("source_doc_key") or "").strip()
        if not doc_code:
            continue
        bucket = grouped.setdefault(
            doc_code,
            {
                "doc_id": str(row.get("doc_id") or ""),
                "titles": [],
                "article_titles": [],
                "snippets": [],
            },
        )
        bucket["titles"].append(str(row.get("title") or ""))
        bucket["article_titles"].append(str(row.get("article_title") or ""))
        bucket["snippets"].append(str(row.get("text") or ""))

    profiles: dict[str, DocProfile] = {}
    for doc_code, bucket in grouped.items():
        profiles[doc_code] = DocProfile(
            doc_code=doc_code,
            doc_id=str(bucket["doc_id"]),
            titles=_truncate_blocks(list(bucket["titles"]), max_items=max_titles, max_chars=max_chars),
            article_titles=_truncate_blocks(list(bucket["article_titles"]), max_items=max_titles, max_chars=max_chars),
            snippets=_truncate_blocks(list(bucket["snippets"]), max_items=max_snippets, max_chars=max_chars),
        )
    return profiles


def _build_candidate_pairs(rows: list[dict[str, str]], top_n: int) -> list[dict[str, str]]:
    selected = rows[:top_n]
    pairs: list[dict[str, str]] = []
    for row in selected:
        query = (row.get("query") or "").strip()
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
                        "query": query,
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
    deduped: dict[tuple[str, str, str], dict[str, str]] = {}
    for pair in pairs:
        key = (pair["query_id"], pair["source_doc_code"], pair["target_doc_code"])
        deduped.setdefault(key, pair)
    return list(deduped.values())


def _build_prompt_payload(pair: dict[str, str], source_profile: DocProfile | None, target_profile: DocProfile | None) -> dict[str, Any]:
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
        "source_document": {
            "doc_code": pair["source_doc_code"],
            "doc_id": source_profile.doc_id if source_profile else "",
            "titles": source_profile.titles if source_profile else [],
            "article_titles": source_profile.article_titles if source_profile else [],
            "snippets": source_profile.snippets if source_profile else [],
        },
        "target_document": {
            "doc_code": pair["target_doc_code"],
            "doc_id": target_profile.doc_id if target_profile else "",
            "titles": target_profile.titles if target_profile else [],
            "article_titles": target_profile.article_titles if target_profile else [],
            "snippets": target_profile.snippets if target_profile else [],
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
        "# Selective MoE Edge Extraction",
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
    profiles = _build_doc_profiles(
        chunks,
        max_titles=args.max_doc_titles,
        max_snippets=args.max_doc_snippets,
        max_chars=args.max_evidence_chars,
    )

    settings = get_settings()
    api_key = (get_setting(settings.synthesis_api_key_name) or "").strip()

    outputs: list[dict[str, Any]] = []
    iterator = pairs
    if not args.no_progress:
        iterator = tqdm(pairs, desc="Selective MoE candidates")

    for pair in iterator:
        source_profile = profiles.get(pair["source_doc_code"])
        target_profile = profiles.get(pair["target_doc_code"])
        payload = _build_prompt_payload(pair, source_profile, target_profile)
        record: dict[str, Any] = {
            "query_id": pair["query_id"],
            "query": pair["query"],
            "source_doc_code": pair["source_doc_code"],
            "target_doc_code": pair["target_doc_code"],
            "target_role": pair["target_role"],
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
                "pairs_processed": len(outputs),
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
