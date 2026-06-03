from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET_LABEL = "KL-RAG-only"
LEGAL_QUERY_BLOCKLIST = (
    "bảo hành",
    "review phim",
    "truyện",
    "game",
    "bài hát",
    "bóng đá",
)
LEGAL_QUERY_HINTS = (
    "phạt",
    "xử phạt",
    "điều",
    "khoản",
    "luật",
    "nghị định",
    "thông tư",
    "ly hôn",
    "lao động",
    "tai nạn",
    "giao thông",
    "thuế",
    "doanh nghiệp",
    "hình sự",
    "đất đai",
    "khiếu nại",
    "tố cáo",
    "hợp đồng",
    "trách nhiệm",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chọn các ví dụ đẹp từ output LLM judge để đưa vào báo cáo."
    )
    parser.add_argument("--config", required=True, help="Đường dẫn file YAML đã dùng cho evaluate_artifact_llm_judge.py")
    parser.add_argument("--top-n", type=int, default=8, help="Số ví dụ tối đa cần trích.")
    parser.add_argument(
        "--target-label",
        default=DEFAULT_TARGET_LABEL,
        help="Pipeline label cần ưu tiên lấy ví dụ thắng điểm đẹp.",
    )
    parser.add_argument(
        "--require-clean-legal-query",
        action="store_true",
        help="Chỉ giữ các query có tín hiệu thuần pháp luật rõ hơn.",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _resolve_from_config(config_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (config_path.parent / candidate).resolve()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _safe_label(label: str) -> str:
    return label.lower().replace(" ", "_").replace("-", "_")


def _is_probably_clean_legal_query(query: str) -> bool:
    normalized = " ".join(str(query or "").lower().split())
    if not normalized:
        return False
    if any(item in normalized for item in LEGAL_QUERY_BLOCKLIST):
        return False
    if len(normalized.split()) < 3:
        return False
    return any(hint in normalized for hint in LEGAL_QUERY_HINTS)


def _score_row(row: dict[str, Any], target_label: str) -> tuple[int, float, float]:
    safe_label = _safe_label(target_label)
    wins = 0
    for metric in ("comprehensiveness", "diversity", "empowerment"):
        if str(row.get(f"winner_{metric}") or "").strip().lower() == target_label.strip().lower():
            wins += 1
    directness = float(row.get(f"{safe_label}_directness") or 0.0)
    overall = (
        float(row.get(f"{safe_label}_comprehensiveness") or 0.0)
        + float(row.get(f"{safe_label}_diversity") or 0.0)
        + float(row.get(f"{safe_label}_empowerment") or 0.0)
        + directness
    ) / 4.0
    return wins, overall, directness


def _build_answer_lookup(answer_output_dir: Path, pipeline_specs: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    lookup: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in pipeline_specs:
        pipeline_name = str(spec["name"])
        rows = _load_jsonl(answer_output_dir / f"{pipeline_name}.jsonl")
        lookup[pipeline_name] = {str(row.get("query_id") or ""): row for row in rows}
    return lookup


def _render_markdown(
    rows: list[dict[str, Any]],
    *,
    target_label: str,
    answer_lookup: dict[str, dict[str, dict[str, Any]]],
    pipeline_specs: list[dict[str, Any]],
) -> str:
    label_by_pipeline = {str(spec["name"]): str(spec.get("label") or spec["name"]) for spec in pipeline_specs}
    lines = [
        "# LLM Judge - Ví Dụ Đẹp",
        "",
        f"- target_label: `{target_label}`",
        f"- selected_examples: `{len(rows)}`",
        "",
    ]
    for index, row in enumerate(rows, start=1):
        lines.extend(
            [
                f"## Ví dụ {index}",
                "",
                f"**Query**: {row['query']}",
                "",
                f"- winner_comprehensiveness: `{row['winner_comprehensiveness']}`",
                f"- winner_diversity: `{row['winner_diversity']}`",
                f"- winner_empowerment: `{row['winner_empowerment']}`",
                f"- winner_directness: `{row['winner_directness']}`",
                f"- judge_note: {row.get('judge_note') or '-'}",
                "",
            ]
        )
        for spec in pipeline_specs:
            pipeline_name = str(spec["name"])
            label = label_by_pipeline[pipeline_name]
            answer_row = answer_lookup.get(pipeline_name, {}).get(str(row["query_id"]), {})
            answer = str(answer_row.get("answer") or "").strip()
            safe = _safe_label(label)
            lines.extend(
                [
                    f"### {label}",
                    "",
                    f"- comprehensiveness: `{row.get(f'{safe}_comprehensiveness', 0)}`",
                    f"- diversity: `{row.get(f'{safe}_diversity', 0)}`",
                    f"- empowerment: `{row.get(f'{safe}_empowerment', 0)}`",
                    f"- directness: `{row.get(f'{safe}_directness', 0)}`",
                    "",
                    answer if answer else "_Không có answer_",
                    "",
                ]
            )
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = _load_yaml(config_path)
    judge_cfg = dict(config.get("judge") or {})
    pipeline_specs = list(judge_cfg.get("pipelines") or [])
    if not pipeline_specs:
        raise SystemExit("Config judge.pipelines đang rỗng.")

    answer_output_dir_value = str(config.get("answer_output_dir") or str(config["output_dir"]) + "_answers")
    answer_output_dir = _resolve_from_config(config_path, answer_output_dir_value)
    judge_output_dir = _resolve_from_config(
        config_path,
        str(judge_cfg.get("output_dir") or str(config["output_dir"]) + "_judge"),
    )
    per_sample_path = judge_output_dir / "per_sample.jsonl"
    if not per_sample_path.exists():
        raise SystemExit(f"Không tìm thấy file judge output: {per_sample_path}")

    per_sample = _load_jsonl(per_sample_path)
    filtered = []
    for row in per_sample:
        if args.require_clean_legal_query and not _is_probably_clean_legal_query(str(row.get("query") or "")):
            continue
        wins, overall, directness = _score_row(row, args.target_label)
        if wins <= 0:
            continue
        enriched = dict(row)
        enriched["_wins"] = wins
        enriched["_overall"] = overall
        enriched["_directness"] = directness
        filtered.append(enriched)

    filtered.sort(
        key=lambda row: (
            int(row["_wins"]),
            float(row["_overall"]),
            float(row["_directness"]),
            len(str(row.get("judge_note") or "")),
        ),
        reverse=True,
    )
    selected = filtered[: max(args.top_n, 0)]

    answer_lookup = _build_answer_lookup(answer_output_dir, pipeline_specs)
    payload = {
        "config": str(config_path),
        "judge_output_dir": str(judge_output_dir),
        "answer_output_dir": str(answer_output_dir),
        "target_label": args.target_label,
        "selected_examples": selected,
    }

    output_dir = judge_output_dir / "examples"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "selected_examples.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "selected_examples.md").write_text(
        _render_markdown(
            selected,
            target_label=args.target_label,
            answer_lookup=answer_lookup,
            pipeline_specs=pipeline_specs,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "target_label": args.target_label,
                "selected_count": len(selected),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
