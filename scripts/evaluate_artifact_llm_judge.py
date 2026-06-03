from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any
from urllib import error, request

import yaml
from tqdm.auto import tqdm


sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_rag_engine.config import get_settings as get_rag_settings
from evaluation.retrieval_metrics import mean
from shared_config.secrets import get_setting


JUDGE_SCHEMA = {
    "name": "artifact_answer_judge",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "scores": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "comprehensiveness": {"type": "integer", "minimum": 1, "maximum": 5},
                        "diversity": {"type": "integer", "minimum": 1, "maximum": 5},
                        "empowerment": {"type": "integer", "minimum": 1, "maximum": 5},
                        "directness": {"type": "integer", "minimum": 1, "maximum": 5},
                    },
                    "required": [
                        "id",
                        "comprehensiveness",
                        "diversity",
                        "empowerment",
                        "directness",
                    ],
                },
            },
            "winners": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "comprehensiveness": {"type": "string"},
                    "diversity": {"type": "string"},
                    "empowerment": {"type": "string"},
                    "directness": {"type": "string"},
                },
                "required": ["comprehensiveness", "diversity", "empowerment", "directness"],
            },
            "note": {"type": "string"},
        },
        "required": ["scores", "winners", "note"],
    },
}


SYSTEM_PROMPT = (
    "Ban la giam khao trung lap cho bai toan Legal RAG. "
    "Nhiem vu: cham 3 cau tra loi cho cung 1 truy van theo 4 tieu chi, thang 1-5. "
    "1 la rat kem, 5 la rat tot. "
    "Comprehensiveness = du chi tiet va bao quat cac y chinh. "
    "Diversity = phong phu goc nhin/can cu/khia canh, khong lap mot y. "
    "Empowerment = giup nguoi doc hieu va tu dua ra nhan dinh/hanh dong tiep theo. "
    "Directness = vao thang van de, tra loi ngay cau hoi. "
    "Khong can dung kien thuc ngoai de sua noi dung. Chi danh gia chat luong cau tra loi hien ra. "
    "Cho phep dong diem khi cac cau tra loi ngang nhau. "
    "Output phai cuc ngan gon theo JSON schema, note toi da 30 tu."
)


@dataclass(frozen=True, slots=True)
class JudgeRuntimeSettings:
    provider: str
    api_style: str
    model: str
    base_url: str
    api_key_name: str
    timeout_seconds: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge artifact answer outputs with an LLM over 4 KG-RAG style metrics.")
    parser.add_argument("--config", required=True, help="Experiment YAML config path.")
    parser.add_argument("--sample-limit", type=int, default=0, help="Optional override sample limit. 0 = all available.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, leaderboard: list[dict[str, Any]], *, judged_samples: int) -> None:
    lines = [
        "# LLM Judge Summary",
        "",
        f"- judged_samples: `{judged_samples}`",
        "",
        "| pipeline | comprehensiveness | diversity | empowerment | directness | overall_mean | comprehensiveness_% | diversity_% | empowerment_% | directness_% | overall_% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in leaderboard:
        lines.append(
            f"| {row['pipeline']} | {row['comprehensiveness_mean']:.4f} | {row['diversity_mean']:.4f} | "
            f"{row['empowerment_mean']:.4f} | {row['directness_mean']:.4f} | {row['overall_mean']:.4f} | "
            f"{row['comprehensiveness_pct']:.2f} | {row['diversity_pct']:.2f} | {row['empowerment_pct']:.2f} | "
            f"{row['directness_pct']:.2f} | {row['overall_pct']:.2f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _truncate_answer(text: str, *, max_chars: int) -> str:
    normalized = " ".join(str(text or "").split())
    if not normalized:
        return "[EMPTY]"
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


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


def _extract_chat_completions_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        fragments: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if text:
                fragments.append(str(text).strip())
        return "\n".join(fragment for fragment in fragments if fragment).strip()
    return ""


def _build_responses_body(*, model: str, prompt_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": json.dumps(prompt_payload, ensure_ascii=False)}],
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": JUDGE_SCHEMA["name"],
                "strict": JUDGE_SCHEMA["strict"],
                "schema": JUDGE_SCHEMA["schema"],
            }
        },
    }


def _build_chat_completions_body(*, model: str, prompt_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": JUDGE_SCHEMA["name"],
                "strict": JUDGE_SCHEMA["strict"],
                "schema": JUDGE_SCHEMA["schema"],
            },
        },
    }


class LLMJudgeClient:
    def __init__(self, settings: JudgeRuntimeSettings):
        self.settings = settings

    def judge(self, prompt_payload: dict[str, Any]) -> dict[str, Any]:
        api_key = (get_setting(self.settings.api_key_name) or "").strip()
        if not api_key:
            raise RuntimeError(f"Missing API key: {self.settings.api_key_name}")

        if self.settings.api_style == "responses":
            endpoint_path = "/responses"
            body = _build_responses_body(model=self.settings.model, prompt_payload=prompt_payload)
        elif self.settings.api_style == "chat_completions":
            endpoint_path = "/chat/completions"
            body = _build_chat_completions_body(model=self.settings.model, prompt_payload=prompt_payload)
        else:
            raise RuntimeError(f"Unsupported API style: {self.settings.api_style}")

        http_request = request.Request(
            url=f"{self.settings.base_url}{endpoint_path}",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=self.settings.timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Judge HTTP {exc.code}: {detail[:500]}") from exc
        except Exception as exc:  # pragma: no cover - network dependent
            raise RuntimeError(f"Judge request failed: {exc}") from exc

        raw_text = (
            _extract_responses_text(response_payload)
            if self.settings.api_style == "responses"
            else _extract_chat_completions_text(response_payload)
        )
        if not raw_text:
            raise RuntimeError("Judge returned empty text payload.")
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Judge returned non-JSON payload: {raw_text[:500]}") from exc


def _judge_settings_from_config(config: dict[str, Any]) -> JudgeRuntimeSettings:
    rag_settings = get_rag_settings()
    judge_cfg = dict(config.get("judge") or {})
    return JudgeRuntimeSettings(
        provider=str(judge_cfg.get("provider") or rag_settings.synthesis_provider).strip().lower(),
        api_style=str(judge_cfg.get("api_style") or rag_settings.synthesis_api_style).strip().lower(),
        model=str(judge_cfg.get("model") or rag_settings.synthesis_model).strip(),
        base_url=str(judge_cfg.get("base_url") or rag_settings.synthesis_base_url).rstrip("/"),
        api_key_name=str(judge_cfg.get("api_key_name") or rag_settings.synthesis_api_key_name).strip(),
        timeout_seconds=int(judge_cfg.get("timeout_seconds") or rag_settings.synthesis_timeout_seconds),
    )


def _load_answer_outputs(
    answer_output_dir: Path,
    pipeline_specs: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    outputs: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in pipeline_specs:
        pipeline_name = str(spec["name"])
        rows = _load_jsonl(answer_output_dir / f"{pipeline_name}.jsonl")
        outputs[pipeline_name] = {str(row.get("query_id") or ""): row for row in rows}
    return outputs


def _winner_rate(rows: list[dict[str, Any]], pipeline_label: str, metric: str) -> float:
    matches = 0.0
    for row in rows:
        if str(row.get(f"winner_{metric}") or "").strip().lower() == pipeline_label.strip().lower():
            matches += 1.0
    return matches / len(rows) if rows else 0.0


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = _load_yaml(config_path)
    judge_cfg = dict(config.get("judge") or {})
    pipeline_specs = list(judge_cfg.get("pipelines") or [])
    if len(pipeline_specs) < 2:
        raise SystemExit("Config judge.pipelines must list at least 2 pipelines to compare.")

    benchmark_rows = _load_jsonl(_resolve_from_config(config_path, str(config["benchmark"])))
    answer_output_dir_value = str(config.get("answer_output_dir") or str(config["output_dir"]) + "_answers")
    answer_output_dir = _resolve_from_config(config_path, answer_output_dir_value)
    judge_output_dir = _resolve_from_config(
        config_path,
        str(judge_cfg.get("output_dir") or str(config["output_dir"]) + "_judge"),
    )
    judge_output_dir.mkdir(parents=True, exist_ok=True)

    sample_limit = args.sample_limit if args.sample_limit > 0 else int(judge_cfg.get("sample_limit") or 0)
    max_answer_chars = int(judge_cfg.get("max_answer_chars") or 1600)
    judge_client = LLMJudgeClient(_judge_settings_from_config(config))

    answer_outputs = _load_answer_outputs(answer_output_dir, pipeline_specs)
    benchmark_iterable = benchmark_rows[:sample_limit] if sample_limit > 0 else benchmark_rows

    per_sample: list[dict[str, Any]] = []
    iterator = tqdm(
        benchmark_iterable,
        desc="LLM judge",
        unit="query",
        disable=args.no_progress,
    )
    for sample in iterator:
        query_id = str(sample.get("query_id") or "")
        query = str(sample.get("query") or "")
        candidates: list[dict[str, str]] = []
        missing = False
        for spec in pipeline_specs:
            pipeline_name = str(spec["name"])
            pipeline_label = str(spec.get("label") or pipeline_name)
            row = answer_outputs.get(pipeline_name, {}).get(query_id)
            if not row:
                missing = True
                break
            candidates.append(
                {
                    "id": pipeline_label,
                    "pipeline": pipeline_name,
                    "answer": _truncate_answer(str(row.get("answer") or ""), max_chars=max_answer_chars),
                }
            )
        if missing or not candidates:
            continue

        prompt_payload = {
            "query_id": query_id,
            "query": query,
            "candidates": [{"id": item["id"], "answer": item["answer"]} for item in candidates],
        }
        judge_result = judge_client.judge(prompt_payload)
        score_rows = {str(item.get("id") or ""): item for item in judge_result.get("scores") or []}
        row: dict[str, Any] = {
            "query_id": query_id,
            "query": query,
            "winner_comprehensiveness": str((judge_result.get("winners") or {}).get("comprehensiveness") or ""),
            "winner_diversity": str((judge_result.get("winners") or {}).get("diversity") or ""),
            "winner_empowerment": str((judge_result.get("winners") or {}).get("empowerment") or ""),
            "winner_directness": str((judge_result.get("winners") or {}).get("directness") or ""),
            "judge_note": str(judge_result.get("note") or "").strip(),
        }
        for candidate in candidates:
            label = candidate["id"]
            safe_label = label.lower().replace(" ", "_").replace("-", "_")
            score = score_rows.get(label, {})
            row[f"{safe_label}_pipeline"] = candidate["pipeline"]
            row[f"{safe_label}_answer_preview"] = candidate["answer"]
            row[f"{safe_label}_comprehensiveness"] = int(score.get("comprehensiveness") or 0)
            row[f"{safe_label}_diversity"] = int(score.get("diversity") or 0)
            row[f"{safe_label}_empowerment"] = int(score.get("empowerment") or 0)
            row[f"{safe_label}_directness"] = int(score.get("directness") or 0)
        per_sample.append(row)

    leaderboard: list[dict[str, Any]] = []
    metrics = ("comprehensiveness", "diversity", "empowerment", "directness")
    for spec in pipeline_specs:
        label = str(spec.get("label") or spec["name"])
        safe_label = label.lower().replace(" ", "_").replace("-", "_")
        metric_means = {
            metric: mean(float(row.get(f"{safe_label}_{metric}") or 0.0) for row in per_sample)
            for metric in metrics
        }
        overall_mean = mean(metric_means.values())
        leaderboard.append(
            {
                "pipeline": label,
                "source_pipeline": str(spec["name"]),
                "comprehensiveness_mean": metric_means["comprehensiveness"],
                "diversity_mean": metric_means["diversity"],
                "empowerment_mean": metric_means["empowerment"],
                "directness_mean": metric_means["directness"],
                "overall_mean": overall_mean,
                "comprehensiveness_pct": metric_means["comprehensiveness"] / 5.0 * 100.0,
                "diversity_pct": metric_means["diversity"] / 5.0 * 100.0,
                "empowerment_pct": metric_means["empowerment"] / 5.0 * 100.0,
                "directness_pct": metric_means["directness"] / 5.0 * 100.0,
                "overall_pct": overall_mean / 5.0 * 100.0,
                "winner_rate_comprehensiveness": _winner_rate(per_sample, label, "comprehensiveness"),
                "winner_rate_diversity": _winner_rate(per_sample, label, "diversity"),
                "winner_rate_empowerment": _winner_rate(per_sample, label, "empowerment"),
                "winner_rate_directness": _winner_rate(per_sample, label, "directness"),
                "samples": len(per_sample),
            }
        )

    leaderboard.sort(
        key=lambda row: (
            row["overall_mean"],
            row["comprehensiveness_mean"],
            row["empowerment_mean"],
            row["diversity_mean"],
            row["directness_mean"],
        ),
        reverse=True,
    )

    _write_jsonl(judge_output_dir / "per_sample.jsonl", per_sample)
    _write_csv(judge_output_dir / "leaderboard.csv", leaderboard)
    _write_markdown(judge_output_dir / "summary.md", leaderboard, judged_samples=len(per_sample))

    payload = {
        "config": str(config_path),
        "answer_output_dir": str(answer_output_dir),
        "judge_output_dir": str(judge_output_dir),
        "judged_samples": len(per_sample),
        "leaderboard": leaderboard,
    }
    (judge_output_dir / "report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
