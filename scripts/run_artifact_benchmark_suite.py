from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import sys


sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run retrieval eval, answer eval, and unified report for one artifact benchmark config."
    )
    parser.add_argument("--config", required=True, help="Experiment YAML config path.")
    parser.add_argument("--skip-retrieval", action="store_true", help="Skip retrieval evaluation.")
    parser.add_argument("--skip-answers", action="store_true", help="Skip answer evaluation.")
    parser.add_argument("--skip-report", action="store_true", help="Skip unified report generation.")
    parser.add_argument("--with-judge", action="store_true", help="Run LLM judge after answer evaluation if judge config is present.")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM judge even if --with-judge is set.")
    parser.add_argument("--verbose", action="store_true", help="Print full stdout/stderr from each step.")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream child script output live so tqdm progress bars stay visible.",
    )
    return parser.parse_args()


def _run_step(script_name: str, config_path: Path, *, stream: bool) -> dict[str, str | int]:
    script_path = REPO_ROOT / "scripts" / script_name
    command = [sys.executable, str(script_path), "--config", str(config_path)]
    if stream:
        completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False, text=True)
        return {
            "script": script_name,
            "returncode": completed.returncode,
            "stdout": "",
            "stderr": "",
        }
    completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False, text=True, capture_output=True)
    return {
        "script": script_name,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()

    steps: list[dict[str, str | int]] = []
    if not args.skip_retrieval:
        steps.append(_run_step("evaluate_artifact_retrieval.py", config_path, stream=args.stream))
    if not args.skip_answers:
        steps.append(_run_step("evaluate_artifact_answers.py", config_path, stream=args.stream))
    if args.with_judge and not args.skip_judge:
        steps.append(_run_step("evaluate_artifact_llm_judge.py", config_path, stream=args.stream))
    if not args.skip_report:
        steps.append(_run_step("report_artifact_benchmark.py", config_path, stream=args.stream))

    failed = [step for step in steps if int(step["returncode"]) != 0]
    for step in steps:
        status = "OK" if int(step["returncode"]) == 0 else "FAILED"
        print(f"[{status}] {step['script']}")
        if args.verbose and step["stdout"]:
            print(str(step["stdout"]).strip())
        if args.verbose and step["stderr"]:
            print(str(step["stderr"]).strip(), file=sys.stderr)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
