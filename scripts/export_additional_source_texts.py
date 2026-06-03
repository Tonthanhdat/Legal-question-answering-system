from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TITLE_FIELD = "Tiêu đề"
CODE_FIELD = "Số ký hiệu"
MARKDOWN_FIELD = "markdown_content"
HTML_FIELD = "html_content"
URL_FIELD = "url"


DEFAULT_CODES = [
    "44/2016/NĐ-CP",
    "07/2016/TT-BLĐTBXH",
    "88/2020/NĐ-CP",
    "04/2015/TT-BLĐTBXH",
    "28/2021/TT-BLĐTBXH",
]


def normalize_code(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def safe_stem(code: str) -> str:
    stem = code.replace("/", "_").replace("\\", "_").replace(" ", "_")
    stem = stem.replace("Đ", "D").replace("đ", "d")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


def clean_markdown_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n")
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.replace("**", "")
    cleaned = cleaned.replace("__", "")
    cleaned = re.sub(r"(?m)^\s*#+\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*>\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*]\s+", "- ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_candidates(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def row_to_dict(table: pa.Table, row_index: int) -> dict[str, object]:
    return {name: table[name][row_index].as_py() for name in table.column_names}


def find_candidate_rows(input_dir: Path, codes: set[str]) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for arrow_path in sorted(input_dir.glob("data-*.arrow")):
        with pa.memory_map(str(arrow_path), "r") as source:
            table = ipc.open_stream(source).read_all()

        for row_index in range(table.num_rows):
            row = row_to_dict(table, row_index)
            code = str(row.get(CODE_FIELD) or "")
            if normalize_code(code) not in codes:
                continue
            row["_shard"] = arrow_path.name
            row["_row_index"] = row_index
            matches.append(row)
    return matches


def export_rows(rows: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        code = str(row.get(CODE_FIELD) or "")
        title = str(row.get(TITLE_FIELD) or "")
        markdown = str(row.get(MARKDOWN_FIELD) or "").strip()
        html = str(row.get(HTML_FIELD) or "").strip()
        content = clean_markdown_text(markdown or html)
        if not content:
            continue

        output_path = output_dir / f"{safe_stem(code)}.txt"
        output_path.write_text(content, encoding="utf-8")
        artifacts.append(
            {
                "code": code,
                "title": title,
                "url": row.get(URL_FIELD),
                "output_path": str(output_path),
                "shard": row.get("_shard"),
                "row_index": row.get("_row_index"),
                "char_count": len(content),
            }
        )

    return artifacts


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export selected additional legal source documents from Arrow shards to UTF-8 TXT.")
    parser.add_argument(
        "--candidates-json",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "additional_legal_source_candidates.json"),
        help="Path to candidate selection JSON",
    )
    parser.add_argument(
        "--input-dir",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "train"),
        help="Directory containing Arrow shards",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data_pipeline" / "fixtures" / "additional_sources"),
        help="Directory where TXT fixtures will be written",
    )
    parser.add_argument(
        "--code",
        action="append",
        default=[],
        help="Specific document code to export. Can be passed multiple times.",
    )
    parser.add_argument(
        "--use-default-selection",
        action="store_true",
        help="Export the curated default set for occupational safety coverage.",
    )
    parser.add_argument(
        "--output-json",
        default=str(ROOT / "data_pipeline" / "DuLieu_VBPL" / "additional_source_text_exports.json"),
        help="Metadata JSON describing exported TXT files",
    )
    return parser


def main() -> None:
    args = build_cli().parse_args()
    candidates = load_candidates(Path(args.candidates_json))
    requested_codes = set(args.code)
    if args.use_default_selection:
        requested_codes.update(DEFAULT_CODES)
    if not requested_codes:
        requested_codes.update(DEFAULT_CODES)

    candidate_codes = {
        str(row.get("code") or "")
        for row in candidates
        if str(row.get("code") or "") in requested_codes
    }
    explicit_codes = {
        code
        for code in requested_codes
        if code and code not in candidate_codes
    }
    selected_codes = candidate_codes | explicit_codes
    normalized_codes = {normalize_code(code) for code in selected_codes}

    rows = find_candidate_rows(Path(args.input_dir), normalized_codes)
    artifacts = export_rows(rows, Path(args.output_dir))
    exported_codes = {str(item.get("code") or "") for item in artifacts}
    missing_codes = sorted(code for code in selected_codes if code not in exported_codes)

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(artifacts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "requested_code_count": len(requested_codes),
                "matched_candidate_count": len(candidate_codes),
                "explicit_code_count": len(explicit_codes),
                "selected_code_count": len(selected_codes),
                "exported_count": len(artifacts),
                "missing_code_count": len(missing_codes),
                "missing_codes": missing_codes,
                "output_dir": str(Path(args.output_dir)),
                "output_json": str(output_json),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
