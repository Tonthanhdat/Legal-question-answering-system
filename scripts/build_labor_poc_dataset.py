from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import unicodedata

import pyarrow as pa
import pyarrow.ipc as ipc


TITLE_FIELD = "Ti\u00eau \u0111\u1ec1"
CODE_FIELD = "S\u1ed1 k\u00fd hi\u1ec7u"
DOC_TYPE_FIELD = "Lo\u1ea1i v\u0103n b\u1ea3n"
ISSUED_FIELD = "Ng\u00e0y ban h\u00e0nh"
URL_FIELD = "url"

LABOR_TITLE_EXACT = "Bộ luật Lao động"
LABOR_CODE_EXACT = "45/2019/QH14"
SANCTION_CODE_EXACT = "12/2022/NĐ-CP"
SANCTION_TITLE_SUBSTRING = "xử phạt vi phạm hành chính trong lĩnh vực lao động"


def normalize_text(value: str | None) -> str:
    raw = value or ""
    decomposed = unicodedata.normalize("NFKD", raw)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    lowered = without_marks.replace("đ", "d").replace("Đ", "D").lower().strip()
    return re.sub(r"\s+", " ", lowered)


LABOR_TITLE_NORMALIZED = normalize_text(LABOR_TITLE_EXACT)
LABOR_CODE_NORMALIZED = normalize_text(LABOR_CODE_EXACT)
SANCTION_CODE_NORMALIZED = normalize_text(SANCTION_CODE_EXACT)
SANCTION_TITLE_NORMALIZED = normalize_text(SANCTION_TITLE_SUBSTRING)


@dataclass(frozen=True, slots=True)
class TargetRule:
    key: str
    description: str

    def matches(self, *, title: str, code: str) -> bool:
        normalized_title = normalize_text(title)
        normalized_code = normalize_text(code)

        if self.key == "labor_code_45_2019_qh14":
            return normalized_code == LABOR_CODE_NORMALIZED or normalized_title == LABOR_TITLE_NORMALIZED

        if self.key == "sanction_code_12_2022_nd_cp":
            return normalized_code == SANCTION_CODE_NORMALIZED

        raise ValueError(f"Unsupported target rule: {self.key}")


TARGET_RULES = (
    TargetRule(
        key="labor_code_45_2019_qh14",
        description="Bo luat Lao dong - 45/2019/QH14",
    ),
    TargetRule(
        key="sanction_code_12_2022_nd_cp",
        description="Nghi dinh xu phat lao dong - 12/2022/ND-CP",
    ),
)


def row_to_dict(table: pa.Table, row_index: int) -> dict[str, object]:
    return {name: table[name][row_index].as_py() for name in table.column_names}


def build_candidate(row: dict[str, object], *, shard_name: str, row_index: int) -> dict[str, object]:
    return {
        "shard": shard_name,
        "row_index": row_index,
        "id": row.get("id"),
        "title": row.get(TITLE_FIELD),
        "code": row.get(CODE_FIELD),
        "doc_type": row.get(DOC_TYPE_FIELD),
        "issued_date": row.get(ISSUED_FIELD),
        "url": row.get(URL_FIELD),
    }


def collect_candidates(row: dict[str, object], *, shard_name: str, row_index: int) -> list[tuple[str, dict[str, object]]]:
    title = str(row.get(TITLE_FIELD) or "")
    code = str(row.get(CODE_FIELD) or "")
    doc_type = str(row.get(DOC_TYPE_FIELD) or "")
    normalized_title = normalize_text(title)
    normalized_code = normalize_text(code)
    candidate = build_candidate(row, shard_name=shard_name, row_index=row_index)
    matches: list[tuple[str, dict[str, object]]] = []

    if "lao dong" in normalized_title or normalized_code == LABOR_CODE_NORMALIZED:
        matches.append(("labor_related", candidate))

    if normalized_code == SANCTION_CODE_NORMALIZED or SANCTION_TITLE_NORMALIZED in normalized_title:
        matches.append(("sanction_related", candidate))

    if doc_type == "Bộ luật":
        matches.append(("all_bo_luat_documents", candidate))

    return matches


def write_arrow_dataset(rows: list[dict[str, object]], *, schema: pa.Schema, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema) if rows else pa.Table.from_pylist([], schema=schema)
    with output_path.open("wb") as handle:
        with ipc.new_stream(handle, table.schema) as writer:
            writer.write_table(table)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Build a seed Arrow dataset for the labor sanctions POC.")
    parser.add_argument(
        "--input-dir",
        default=r"d:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\train",
        help="Directory containing HuggingFace Arrow shards.",
    )
    parser.add_argument(
        "--output-arrow",
        default=r"d:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\labor_poc_dataset.arrow",
        help="Output Arrow file for the isolated seed dataset.",
    )
    parser.add_argument(
        "--output-report",
        default=r"d:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\labor_poc_report.json",
        help="JSON report with found and missing targets.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_arrow = Path(args.output_arrow)
    output_report = Path(args.output_report)

    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    selected_rows: list[dict[str, object]] = []
    selected_keys: set[tuple[str, object]] = set()
    matched_targets: dict[str, list[dict[str, object]]] = {rule.key: [] for rule in TARGET_RULES}
    candidate_buckets: dict[str, list[dict[str, object]]] = {
        "labor_related": [],
        "sanction_related": [],
        "all_bo_luat_documents": [],
    }

    schema: pa.Schema | None = None

    for arrow_path in sorted(input_dir.glob("data-*.arrow")):
        with pa.memory_map(str(arrow_path), "r") as source:
            table = ipc.open_stream(source).read_all()

        if schema is None:
            schema = table.schema

        for row_index in range(table.num_rows):
            row = row_to_dict(table, row_index)
            title = str(row.get(TITLE_FIELD) or "")
            code = str(row.get(CODE_FIELD) or "")

            for bucket_name, candidate in collect_candidates(row, shard_name=arrow_path.name, row_index=row_index):
                if len(candidate_buckets[bucket_name]) < 30:
                    candidate_buckets[bucket_name].append(candidate)

            for rule in TARGET_RULES:
                if not rule.matches(title=title, code=code):
                    continue

                row_key = (rule.key, row.get("id"))
                if row_key in selected_keys:
                    continue

                selected_keys.add(row_key)
                selected_rows.append(row)
                matched_targets[rule.key].append(
                    {
                        "shard": arrow_path.name,
                        "row_index": row_index,
                        "id": row.get("id"),
                        "title": row.get(TITLE_FIELD),
                        "code": row.get(CODE_FIELD),
                        "doc_type": row.get(DOC_TYPE_FIELD),
                        "issued_date": row.get(ISSUED_FIELD),
                        "url": row.get(URL_FIELD),
                    }
                )

    if schema is None:
        raise SystemExit(f"No Arrow shards found in {input_dir}")

    write_arrow_dataset(selected_rows, schema=schema, output_path=output_arrow)

    report = {
        "input_dir": str(input_dir),
        "output_arrow": str(output_arrow),
        "selected_row_count": len(selected_rows),
        "targets": [
            {
                "key": rule.key,
                "description": rule.description,
                "found_count": len(matched_targets[rule.key]),
                "found_rows": matched_targets[rule.key],
                "status": "found" if matched_targets[rule.key] else "missing",
            }
            for rule in TARGET_RULES
        ],
        "candidate_buckets": candidate_buckets,
    }

    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
