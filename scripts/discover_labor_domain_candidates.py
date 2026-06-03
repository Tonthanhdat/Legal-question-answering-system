from __future__ import annotations

import argparse
from collections import Counter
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
AUTHORITY_FIELD = "C\u01a1 quan ban h\u00e0nh/ Ch\u1ee9c danh / Ng\u01b0\u1eddi k\u00fd"
SECTOR_FIELD = "Ng\u00e0nh"
FIELD_FIELD = "L\u0129nh v\u1ef1c"
MARKDOWN_FIELD = "markdown_content"
HTML_FIELD = "html_content"
URL_FIELD = "url"

LABOR_LAW_CODE = "45/2019/QH14"
LABOR_LAW_TITLE = "Bộ luật Lao động"
SANCTION_CODE = "12/2022/NĐ-CP"
SANCTION_TITLE = "Quy định xử phạt vi phạm hành chính trong lĩnh vực lao động"

TITLE_KEYWORDS = {
    "lao dong": 20,
    "nguoi lao dong": 14,
    "hop dong lao dong": 16,
    "an toan, ve sinh lao dong": 24,
    "tai nan lao dong": 20,
    "benh nghe nghiep": 20,
    "kiem dinh ky thuat an toan": 18,
    "quan trac moi truong lao dong": 18,
    "tien luong": 16,
    "lam them gio": 18,
    "thoi gio lam viec": 18,
    "thoi gio nghi ngoi": 18,
    "bao hiem xa hoi": 14,
    "thoa uoc lao dong tap the": 16,
    "tranh chap lao dong": 16,
    "dinh cong": 12,
    "viec lam": 10,
    "xu phat": 12,
    "vi pham hanh chinh": 12,
}

AUTHORITY_KEYWORDS = {
    "bộ lao động - thương binh và xã hội": 24,
    "bo lao dong - thuong binh va xa hoi": 24,
    "blđtbxh": 24,
    "bldtbxh": 24,
}

INTRO_PATTERNS = (
    ("references_labor_law_code", re.compile(r"45/2019/qh14", re.IGNORECASE), 40),
    ("references_labor_law_title", re.compile(r"b[oộ]\s+lu[aậ]t\s+lao\s+[dđ]ộng", re.IGNORECASE), 38),
    ("references_sanction_code", re.compile(r"12/2022/n[đd]-cp", re.IGNORECASE), 18),
)


def normalize_text(value: str | None) -> str:
    raw = value or ""
    decomposed = unicodedata.normalize("NFKD", raw)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    lowered = without_marks.replace("đ", "d").replace("Đ", "D").lower().strip()
    return re.sub(r"\s+", " ", lowered)


def first_lines(text: str, limit: int = 12) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines[:limit])


def row_to_dict(table: pa.Table, row_index: int) -> dict[str, object]:
    return {name: table[name][row_index].as_py() for name in table.column_names}


@dataclass(slots=True)
class ScoredCandidate:
    row: dict[str, object]
    score: int
    reasons: list[str]
    shard: str
    row_index: int
    predicted_bucket: str

    def to_report_dict(self) -> dict[str, object]:
        return {
            "shard": self.shard,
            "row_index": self.row_index,
            "id": self.row.get("id"),
            "title": self.row.get(TITLE_FIELD),
            "code": self.row.get(CODE_FIELD),
            "doc_type": self.row.get(DOC_TYPE_FIELD),
            "issued_date": self.row.get(ISSUED_FIELD),
            "authority": self.row.get(AUTHORITY_FIELD),
            "sector": self.row.get(SECTOR_FIELD),
            "field": self.row.get(FIELD_FIELD),
            "url": self.row.get(URL_FIELD),
            "score": self.score,
            "predicted_bucket": self.predicted_bucket,
            "reasons": self.reasons,
        }


def infer_bucket(*, normalized_title: str, reasons: list[str]) -> str:
    if (
        "title:an toan, ve sinh lao dong" in reasons
        or "title:tai nan lao dong" in reasons
        or "title:benh nghe nghiep" in reasons
        or "title:kiem dinh ky thuat an toan" in reasons
        or "title:quan trac moi truong lao dong" in reasons
    ):
        return "occupational_safety"
    if "exact_sanction_code" in reasons or "title:xu phat" in reasons or "title:vi pham hanh chinh" in reasons:
        return "sanction"
    if "title:thoi gio lam viec" in reasons or "title:thoi gio nghi ngoi" in reasons:
        return "working_time"
    if "title:tien luong" in reasons:
        return "wage"
    if "title:bao hiem xa hoi" in reasons:
        return "social_insurance"
    if (
        "title:hop dong lao dong" in reasons
        or "title:tranh chap lao dong" in reasons
        or "title:thoa uoc lao dong tap the" in reasons
        or "title:viec lam" in reasons
    ):
        return "employment_relation"
    if "lao dong" in normalized_title:
        return "labor_general"
    return "labor_related_other"


def score_candidate(row: dict[str, object], *, shard: str, row_index: int) -> ScoredCandidate | None:
    title = str(row.get(TITLE_FIELD) or "")
    code = str(row.get(CODE_FIELD) or "")
    doc_type = str(row.get(DOC_TYPE_FIELD) or "")
    authority = str(row.get(AUTHORITY_FIELD) or "")
    markdown = str(row.get(MARKDOWN_FIELD) or "")
    html = str(row.get(HTML_FIELD) or "")

    normalized_title = normalize_text(title)
    normalized_code = normalize_text(code)
    normalized_authority = normalize_text(authority)
    normalized_intro = normalize_text(first_lines(markdown or html))

    score = 0
    reasons: list[str] = []

    if normalized_code == normalize_text(LABOR_LAW_CODE):
        score += 200
        reasons.append("exact_labor_law_code")

    if normalized_title == normalize_text(LABOR_LAW_TITLE):
        score += 180
        reasons.append("exact_labor_law_title")

    if normalized_code == normalize_text(SANCTION_CODE):
        score += 160
        reasons.append("exact_sanction_code")

    if normalize_text(SANCTION_TITLE) in normalized_title:
        score += 120
        reasons.append("exact_sanction_title_family")

    for keyword, weight in AUTHORITY_KEYWORDS.items():
        if keyword in normalized_authority:
            score += weight
            reasons.append(f"authority:{keyword}")

    if normalized_code.endswith("/tt-bldtbxh"):
        score += 22
        reasons.append("code_suffix:tt-bldtbxh")

    if normalized_code.endswith("/nd-cp") and "lao dong" in normalized_title:
        score += 12
        reasons.append("government_decree_labor_title")

    for keyword, weight in TITLE_KEYWORDS.items():
        if keyword in normalized_title:
            score += weight
            reasons.append(f"title:{keyword}")

    for reason, pattern, weight in INTRO_PATTERNS:
        if pattern.search(normalized_intro):
            score += weight
            reasons.append(reason)

    if doc_type in {"Luật", "Bộ luật"} and "lao dong" in normalized_title:
        score += 30
        reasons.append("law_or_code_with_labor_title")

    if score == 0:
        return None

    return ScoredCandidate(
        row=row,
        score=score,
        reasons=reasons,
        shard=shard,
        row_index=row_index,
        predicted_bucket=infer_bucket(normalized_title=normalized_title, reasons=reasons),
    )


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

    parser = argparse.ArgumentParser(description="Discover labor-domain candidates from VBPL Arrow shards.")
    parser.add_argument(
        "--input-dir",
        default=r"d:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\train",
        help="Directory containing HuggingFace Arrow shards.",
    )
    parser.add_argument(
        "--output-arrow",
        default=r"d:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\labor_domain_candidates.arrow",
        help="Output Arrow file with scored labor-domain candidates.",
    )
    parser.add_argument(
        "--output-report",
        default=r"d:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\labor_domain_candidates_report.json",
        help="JSON report with top-scored candidates and summary.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=20,
        help="Minimum score required to keep a candidate in the Arrow subset.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=100,
        help="Number of top candidates to keep in the JSON report.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_arrow = Path(args.output_arrow)
    output_report = Path(args.output_report)

    candidates: list[ScoredCandidate] = []
    schema: pa.Schema | None = None

    for arrow_path in sorted(input_dir.glob("data-*.arrow")):
        with pa.memory_map(str(arrow_path), "r") as source:
            table = ipc.open_stream(source).read_all()

        if schema is None:
            schema = table.schema

        for row_index in range(table.num_rows):
            row = row_to_dict(table, row_index)
            candidate = score_candidate(row, shard=arrow_path.name, row_index=row_index)
            if candidate is not None:
                candidates.append(candidate)

    if schema is None:
        raise SystemExit(f"No Arrow shards found in {input_dir}")

    candidates.sort(key=lambda item: (-item.score, str(item.row.get(CODE_FIELD) or ""), str(item.row.get("id") or "")))

    selected_rows = [candidate.row for candidate in candidates if candidate.score >= args.min_score]
    selected_bucket_counts = Counter(
        candidate.predicted_bucket for candidate in candidates if candidate.score >= args.min_score
    )
    write_arrow_dataset(selected_rows, schema=schema, output_path=output_arrow)

    report = {
        "input_dir": str(input_dir),
        "output_arrow": str(output_arrow),
        "min_score": args.min_score,
        "candidate_count_total": len(candidates),
        "candidate_count_selected": len(selected_rows),
        "selected_bucket_counts": dict(selected_bucket_counts),
        "top_candidates": [candidate.to_report_dict() for candidate in candidates[: args.top_n]],
        "core_targets": {
            "labor_law_45_2019_qh14_present": any(
                normalize_text(str(candidate.row.get(CODE_FIELD) or "")) == normalize_text(LABOR_LAW_CODE)
                for candidate in candidates
            ),
            "sanction_decree_12_2022_nd_cp_present": any(
                normalize_text(str(candidate.row.get(CODE_FIELD) or "")) == normalize_text(SANCTION_CODE)
                for candidate in candidates
            ),
        },
    }

    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
