from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.text_extraction import extract_text  # noqa: E402


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export labor seed documents to UTF-8 .txt fixtures.")
    parser.add_argument(
        "--labor-doc",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_Test\45_2019_QH14_333670.doc",
        help="Path to the labor code source document.",
    )
    parser.add_argument(
        "--sanction-doc",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_Test\12_2022_ND-CP_479312.doc",
        help="Path to the sanctions decree source document.",
    )
    parser.add_argument(
        "--output-dir",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\fixtures\labor_seed",
        help="Directory to write .txt fixtures into.",
    )
    return parser


def export_one(input_path: str, output_path: Path) -> dict[str, object]:
    text = extract_text(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return {
        "input_path": str(Path(input_path).resolve()),
        "output_path": str(output_path.resolve()),
        "char_count": len(text),
    }


def main() -> None:
    args = build_cli().parse_args()
    output_dir = Path(args.output_dir)
    labor_out = output_dir / "45_2019_QH14_333670.txt"
    sanction_out = output_dir / "12_2022_ND_CP_479312.txt"

    results = {
        "labor_doc": export_one(args.labor_doc, labor_out),
        "sanction_doc": export_one(args.sanction_doc, sanction_out),
    }
    print(results)


if __name__ == "__main__":
    main()
