from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.parsers import LaborLegalDocumentParser  # noqa: E402
from data_pipeline.text_extraction import extract_text  # noqa: E402


def print_json_payload(text: str) -> None:
    try:
        sys.stdout.write(text + "\n")
    except UnicodeEncodeError:
        payload = json.loads(text)
        sys.stdout.write(json.dumps(payload, ensure_ascii=True, indent=2) + "\n")


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect labor parser output without touching DB services.")
    parser.add_argument("file_path", help="Path to a local labor-related document.")
    parser.add_argument("--law-type", default="labor", help="Law type to pass into parser.")
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional JSON output path. If omitted, prints to stdout.",
    )
    return parser


def main() -> None:
    args = build_cli().parse_args()
    parser = LaborLegalDocumentParser()
    raw_text = extract_text(args.file_path)
    document = parser.parse(args.file_path, raw_text, law_type=args.law_type)
    payload = {
        "document": document.summary(),
        "document_metadata": document.metadata,
        "articles": [
            {
                "article_id": article.article_id,
                "article_number": article.article_number,
                "title": article.title,
                "metadata": article.metadata,
                "clauses": [
                    {
                        "clause_id": clause.clause_id,
                        "clause_number": clause.clause_number,
                        "metadata": clause.metadata,
                    }
                    for clause in article.clauses
                ],
            }
            for article in document.articles
        ],
    }
    output = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(output, encoding="utf-8")
    else:
        print_json_payload(output)


if __name__ == "__main__":
    main()
