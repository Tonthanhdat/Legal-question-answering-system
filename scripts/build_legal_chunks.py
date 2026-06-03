from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.legal_chunk_builder import LegalChunkBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build legal_chunks.jsonl from local legal corpus parquet files.")
    parser.add_argument("--content", required=True, help="Path to content parquet file or parquet shard directory.")
    parser.add_argument("--metadata", required=True, help="Path to metadata parquet file.")
    parser.add_argument("--output", required=True, help="Output JSONL path for legal chunks.")
    parser.add_argument("--limit-docs", type=int, default=None, help="Optional number of documents to process.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    builder = LegalChunkBuilder()
    stats = builder.build_chunks(
        content_path=args.content,
        metadata_path=args.metadata,
        output_path=args.output,
        limit_docs=args.limit_docs,
    )
    print(json.dumps({"output": str(Path(args.output).resolve()), "stats": stats.as_dict()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
