from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.legal_graph_builder import LegalGraphBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build graph JSONL artifacts from legal chunks and relationships parquet.")
    parser.add_argument("--chunks", required=True, help="Path to legal_chunks.jsonl.")
    parser.add_argument("--relationships", required=True, help="Path to relationships parquet.")
    parser.add_argument("--nodes-out", required=True, help="Output JSONL path for graph nodes.")
    parser.add_argument("--edges-out", required=True, help="Output JSONL path for graph edges.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    builder = LegalGraphBuilder()
    stats = builder.build_graph(
        chunks_path=args.chunks,
        relationships_path=args.relationships,
        nodes_out=args.nodes_out,
        edges_out=args.edges_out,
    )
    print(
        json.dumps(
            {
                "nodes_out": str(Path(args.nodes_out).resolve()),
                "edges_out": str(Path(args.edges_out).resolve()),
                "stats": stats.as_dict(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
