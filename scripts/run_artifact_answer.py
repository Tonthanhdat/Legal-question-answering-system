from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_rag_engine.artifact_answer import ArtifactGraphRAG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run grounded answer generation directly on artifact chunks and graph.")
    parser.add_argument("--chunks", required=True, help="Path to legal chunks JSONL.")
    parser.add_argument("--nodes", required=True, help="Path to graph nodes JSONL.")
    parser.add_argument("--edges", required=True, help="Path to graph edges JSONL.")
    parser.add_argument("--dense-index", default=None, help="Optional dense index .npz path.")
    parser.add_argument("--query", required=True, help="User query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieval results to keep.")
    parser.add_argument("--retrieval-mode", choices=("bm25", "dense", "hybrid"), default="bm25", help="Base retrieval mode.")
    parser.add_argument("--use-graph", action="store_true", help="Enable graph expansion.")
    parser.add_argument("--graph-hops", type=int, default=1, help="Graph hop depth.")
    parser.add_argument("--graph-limit", type=int, default=10, help="Graph neighbors per seed.")
    parser.add_argument("--graph-profile", choices=("balanced", "safe", "interdoc", "structure"), default="balanced", help="Graph expansion profile.")
    parser.add_argument("--rerank", action="store_true", help="Enable reranking.")
    parser.add_argument("--rerank-depth", type=int, default=20, help="How many candidates to rerank.")
    parser.add_argument("--synthesize", action="store_true", help="Enable API synthesis if configured.")
    parser.add_argument("--field", default=None, help="Optional field filter.")
    parser.add_argument("--doc-type", default=None, help="Optional document type filter.")
    parser.add_argument("--status", default=None, help="Optional status filter.")
    parser.add_argument("--agency", default=None, help="Optional agency filter.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = ArtifactGraphRAG(
        chunks_path=args.chunks,
        nodes_path=args.nodes,
        edges_path=args.edges,
        dense_index_path=args.dense_index,
    )
    answer = engine.answer(
        args.query,
        top_k=args.top_k,
        retrieval_mode=args.retrieval_mode,
        use_graph=args.use_graph,
        graph_hops=args.graph_hops,
        graph_limit=args.graph_limit,
        graph_profile=args.graph_profile,
        rerank=args.rerank,
        rerank_depth=args.rerank_depth,
        synthesize=args.synthesize,
        filters={
            "field": args.field,
            "doc_type": args.doc_type,
            "status": args.status,
            "agency": args.agency,
        },
    )
    print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
