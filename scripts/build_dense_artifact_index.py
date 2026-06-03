from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local dense embedding index for artifact chunks.")
    parser.add_argument("--chunks", required=True, help="Path to chunks.jsonl.")
    parser.add_argument("--output", required=True, help="Path to output .npz dense index.")
    parser.add_argument(
        "--model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="SentenceTransformer model name.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Embedding device. 'auto' prefers CUDA when available.",
    )
    return parser.parse_args()


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _chunk_text(row: dict) -> str:
    title = str(row.get("title") or "")
    article_title = str(row.get("article_title") or "")
    text = str(row.get("text") or "")
    return "\n".join(part for part in (title, article_title, text) if part)


def _resolve_device(requested: str) -> str:
    import torch

    requested = str(requested or "auto").strip().lower()
    if requested == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> int:
    args = parse_args()
    chunks_path = Path(args.chunks)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer

    rows = _load_jsonl(chunks_path)
    texts = [_chunk_text(row) for row in rows]
    chunk_ids = np.asarray([str(row["chunk_id"]) for row in rows], dtype=str)

    device = _resolve_device(args.device)
    model = SentenceTransformer(args.model, device=device)
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    np.savez_compressed(
        output_path,
        embeddings=embeddings,
        chunk_ids=chunk_ids,
        model_name=np.asarray([args.model]),
    )

    print(
        json.dumps(
            {
                "chunks": str(chunks_path),
                "output": str(output_path),
                "model": args.model,
                "device": device,
                "rows_indexed": len(rows),
                "embedding_dim": int(embeddings.shape[1]) if len(rows) else 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
