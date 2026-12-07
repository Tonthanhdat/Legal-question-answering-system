# FILE MAP — data_pipeline/main_pipeline.py
#
# Vai trò: facade/CLI đồng bộ cho ingestion. `process_law_document()` mở context
# `IngestionPipeline`, gọi `process_file()` và trả dict serializable; worker
# Celery cũng dùng đúng hàm này nên CLI và runtime worker dùng chung logic.
# `build_cli()`/`main()` chỉ là entry point chạy thủ công, không phải API server.

from __future__ import annotations

import argparse
import json
import logging

from data_pipeline.pipeline import IngestionPipeline


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def process_law_document(
    file_path: str,
    *,
    law_type: str = "general",
    metadata_overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    with IngestionPipeline() as pipeline:
        result = pipeline.process_file(file_path, law_type=law_type, metadata_overrides=metadata_overrides)
    return result.as_dict()


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the legal document ingestion pipeline.")
    parser.add_argument("file_path", help="Path to the .docx, .pdf, or .txt document.")
    parser.add_argument("--law-type", default="general", help="Law domain used for metadata routing.")
    return parser


def main() -> None:
    args = build_cli().parse_args()
    result = process_law_document(args.file_path, law_type=args.law_type)
    print(json.dumps(result, ensure_ascii=False, default=str, indent=2))


if __name__ == "__main__":
    main()
