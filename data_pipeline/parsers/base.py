# FILE MAP — data_pipeline/parsers/base.py
#
# Vai trò: interface `BaseParser` cho mọi parser văn bản pháp luật. Pipeline chọn
# parser theo law_type/tên file rồi gọi `parse(source_name, raw_text, law_type)`.
# Parser phải trả về một `ParsedDocument` có identity, articles, clauses và metadata.
#
# Các implementation runtime: `GenericLegalDocumentParser` cho văn bản chung và
# `LaborLegalDocumentParser` cho Bộ luật Lao động/nghị định xử phạt lao động.

from __future__ import annotations

from abc import ABC, abstractmethod

from data_pipeline.models import ParsedDocument


class BaseParser(ABC):
    supported_extensions: tuple[str, ...] = ()

    def can_parse(self, file_path: str) -> bool:
        return file_path.lower().endswith(self.supported_extensions)

    @abstractmethod
    def parse(self, file_path: str, raw_text: str, *, law_type: str) -> ParsedDocument:
        raise NotImplementedError
