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
