from .base import BaseParser
from .legal_text import GenericLegalDocumentParser
from .labor_legal import LaborLegalDocumentParser

__all__ = ["BaseParser", "GenericLegalDocumentParser", "LaborLegalDocumentParser"]
