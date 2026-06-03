from __future__ import annotations

from pathlib import Path
import re
import unicodedata

from data_pipeline.models import ArticleChunk, ClauseChunk, ParsedDocument
from data_pipeline.parsers.base import BaseParser


ARTICLE_PATTERN = re.compile(
    r"(?mi)^\s*((?:Điều|ĐIỀU|Dieu|DIEU)\s+(?P<number>\d+[A-Za-z]?))\s*[\.:]?\s*(?P<title>[^\n]*)"
)
CLAUSE_PATTERN = re.compile(r"(?m)^\s*(?P<number>\d+)\.\s+")


def build_doc_code(file_name: str) -> str:
    stem = Path(file_name).stem.upper()
    stem = stem.replace("Đ", "D")
    stem = "".join(ch for ch in unicodedata.normalize("NFKD", stem) if not unicodedata.combining(ch))
    normalized = re.sub(r"[^0-9A-Z]+", "_", stem).strip("_")
    return normalized or "UNKNOWN_DOCUMENT"


def build_doc_id(doc_code: str) -> str:
    return f"DOC_{doc_code}"


def build_article_id(article_number: str, doc_code: str) -> str:
    normalized = re.sub(r"[^0-9A-Z]+", "_", article_number.upper()).strip("_")
    return f"ART_{normalized}_{doc_code}"


def build_clause_id(article_number: str, clause_number: str, doc_code: str) -> str:
    left = re.sub(r"[^0-9A-Z]+", "_", article_number.upper()).strip("_")
    right = re.sub(r"[^0-9A-Z]+", "_", clause_number.upper()).strip("_")
    return f"CLAUSE_{left}_{right}_{doc_code}"


class GenericLegalDocumentParser(BaseParser):
    supported_extensions = (".docx", ".pdf", ".txt")

    def parse(self, file_path: str, raw_text: str, *, law_type: str) -> ParsedDocument:
        file_name = Path(file_path).name
        doc_code = build_doc_code(file_name)
        doc_id = build_doc_id(doc_code)
        articles = self._extract_articles(doc_id=doc_id, doc_code=doc_code, raw_text=raw_text, law_type=law_type)

        return ParsedDocument(
            doc_id=doc_id,
            doc_code=doc_code,
            title=file_name,
            source_path=str(Path(file_path).resolve()),
            law_type=law_type,
            raw_text=raw_text,
            articles=articles,
        )

    def _extract_articles(
        self,
        *,
        doc_id: str,
        doc_code: str,
        raw_text: str,
        law_type: str,
    ) -> list[ArticleChunk]:
        matches = list(ARTICLE_PATTERN.finditer(raw_text))
        if not matches:
            fallback_id = build_article_id("0", doc_code)
            fallback_article = ArticleChunk(
                article_id=fallback_id,
                doc_id=doc_id,
                article_number="0",
                title="Toan van van ban",
                content=raw_text.strip(),
                order=1,
                law_type=law_type,
            )
            return [fallback_article]

        articles: list[ArticleChunk] = []
        for index, match in enumerate(matches, start=1):
            article_number = match.group("number").strip()
            article_title = (match.group("title") or "").strip()
            body_start = match.end()
            body_end = matches[index].start() if index < len(matches) else len(raw_text)
            article_body = raw_text[body_start:body_end].strip()
            article_id = build_article_id(article_number, doc_code)
            clauses = self._extract_clauses(
                article_id=article_id,
                article_number=article_number,
                doc_code=doc_code,
                article_body=article_body,
                law_type=law_type,
            )

            articles.append(
                ArticleChunk(
                    article_id=article_id,
                    doc_id=doc_id,
                    article_number=article_number,
                    title=article_title,
                    content=article_body,
                    order=index,
                    law_type=law_type,
                    clauses=clauses,
                )
            )
        return articles

    def _extract_clauses(
        self,
        *,
        article_id: str,
        article_number: str,
        doc_code: str,
        article_body: str,
        law_type: str,
    ) -> list[ClauseChunk]:
        matches = list(CLAUSE_PATTERN.finditer(article_body))
        if not matches:
            return []

        clauses: list[ClauseChunk] = []
        for index, match in enumerate(matches, start=1):
            clause_number = match.group("number").strip()
            clause_start = match.end()
            clause_end = matches[index].start() if index < len(matches) else len(article_body)
            clause_text = article_body[clause_start:clause_end].strip()
            clause_id = build_clause_id(article_number, clause_number, doc_code)
            clauses.append(
                ClauseChunk(
                    clause_id=clause_id,
                    article_id=article_id,
                    clause_number=clause_number,
                    text=clause_text,
                    order=index,
                    law_type=law_type,
                )
            )
        return clauses
