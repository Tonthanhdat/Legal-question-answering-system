from __future__ import annotations

from html import unescape
from html.parser import HTMLParser
import re


_BLOCK_TAGS = {
    "br",
    "div",
    "p",
    "section",
    "article",
    "header",
    "footer",
    "li",
    "ul",
    "ol",
    "table",
    "tr",
    "td",
    "th",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}

_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")


class _LegalHTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # type: ignore[override]
        if tag.lower() in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:  # type: ignore[override]
        if tag.lower() in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:  # type: ignore[override]
        if data:
            self._parts.append(data)

    def handle_entityref(self, name: str) -> None:  # type: ignore[override]
        self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:  # type: ignore[override]
        self._parts.append(f"&#{name};")

    def get_text(self) -> str:
        return "".join(self._parts)


def looks_like_html(text: str) -> bool:
    return bool(_TAG_PATTERN.search(text))


def clean_legal_text(text: str) -> str:
    """Normalize dataset content while preserving legal structure line breaks."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if looks_like_html(cleaned):
        stripper = _LegalHTMLStripper()
        stripper.feed(cleaned)
        stripper.close()
        cleaned = stripper.get_text()

    cleaned = unescape(cleaned)
    cleaned = cleaned.replace("\xa0", " ")
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = _MULTI_NEWLINE_PATTERN.sub("\n\n", cleaned)
    return cleaned.strip()
