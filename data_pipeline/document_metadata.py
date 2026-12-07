# FILE MAP — data_pipeline/document_metadata.py
#
# Vai trò: suy luận metadata chuẩn từ title/raw_text/official_code và làm giàu
# ParsedDocument trước khi persist. Các hàm `infer_doc_type`, `infer_issuing_body`,
# `infer_issued_date`, `infer_legal_domain`, `infer_collection_title` dùng rule
# text/filename, không gọi LLM hay database.
#
# `enrich_document_metadata(document)` là entry point; nó điền các field còn thiếu
# và đồng bộ metadata document/article/clause cần cho search, filter, graph và
# vector payload. Metadata override từ upload được áp dụng trước enrichment nên
# giá trị người dùng nhập có thể thắng giá trị suy luận.

from __future__ import annotations

from pathlib import Path
import re
import unicodedata

from data_pipeline.models import ParsedDocument
from data_pipeline.text_normalization import normalize_search_text


_DATE_SLASH_PATTERN = re.compile(r"\b(?P<day>\d{1,2})/(?P<month>\d{1,2})/(?P<year>\d{4})\b")
_DATE_TEXT_PATTERN = re.compile(
    r"ngay\s+(?P<day>\d{1,2})\s+thang\s+(?P<month>\d{1,2})\s+nam\s+(?P<year>\d{4})",
    re.IGNORECASE,
)

_DOC_TYPE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("hien_phap", ("hien phap",)),
    ("bo_luat", ("bo luat",)),
    ("luat", (" luat ", "cua quoc hoi")),
    ("nghi_dinh", ("nghi dinh",)),
    ("thong_tu_lien_tich", ("thong tu lien tich",)),
    ("thong_tu", ("thong tu",)),
    ("nghi_quyet_lien_tich", ("nghi quyet lien tich",)),
    ("nghi_quyet", ("nghi quyet",)),
    ("quyet_dinh", ("quyet dinh",)),
    ("phap_lenh", ("phap lenh",)),
    ("lenh", (" lenh ",)),
]

_ISSUING_BODY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Quoc hoi", ("quoc hoi",)),
    ("Uy ban Thuong vu Quoc hoi", ("uy ban thuong vu quoc hoi",)),
    ("Chu tich nuoc", ("chu tich nuoc",)),
    ("Chinh phu", ("chinh phu",)),
    ("Thu tuong Chinh phu", ("thu tuong chinh phu",)),
    ("Hoi dong tham phan Toa an nhan dan toi cao", ("hoi dong tham phan toa an nhan dan toi cao",)),
    ("Toa an nhan dan toi cao", ("toa an nhan dan toi cao",)),
    ("Vien kiem sat nhan dan toi cao", ("vien kiem sat nhan dan toi cao",)),
    ("Bo Lao dong - Thuong binh va Xa hoi", ("bo lao dong thuong binh va xa hoi",)),
    ("Bo Tu phap", ("bo tu phap",)),
]

_LABOR_COLLECTION_TOKENS = (
    "lao dong",
    "bao hiem xa hoi",
    "an toan ve sinh lao dong",
    "viec lam",
    "nguoi giup viec gia dinh",
)


def _ascii_slug(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_only = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "_", ascii_only.lower()).strip("_")


def _first_matching_rule(text: str, rules: list[tuple[str, tuple[str, ...]]]) -> str | None:
    for output, tokens in rules:
        if any(token in text for token in tokens):
            return output
    return None


def infer_doc_type(*, title: str, raw_text: str, official_code: str) -> str | None:
    haystack = normalize_search_text(f"{title}\n{official_code}\n{raw_text[:1500]}")
    return _first_matching_rule(haystack, _DOC_TYPE_RULES)


def infer_issuing_body(*, title: str, raw_text: str, official_title: str) -> str | None:
    haystack = normalize_search_text(f"{title}\n{official_title}\n{raw_text[:2000]}")
    return _first_matching_rule(haystack, _ISSUING_BODY_RULES)


def infer_issued_date(raw_text: str) -> str | None:
    # Dates in the legal basis section ("Căn cứ ... ngày ...") are not the
    # instrument's issuance date. Only infer from the document header before
    # the first legal-basis paragraph; when that header is missing, leave the
    # date unset for explicit metadata or later enrichment.
    intro = raw_text[:2500]
    legal_basis = re.search(r"(?i)\bcăn\s+cứ\b", intro)
    if legal_basis:
        intro = intro[: legal_basis.start()]
    else:
        intro = intro[:800]

    slash_match = _DATE_SLASH_PATTERN.search(intro)
    if slash_match:
        day = int(slash_match.group("day"))
        month = int(slash_match.group("month"))
        year = int(slash_match.group("year"))
        return f"{year:04d}-{month:02d}-{day:02d}"

    normalized_intro = normalize_search_text(intro)
    text_match = _DATE_TEXT_PATTERN.search(normalized_intro)
    if text_match:
        day = int(text_match.group("day"))
        month = int(text_match.group("month"))
        year = int(text_match.group("year"))
        return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def infer_legal_domain(*, law_type: str, title: str, raw_text: str, doc_role: str | None) -> str | None:
    if law_type == "labor" or (doc_role or "").startswith("labor"):
        return "labor"

    haystack = normalize_search_text(f"{title}\n{raw_text[:2000]}")
    if any(token in haystack for token in _LABOR_COLLECTION_TOKENS):
        return "labor"
    return law_type or "general"


def infer_collection_title(
    *,
    title: str,
    official_title: str,
    legal_domain: str | None,
    doc_role: str | None,
) -> str | None:
    selected_title = official_title.strip() or title.strip()
    normalized = normalize_search_text(selected_title)

    if doc_role == "labor_code" or "bo luat lao dong" in normalized:
        return "Bo luat Lao dong"
    if legal_domain == "labor":
        return "Bo luat Lao dong"
    return None


def enrich_document_metadata(document: ParsedDocument) -> None:
    metadata = document.metadata
    official_title = str(metadata.get("official_title") or "").strip()
    official_code = str(metadata.get("official_code") or "").strip()
    doc_role = str(metadata.get("doc_role") or "").strip() or None

    title = document.title.strip()
    raw_text = document.raw_text

    doc_type = metadata.get("doc_type") or infer_doc_type(
        title=title,
        raw_text=raw_text,
        official_code=official_code,
    )
    issuing_body = metadata.get("issuing_body") or infer_issuing_body(
        title=title,
        raw_text=raw_text,
        official_title=official_title,
    )
    issued_date = metadata.get("issued_date") or infer_issued_date(raw_text)
    legal_domain = metadata.get("legal_domain") or infer_legal_domain(
        law_type=document.law_type,
        title=title,
        raw_text=raw_text,
        doc_role=doc_role,
    )
    collection_title = metadata.get("collection_title") or infer_collection_title(
        title=title,
        official_title=official_title,
        legal_domain=legal_domain,
        doc_role=doc_role,
    )
    collection_key = metadata.get("collection_key")
    if not collection_key and collection_title:
        collection_key = _ascii_slug(collection_title)

    if doc_type:
        metadata["doc_type"] = doc_type
    if issuing_body:
        metadata["issuing_body"] = issuing_body
    if issued_date:
        metadata["issued_date"] = issued_date
    if legal_domain:
        metadata["legal_domain"] = legal_domain
    if collection_title:
        metadata["collection_title"] = collection_title
    if collection_key:
        metadata["collection_key"] = collection_key

    if not metadata.get("official_title") and title:
        metadata["official_title"] = title
    if not metadata.get("version_group") and official_code:
        metadata["version_group"] = official_code
    if not metadata.get("source_file_name"):
        metadata["source_file_name"] = Path(document.source_path).name
