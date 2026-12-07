# FILE MAP — backend_api/services/preview_metadata_extractor.py
#
# Vai trò: bổ sung metadata suy ra trong preview khi file thiếu title/code/date.
# `apply_preview_metadata_overrides()` đọc heading, tên file và text để điền
# official title/code/issued date trước khi `enrich_document_metadata()` chạy.
#
# Đây là metadata tạm cho response preview; chỉ khi upload và worker persist thì
# các giá trị mới đi vào MongoDB/Neo4j/MinIO/Qdrant. Nếu không suy ra được field,
# giữ nguyên giá trị parser hoặc None, không tự publish document.

from __future__ import annotations

from pathlib import Path
import re
import unicodedata

from data_pipeline.models import ParsedDocument


_DOC_TYPE_HEADING_LABELS = {
    "nghi dinh": ("Nghị định", "nghi_dinh"),
    "thong tu": ("Thông tư", "thong_tu"),
    "thong tu lien tich": ("Thông tư liên tịch", "thong_tu_lien_tich"),
    "quyet dinh": ("Quyết định", "quyet_dinh"),
    "nghi quyet": ("Nghị quyết", "nghi_quyet"),
    "bo luat": ("Bộ luật", "bo_luat"),
    "luat": ("Luật", "luat"),
    "phap lenh": ("Pháp lệnh", "phap_lenh"),
    "lenh": ("Lệnh", "lenh"),
    "hien phap": ("Hiến pháp", "hien_phap"),
}


def _normalize_ascii(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value or "")
    ascii_like = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return ascii_like.replace("đ", "d").replace("Đ", "D").lower()


def _preview_lines(raw_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in str(raw_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^#+\s*", "", line).strip()
        if line:
            lines.append(line)
    return lines


_OFFICIAL_CODE_PATTERN = re.compile(r"(?:Số|So)\s*:\s*([0-9A-Za-zÀ-ỹ/\-.]+)")
_ISSUED_DATE_PATTERN = re.compile(
    r"ngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(\d{4})",
    re.IGNORECASE,
)


def _looks_like_filename_title(title: str, source_path: str) -> bool:
    raw_title = str(title or "").strip()
    if not raw_title:
        return True
    source_name = Path(source_path).name
    return raw_title == source_name or raw_title == Path(source_name).stem


def _infer_heading_title(raw_text: str) -> tuple[str | None, str | None]:
    lines = _preview_lines(raw_text)[:220]
    if not lines:
        return None, None

    for index, first in enumerate(lines[:180]):
        if first.startswith("<") and first.endswith(">"):
            continue
        if "<table" in first.lower() or "<tr" in first.lower() or "<td" in first.lower() or "<p>" in first.lower():
            continue
        first_norm = _normalize_ascii(first)
        for token, (display, doc_type_code) in _DOC_TYPE_HEADING_LABELS.items():
            if token != first_norm:
                continue
            for candidate in lines[index + 1 : index + 10]:
                if candidate.startswith("<") and candidate.endswith(">"):
                    continue
                if "<table" in candidate.lower() or "<tr" in candidate.lower() or "<td" in candidate.lower():
                    continue
                lowered = _normalize_ascii(candidate)
                if lowered.startswith("can cu "):
                    continue
                if len(candidate) < 4:
                    continue
                return f"{display} {candidate}".strip(), doc_type_code
            return display, doc_type_code
    return None, None


def _infer_official_code_from_filename(source_path: str) -> str | None:
    stem = Path(source_path).stem.strip()
    if not stem:
        return None
    if re.fullmatch(r"[A-Za-z]{1,4}[_\-]\d+[A-Za-z0-9_\-]*", stem):
        return stem.replace("-", "_")
    return None


def _infer_official_code_from_text(raw_text: str) -> str | None:
    match = _OFFICIAL_CODE_PATTERN.search(raw_text[:2000])
    if not match:
        return None
    return re.sub(r"\s+", "", match.group(1)).strip()


def _infer_issued_date_from_text(raw_text: str) -> str | None:
    match = _ISSUED_DATE_PATTERN.search(raw_text[:2000])
    if not match:
        return None
    day, month, year = match.groups()
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def apply_preview_metadata_overrides(document: ParsedDocument, *, source_text: str | None = None) -> None:
    raw_text = str(source_text if source_text is not None else (document.raw_text or ""))
    heading_title, heading_doc_type = _infer_heading_title(raw_text)
    if heading_title:
        document.metadata.setdefault("official_title", heading_title)
        if _looks_like_filename_title(document.title, document.source_path):
            document.title = heading_title
    if heading_doc_type and not document.metadata.get("doc_type"):
        document.metadata["doc_type"] = heading_doc_type

    if not document.metadata.get("official_code"):
        inferred_code = _infer_official_code_from_text(raw_text)
        if inferred_code:
            document.metadata["official_code"] = inferred_code

    if not document.metadata.get("official_code"):
        inferred_code = _infer_official_code_from_filename(document.source_path)
        if inferred_code:
            document.metadata["official_code"] = inferred_code

    if not document.metadata.get("issued_date"):
        inferred_issued_date = _infer_issued_date_from_text(raw_text)
        if inferred_issued_date:
            document.metadata["issued_date"] = inferred_issued_date
