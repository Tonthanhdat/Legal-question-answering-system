# FILE MAP — data_pipeline/text_normalization.py
#
# Vai trò: chuẩn hóa tiếng Việt và text pháp luật cho search/ranking. Hàm trung
# tâm `normalize_search_text()` thường lower-case, bỏ dấu/chuẩn hóa whitespace và
# ký tự để query, title, official code và raw text so sánh nhất quán.
#
# File này không thay đổi nội dung pháp lý lưu trữ; chỉ tạo representation phục vụ
# matching. Vì các anchor trong query.py và query_router.py phụ thuộc output này,
# mọi thay đổi ở đây có thể làm đổi law-type inference, score và kết quả RAG.

from __future__ import annotations

import re
import unicodedata


WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_search_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    normalized = (
        without_marks.replace("đ", "d")
        .replace("Đ", "D")
        .replace("Ä‘", "d")
        .replace("Ä", "D")
    )
    normalized = normalized.lower().strip()
    return WHITESPACE_PATTERN.sub(" ", normalized)
