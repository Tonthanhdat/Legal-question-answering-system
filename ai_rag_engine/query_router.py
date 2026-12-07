# FILE MAP — ai_rag_engine/query_router.py
#
# Vai trò: phân loại nhẹ câu hỏi pháp luật trước retrieval. `normalize_text()`
# tạo dạng so sánh; `infer_law_type(query)` trả domain như `labor` hoặc `general`
# dựa trên keyword/phrase. Đây là rule-based router, không gọi LLM.
#
# Giá trị `law_type` tác động đến parser selection, Mongo/Qdrant filter và scoring.
# Request có law_type explicit có thể override inference ở product query, trong khi
# TVPL demo mode hiện ép về `general` để giới hạn seed corpus.

from __future__ import annotations

import re


LAW_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "tax": ("thuế", "thu e", "hoá đơn", "hoa don", "khấu trừ", "khau tru"),
    "labor": ("lao động", "lao dong", "người lao động", "nguoi lao dong", "tiền lương", "tien luong"),
    "land": ("đất đai", "dat dai", "quyền sử dụng đất", "quyen su dung dat", "sổ đỏ", "so do"),
    "health": ("bảo hiểm y tế", "bao hiem y te", "khám chữa bệnh", "kham chua benh", "y tế", "y te"),
    "traffic": ("giao thông", "giao thong", "giấy phép lái xe", "giay phep lai xe", "xử phạt", "xu phat"),
    "general": (),
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def infer_law_type(query: str) -> str:
    normalized = normalize_text(query)
    for law_type, keywords in LAW_TYPE_KEYWORDS.items():
        if law_type == "general":
            continue
        if any(keyword in normalized for keyword in keywords):
            return law_type
    return "general"
