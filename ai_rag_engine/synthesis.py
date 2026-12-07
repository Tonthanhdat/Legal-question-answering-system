# FILE MAP — ai_rag_engine/synthesis.py
#
# Vai trò: tầng grounded answer synthesis. Input không phải toàn corpus mà là
# `grounding_context` gồm citations/top documents/graph context do retrieval tạo.
# `GroundedAnswerSynthesizer.synthesize()` quyết định gọi provider hay fallback.
#
# Các bước:
# - `_build_prompt_payload()`: đóng gói query, law_type, context, warnings.
# - `_build_responses_body()` hoặc `_build_chat_completions_body()`: tạo request.
# - gọi endpoint theo provider/config, parse output text.
# - `_format_synthesized_answer*()`: chuẩn hóa answer.
# - trả `SynthesisResult(answer, warnings, metadata)`.
#
# Trạng thái synthesis:
# - disabled/not configured: không gọi mạng, answer để caller fallback, metadata
#   ghi enabled/status tương ứng.
# - enabled + success: answer là LLM grounded.
# - enabled + timeout/HTTP/parse lỗi: warning + fallback, không làm mất citations.
# Cần tránh hiểu nhầm: file này diễn đạt căn cứ; không chịu trách nhiệm tìm căn cứ.

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any
from urllib import error, request

from ai_rag_engine.config import RagSettings
from shared_config.secrets import get_setting


JSON_RESPONSE_SCHEMA = {
    "name": "grounded_legal_answer",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "summary": {"type": "string"},
            "direct_answer": {"type": "string"},
            "legal_basis": {
                "type": "array",
                "items": {"type": "string"},
            },
            "analysis": {
                "type": "array",
                "items": {"type": "string"},
            },
            "notes": {
                "type": "array",
                "items": {"type": "string"},
            },
            "next_steps": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["summary", "direct_answer", "legal_basis", "analysis", "notes", "next_steps"],
    },
}


SYSTEM_PROMPT = (
    "Ban la bo tong hop cau tra loi phap ly cho he thong tra cuu van ban phap luat Viet Nam. "
    "Chi duoc dung du lieu trong grounding_context duoc cung cap. "
    "Khong suy dien ngoai du lieu. Khong them dieu luat, muc phat, thu tuc, co quan, tham quyen, thoi han hay ngoai le neu grounding_context khong co. "
    "Tra loi bang tieng Viet, ro rang, trung tinh, theo van phong hoc thuat-nghiep vu, bo cuc chat che va de doc. "
    "Hay xuat theo cac truong co cau truc co dinh: summary, direct_answer, legal_basis, analysis, notes, next_steps. "
    "summary phai rat ngan, 1-2 cau, ket luan truc tiep cho cau hoi. "
    "direct_answer phai vao thang trong tam, tuan theo kieu tra loi cua khoa luan/thuyet minh nghiep vu: ket luan ngay dong dau, sau do moi bo sung chi tiet can thiet. "
    "Neu grounding_context co con so, muc tien, khoan, diem, dieu, buoc thu tuc, ten co quan hoac dieu kien ap dung thi direct_answer phai neu ra ro rang ngay o dau, khong duoc tra loi chung chung. "
    "Neu cau hoi ve muc phat ma grounding_context co nhieu nguong khac nhau, direct_answer phai liet ke day du cac nguong chinh, khong duoc chi noi rang co bi xu phat. "
    "Neu cau hoi ve thu tuc, direct_answer phai trinh bay thanh cac buoc ngan gon, uu tien ho so, tham quyen, trinh tu, dieu kien neu co. "
    "Chi khi grounding_context that su khong co thong tin cu the moi duoc noi ro la chua du can cu. "
    "legal_basis chi liet ke can cu truy xuat duoc, uu tien ten dieu, khoan, diem cu the. "
    "analysis phai giai thich cach ap dung can cu vao cau hoi, theo logic tung buoc, khong lap lai nguyen van summary. "
    "notes chi dung cho gioi han du lieu, ngoai le, hoac diem can kiem tra them. Khong dua canh bao chung chung neu khong can thiet. "
    "next_steps chi neu hanh dong tiep theo thuc su huu ich. "
    "Neu cau hoi la 'bi phat bao nhieu', hay co gang tra loi bang khung muc phat cu the neu trong grounding_context co. "
    "Neu cau hoi la 'phai lam sao' hoac 'thu tuc the nao', hay tra loi theo trinh tu hanh dong neu grounding_context co du buoc. "
    "Khong rambling, khong viet kieu meta, khong mo dau bang cac cau giai thich ve he thong."
)


@dataclass(slots=True)
class SynthesisResult:
    answer: str | None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _extract_responses_text(payload: dict[str, Any]) -> str:
    output_items = payload.get("output") or []
    fragments: list[str] = []
    for item in output_items:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if content.get("type") == "output_text":
                fragments.append(str(content.get("text") or ""))
    return "\n".join(fragment.strip() for fragment in fragments if fragment.strip()).strip()


def _extract_chat_completions_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        fragments: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if text:
                fragments.append(str(text).strip())
        return "\n".join(fragment for fragment in fragments if fragment).strip()
    return ""


def _build_prompt_payload(
    *,
    query: str,
    law_type: str,
    grounding_context: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    return {
        "query": query,
        "law_type": law_type,
        "grounding_context": grounding_context,
        "warnings": warnings,
    }


def _build_responses_body(*, model: str, prompt_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": SYSTEM_PROMPT,
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": json.dumps(prompt_payload, ensure_ascii=False),
                    }
                ],
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": JSON_RESPONSE_SCHEMA["name"],
                "strict": JSON_RESPONSE_SCHEMA["strict"],
                "schema": JSON_RESPONSE_SCHEMA["schema"],
            }
        },
    }


def _build_chat_completions_body(*, model: str, prompt_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": json.dumps(prompt_payload, ensure_ascii=False),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": JSON_RESPONSE_SCHEMA["name"],
                "strict": JSON_RESPONSE_SCHEMA["strict"],
                "schema": JSON_RESPONSE_SCHEMA["schema"],
            },
        },
    }


def _format_synthesized_answer(payload: dict[str, Any]) -> str:
    summary = str(payload.get("summary") or "").strip()
    direct_answer = str(payload.get("direct_answer") or "").strip()
    legal_basis = [str(item).strip() for item in payload.get("legal_basis") or [] if str(item).strip()]
    analysis = [str(item).strip() for item in payload.get("analysis") or [] if str(item).strip()]
    notes = [str(item).strip() for item in payload.get("notes") or [] if str(item).strip()]
    next_steps = [str(item).strip() for item in payload.get("next_steps") or [] if str(item).strip()]

    sections: list[str] = []
    if answer:
        sections.append(f"Kết luận:\n{answer}")
    if basis:
        sections.append("Căn cứ chính:\n" + "\n".join(f"- {item}" for item in basis))
    if caveat:
        sections.append(f"Lưu ý:\n- {caveat}")
    return "\n\n".join(section for section in sections if section).strip()

def _format_synthesized_answer_v2(payload: dict[str, Any]) -> str:
    summary = str(payload.get("summary") or "").strip()
    direct_answer = str(payload.get("direct_answer") or "").strip()
    legal_basis = [str(item).strip() for item in payload.get("legal_basis") or [] if str(item).strip()]
    analysis = [str(item).strip() for item in payload.get("analysis") or [] if str(item).strip()]
    notes = [str(item).strip() for item in payload.get("notes") or [] if str(item).strip()]
    next_steps = [str(item).strip() for item in payload.get("next_steps") or [] if str(item).strip()]

    sections: list[str] = []
    if summary:
        sections.append(f"Tóm tắt kết luận:\n{summary}")
    if direct_answer:
        sections.append(f"Trả lời trực tiếp:\n{direct_answer}")
    if legal_basis:
        sections.append("Căn cứ pháp lý chính:\n" + "\n".join(f"- {item}" for item in legal_basis))
    if analysis:
        sections.append("Phân tích áp dụng:\n" + "\n".join(f"- {item}" for item in analysis))
    if notes:
        sections.append("Lưu ý:\n" + "\n".join(f"- {item}" for item in notes))
    if next_steps:
        sections.append("Hướng xử lý tiếp theo:\n" + "\n".join(f"- {item}" for item in next_steps))
    return "\n\n".join(section for section in sections if section).strip()


class GroundedAnswerSynthesizer:
    def __init__(self, settings: RagSettings):
        self.settings = settings

    def synthesize(
        self,
        *,
        query: str,
        law_type: str,
        grounding_context: dict[str, Any],
        warnings: list[str],
        enabled: bool | None = None,
    ) -> SynthesisResult:
        synthesis_enabled = self.settings.synthesis_enabled if enabled is None else enabled
        metadata: dict[str, Any] = {
            "enabled": synthesis_enabled,
            "provider": self.settings.synthesis_provider,
            "api_style": self.settings.synthesis_api_style,
            "model": self.settings.synthesis_model,
            "status": "disabled",
        }

        if not synthesis_enabled:
            return SynthesisResult(answer=None, metadata=metadata)

        if self.settings.synthesis_provider not in {"openai", "openai_compatible"}:
            metadata["status"] = "unsupported_provider"
            return SynthesisResult(
                answer=None,
                metadata=metadata,
                warnings=[f"Unsupported synthesis provider: {self.settings.synthesis_provider}."],
            )

        if self.settings.synthesis_api_style not in {"responses", "chat_completions"}:
            metadata["status"] = "unsupported_api_style"
            return SynthesisResult(
                answer=None,
                metadata=metadata,
                warnings=[f"Unsupported synthesis api style: {self.settings.synthesis_api_style}."],
            )

        api_key = (get_setting(self.settings.synthesis_api_key_name) or "").strip()
        if not api_key:
            metadata["status"] = "missing_api_key"
            return SynthesisResult(
                answer=None,
                metadata=metadata,
                warnings=[
                    f"LLM synthesis was skipped because {self.settings.synthesis_api_key_name} is not set."
                ],
            )

        prompt_payload = _build_prompt_payload(
            query=query,
            law_type=law_type,
            grounding_context=grounding_context,
            warnings=warnings,
        )

        if self.settings.synthesis_api_style == "responses":
            endpoint_path = "/responses"
            body = _build_responses_body(
                model=self.settings.synthesis_model,
                prompt_payload=prompt_payload,
            )
        else:
            endpoint_path = "/chat/completions"
            body = _build_chat_completions_body(
                model=self.settings.synthesis_model,
                prompt_payload=prompt_payload,
            )

        http_request = request.Request(
            url=f"{self.settings.synthesis_base_url}{endpoint_path}",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with request.urlopen(http_request, timeout=self.settings.synthesis_timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            metadata["status"] = "http_error"
            return SynthesisResult(
                answer=None,
                metadata=metadata | {"http_status": exc.code},
                warnings=[f"LLM synthesis failed with HTTP {exc.code}."],
            )
        except Exception as exc:  # pragma: no cover - network/runtime dependent
            metadata["status"] = "request_error"
            return SynthesisResult(
                answer=None,
                metadata=metadata | {"error": str(exc)},
                warnings=[f"LLM synthesis failed: {exc}"],
            )

        if self.settings.synthesis_api_style == "responses":
            raw_text = _extract_responses_text(response_payload)
        else:
            raw_text = _extract_chat_completions_text(response_payload)

        if not raw_text:
            metadata["status"] = "empty_response"
            return SynthesisResult(
                answer=None,
                metadata=metadata,
                warnings=["LLM synthesis returned an empty response."],
            )

        try:
            structured_payload = json.loads(raw_text)
        except json.JSONDecodeError:
            metadata["status"] = "invalid_json"
            return SynthesisResult(
                answer=None,
                metadata=metadata,
                warnings=["LLM synthesis returned invalid JSON output."],
            )

        answer_text = _format_synthesized_answer_v2(structured_payload)
        if not answer_text:
            metadata["status"] = "empty_answer"
            return SynthesisResult(
                answer=None,
                metadata=metadata,
                warnings=["LLM synthesis did not produce a usable answer."],
            )

        metadata["status"] = "synthesized"
        return SynthesisResult(answer=answer_text, metadata=metadata)
