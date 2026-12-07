# FILE MAP — ai_rag_engine/config.py
#
# Vai trò: cấu hình retrieval/synthesis cho RAG, đồng thời nhúng `PipelineSettings`
# để các engine dùng cùng database/config với ingestion.
#
# Field chính:
# - `top_k`: số kết quả retrieval mặc định.
# - `graph_preview_limit`, `graph_clause_limit`: giới hạn graph context.
# - `vector_search_enabled`: cho phép dense/Qdrant path.
# - `synthesis_enabled`: bật mặc định khi có OPENAI_API_KEY, có thể override
#   bằng RAG_SYNTHESIS_ENABLED.
# - `synthesis_provider`, `synthesis_api_style`, `synthesis_model`,
#   `synthesis_base_url`, `synthesis_api_key_name`, timeout: cấu hình LLM.
#
# Synthesis không bắt buộc cho retrieval: thiếu key/tắt cờ thì engine vẫn trả
# grounded fallback dựa trên citation/context.

from __future__ import annotations

from dataclasses import dataclass

from data_pipeline.config import Settings as PipelineSettings
from data_pipeline.config import get_settings as get_pipeline_settings
from shared_config.secrets import get_setting


def _get_bool(name: str, default: bool) -> bool:
    raw_value = get_setting(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class RagSettings:
    pipeline: PipelineSettings
    top_k: int
    graph_preview_limit: int
    graph_clause_limit: int
    vector_search_enabled: bool
    synthesis_enabled: bool
    synthesis_provider: str
    synthesis_api_style: str
    synthesis_model: str
    synthesis_base_url: str
    synthesis_api_key_name: str
    synthesis_timeout_seconds: int


def get_settings() -> RagSettings:
    pipeline = get_pipeline_settings()
    return RagSettings(
        pipeline=pipeline,
        top_k=int(get_setting("RAG_TOP_K", "5")),
        graph_preview_limit=int(get_setting("RAG_GRAPH_PREVIEW_LIMIT", "50")),
        graph_clause_limit=int(get_setting("RAG_GRAPH_CLAUSE_LIMIT", "5")),
        vector_search_enabled=_get_bool(
            "RAG_VECTOR_SEARCH_ENABLED",
            pipeline.vector_indexing_enabled,
        ),
        synthesis_enabled=_get_bool(
            "RAG_SYNTHESIS_ENABLED",
            bool(get_setting("OPENAI_API_KEY")),
        ),
        synthesis_provider=get_setting("RAG_SYNTHESIS_PROVIDER", "openai").strip().lower(),
        synthesis_api_style=get_setting("RAG_SYNTHESIS_API_STYLE", "responses").strip().lower(),
        synthesis_model=get_setting(
            "RAG_SYNTHESIS_MODEL",
            get_setting("OPENAI_MODEL", "gpt-5.4-mini"),
        ).strip(),
        synthesis_base_url=get_setting("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        synthesis_api_key_name=get_setting(
            "RAG_SYNTHESIS_API_KEY_NAME",
            "OPENAI_API_KEY",
        ).strip(),
        synthesis_timeout_seconds=int(get_setting("RAG_SYNTHESIS_TIMEOUT_SECONDS", "45")),
    )
