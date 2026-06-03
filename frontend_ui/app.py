from __future__ import annotations

# LEGACY FRONTEND NOTE:
# Streamlit frontend này được giữ lại như bản fallback/đối chiếu trong giai đoạn
# migration sang frontend HTML mới. Không xóa để tránh mất luồng cũ, nhưng cũng
# không còn là frontend mặc định sau khi docker-compose chuyển sang frontend_web.

import html
import json
import os
import re
from typing import Any
from uuid import uuid4

import requests
import streamlit as st


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
PUBLIC_BACKEND_URL = os.getenv("PUBLIC_BACKEND_URL", "http://localhost:8000").rstrip("/")
API_PREFIX = os.getenv("API_PREFIX", "/api/v1").rstrip("/")
DEFAULT_ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "").strip()
REQUEST_TIMEOUT_SECONDS = 120
REGRESSION_QUERY = (
    "Người sử dụng lao động không sơ cứu, cấp cứu người lao động "
    "bị tai nạn lao động thì bị xử phạt như thế nào?"
)
PAGE_CHAT = "Hỏi đáp pháp luật"
PAGE_DOCUMENTS = "Văn bản pháp luật"
PAGE_ADMIN = "Quản trị tài liệu"
PAGE_BENCHMARKS = "Benchmark artifact"
LIFECYCLE_OPTIONS = ("active", "expired", "superseded", "draft")
PUBLICATION_OPTIONS = ("draft", "review_pending", "published", "rejected")
DOC_ROLE_OPTIONS = ("labor_related", "labor_code", "sanction_decree", "general")
CHAT_BACKEND_SYSTEM = "system"
CHAT_BACKEND_TVPL = "greennode_tvpl_retrieval_vn"
CHAT_BACKEND_ZALO = "greennode_zalo_ai_legal_text_retrieval_vn"
TVPL_DEMO_MODE = True
TVPL_DEMO_COLLECTION_TITLE = "TVPL seed corpus"
DEFAULT_CHAT_BACKEND = CHAT_BACKEND_SYSTEM
CHAT_LAW_TYPE_OPTIONS = ("auto", "labor", "general")
CHAT_LAW_TYPE_LABELS = {
    "auto": "Tự động",
    "labor": "Lao động",
    "general": "Tổng quát",
}
CHAT_BACKEND_LABELS = {
    CHAT_BACKEND_SYSTEM: "TVPL demo graph",
    CHAT_BACKEND_TVPL: "Artifact benchmark: TVPL",
    CHAT_BACKEND_ZALO: "Artifact benchmark: Zalo legal retrieval",
}
VISIBLE_CHAT_BACKENDS = (CHAT_BACKEND_SYSTEM,) if TVPL_DEMO_MODE else (
    CHAT_BACKEND_SYSTEM,
    CHAT_BACKEND_TVPL,
    CHAT_BACKEND_ZALO,
)
ARTIFACT_RETRIEVAL_OPTIONS = ("bm25", "dense", "hybrid")
ARTIFACT_GRAPH_PROFILE_OPTIONS = ("balanced", "safe", "interdoc", "structure")


class BackendApiError(RuntimeError):
    """Raised when backend API calls fail."""


def api_url(path: str) -> str:
    normalized_path = path if path.startswith("/") else f"/{path}"
    return f"{BACKEND_URL}{API_PREFIX}{normalized_path}"


def current_admin_token() -> str:
    return str(st.session_state.get("admin_token") or DEFAULT_ADMIN_TOKEN).strip()


def current_auth_session_token() -> str:
    return str(st.session_state.get("auth_session_token") or "").strip()


def current_auth_role() -> str:
    return str(st.session_state.get("auth_role") or "").strip()


def current_auth_display_name() -> str:
    return str(st.session_state.get("auth_display_name") or st.session_state.get("auth_username") or "").strip()


def auth_headers() -> dict[str, str]:
    token = current_auth_session_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def admin_headers() -> dict[str, str]:
    token = current_admin_token()
    return {"x-admin-token": token} if token else {}


def request_json(method: str, path: str, **kwargs: Any) -> Any:
    params = kwargs.get("params")
    if isinstance(params, dict):
        kwargs["params"] = {
            key: value
            for key, value in params.items()
            if value is not None and value != ""
        }

    headers = dict(auth_headers())
    headers.update(dict(kwargs.pop("headers", {}) or {}))
    if kwargs.pop("use_admin_token", False):
        headers.update(admin_headers())
    if headers:
        kwargs["headers"] = headers

    try:
        response = requests.request(
            method,
            api_url(path),
            timeout=REQUEST_TIMEOUT_SECONDS,
            **kwargs,
        )
    except requests.RequestException as exc:  # pragma: no cover - runtime/network path
        raise BackendApiError(f"Không kết nối được backend: {exc}") from exc

    if response.status_code >= 400:
        detail: str
        try:
            payload = response.json()
            detail = str(payload.get("detail") or payload)
        except ValueError:
            detail = response.text.strip() or response.reason
        if response.status_code == 401 and current_auth_session_token():
            st.session_state.auth_session_token = ""
            st.session_state.auth_username = ""
            st.session_state.auth_role = ""
            st.session_state.auth_display_name = ""
            st.session_state.auth_expires_at = ""
        raise BackendApiError(f"{response.status_code} {response.reason}: {detail}")

    if not response.content:
        return {}
    return response.json()


def fetch_auth_session_status() -> dict[str, Any]:
    return dict(request_json("GET", "/auth/session") or {})


def login_with_password(username: str, password: str) -> dict[str, Any]:
    return dict(request_json("POST", "/auth/login", json={"username": username, "password": password}) or {})


def logout_current_session() -> dict[str, Any]:
    return dict(request_json("POST", "/auth/logout") or {})


@st.cache_data(show_spinner=False, ttl=20)
def fetch_health_snapshot() -> dict[str, Any]:
    root_response = requests.get(f"{BACKEND_URL}/", timeout=10)
    health_response = requests.get(f"{BACKEND_URL}/health", timeout=10)
    root_response.raise_for_status()
    health_response.raise_for_status()
    return {
        "root": root_response.json(),
        "health": health_response.json(),
    }


@st.cache_data(show_spinner=False, ttl=20)
def fetch_featured_documents(law_type: str, limit: int) -> list[dict[str, Any]]:
    response = request_json(
        "GET",
        "/search/documents",
        params={"law_type": law_type, "limit": limit},
    )
    return list(response.get("results") or [])


@st.cache_data(show_spinner=False, ttl=20)
def fetch_featured_artifact_documents(dataset_key: str, limit: int) -> list[dict[str, Any]]:
    response = request_json(
        "GET",
        "/search/documents",
        params={"artifact_dataset": dataset_key, "limit": limit},
    )
    return list(response.get("results") or [])


@st.cache_data(show_spinner=False, ttl=20)
def fetch_library_browser(source_mode: str, law_type: str, collection_limit: int = 12, limit_per_group: int = 6) -> dict[str, Any]:
    params: dict[str, Any] = {
        "collection_limit": collection_limit,
        "limit_per_group": limit_per_group,
    }
    if source_mode == CHAT_BACKEND_SYSTEM:
        params["law_type"] = law_type
        params["collection_title"] = str(st.session_state.get("search_collection_title") or "").strip() or None
        params["issuing_body"] = str(st.session_state.get("search_issuing_body") or "").strip() or None
        params["doc_type"] = str(st.session_state.get("search_doc_type") or "").strip() or None
        params["lifecycle_status"] = str(st.session_state.get("search_lifecycle_status") or "").strip() or None
    else:
        params["artifact_dataset"] = source_mode
    return dict(request_json("GET", "/libraries/browse", params=params) or {})


@st.cache_data(show_spinner=False, ttl=20)
def fetch_document_filter_options(law_type: str, collection_title: str | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {"law_type": law_type}
    if collection_title:
        params["collection_title"] = collection_title
    return dict(request_json("GET", "/search/filter-options", params=params) or {})


@st.cache_data(show_spinner=False, ttl=20)
def fetch_artifact_benchmark_reports(dataset_key: str) -> list[dict[str, Any]]:
    response = request_json("GET", f"/artifacts/{dataset_key}/benchmark-reports")
    return list(response.get("reports") or [])


@st.cache_data(show_spinner=False, ttl=20)
def fetch_artifact_benchmark_report(dataset_key: str, report_dir: str) -> dict[str, Any]:
    response = request_json("GET", f"/artifacts/{dataset_key}/benchmark-reports/{report_dir}")
    return dict(response.get("report") or {})


def fetch_review_queue(
    *,
    publication_status: str,
    query: str = "",
    law_type: str | None = None,
    collection_title: str | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "publication_status": publication_status,
        "q": query.strip() or None,
        "law_type": law_type,
        "collection_title": collection_title.strip() if collection_title else None,
        "limit": limit,
    }
    return dict(request_json("GET", "/ingestion/review-queue", params=params, use_admin_token=True) or {})


@st.cache_data(show_spinner=False, ttl=20)
def fetch_chat_sessions(client_id: str, query: str = "", limit: int = 20) -> list[dict[str, Any]]:
    return list(
        request_json(
            "GET",
            "/chat/sessions",
            params={"client_id": client_id, "q": query.strip() or None, "limit": limit},
        )
        or []
    )


@st.cache_data(show_spinner=False, ttl=20)
def fetch_chat_session_detail(session_id: str, client_id: str) -> dict[str, Any]:
    return dict(request_json("GET", f"/chat/sessions/{session_id}", params={"client_id": client_id}) or {})


def fetch_document_related(doc_id: str) -> dict[str, Any]:
    return dict(request_json("GET", f"/ingestion/documents/{doc_id}/related", use_admin_token=bool(current_admin_token())) or {})


def create_chat_session(client_id: str, *, title: str, backend_mode: str | None) -> dict[str, Any]:
    payload = {"client_id": client_id, "title": title, "backend_mode": backend_mode}
    response = request_json("POST", "/chat/sessions", json=payload)
    fetch_chat_sessions.clear()
    return dict(response.get("session") or {})


def rename_chat_session(session_id: str, client_id: str, *, title: str) -> dict[str, Any]:
    response = request_json(
        "PATCH",
        f"/chat/sessions/{session_id}",
        params={"client_id": client_id},
        json={"title": title},
    )
    fetch_chat_sessions.clear()
    fetch_chat_session_detail.clear()
    return dict(response or {})


def archive_chat_session(session_id: str, client_id: str) -> None:
    request_json("DELETE", f"/chat/sessions/{session_id}", params={"client_id": client_id})
    fetch_chat_sessions.clear()
    fetch_chat_session_detail.clear()


def append_chat_turn(session_id: str, client_id: str, *, query: str, response_payload: dict[str, Any], request_payload: dict[str, Any], backend_mode: str | None) -> dict[str, Any]:
    payload = {
        "client_id": client_id,
        "query": query,
        "response": response_payload,
        "request_payload": request_payload,
        "backend_mode": backend_mode,
    }
    response = request_json("POST", f"/chat/sessions/{session_id}/turns", json=payload)
    fetch_chat_sessions.clear()
    fetch_chat_session_detail.clear()
    return dict(response or {})


def init_state() -> None:
    client_id = str(st.query_params.get("client_id", "")).strip()
    if not client_id:
        client_id = uuid4().hex
        st.query_params["client_id"] = client_id

    st.session_state.setdefault("page", PAGE_CHAT)
    st.session_state.setdefault("client_id", client_id)
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("latest_rag", None)
    st.session_state.setdefault("active_chat_session_id", None)
    st.session_state.setdefault("pending_chat_query", REGRESSION_QUERY)
    st.session_state.setdefault("selected_doc_id", None)
    st.session_state.setdefault("selected_article_index", 0)
    st.session_state.setdefault("search_results", [])
    st.session_state.setdefault("search_response_payload", None)
    st.session_state.setdefault("search_query", "")
    st.session_state.setdefault("search_law_type", "general")
    st.session_state.setdefault("search_limit", 8)
    st.session_state.setdefault("search_collection_title", TVPL_DEMO_COLLECTION_TITLE if TVPL_DEMO_MODE else "")
    st.session_state.setdefault("search_issuing_body", "")
    st.session_state.setdefault("search_doc_type", "")
    st.session_state.setdefault("search_lifecycle_status", "")
    st.session_state.setdefault("search_sort_by", "recent_activity")
    st.session_state.setdefault("documents_source_mode", CHAT_BACKEND_SYSTEM)
    st.session_state.setdefault("benchmark_dataset_mode", CHAT_BACKEND_TVPL)
    st.session_state.setdefault("benchmark_report_dir", "")
    st.session_state.setdefault("loaded_document_detail", None)
    st.session_state.setdefault("loaded_document_related", None)
    st.session_state.setdefault("loaded_document_status", None)
    st.session_state.setdefault("selected_doc_source_mode", CHAT_BACKEND_SYSTEM)
    st.session_state.setdefault("selected_doc_artifact_dataset", None)
    st.session_state.setdefault("last_task", None)
    st.session_state.setdefault("chat_seed_document", None)
    st.session_state.setdefault("chat_request_in_flight", False)
    st.session_state.setdefault("queued_chat_request", None)
    st.session_state.setdefault("queued_chat_include_debug", True)
    st.session_state.setdefault("chat_backend_mode", DEFAULT_CHAT_BACKEND)
    st.session_state.setdefault("chat_backend_user_selected", False)
    st.session_state.setdefault("chat_law_type", "auto")
    st.session_state.setdefault("chat_top_k", 8)
    st.session_state.setdefault("chat_synthesize", True)
    st.session_state.setdefault("artifact_retrieval_mode", "bm25")
    st.session_state.setdefault("artifact_use_graph", True)
    st.session_state.setdefault("artifact_graph_hops", 1)
    st.session_state.setdefault("artifact_graph_limit", 10)
    st.session_state.setdefault("artifact_graph_profile", "safe")
    st.session_state.setdefault("artifact_rerank", True)
    st.session_state.setdefault("artifact_rerank_depth", 20)
    st.session_state.setdefault("auth_session_token", "")
    st.session_state.setdefault("auth_username", "")
    st.session_state.setdefault("auth_role", "")
    st.session_state.setdefault("auth_display_name", "")
    st.session_state.setdefault("auth_expires_at", "")
    st.session_state.setdefault("admin_token", DEFAULT_ADMIN_TOKEN)
    st.session_state.setdefault("admin_preview", None)
    st.session_state.setdefault("staged_upload", None)
    st.session_state.setdefault("last_upload_response", None)
    st.session_state.setdefault("admin_task_lookup_input", "")
    st.session_state.setdefault("admin_doc_lookup_input", "")
    st.session_state.setdefault("chat_session_search", "")
    st.session_state.setdefault("chat_session_rename_input", "")
    st.session_state.setdefault("pending_task_lookup_id_update", None)
    st.session_state.setdefault("pending_doc_lookup_id_update", None)
    st.session_state.setdefault("pending_preview_prefill", None)
    st.session_state.setdefault("admin_review_status", "review_pending")
    st.session_state.setdefault("admin_review_query", "")
    st.session_state.setdefault("admin_review_law_type", "")
    st.session_state.setdefault("admin_review_collection_title", "")
    st.session_state.setdefault("admin_review_limit", 25)
    st.session_state.setdefault("preview_title", "")
    st.session_state.setdefault("preview_official_code", "")
    st.session_state.setdefault("preview_doc_type", "")
    st.session_state.setdefault("preview_issuing_body", "")
    st.session_state.setdefault("preview_issued_date", "")
    st.session_state.setdefault("preview_legal_domain", "")
    st.session_state.setdefault("preview_collection_title", "")
    st.session_state.setdefault("preview_collection_key", "")
    st.session_state.setdefault("preview_doc_role", "labor_related")
    st.session_state.setdefault("preview_lifecycle_status", "active")
    st.session_state.setdefault("preview_publication_status", "draft")
    st.session_state.setdefault("preview_effective_date", "")
    st.session_state.setdefault("preview_expiry_date", "")
    st.session_state.setdefault("preview_replaced_by_doc_id", "")
    st.session_state.setdefault("preview_replaces_doc_ids", "")
    st.session_state.setdefault("preview_version_group", "")

    if st.session_state.get("chat_backend_mode") not in VISIBLE_CHAT_BACKENDS:
        st.session_state.chat_backend_mode = CHAT_BACKEND_SYSTEM
    if (
        not st.session_state.get("chat_backend_user_selected")
        and not st.session_state.get("chat_seed_document")
    ):
        st.session_state.chat_backend_mode = DEFAULT_CHAT_BACKEND
    if st.session_state.get("documents_source_mode") not in VISIBLE_CHAT_BACKENDS:
        st.session_state.documents_source_mode = CHAT_BACKEND_SYSTEM
    if st.session_state.get("selected_doc_source_mode") not in {CHAT_BACKEND_SYSTEM, *VISIBLE_CHAT_BACKENDS}:
        st.session_state.selected_doc_source_mode = CHAT_BACKEND_SYSTEM
    if TVPL_DEMO_MODE:
        st.session_state.search_law_type = "general"
        st.session_state.search_collection_title = TVPL_DEMO_COLLECTION_TITLE
        st.session_state.documents_source_mode = CHAT_BACKEND_SYSTEM
        st.session_state.chat_backend_mode = CHAT_BACKEND_SYSTEM


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #f4f7fb;
            --panel: #ffffff;
            --panel-soft: #f8fbff;
            --text: #0f172a;
            --muted: #475569;
            --line: #d6dde8;
            --primary: #165dff;
            --primary-soft: #ecf3ff;
            --success-soft: #edfdf3;
            --warning-soft: #fff7e7;
            --danger-soft: #fff1f2;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(22, 93, 255, 0.08), transparent 26%),
                linear-gradient(180deg, #f8fbff 0%, #f2f6fb 100%);
        }

        html, body, [class*="css"], .stMarkdown, .stText, .stCaption, label, p, span, div {
            color: var(--text) !important;
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--line);
        }

        [data-testid="stSidebar"] * {
            color: var(--text) !important;
        }

        header[data-testid="stHeader"] {
            background-color: rgba(255, 255, 255, 0.96) !important;
        }

        [data-testid="stBottom"], [data-testid="stBottom"] > div {
            background-color: #ffffff !important;
        }

        [data-testid="stChatInput"] {
            background-color: #f8fafc !important;
            border: 1px solid var(--line) !important;
        }

        [data-testid="stChatInput"] textarea {
            color: var(--text) !important;
        }

        .stButton > button,
        .stDownloadButton > button {
            background-color: #f8fafc !important;
            border: 1px solid #d1d5db !important;
            color: #0f172a !important;
            font-weight: 500 !important;
            transition: all 0.2s ease-in-out;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: #ffffff !important;
            border-color: #94a3b8 !important;
        }

        .block-container {
            max-width: 1450px;
            padding-top: 1rem;
            padding-bottom: 2rem;
        }

        .page-title {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.15;
            margin-bottom: 0.35rem;
            letter-spacing: -0.03em;
        }

        .page-copy {
            color: var(--muted) !important;
            margin-bottom: 1rem;
        }

        .chip {
            display: inline-flex;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            background: var(--primary-soft);
            border: 1px solid #cfe0ff;
            color: var(--primary) !important;
            font-size: 0.8rem;
            font-weight: 700;
            margin-bottom: 0.7rem;
        }

        .panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1rem 1.1rem;
            box-shadow: 0 18px 48px rgba(15, 23, 42, 0.05);
        }

        .panel-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }

        .panel-copy {
            color: var(--muted) !important;
            font-size: 0.92rem;
            margin-bottom: 0.9rem;
        }

        .brand-title {
            font-size: 1.12rem;
            font-weight: 800;
            letter-spacing: -0.03em;
        }

        .brand-copy {
            color: var(--muted) !important;
            font-size: 0.9rem;
            margin-top: 0.25rem;
        }

        .status-inline {
            color: var(--muted) !important;
            font-size: 0.88rem;
        }

        .doc-snippet {
            color: var(--muted) !important;
            font-size: 0.92rem;
            line-height: 1.6;
        }

        .sticky-pane {
            position: sticky;
            top: 1rem;
            max-height: calc(100vh - 2rem);
            overflow-y: auto;
            padding-right: 0.2rem;
        }

        mark {
            background: #fff2b3;
            color: #111827 !important;
            padding: 0 0.12rem;
            border-radius: 0.2rem;
        }

        [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #f3f4f6;
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 0.35rem;
        }

        [data-baseweb="tab"] {
            background: #f8fafc !important;
            border: 1px solid #e5e7eb !important;
            border-radius: 10px !important;
            color: var(--text) !important;
            font-weight: 600 !important;
            min-height: 40px;
            padding: 0.45rem 0.9rem;
        }

        [data-baseweb="tab"] * {
            color: var(--text) !important;
        }

        [data-baseweb="tab"]:hover {
            background: #ffffff !important;
            border-color: #d1d5db !important;
        }

        button[role="tab"][aria-selected="true"] {
            background: #f9fafb !important;
            border-color: #d1d5db !important;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
        }

        button[role="tab"][aria-selected="true"] * {
            color: var(--text) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def escape_text(value: str | None) -> str:
    return html.escape(str(value or ""))


def render_page_header(title: str, subtitle: str, chip: str) -> None:
    st.markdown(
        f"""
        <div class="chip">{escape_text(chip)}</div>
        <div class="page-title">{escape_text(title)}</div>
        <div class="page-copy">{escape_text(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def panel_start(title: str, subtitle: str | None = None) -> None:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown(f'<div class="panel-title">{escape_text(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="panel-copy">{escape_text(subtitle)}</div>', unsafe_allow_html=True)


def panel_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def lifecycle_badge(status: str | None) -> str:
    normalized = str(status or "active").lower()
    palette = {
        "active": ("#edfdf3", "#166534"),
        "expired": ("#fff7e7", "#9a5b00"),
        "superseded": ("#fff1f2", "#be123c"),
        "draft": ("#ecf3ff", "#165dff"),
    }
    bg, fg = palette.get(normalized, ("#f1f5f9", "#334155"))
    return (
        f"<span style='display:inline-flex;align-items:center;padding:0.2rem 0.6rem;"
        f"border-radius:999px;background:{bg};color:{fg};font-size:0.78rem;"
        f"font-weight:700;border:1px solid #dbe4ef'>{escape_text(normalized)}</span>"
    )


def publication_badge(status: str | None) -> str:
    normalized = str(status or "review_pending").lower()
    palette = {
        "draft": ("#f1f5f9", "#334155"),
        "review_pending": ("#fff7e7", "#9a5b00"),
        "published": ("#edfdf3", "#166534"),
        "rejected": ("#fff1f2", "#be123c"),
    }
    bg, fg = palette.get(normalized, ("#ecf3ff", "#165dff"))
    label = normalized.replace("_", " ")
    return (
        f"<span style='display:inline-flex;align-items:center;padding:0.2rem 0.6rem;"
        f"border-radius:999px;background:{bg};color:{fg};font-size:0.78rem;"
        f"font-weight:700;border:1px solid #dbe4ef'>publication: {escape_text(label)}</span>"
    )


def short_text(value: str | None, limit: int = 220) -> str:
    normalized = " ".join((value or "").split()).strip()
    if len(normalized) <= limit:
        return normalized
    clipped = normalized[: limit - 3].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip(" ,;:.") + "..."


def user_visible_warnings(warnings: list[str] | None) -> list[str]:
    hidden_fragments = (
        "TVPL-only retrieval",
        "Neo4j runtime",
        "gioi han trong kho",
        "giới hạn trong kho",
    )
    visible: list[str] = []
    for warning in warnings or []:
        text = str(warning or "").strip()
        if not text:
            continue
        lowered = text.lower()
        if any(fragment.lower() in lowered for fragment in hidden_fragments):
            continue
        visible.append(text)
    return visible


def highlight_text(value: str | None, query: str | None) -> str:
    text = str(value or "")
    escaped_text = escape_text(text)
    raw_query = str(query or "").strip()
    if not raw_query:
        return escaped_text
    pattern = re.escape(raw_query)
    return re.sub(
        pattern,
        lambda match: f"<mark>{escape_text(match.group(0))}</mark>",
        escaped_text,
        flags=re.IGNORECASE,
    )


def open_document(doc_id: str, *, source_mode: str | None = None, artifact_dataset: str | None = None) -> None:
    st.session_state.selected_doc_id = doc_id
    st.session_state.selected_doc_source_mode = source_mode or str(
        st.session_state.get("documents_source_mode") or CHAT_BACKEND_SYSTEM
    )
    st.session_state.selected_doc_artifact_dataset = artifact_dataset
    st.session_state.loaded_document_detail = None
    st.session_state.loaded_document_related = None
    st.session_state.loaded_document_status = None
    st.session_state.selected_article_index = 0
    navigate_to(PAGE_DOCUMENTS)


def set_chat_seed_document(item: dict[str, Any]) -> None:
    artifact_dataset = item.get("artifact_dataset")
    st.session_state.chat_seed_document = {
        "doc_id": str(item.get("doc_id") or ""),
        "title": str(item.get("title") or ""),
        "official_code": str(item.get("official_code") or item.get("doc_code") or ""),
        "collection_title": str(item.get("collection_title") or ""),
    }
    if artifact_dataset:
        st.session_state.chat_backend_mode = str(artifact_dataset)
    else:
        st.session_state.chat_backend_mode = CHAT_BACKEND_SYSTEM
    navigate_to(PAGE_CHAT)


def navigate_to(page: str) -> None:
    st.session_state.page = page


def mark_chat_backend_selected() -> None:
    st.session_state.chat_backend_user_selected = True


def normalize_chat_history() -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in st.session_state.chat_history:
        if isinstance(item, dict) and "response" in item:
            normalized.append(item)
            continue
        if isinstance(item, dict):
            normalized.append(
                {
                    "id": uuid4().hex,
                    "query": str(item.get("query") or ""),
                    "response": item,
                }
            )
    st.session_state.chat_history = normalized
    return normalized


def reset_chat_session_state(*, keep_client: bool = True) -> None:
    st.session_state.chat_history = []
    st.session_state.latest_rag = None
    st.session_state.active_chat_session_id = None
    st.session_state.chat_session_rename_input = ""
    if not keep_client:
        new_client_id = uuid4().hex
        st.session_state.client_id = new_client_id
        st.query_params["client_id"] = new_client_id


def load_chat_session_into_state(session_id: str) -> None:
    client_id = str(st.session_state.get("client_id") or "")
    payload = fetch_chat_session_detail(session_id, client_id)
    turns = list(payload.get("turns") or [])
    history: list[dict[str, Any]] = []
    latest_rag = None
    for turn in turns:
        response_payload = dict(turn.get("response") or {})
        request_id = response_payload.get("_ui_request_id") or turn.get("turn_id") or uuid4().hex
        response_payload["_ui_request_id"] = request_id
        history.append(
            {
                "id": request_id,
                "query": str(turn.get("query") or ""),
                "response": response_payload,
            }
        )
        latest_rag = response_payload
    st.session_state.chat_history = history
    st.session_state.latest_rag = latest_rag
    st.session_state.active_chat_session_id = session_id


def queue_chat_request(query: str, *, include_debug: bool) -> None:
    if st.session_state.chat_request_in_flight:
        return
    navigate_to(PAGE_CHAT)
    st.session_state.queued_chat_request = query.strip()
    st.session_state.queued_chat_include_debug = include_debug
    st.session_state.chat_request_in_flight = True
    st.rerun()


def build_chat_request_payload(query: str, *, include_debug: bool) -> dict[str, Any]:
    backend_mode = str(st.session_state.get("chat_backend_mode") or CHAT_BACKEND_SYSTEM)
    payload: dict[str, Any] = {
        "query": query,
        "top_k": int(st.session_state.get("chat_top_k") or 8),
        "synthesize": bool(st.session_state.get("chat_synthesize", True)),
        "include_debug": include_debug,
    }
    if backend_mode == CHAT_BACKEND_SYSTEM:
        selected_law_type = str(st.session_state.get("chat_law_type") or "auto").strip().lower()
        if selected_law_type in {"labor", "general"}:
            payload["law_type"] = selected_law_type
        if TVPL_DEMO_MODE:
            payload["collection_title"] = TVPL_DEMO_COLLECTION_TITLE
        seed_document = st.session_state.get("chat_seed_document") or {}
        if seed_document:
            payload["seed_doc_id"] = str(seed_document.get("doc_id") or "").strip() or None
            payload["seed_collection_title"] = (
                TVPL_DEMO_COLLECTION_TITLE
                if TVPL_DEMO_MODE
                else str(seed_document.get("collection_title") or "").strip() or None
            )
            payload["seed_official_code"] = str(seed_document.get("official_code") or "").strip() or None
        return payload

    payload.update(
        {
            "artifact_dataset": backend_mode,
            "artifact_retrieval_mode": str(st.session_state.get("artifact_retrieval_mode") or "bm25"),
            "artifact_use_graph": bool(st.session_state.get("artifact_use_graph", False)),
            "artifact_graph_hops": int(st.session_state.get("artifact_graph_hops") or 1),
            "artifact_graph_limit": int(st.session_state.get("artifact_graph_limit") or 10),
            "artifact_graph_profile": str(st.session_state.get("artifact_graph_profile") or "balanced"),
            "artifact_rerank": bool(st.session_state.get("artifact_rerank", False)),
            "artifact_rerank_depth": int(st.session_state.get("artifact_rerank_depth") or 20),
        }
    )
    return payload


def process_queued_chat_request() -> None:
    query = st.session_state.get("queued_chat_request")
    if not st.session_state.get("chat_request_in_flight") or not query:
        return

    include_debug = bool(st.session_state.get("queued_chat_include_debug", True))
    backend_mode = str(st.session_state.get("chat_backend_mode") or CHAT_BACKEND_SYSTEM)
    request_payload = build_chat_request_payload(query, include_debug=include_debug)
    try:
        with st.spinner("Đang truy vấn GraphRAG..."):
            response = request_json(
                "POST",
                "/rag/query",
                json=request_payload,
            )
        request_id = uuid4().hex
        response["_ui_request_id"] = request_id
        response["_backend_mode"] = backend_mode
        entry = {
            "id": request_id,
            "query": query,
            "response": response,
        }
        st.session_state.latest_rag = response
        normalize_chat_history()
        st.session_state.chat_history.append(entry)
        st.session_state.pending_chat_query = query
        client_id = str(st.session_state.get("client_id") or "")
        session_id = str(st.session_state.get("active_chat_session_id") or "")
        if not session_id:
            session = create_chat_session(
                client_id,
                title=short_text(query, limit=80) or "Hội thoại mới",
                backend_mode=backend_mode,
            )
            session_id = str(session.get("session_id") or "")
            st.session_state.active_chat_session_id = session_id
        if session_id:
            append_chat_turn(
                session_id,
                client_id,
                query=query,
                response_payload=response,
                request_payload=request_payload,
                backend_mode=backend_mode,
            )
    except BackendApiError as exc:
        st.error(str(exc))
    finally:
        st.session_state.chat_request_in_flight = False
        st.session_state.queued_chat_request = None
        st.session_state.queued_chat_include_debug = True


def apply_pending_admin_updates() -> None:
    pending_task = st.session_state.get("pending_task_lookup_id_update")
    if pending_task:
        st.session_state.admin_task_lookup_input = str(pending_task)
        st.session_state.pending_task_lookup_id_update = None

    pending_doc = st.session_state.get("pending_doc_lookup_id_update")
    if pending_doc:
        st.session_state.admin_doc_lookup_input = str(pending_doc)
        st.session_state.pending_doc_lookup_id_update = None

    preview = st.session_state.get("pending_preview_prefill")
    if preview:
        st.session_state.preview_title = str(preview.get("title") or "")
        st.session_state.preview_official_code = str(preview.get("official_code") or "")
        st.session_state.preview_doc_type = str(preview.get("doc_type") or "")
        st.session_state.preview_issuing_body = str(preview.get("issuing_body") or "")
        st.session_state.preview_issued_date = str(preview.get("issued_date") or "")
        st.session_state.preview_legal_domain = str(preview.get("legal_domain") or "")
        st.session_state.preview_collection_title = str(preview.get("collection_title") or "")
        st.session_state.preview_collection_key = str(preview.get("collection_key") or "")
        st.session_state.preview_doc_role = str(preview.get("doc_role") or "labor_related")
        st.session_state.preview_lifecycle_status = str(preview.get("lifecycle_status") or "active")
        st.session_state.preview_publication_status = str(preview.get("publication_status") or "draft")
        st.session_state.preview_effective_date = str(preview.get("effective_date") or "")
        st.session_state.preview_expiry_date = str(preview.get("expiry_date") or "")
        st.session_state.preview_replaced_by_doc_id = str(preview.get("replaced_by_doc_id") or "")
        st.session_state.preview_replaces_doc_ids = ", ".join(preview.get("replaces_doc_ids") or [])
        st.session_state.preview_version_group = str(preview.get("version_group") or "")
        st.session_state.pending_preview_prefill = None


def render_auth_panel() -> None:
    st.markdown("### Đăng nhập")
    try:
        auth_status = fetch_auth_session_status()
    except BackendApiError as exc:
        st.error(str(exc))
        return

    if not auth_status.get("auth_enabled"):
        st.info("Deployment hiện tại đang chạy open mode. Auth/RBAC đã có trong code nhưng chưa được bật bằng cấu hình.")
        return

    auth_role = current_auth_role()
    auth_name = current_auth_display_name()
    if current_auth_session_token() and auth_role:
        st.success(f"Đã đăng nhập: {auth_name or 'user'} · role={auth_role}")
        if st.session_state.get("auth_expires_at"):
            st.caption(f"Hết hạn phiên: {st.session_state.auth_expires_at}")
        if st.button("Đăng xuất", use_container_width=True):
            try:
                logout_current_session()
            except BackendApiError:
                pass
            st.session_state.auth_session_token = ""
            st.session_state.auth_username = ""
            st.session_state.auth_role = ""
            st.session_state.auth_display_name = ""
            st.session_state.auth_expires_at = ""
            st.rerun()
        return

    with st.form("auth_login_form"):
        username = st.text_input("Username", key="auth_login_username")
        password = st.text_input("Password", type="password", key="auth_login_password")
        submitted = st.form_submit_button("Đăng nhập", use_container_width=True)
    if submitted:
        try:
            payload = login_with_password(username.strip(), password)
            user = dict(payload.get("user") or {})
            st.session_state.auth_session_token = str(payload.get("session_token") or "")
            st.session_state.auth_username = str(user.get("username") or "")
            st.session_state.auth_role = str(user.get("role") or "")
            st.session_state.auth_display_name = str(user.get("display_name") or user.get("username") or "")
            st.session_state.auth_expires_at = str(payload.get("expires_at") or "")
            st.success("Đăng nhập thành công.")
            st.rerun()
        except BackendApiError as exc:
            st.error(str(exc))
    st.caption("Nếu auth chưa cấu hình cho deployment này, app vẫn có thể đang chạy ở open mode hoặc qua admin token cũ.")


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-title">Legal Center</div>
            <div class="brand-copy">
                Giao diện giai đoạn đầu cho hỏi đáp, xem văn bản và kiểm tra nhanh backend.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("")
        render_auth_panel()
        st.markdown("---")

        options = [PAGE_CHAT, PAGE_DOCUMENTS, PAGE_BENCHMARKS, PAGE_ADMIN]
        current_page = (
            st.session_state.page
            if st.session_state.page in options
            else PAGE_CHAT
        )
        page = st.radio(
            "Điều hướng",
            options=options,
            index=options.index(current_page),
            label_visibility="collapsed",
        )
        if page != st.session_state.page:
            st.session_state.page = page

        # DEBUG UI - tạm comment lại để giao diện sạch hơn.
        # Muốn bật lại, uncomment khối bên dưới.
        #
        # st.markdown("---")
        # st.markdown("### Kiểm tra hệ thống")
        # st.caption("Giữ lại để xác định backend và API còn hoạt động trong lúc hoàn thiện UI.")
        #
        # if st.button("Làm mới trạng thái backend", use_container_width=True):
        #     fetch_health_snapshot.clear()
        #
        # try:
        #     snapshot = fetch_health_snapshot()
        #     st.success(
        #         f"Backend: {snapshot['health'].get('status', 'unknown')} | "
        #         f"phase={snapshot['root'].get('phase', 'unknown')}"
        #     )
        # except Exception as exc:  # pragma: no cover
        #     st.error(str(exc))
        #
        # st.code(f"BACKEND_URL={BACKEND_URL}\nAPI_PREFIX={API_PREFIX}", language="bash")
        #
        # if st.button("Nạp query smoke test", use_container_width=True):
        #     st.session_state.pending_chat_query = REGRESSION_QUERY
        #     st.session_state.page = PAGE_CHAT
        #     queue_chat_request(REGRESSION_QUERY, include_debug=True)

        st.markdown("---")
        st.markdown("### Tiện ích nhanh")
        if st.button("Xóa lịch sử chat", use_container_width=True):
            reset_chat_session_state()
            st.success("Đã xóa lịch sử chat.")

        if st.button("Bỏ chọn văn bản đang mở", use_container_width=True):
            st.session_state.selected_doc_id = None
            st.session_state.loaded_document_detail = None
            st.session_state.selected_article_index = 0

        render_chat_history_sidebar()

        # DEBUG UI - tạm comment lại để giao diện sạch hơn.
        # Muốn bật lại, uncomment khối bên dưới.
        #
        # with st.expander("Task / Document nhanh", expanded=False):
        #     task_id = st.text_input("Task ID", key="sidebar_task_lookup_input")
        #     if st.button("Xem task", use_container_width=True):
        #         if task_id.strip():
        #             try:
        #                 payload = request_json("GET", f"/ingestion/tasks/{task_id.strip()}")
        #                 st.json(payload)
        #             except BackendApiError as exc:
        #                 st.error(str(exc))
        #         else:
        #             st.warning("Cần nhập Task ID.")
        #
        #     doc_id = st.text_input("Doc ID", key="sidebar_doc_lookup_input")
        #     if st.button("Xem document status", use_container_width=True):
        #         if doc_id.strip():
        #             try:
        #                 payload = request_json("GET", f"/ingestion/documents/{doc_id.strip()}")
        #                 st.session_state.loaded_document_status = payload
        #                 st.success("Đã nạp trạng thái document.")
        #             except BackendApiError as exc:
        #                 st.error(str(exc))
        #         else:
        #             st.warning("Cần nhập Doc ID.")


def render_chat_history_sidebar() -> None:
    client_id = str(st.session_state.get("client_id") or "")
    with st.expander("Lịch sử hội thoại", expanded=False):
        session_col1, session_col2 = st.columns([2.4, 1])
        with session_col1:
            st.caption(f"Client ID: {client_id}")
        with session_col2:
            if st.button("Hội thoại mới", key="sidebar_new_chat_session", use_container_width=True):
                reset_chat_session_state()
                st.rerun()

        search_col1, search_col2 = st.columns([2.2, 1])
        with search_col1:
            st.text_input(
                "Tìm hội thoại",
                key="chat_session_search",
                placeholder="Tiêu đề hội thoại...",
            )
        with search_col2:
            if st.button("Làm mới danh sách", key="sidebar_refresh_chat_sessions", use_container_width=True):
                fetch_chat_sessions.clear()
                fetch_chat_session_detail.clear()
                st.rerun()

        try:
            sessions = list(
                fetch_chat_sessions(client_id, str(st.session_state.get("chat_session_search") or ""), 50)
            )
        except BackendApiError as exc:
            sessions = []
            st.error(str(exc))

        if not sessions:
            st.caption("Chưa có hội thoại đã lưu.")
            return

        for session in sessions:
            session_id = str(session.get("session_id") or "")
            title = str(session.get("title") or "Hội thoại mới")
            turn_count = int(session.get("turn_count") or 0)
            updated_at = str(session.get("updated_at") or "")
            backend_mode_label = CHAT_BACKEND_LABELS.get(
                str(session.get("backend_mode") or ""),
                str(session.get("backend_mode") or "-"),
            )
            is_active = session_id == str(st.session_state.get("active_chat_session_id") or "")

            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(
                    f"{backend_mode_label} · {turn_count} lượt · cập nhật {updated_at[:19].replace('T', ' ')}"
                )
                if is_active:
                    st.caption("Đang mở")
                row_col1, row_col2, row_col3 = st.columns([1.15, 1, 1])
                with row_col1:
                    if st.button(
                        "Mở hội thoại",
                        key=f"sidebar_open_chat_session_{session_id}",
                        use_container_width=True,
                        disabled=is_active,
                    ):
                        load_chat_session_into_state(session_id)
                        st.session_state.chat_session_rename_input = title
                        st.rerun()
                with row_col2:
                    if st.button(
                        "Đổi tên",
                        key=f"sidebar_rename_chat_session_{session_id}",
                        use_container_width=True,
                    ):
                        try:
                            new_title = st.session_state.get(f"sidebar_rename_value_{session_id}") or title
                            rename_chat_session(session_id, client_id, title=str(new_title))
                            if is_active:
                                st.session_state.chat_session_rename_input = str(new_title)
                            st.success("Đã đổi tên hội thoại.")
                            st.rerun()
                        except BackendApiError as exc:
                            st.error(str(exc))
                with row_col3:
                    if st.button(
                        "Lưu trữ",
                        key=f"sidebar_archive_chat_session_{session_id}",
                        use_container_width=True,
                    ):
                        try:
                            archive_chat_session(session_id, client_id)
                            if is_active:
                                reset_chat_session_state()
                            st.success("Đã lưu trữ hội thoại.")
                            st.rerun()
                        except BackendApiError as exc:
                            st.error(str(exc))
                st.text_input(
                    "Tên mới",
                    value=title,
                    key=f"sidebar_rename_value_{session_id}",
                    label_visibility="collapsed",
                    placeholder="Tên mới",
                )


def render_penalty_sidebar() -> None:
    st.markdown("<div class='sticky-pane'>", unsafe_allow_html=True)
    panel_start(
        "Căn cứ trả lời",
        "Khối này được tách riêng ở cột phải để đọc nhanh. Các citation bên dưới sẽ mở thẳng document viewer.",
    )

    latest_rag = st.session_state.latest_rag
    if not latest_rag:
        st.info("Chưa có kết quả truy vấn gần nhất.")
        panel_end()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    request_id = str(latest_rag.get("_ui_request_id") or "latest")
    grounding_context = latest_rag.get("grounding_context") or {}
    penalty_groups = list(grounding_context.get("top_penalty_groups") or [])
    if penalty_groups:
        for index, group in enumerate(penalty_groups[:4], start=1):
            primary = group.get("primary") or {}
            remedies = list(group.get("remedies") or [])
            with st.container(border=True):
                st.markdown(
                    f"**{index}. Điều {primary.get('article_number') or '?'}**\n"
                    f"{primary.get('article_title') or 'Không rõ tiêu đề'}"
                )
                st.caption(
                    "Target: "
                    f"Điều {group.get('target_article_number') or '?'}"
                    f" · {group.get('target_article_title') or 'Không rõ target'}"
                )
                st.write(
                    f"Mức phạt: {primary.get('fine_min') or '?'} - {primary.get('fine_max') or '?'}"
                )
                if primary.get("snippet"):
                    st.caption(short_text(str(primary["snippet"]), limit=180))
                if remedies:
                    st.write(f"Khắc phục: {short_text(str(remedies[0]), limit=160)}")
    else:
        st.info("Truy vấn gần nhất không phải dạng xử phạt, nên cột phải đang hiển thị theo citation thay vì penalty group.")

    warnings = user_visible_warnings(list(latest_rag.get("warnings") or []))
    if warnings:
        st.markdown("#### Cảnh báo")
        for warning in warnings:
            st.warning(str(warning))

    citations = list(latest_rag.get("citations") or [])
    if citations:
        st.markdown("#### Citation chính")
        render_citation_cards(
            citations[:5],
            request_id=request_id,
            backend_mode=str(latest_rag.get("_backend_mode") or st.session_state.get("chat_backend_mode") or CHAT_BACKEND_SYSTEM),
            key_namespace="sidebar",
        )

    panel_end()
    st.markdown("</div>", unsafe_allow_html=True)

def render_citation_cards(
    citations: list[dict[str, Any]],
    *,
    request_id: str,
    backend_mode: str,
    key_namespace: str,
) -> None:
    for citation_index, citation in enumerate(citations, start=1):
        doc_title = citation.get("doc_title") or citation.get("doc_id") or "Không rõ văn bản"
        article_label = ""
        if citation.get("article_number"):
            article_label = f" · Điều {citation.get('article_number')}"
        meta_parts = [
            part
            for part in [
                citation.get("official_code"),
                citation.get("doc_type"),
                citation.get("issued_date"),
                citation.get("collection_title"),
            ]
            if part
        ]
        snippet = str(citation.get("snippet") or "").strip()
        with st.container(border=True):
            st.markdown(f"**{citation.get('citation_type') or 'citation'}{article_label}**")
            st.write(doc_title)
            if citation.get("article_title"):
                st.caption(str(citation.get("article_title")))
            if meta_parts:
                st.caption(" · ".join(str(part) for part in meta_parts))
            if snippet:
                st.write(short_text(snippet, limit=260))
            if citation.get("doc_id") and st.button(
                "Mở văn bản",
                key=(
                    f"citation_open_{key_namespace}_{request_id}_{citation_index}_"
                    f"{citation.get('doc_id')}_{citation.get('article_number')}"
                ),
                use_container_width=True,
            ):
                source_mode = backend_mode if backend_mode in VISIBLE_CHAT_BACKENDS else CHAT_BACKEND_SYSTEM
                artifact_dataset = source_mode if source_mode != CHAT_BACKEND_SYSTEM else None
                open_document(str(citation["doc_id"]), source_mode=source_mode, artifact_dataset=artifact_dataset)
                st.rerun()


def render_chat_page() -> None:
    process_queued_chat_request()

    render_page_header(
        "Trợ lý hỏi đáp pháp luật",
        "Chat dùng backend GraphRAG hiện tại. Khi đang trả lời, ô nhập sẽ bị khóa để tránh gửi chồng yêu cầu.",
        "Legal Q&A",
    )

    main_col, right_col = st.columns([4.7, 1.8], gap="large")

    with main_col:
        panel_start(
            "Luồng hỏi đáp",
            "Giữ icon người và máy qua chat message, đồng thời vẫn có trace và debug để kiểm tra grounding khi cần.",
        )

        with st.expander("Cấu hình nguồn chat", expanded=False):
            if TVPL_DEMO_MODE:
                backend_mode = CHAT_BACKEND_SYSTEM
                st.session_state.chat_backend_mode = CHAT_BACKEND_SYSTEM
                # st.caption(f"Nguồn trả lời đã khóa: {CHAT_BACKEND_LABELS[CHAT_BACKEND_SYSTEM]}")
            else:
                backend_mode = st.selectbox(
                    "Nguồn trả lời",
                    options=list(VISIBLE_CHAT_BACKENDS),
                    format_func=lambda key: CHAT_BACKEND_LABELS.get(key, key),
                    key="chat_backend_mode",
                    on_change=mark_chat_backend_selected,
                )
            config_col1, config_col2, config_col3 = st.columns(3)
            with config_col1:
                st.number_input("Top K", min_value=3, max_value=20, step=1, key="chat_top_k")
            with config_col2:
                st.toggle("Synthesize", key="chat_synthesize")
            with config_col3:
                if backend_mode == CHAT_BACKEND_SYSTEM:
                    st.selectbox(
                        "Nhóm luật",
                        options=list(CHAT_LAW_TYPE_OPTIONS),
                        key="chat_law_type",
                        format_func=lambda value: CHAT_LAW_TYPE_LABELS.get(value, value),
                    )
                else:
                    st.selectbox("Retrieval mode", options=list(ARTIFACT_RETRIEVAL_OPTIONS), key="artifact_retrieval_mode")

            if backend_mode != CHAT_BACKEND_SYSTEM:
                artifact_col1, artifact_col2, artifact_col3 = st.columns(3)
                with artifact_col1:
                    st.toggle("Use graph", key="artifact_use_graph")
                    st.toggle("Rerank", key="artifact_rerank")
                with artifact_col2:
                    st.number_input("Graph hops", min_value=1, max_value=3, step=1, key="artifact_graph_hops")
                    st.number_input("Graph limit", min_value=4, max_value=40, step=2, key="artifact_graph_limit")
                with artifact_col3:
                    st.selectbox("Graph profile", options=list(ARTIFACT_GRAPH_PROFILE_OPTIONS), key="artifact_graph_profile")
                    st.number_input("Rerank depth", min_value=5, max_value=60, step=5, key="artifact_rerank_depth")
                st.caption(
                    "Artifact mode dùng benchmark artifacts cục bộ qua backend `/rag/query`. "
                    "Lane này phục vụ benchmark/research, không nên coi là nguồn tư vấn pháp lý mặc định cho câu hỏi đời thực."
                )
            else:
                if TVPL_DEMO_MODE:
                    # st.caption("Chat user hiện đang khóa về TVPL demo mode trên production corpus, dùng BM25 + graph only qua Neo4j.")
                    pass
                else:
                    # st.caption(
                    #     "System mode đang trả lời trên production corpus hiện tại. "
                    #     "Đây là lane mặc định phù hợp hơn cho hỏi đáp pháp lý và cho luồng tóm tắt/phân tích từ trang văn bản."
                    # )
                    pass

        quick_col1, quick_col2, quick_col3 = st.columns([2.2, 1.2, 1.2])
        with quick_col1:
            # st.caption(f"Smoke test hiện tại: {st.session_state.pending_chat_query}")
            pass
        with quick_col2:
            smoke_clicked = st.button("Chạy smoke test", use_container_width=True)
        with quick_col3:
            # DEBUG UI - tạm comment lại toggle debug.
            # Muốn bật lại, uncomment dòng bên dưới và bỏ dòng gán cứng.
            # include_debug = st.toggle("Debug", value=True)
            include_debug = True

        seed_document = st.session_state.get("chat_seed_document")
        if seed_document:
            # st.info(
            #     "Đang dùng văn bản làm ngữ cảnh gợi ý cho chat: "
            #     f"{seed_document.get('title') or seed_document.get('doc_id')}"
            # )
            seed_col1, seed_col2, seed_col3 = st.columns(3)
            summary_prompt = (
                f"Hãy tóm tắt nội dung chính của văn bản "
                f"{seed_document.get('official_code') or seed_document.get('title')}"
            )
            with seed_col1:
                if st.button("Tóm tắt văn bản", use_container_width=True):
                    queue_chat_request(summary_prompt, include_debug=include_debug)
            with seed_col2:
                if st.button("Phân tích nhanh", use_container_width=True):
                    queue_chat_request(
                        f"Phân tích nhanh các nội dung đáng chú ý của văn bản "
                        f"{seed_document.get('official_code') or seed_document.get('title')}",
                        include_debug=include_debug,
                    )
            with seed_col3:
                if st.button("Bỏ ngữ cảnh văn bản", use_container_width=True):
                    st.session_state.chat_seed_document = None
                    if not st.session_state.get("chat_backend_user_selected"):
                        st.session_state.chat_backend_mode = DEFAULT_CHAT_BACKEND
                    st.rerun()

        history = normalize_chat_history()
        if not history:
            pass

        for index, item in enumerate(history, start=1):
            query = str(item.get("query") or "")
            response = item.get("response") or {}
            answer = str(response.get("answer") or "")
            response_backend_mode = str(response.get("_backend_mode") or st.session_state.get("chat_backend_mode") or CHAT_BACKEND_SYSTEM)
            with st.chat_message("user", avatar="👤"):
                st.write(query)
            with st.chat_message("assistant", avatar="🤖"):
                st.write(answer)
                warnings = user_visible_warnings(list(response.get("warnings") or []))
                for warning in warnings:
                    st.warning(str(warning))
                citations = list(response.get("citations") or [])
                if citations:
                    with st.expander(f"Citation · lượt {index}", expanded=False):
                        render_citation_cards(
                            citations[:5],
                            request_id=str(response.get("_ui_request_id") or f"turn_{index}"),
                            backend_mode=response_backend_mode,
                            key_namespace=f"history_{index}",
                        )
                # DEBUG UI - tạm comment lại retrieval trace.
                # Muốn bật lại, uncomment khối bên dưới.
                # retrieval_trace = response.get("retrieval_trace")
                # if retrieval_trace:
                #     with st.expander(f"Retrieval trace · lượt {index}", expanded=False):
                #         st.text(str(retrieval_trace))

        # st.info(
        #     "Câu trả lời đang phục vụ kiểm tra grounding của hệ thống, chưa thay thế tư vấn pháp lý chuyên sâu."
        # )
        panel_end()

    with right_col:
        render_penalty_sidebar()

    if smoke_clicked and not st.session_state.chat_request_in_flight:
        queue_chat_request(st.session_state.pending_chat_query.strip(), include_debug=include_debug)

    if st.session_state.chat_request_in_flight:
        return

    prompt = st.chat_input(
        "Nhập câu hỏi pháp lý bằng tiếng Việt...",
        disabled=st.session_state.chat_request_in_flight,
    )
    if prompt:
        queue_chat_request(prompt.strip(), include_debug=include_debug)


def render_document_card(item: dict[str, Any], key: str) -> None:
    with st.container(border=True):
        top_left, top_right = st.columns([1.3, 1])
        with top_left:
            st.caption(item.get("law_type") or "văn bản")
        with top_right:
            st.caption(item.get("official_code") or item.get("doc_code") or "")
        extra_meta_parts: list[str] = []
        if item.get("collection_title"):
            extra_meta_parts.append(str(item.get("collection_title")))
        if item.get("doc_type"):
            extra_meta_parts.append(str(item.get("doc_type")))
        if item.get("issuing_body"):
            extra_meta_parts.append(str(item.get("issuing_body")))
        if item.get("issued_date"):
            extra_meta_parts.append(f"Ban hành: {item.get('issued_date')}")
        if extra_meta_parts:
            st.caption(" · ".join(extra_meta_parts))

        st.markdown(f"**{item.get('title') or item.get('doc_id') or 'Không rõ văn bản'}**")
        st.markdown(
            f"<div class='doc-snippet'>{highlight_text(item.get('highlight') or item.get('snippet') or 'Chưa có mô tả ngắn.', st.session_state.get('search_query'))}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='status-inline'>Lifecycle: {escape_text(item.get('lifecycle_status') or 'active')}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='status-inline'>Publication: {escape_text(item.get('publication_status') or 'review_pending')}</div>",
            unsafe_allow_html=True,
        )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("Xem văn bản", key=f"open_{key}", use_container_width=True):
                current_source_mode = str(st.session_state.get("documents_source_mode") or CHAT_BACKEND_SYSTEM)
                open_document(
                    str(item["doc_id"]),
                    source_mode=current_source_mode,
                    artifact_dataset=(current_source_mode if current_source_mode != CHAT_BACKEND_SYSTEM else None),
                )
                st.rerun()
        with btn_col2:
            if st.button("Dùng cho chat", key=f"seed_{key}", use_container_width=True):
                current_source_mode = str(st.session_state.get("documents_source_mode") or CHAT_BACKEND_SYSTEM)
                payload = dict(item)
                if current_source_mode != CHAT_BACKEND_SYSTEM:
                    payload["artifact_dataset"] = current_source_mode
                set_chat_seed_document(payload)
                st.rerun()


def load_selected_document() -> dict[str, Any] | None:
    doc_id = st.session_state.selected_doc_id
    if not doc_id:
        return None
    if (
        st.session_state.loaded_document_detail
        and st.session_state.loaded_document_detail.get("doc_id") == doc_id
    ):
        return st.session_state.loaded_document_detail

    source_mode = str(st.session_state.get("selected_doc_source_mode") or CHAT_BACKEND_SYSTEM)
    artifact_dataset = st.session_state.get("selected_doc_artifact_dataset")
    if source_mode == CHAT_BACKEND_SYSTEM:
        detail = request_json(
            "GET",
            f"/ingestion/documents/{doc_id}/detail",
            params={"include_raw_text": True, "include_articles": True},
            use_admin_token=bool(current_admin_token()),
        )
    else:
        detail = request_json(
            "GET",
            f"/artifacts/{artifact_dataset}/documents/{doc_id}/detail",
        )
    st.session_state.loaded_document_detail = detail
    return detail


def load_selected_document_related() -> dict[str, Any] | None:
    doc_id = st.session_state.selected_doc_id
    if not doc_id:
        return None
    if (
        st.session_state.loaded_document_related
        and st.session_state.loaded_document_related.get("doc_id") == doc_id
    ):
        return st.session_state.loaded_document_related

    source_mode = str(st.session_state.get("selected_doc_source_mode") or CHAT_BACKEND_SYSTEM)
    if source_mode != CHAT_BACKEND_SYSTEM:
        return None
    payload = fetch_document_related(doc_id)
    st.session_state.loaded_document_related = payload
    return payload


def render_document_viewer() -> None:
    try:
        detail = load_selected_document()
    except BackendApiError as exc:
        st.error(str(exc))
        return
    try:
        related_payload = load_selected_document_related()
    except BackendApiError as exc:
        related_payload = None
        st.warning(f"Không tải được thông tin version/lifecycle liên quan: {exc}")

    source_mode = str(st.session_state.get("selected_doc_source_mode") or CHAT_BACKEND_SYSTEM)
    raw_text = str((detail or {}).get("raw_text") or "")

    st.markdown("<div class='sticky-pane'>", unsafe_allow_html=True)
    panel_start(
        "Trình xem văn bản",
        "Viewer hiển thị theo đúng format document -> article -> clause. Citation từ chat sẽ nhảy ngược về đây.",
    )

    if not detail:
        st.info("Chọn một văn bản ở danh sách bên trái để xem chi tiết.")
        panel_end()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    st.markdown(f"### {detail.get('title') or detail.get('doc_id')}")
    st.caption(
        f"{detail.get('official_code') or detail.get('doc_code') or '-'}"
        f" · Articles: {detail.get('article_count') or 0}"
        f" · Clauses: {detail.get('clause_count') or 0}"
    )
    st.markdown(lifecycle_badge(detail.get("lifecycle_status")), unsafe_allow_html=True)
    st.markdown(publication_badge(detail.get("publication_status")), unsafe_allow_html=True)
    detail_meta_parts: list[str] = []
    if detail.get("collection_title"):
        detail_meta_parts.append(str(detail.get("collection_title")))
    if detail.get("doc_type"):
        detail_meta_parts.append(str(detail.get("doc_type")))
    if detail.get("issuing_body"):
        detail_meta_parts.append(str(detail.get("issuing_body")))
    if detail.get("issued_date"):
        detail_meta_parts.append(f"Ban hành: {detail.get('issued_date')}")
    if detail_meta_parts:
        st.caption(" · ".join(detail_meta_parts))
    st.markdown("")

    action_col1, action_col2, action_col3, action_col4, action_col5 = st.columns(5)
    filename_base = (
        str(detail.get("official_code") or detail.get("doc_code") or detail.get("doc_id") or "document")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )
    export_docx_url = (
        f"{PUBLIC_BACKEND_URL}/api/v1/ingestion/documents/{detail.get('doc_id')}/export.docx"
        if source_mode == CHAT_BACKEND_SYSTEM
        else None
    )
    export_pdf_url = (
        f"{PUBLIC_BACKEND_URL}/api/v1/ingestion/documents/{detail.get('doc_id')}/export.pdf"
        if source_mode == CHAT_BACKEND_SYSTEM
        else None
    )
    with action_col1:
        st.download_button(
            "Tải xuống bản text",
            data=raw_text.encode("utf-8"),
            file_name=f"{filename_base}.txt",
            mime="text/plain",
            use_container_width=True,
            disabled=not bool(raw_text),
        )
    with action_col2:
        st.download_button(
            "Tải metadata JSON",
            data=json.dumps(detail, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"{filename_base}.json",
            mime="application/json",
            use_container_width=True,
        )
    with action_col3:
        if export_docx_url:
            st.link_button("Xuất DOCX", export_docx_url, use_container_width=True)
        else:
            st.button("Xuất DOCX", disabled=True, use_container_width=True)
    with action_col4:
        if export_pdf_url:
            st.link_button("Xuất PDF", export_pdf_url, use_container_width=True)
        else:
            st.button("Xuất PDF", disabled=True, use_container_width=True)
    with action_col5:
        download_url = detail.get("minio_download_url")
        if download_url:
            st.link_button("Tải file gốc", download_url, use_container_width=True)
        else:
            st.button("Tải file gốc", disabled=True, use_container_width=True)

    if st.button("Làm mới viewer", use_container_width=True):
        st.session_state.loaded_document_detail = None
        st.session_state.loaded_document_related = None
        st.rerun()

    overview_tab, article_tab, raw_tab = st.tabs(["Tổng quan", "Điều / Khoản", "Toàn văn"])
    with overview_tab:
        stat1, stat2, stat3 = st.columns(3)
        with stat1:
            st.metric("Hiệu lực", detail.get("lifecycle_status") or "active")
        with stat2:
            st.metric("Xuất bản", detail.get("publication_status") or "review_pending")
        with stat3:
            st.metric("Nhóm phiên bản", detail.get("version_group") or "-")
        st.caption(
            "Nhóm phiên bản dùng để gom các bản cùng một văn bản theo chuỗi sửa đổi/thay thế. "
            "Nếu danh sách liên quan đang rỗng thì dữ liệu hiện tại mới chỉ có 1 bản trong nhóm này."
        )

        lifecycle_status = str(detail.get("lifecycle_status") or "active").lower()
        if lifecycle_status == "expired":
            st.warning("Văn bản này đã hết hiệu lực. Kiểm tra version mới hơn trước khi dùng cho user.")
        elif lifecycle_status == "superseded":
            st.warning("Văn bản này đã bị thay thế. Ưu tiên mở văn bản thay thế hoặc version đang active.")

        st.metric("Vai trò", detail.get("doc_role") or "-")

        if detail.get("replaced_by_doc_id"):
            st.info(f"Văn bản này bị thay thế bởi: {detail['replaced_by_doc_id']}")
        stat4, stat5, stat6 = st.columns(3)
        with stat4:
            st.metric("Ban hành", detail.get("issued_date") or "-")
        with stat5:
            st.metric("Loại", detail.get("doc_type") or "-")
        with stat6:
            st.metric("Cơ quan", detail.get("issuing_body") or "-")
        if detail.get("expiry_date"):
            st.info(f"Hết hiệu lực vào: {detail['expiry_date']}")

        replaces = list(detail.get("replaces_doc_ids") or [])
        if replaces:
            st.info("Văn bản này thay thế: " + ", ".join(replaces))
        if detail.get("source_path"):
            st.caption(f"Đường dẫn nguồn: {detail['source_path']}")

        if related_payload and (
            related_payload.get("replaced_by")
            or related_payload.get("replaces")
            or related_payload.get("versions")
        ):
            st.markdown("##### Điều hướng version / lifecycle")
            replaced_by = related_payload.get("replaced_by")
            if replaced_by:
                rel_col1, rel_col2 = st.columns([4.2, 1.2])
                with rel_col1:
                    st.caption(
                        "Bị thay thế bởi: "
                        f"{replaced_by.get('title') or replaced_by.get('doc_id')} · "
                        f"{replaced_by.get('official_code') or replaced_by.get('doc_code') or '-'} · "
                        f"{replaced_by.get('lifecycle_status') or 'active'}"
                    )
                with rel_col2:
                    if st.button("Mở bản thay thế", key=f"open_replaced_by_{replaced_by.get('doc_id')}", use_container_width=True):
                        open_document(str(replaced_by.get("doc_id")), source_mode=CHAT_BACKEND_SYSTEM)
                        st.rerun()

            versions = list(related_payload.get("versions") or [])
            if versions:
                st.caption("Các version cùng nhóm")
                for version in versions[:6]:
                    row_col1, row_col2 = st.columns([4.2, 1.2])
                    with row_col1:
                        st.write(
                            f"- **{version.get('title') or version.get('doc_id')}** · "
                            f"{version.get('official_code') or version.get('doc_code') or '-'} · "
                            f"{version.get('issued_date') or '-'} · "
                            f"{version.get('lifecycle_status') or 'active'}"
                        )
                    with row_col2:
                        if st.button("Mở version", key=f"open_version_{version.get('doc_id')}", use_container_width=True):
                            open_document(str(version.get("doc_id")), source_mode=CHAT_BACKEND_SYSTEM)
                            st.rerun()

            replaces_docs = list(related_payload.get("replaces") or [])
            if replaces_docs:
                st.caption("Các văn bản cũ bị văn bản này thay thế")
                for replaced in replaces_docs[:6]:
                    row_col1, row_col2 = st.columns([4.2, 1.2])
                    with row_col1:
                        st.write(
                            f"- **{replaced.get('title') or replaced.get('doc_id')}** · "
                            f"{replaced.get('official_code') or replaced.get('doc_code') or '-'} · "
                            f"{replaced.get('issued_date') or '-'} · "
                            f"{replaced.get('lifecycle_status') or 'active'}"
                        )
                    with row_col2:
                        if st.button("Mở văn bản cũ", key=f"open_replaces_{replaced.get('doc_id')}", use_container_width=True):
                            open_document(str(replaced.get("doc_id")), source_mode=CHAT_BACKEND_SYSTEM)
                            st.rerun()
        else:
            st.info(
                "Chưa có chuỗi phiên bản/thay thế đầy đủ cho văn bản này. "
                "Điều này thường xảy ra với document seed mới import hoặc bản hiện mới có một phiên bản."
            )

    with article_tab:
        articles = list(detail.get("articles") or [])
        if not articles:
            st.warning("Văn bản này chưa có cấu trúc article/clause.")
        else:
            labels = [
                f"Điều {item.get('article_number') or '?'} · {item.get('title') or 'Không rõ tiêu đề'}"
                for item in articles
            ]
            selected_index = st.selectbox(
                "Chọn điều",
                options=list(range(len(labels))),
                format_func=lambda idx: labels[idx],
                index=min(st.session_state.selected_article_index, len(labels) - 1),
                key=f"article_select_{detail.get('doc_id')}",
            )
            st.session_state.selected_article_index = selected_index
            article = articles[selected_index]

            st.markdown(f"#### Điều {article.get('article_number') or '?'}")
            if article.get("title"):
                st.markdown(f"**{article['title']}**")
            if article.get("content"):
                st.write(article["content"])

            clauses = list(article.get("clauses") or [])
            if clauses:
                st.markdown("##### Các khoản")
                for clause in clauses:
                    with st.expander(f"Khoản {clause.get('clause_number') or '?'}", expanded=False):
                        st.write(clause.get("text") or "")
            else:
                st.caption("Điều này chưa có clause riêng.")

    with raw_tab:
        st.text_area("Nội dung gốc", value=raw_text, height=460, disabled=True)

    panel_end()
    st.markdown("</div>", unsafe_allow_html=True)

def run_search() -> None:
    source_mode = str(st.session_state.get("documents_source_mode") or CHAT_BACKEND_SYSTEM)
    params = {
        "q": st.session_state.search_query.strip() or None,
        "limit": st.session_state.search_limit,
    }
    if source_mode == CHAT_BACKEND_SYSTEM:
        params["law_type"] = st.session_state.search_law_type
        params["collection_title"] = str(st.session_state.get("search_collection_title") or "").strip() or None
        params["issuing_body"] = str(st.session_state.get("search_issuing_body") or "").strip() or None
        params["doc_type"] = str(st.session_state.get("search_doc_type") or "").strip() or None
        params["lifecycle_status"] = str(st.session_state.get("search_lifecycle_status") or "").strip() or None
        params["sort_by"] = str(st.session_state.get("search_sort_by") or "recent_activity")
    else:
        params["artifact_dataset"] = source_mode
    response = request_json("GET", "/search/documents", params=params)
    st.session_state.search_response_payload = dict(response or {})
    st.session_state.search_results = list(response.get("results") or [])


def render_library_browser(source_mode: str, law_type: str) -> None:
    try:
        payload = fetch_library_browser(source_mode, law_type, collection_limit=12, limit_per_group=6)
    except BackendApiError as exc:
        st.error(str(exc))
        return

    collections = list(payload.get("collections") or [])
    if not collections:
        st.info("Chưa có kho văn bản nào để hiển thị.")
        return

    st.markdown("#### Kho văn bản")
    st.caption("Nhóm theo bộ/kho văn bản, sau đó tách theo loại văn bản để duyệt nhanh giống thư viện pháp luật.")
    for collection in collections:
        title = str(collection.get("collection_title") or "Kho văn bản khác")
        total = int(collection.get("total") or 0)
        legal_domain = str(collection.get("legal_domain") or "").strip()
        subtitle = f"{total} văn bản"
        if legal_domain:
            subtitle += f" · {legal_domain}"
        with st.expander(f"{title} ({total})", expanded=False):
            st.caption(subtitle)
            for section in collection.get("sections") or []:
                doc_type = str(section.get("doc_type") or "Khác")
                items = list(section.get("items") or [])
                if not items:
                    continue
                st.markdown(f"**{doc_type}**")
                for item in items:
                    row_col1, row_col2 = st.columns([4.2, 1.2])
                    with row_col1:
                        meta_parts: list[str] = []
                        if item.get("official_code"):
                            meta_parts.append(str(item.get("official_code")))
                        if item.get("issued_date"):
                            meta_parts.append(f"Ban hành: {item.get('issued_date')}")
                        if item.get("lifecycle_status"):
                            meta_parts.append(f"Trạng thái: {item.get('lifecycle_status')}")
                        st.markdown(f"- **{item.get('title') or item.get('doc_id')}**")
                        if meta_parts:
                            st.caption(" · ".join(meta_parts))
                    with row_col2:
                        if st.button("Mở", key=f"library_open_{source_mode}_{item.get('doc_id')}", use_container_width=True):
                            open_document(
                                str(item["doc_id"]),
                                source_mode=source_mode,
                                artifact_dataset=(source_mode if source_mode != CHAT_BACKEND_SYSTEM else None),
                            )
                            st.rerun()


def render_documents_page() -> None:
    render_page_header(
        "Văn bản pháp luật",
        "Trang này tách riêng vùng tìm kiếm và vùng kho văn bản để bạn không bị mất ngữ cảnh khi đang tra cứu.",
        "Documents",
    )

    left_col, right_col = st.columns([2.25, 1.9], gap="large")

    with left_col:
        panel_start(
            "Tìm và mở văn bản",
            "Mặc định chỉ cần nhập từ khóa. Các bộ lọc pháp lý sẽ nằm trong phần tìm kiếm nâng cao.",
        )
        current_filter_options: dict[str, Any] = {}
        try:
            current_filter_options = fetch_document_filter_options(
                str(st.session_state.get("search_law_type") or "general"),
                str(st.session_state.get("search_collection_title") or "").strip() or None,
            )
        except BackendApiError as exc:
            st.warning(f"Không tải được danh sách bộ lọc: {exc}")
        with st.form("document_search_form"):
            query = st.text_input(
                "Từ khóa",
                value=st.session_state.search_query,
                placeholder="Tìm theo tên văn bản, mã chính thức, doc code...",
            )
            with st.expander("Tìm kiếm nâng cao", expanded=False):
                if TVPL_DEMO_MODE:
                    source_mode = CHAT_BACKEND_SYSTEM
                    st.caption(f"Kho demo đã khóa: {TVPL_DEMO_COLLECTION_TITLE}")
                else:
                    source_mode = st.selectbox(
                        "Nguồn văn bản",
                        options=list(VISIBLE_CHAT_BACKENDS),
                        format_func=lambda key: CHAT_BACKEND_LABELS.get(key, key),
                        index=list(VISIBLE_CHAT_BACKENDS).index(
                            st.session_state.documents_source_mode
                            if st.session_state.documents_source_mode in VISIBLE_CHAT_BACKENDS
                            else CHAT_BACKEND_TVPL
                        ),
                    )
                filter_col1, filter_col2 = st.columns([1.2, 1])
                with filter_col1:
                    if TVPL_DEMO_MODE:
                        law_type = "general"
                        st.caption("Nhóm luật đang khóa: Tổng quát TVPL")
                    else:
                        law_type_options = ["labor", "general"]
                        selected_index = law_type_options.index(st.session_state.search_law_type)
                        law_type = st.selectbox("Nhóm luật", options=law_type_options, index=selected_index)
                with filter_col2:
                    limit = st.slider("Số kết quả", min_value=4, max_value=12, value=int(st.session_state.search_limit))
                collection_title = str(st.session_state.get("search_collection_title") or "")
                issuing_body = str(st.session_state.get("search_issuing_body") or "")
                doc_type_value = str(st.session_state.get("search_doc_type") or "")
                lifecycle_value = str(st.session_state.get("search_lifecycle_status") or "")
                collection_options = ["", *list(current_filter_options.get("collection_titles") or [])]
                doc_type_options = ["", *list(current_filter_options.get("doc_types") or [])]
                issuing_body_options = ["", *list(current_filter_options.get("issuing_bodies") or [])]
                lifecycle_options = list(dict.fromkeys(["", *list(current_filter_options.get("lifecycle_statuses") or []), *LIFECYCLE_OPTIONS]))
                if collection_title and collection_title not in collection_options:
                    collection_options.append(collection_title)
                if doc_type_value and doc_type_value not in doc_type_options:
                    doc_type_options.append(doc_type_value)
                if issuing_body and issuing_body not in issuing_body_options:
                    issuing_body_options.append(issuing_body)
                if lifecycle_value and lifecycle_value not in lifecycle_options:
                    lifecycle_options.append(lifecycle_value)
                sort_options = ["recent_activity", "relevance", "issued_date_desc", "issued_date_asc", "title_asc"]
                sort_labels = {
                    "recent_activity": "Mới cập nhật",
                    "relevance": "Độ liên quan",
                    "issued_date_desc": "Ngày ban hành mới nhất",
                    "issued_date_asc": "Ngày ban hành cũ nhất",
                    "title_asc": "Tiêu đề A-Z",
                }
                sort_by = str(st.session_state.get("search_sort_by") or "recent_activity")
                if source_mode == CHAT_BACKEND_SYSTEM:
                    meta_col1, meta_col2 = st.columns(2)
                    with meta_col1:
                        collection_title = st.selectbox(
                            "Kho / bộ sưu tập",
                            options=collection_options,
                            index=collection_options.index(collection_title) if collection_title in collection_options else 0,
                            format_func=lambda value: value or "Tất cả",
                            disabled=TVPL_DEMO_MODE,
                        )
                        doc_type_value = st.selectbox(
                            "Loại văn bản",
                            options=doc_type_options,
                            index=doc_type_options.index(doc_type_value) if doc_type_value in doc_type_options else 0,
                            format_func=lambda value: value or "Tất cả",
                        )
                    with meta_col2:
                        issuing_body = st.selectbox(
                            "Cơ quan ban hành",
                            options=issuing_body_options,
                            index=issuing_body_options.index(issuing_body) if issuing_body in issuing_body_options else 0,
                            format_func=lambda value: value or "Tất cả",
                        )
                        lifecycle_value = st.selectbox(
                            "Vòng đời hiệu lực",
                            options=lifecycle_options,
                            index=lifecycle_options.index(lifecycle_value) if lifecycle_value in lifecycle_options else 0,
                            format_func=lambda value: value or "Tất cả",
                        )
                    sort_by = st.selectbox(
                        "Sắp xếp",
                        options=sort_options,
                        format_func=lambda key: sort_labels.get(key, key),
                        index=sort_options.index(sort_by) if sort_by in sort_options else 0,
                    )
                else:
                    collection_title = ""
                    issuing_body = ""
                    doc_type_value = ""
                    lifecycle_value = ""
                    sort_by = "recent_activity"
            submitted = st.form_submit_button("Tìm văn bản", use_container_width=True)

        if submitted:
            st.session_state.documents_source_mode = source_mode
            st.session_state.search_query = query
            st.session_state.search_law_type = law_type
            st.session_state.search_limit = limit
            st.session_state.search_collection_title = TVPL_DEMO_COLLECTION_TITLE if TVPL_DEMO_MODE else collection_title
            st.session_state.search_issuing_body = issuing_body
            st.session_state.search_doc_type = doc_type_value
            st.session_state.search_lifecycle_status = lifecycle_value
            st.session_state.search_sort_by = sort_by
            try:
                run_search()
            except BackendApiError as exc:
                st.error(str(exc))

        active_source_mode = str(st.session_state.get("documents_source_mode") or CHAT_BACKEND_SYSTEM)
        active_law_type = str(st.session_state.get("search_law_type") or "general")
        search_tab, library_tab = st.tabs(["Kết quả tìm kiếm", "Kho văn bản"])

        with search_tab:
            if not st.session_state.search_results:
                try:
                    if active_source_mode == CHAT_BACKEND_SYSTEM:
                        featured = fetch_featured_documents(active_law_type, int(st.session_state.search_limit))
                    else:
                        featured = fetch_featured_artifact_documents(
                            active_source_mode,
                            int(st.session_state.search_limit),
                        )
                except BackendApiError as exc:
                    st.error(str(exc))
                    featured = []
                if not st.session_state.search_query:
                    st.caption("Danh sách mặc định từ database:")
                    results = featured
                else:
                    results = []
            else:
                results = list(st.session_state.search_results or [])

            search_payload = dict(st.session_state.get("search_response_payload") or {})
            total_hits = int(search_payload.get("total") or len(results))
            if results:
                st.caption(f"Đang hiển thị {len(results)} / {total_hits} văn bản phù hợp.")
            if not results and st.session_state.search_query:
                st.info("Không có kết quả phù hợp.")
            elif not results:
                st.info("Chưa có văn bản nào để hiển thị.")
            else:
                facets = dict(search_payload.get("facets") or {})
                if active_source_mode == CHAT_BACKEND_SYSTEM and facets:
                    with st.expander("Facet nhanh", expanded=False):
                        facet_blocks = [
                            ("Bộ sưu tập", list(facets.get("collection_titles") or [])),
                            ("Loại văn bản", list(facets.get("doc_types") or [])),
                            ("Vòng đời hiệu lực", list(facets.get("lifecycle_statuses") or [])),
                            ("Cơ quan ban hành", list(facets.get("issuing_bodies") or [])),
                        ]
                        for label, buckets in facet_blocks:
                            if not buckets:
                                continue
                            st.caption(label)
                            st.write(" · ".join(f"{item.get('value')} ({item.get('count')})" for item in buckets))
                grid_left, grid_right = st.columns(2, gap="medium")
                for index, item in enumerate(results):
                    target_col = grid_left if index % 2 == 0 else grid_right
                    with target_col:
                        render_document_card(item, key=f"doc_{index}_{item.get('doc_id')}")

        with library_tab:
            render_library_browser(active_source_mode, active_law_type)
        panel_end()

    with right_col:
        render_document_viewer()


def preview_document(uploaded_file: Any, law_type: str) -> dict[str, Any]:
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    return request_json(
        "POST",
        "/ingestion/preview",
        files=files,
        data={"law_type": law_type},
        use_admin_token=True,
    )


def submit_upload_document(
    *,
    staged_upload: dict[str, Any],
    metadata_payload: dict[str, str],
) -> dict[str, Any]:
    files = {
        "file": (
            staged_upload["name"],
            staged_upload["bytes"],
            staged_upload.get("mime") or "application/octet-stream",
        )
    }
    form_data = {
        "law_type": staged_upload["law_type"],
        **metadata_payload,
    }
    return request_json(
        "POST",
        "/ingestion/upload",
        files=files,
        data=form_data,
        use_admin_token=True,
    )


def render_admin_security_panel() -> None:
    panel_start(
        "Quyền quản trị",
        "Ưu tiên đăng nhập bằng role admin/editor ở sidebar. Admin token được giữ lại như đường compatibility cho các deployment cũ.",
    )
    token = st.text_input("Admin token", type="password", key="admin_token_input")
    save_clicked = st.button("Lưu admin token cho phiên này", use_container_width=True)
    clear_clicked = st.button("Xóa admin token", use_container_width=True)

    if save_clicked:
        st.session_state.admin_token = token.strip()
        st.success("Đã lưu admin token cho phiên hiện tại.")
    if clear_clicked:
        st.session_state.admin_token = ""
        st.info("Đã xóa admin token khỏi phiên hiện tại.")

    auth_role = current_auth_role()
    if auth_role in {"admin", "editor"}:
        st.success(f"Phiên hiện tại có role {auth_role}. Có thể dùng flow quản trị mà không cần admin token.")
    elif current_admin_token():
        st.success("Phiên hiện tại đang có admin token.")
    else:
        st.warning(
            "Phiên hiện tại chưa có role quản trị và cũng chưa có admin token. "
            "Nếu backend đang bật auth, các thao tác quản trị sẽ bị từ chối."
        )
    panel_end()


def build_preview_metadata_payload() -> dict[str, str]:
    return {
        "title": str(st.session_state.preview_title or "").strip(),
        "official_code": str(st.session_state.preview_official_code or "").strip(),
        "doc_type": str(st.session_state.preview_doc_type or "").strip(),
        "issuing_body": str(st.session_state.preview_issuing_body or "").strip(),
        "issued_date": str(st.session_state.preview_issued_date or "").strip(),
        "legal_domain": str(st.session_state.preview_legal_domain or "").strip(),
        "collection_title": str(st.session_state.preview_collection_title or "").strip(),
        "collection_key": str(st.session_state.preview_collection_key or "").strip(),
        "doc_role": str(st.session_state.preview_doc_role or "").strip(),
        "lifecycle_status": str(st.session_state.preview_lifecycle_status or "").strip(),
        "effective_date": str(st.session_state.preview_effective_date or "").strip(),
        "expiry_date": str(st.session_state.preview_expiry_date or "").strip(),
        "replaced_by_doc_id": str(st.session_state.preview_replaced_by_doc_id or "").strip(),
        "replaces_doc_ids": str(st.session_state.preview_replaces_doc_ids or "").strip(),
        "version_group": str(st.session_state.preview_version_group or "").strip(),
    }


def render_pre_ingest_editor() -> None:
    preview = st.session_state.get("admin_preview")
    staged_upload = st.session_state.get("staged_upload")

    if not preview or not staged_upload:
        st.info("Bước này sẽ hiện sau khi admin bấm “Đọc và phân tích file”.")
        return

    st.success(
        "File đã được đọc thử thành công. Đây là bước preview metadata, chưa thêm gì vào database."
    )
    st.caption(
        f"Doc ID dự đoán: {preview.get('doc_id')} · "
        f"Doc code: {preview.get('doc_code')} · "
        f"Publication: {preview.get('publication_status') or 'draft'} · "
        f"Articles: {preview.get('article_count')} · "
        f"Clauses: {preview.get('clause_count')}"
    )
    if preview.get("text_excerpt"):
        st.caption(f"Excerpt: {preview['text_excerpt']}")

    st.text_input("Tiêu đề", key="preview_title")
    first_col, second_col = st.columns(2)
    with first_col:
        st.text_input("Mã chính thức", key="preview_official_code")
    with second_col:
        current_role = str(st.session_state.get("preview_doc_role") or "labor_related")
        if current_role not in DOC_ROLE_OPTIONS:
            current_role = "labor_related"
        st.selectbox("Vai trò tài liệu", DOC_ROLE_OPTIONS, key="preview_doc_role")

    meta_col1, meta_col2, meta_col3 = st.columns(3)
    with meta_col1:
        st.text_input("Loại văn bản", key="preview_doc_type")
    with meta_col2:
        st.text_input("Cơ quan ban hành", key="preview_issuing_body")
    with meta_col3:
        st.text_input("Ngày ban hành", placeholder="YYYY-MM-DD", key="preview_issued_date")

    taxonomy_col1, taxonomy_col2 = st.columns(2)
    with taxonomy_col1:
        st.text_input("Kho / bộ luật", key="preview_collection_title")
    with taxonomy_col2:
        st.text_input("Miền pháp lý", key="preview_legal_domain")

    st.text_input("Khóa bộ sưu tập", key="preview_collection_key")

    status_col1, status_col2, status_col3 = st.columns(3)
    with status_col1:
        st.selectbox("Trạng thái hiệu lực", LIFECYCLE_OPTIONS, key="preview_lifecycle_status")
    with status_col2:
        st.text_input("Hiệu lực từ", placeholder="YYYY-MM-DD", key="preview_effective_date")
    with status_col3:
        st.text_input("Hết hiệu lực", placeholder="YYYY-MM-DD", key="preview_expiry_date")

    st.text_input("Bị thay thế bởi", key="preview_replaced_by_doc_id")
    st.text_input("Danh sách văn bản bị thay thế", key="preview_replaces_doc_ids", placeholder="DOC_A, DOC_B")
    st.text_input("Nhóm phiên bản", key="preview_version_group")
    st.caption("Publication path hiện tại: preview = draft -> ingest xong = review_pending -> admin publish sau khi duyệt.")

    action_col1, action_col2 = st.columns(2)
    with action_col1:
        if st.button("Thêm vào database", use_container_width=True):
            try:
                payload = submit_upload_document(
                    staged_upload=staged_upload,
                    metadata_payload=build_preview_metadata_payload(),
                )
                st.session_state.last_upload_response = payload
                st.session_state.last_task = payload
                st.session_state.pending_task_lookup_id_update = payload.get("task_id")
                st.session_state.admin_preview = None
                st.session_state.staged_upload = None
                st.success(
                    "Đã tạo task ingest. Lúc này file mới được đưa vào queue để worker parse, ghi Mongo/Neo4j/MinIO và tạo node/edge."
                )
                st.rerun()
            except BackendApiError as exc:
                st.error(str(exc))
    with action_col2:
        if st.button("Hủy file đang chờ", use_container_width=True):
            st.session_state.admin_preview = None
            st.session_state.staged_upload = None
            st.info("Đã hủy file preview hiện tại.")
            st.rerun()


def render_existing_lifecycle_form() -> None:
    st.caption(
        "Patch lifecycle không phải bước ingest file mới. Nó chỉ cập nhật metadata lifecycle của document đã tồn tại trong Mongo/Neo4j."
    )
    with st.form("existing_lifecycle_patch_form"):
        lifecycle_doc_id = st.text_input("Doc ID")
        lifecycle_status = st.selectbox("Trạng thái", options=["", *LIFECYCLE_OPTIONS], index=0)
        effective_date = st.text_input("Hiệu lực từ", placeholder="YYYY-MM-DD")
        expiry_date = st.text_input("Hết hiệu lực", placeholder="YYYY-MM-DD")
        replaced_by_doc_id = st.text_input("Bị thay thế bởi")
        replaces_doc_ids = st.text_input("Danh sách văn bản bị thay thế", placeholder="DOC_A, DOC_B")
        version_group = st.text_input("Nhóm phiên bản")
        update_reason = st.text_input("Lý do cập nhật")
        patch_submitted = st.form_submit_button("Cập nhật lifecycle", use_container_width=True)

    if patch_submitted:
        payload: dict[str, Any] = {}
        if lifecycle_status:
            payload["lifecycle_status"] = lifecycle_status
        if effective_date.strip():
            payload["effective_date"] = effective_date.strip()
        if expiry_date.strip():
            payload["expiry_date"] = expiry_date.strip()
        if replaced_by_doc_id.strip():
            payload["replaced_by_doc_id"] = replaced_by_doc_id.strip()
        if replaces_doc_ids.strip():
            payload["replaces_doc_ids"] = [item.strip() for item in replaces_doc_ids.split(",") if item.strip()]
        if version_group.strip():
            payload["version_group"] = version_group.strip()
        if update_reason.strip():
            payload["update_reason"] = update_reason.strip()

        if not lifecycle_doc_id.strip():
            st.warning("Cần Doc ID để patch.")
        elif not payload:
            st.warning("Chưa có field nào để cập nhật.")
        else:
            try:
                updated_payload = request_json(
                    "PATCH",
                    f"/ingestion/documents/{lifecycle_doc_id.strip()}/lifecycle",
                    json=payload,
                    use_admin_token=True,
                )
                st.session_state.loaded_document_status = updated_payload
                st.session_state.pending_doc_lookup_id_update = updated_payload.get("doc_id")
                st.success("Đã cập nhật lifecycle cho document đang có.")
                st.json(updated_payload)
            except BackendApiError as exc:
                st.error(str(exc))


def render_existing_publication_form() -> None:
    st.caption(
        "Trạng thái xuất bản tách riêng khỏi hiệu lực. Search và library cho user hiện chỉ hiển thị document đã published."
    )
    with st.form("existing_publication_patch_form"):
        publication_doc_id = st.text_input("Doc ID publish/review")
        publication_status = st.selectbox("Trạng thái xuất bản", options=list(PUBLICATION_OPTIONS), index=1)
        publication_note = st.text_input("Ghi chú review / publish")
        patch_submitted = st.form_submit_button("Cập nhật publication", use_container_width=True)

    if patch_submitted:
        if not publication_doc_id.strip():
            st.warning("Cần Doc ID để cập nhật publication.")
            return
        try:
            updated_payload = request_json(
                "PATCH",
                f"/ingestion/documents/{publication_doc_id.strip()}/publication",
                json={
                    "publication_status": publication_status,
                    "publication_note": publication_note.strip() or None,
                },
                use_admin_token=True,
            )
            st.session_state.loaded_document_status = updated_payload
            st.session_state.pending_doc_lookup_id_update = updated_payload.get("doc_id")
            st.success("Đã cập nhật publication state cho document.")
            st.json(updated_payload)
        except BackendApiError as exc:
            st.error(str(exc))


def render_review_queue() -> None:
    st.caption(
        "Danh sách này gom các document theo publication state để admin/editor duyệt nhanh, mở viewer, rồi publish hoặc reject ngay."
    )
    filter_col1, filter_col2 = st.columns([1.15, 1.85])
    with filter_col1:
        st.selectbox(
            "Hàng chờ xuất bản",
            options=list(PUBLICATION_OPTIONS),
            key="admin_review_status",
        )
    with filter_col2:
        st.text_input("Lọc theo tiêu đề / mã", key="admin_review_query")

    filter_col3, filter_col4, filter_col5 = st.columns([1, 1.3, 0.8])
    with filter_col3:
        st.selectbox(
            "Nhóm luật",
            options=["", "general", "labor"],
            format_func=lambda value: value or "Tất cả",
            key="admin_review_law_type",
        )
    with filter_col4:
        st.text_input("Kho / bộ sưu tập", key="admin_review_collection_title")
    with filter_col5:
        st.number_input("Số lượng", min_value=5, max_value=100, step=5, key="admin_review_limit")

    try:
        payload = fetch_review_queue(
            publication_status=str(st.session_state.get("admin_review_status") or "review_pending"),
            query=str(st.session_state.get("admin_review_query") or ""),
            law_type=str(st.session_state.get("admin_review_law_type") or "").strip() or None,
            collection_title=str(st.session_state.get("admin_review_collection_title") or ""),
            limit=int(st.session_state.get("admin_review_limit") or 25),
        )
    except BackendApiError as exc:
        st.error(str(exc))
        return

    items = list(payload.get("items") or [])
    total = int(payload.get("total") or 0)
    current_status = str(payload.get("publication_status") or st.session_state.get("admin_review_status") or "review_pending")
    st.caption(f"Tìm thấy {total} document ở queue `{current_status}`.")
    if not items:
        st.info("Queue hiện không có document nào khớp bộ lọc.")
        return

    for item in items:
        doc_id = str(item.get("doc_id") or "")
        title = str(item.get("title") or doc_id or "Không rõ văn bản")
        with st.container(border=True):
            st.markdown(f"**{title}**")
            meta_parts = [
                part
                for part in [
                    item.get("official_code") or item.get("doc_code"),
                    item.get("collection_title"),
                    item.get("doc_type"),
                    item.get("issuing_body"),
                    f"Ban hành: {item.get('issued_date')}" if item.get("issued_date") else None,
                    f"Storage: {item.get('storage_stage')}" if item.get("storage_stage") else None,
                ]
                if part
            ]
            if meta_parts:
                st.caption(" · ".join(str(part) for part in meta_parts))
            badge_col1, badge_col2 = st.columns([1, 1.3])
            with badge_col1:
                st.markdown(lifecycle_badge(item.get("lifecycle_status")), unsafe_allow_html=True)
            with badge_col2:
                st.markdown(publication_badge(item.get("publication_status")), unsafe_allow_html=True)
            if item.get("text_excerpt"):
                st.caption(str(item.get("text_excerpt")))

            action_col1, action_col2, action_col3 = st.columns([1.1, 1, 1])
            with action_col1:
                if st.button("Mở viewer", key=f"review_open_{doc_id}", use_container_width=True):
                    st.session_state.loaded_document_status = item
                    open_document(doc_id, source_mode=CHAT_BACKEND_SYSTEM)
                    st.rerun()
            with action_col2:
                if st.button("Publish", key=f"review_publish_{doc_id}", use_container_width=True):
                    try:
                        updated_payload = request_json(
                            "PATCH",
                            f"/ingestion/documents/{doc_id}/publication",
                            json={
                                "publication_status": "published",
                                "publication_note": "published from admin review queue",
                            },
                            use_admin_token=True,
                        )
                        st.session_state.loaded_document_status = updated_payload
                        st.session_state.pending_doc_lookup_id_update = updated_payload.get("doc_id")
                        st.success(f"Đã publish {doc_id}.")
                        st.rerun()
                    except BackendApiError as exc:
                        st.error(str(exc))
            with action_col3:
                if st.button("Reject", key=f"review_reject_{doc_id}", use_container_width=True):
                    try:
                        updated_payload = request_json(
                            "PATCH",
                            f"/ingestion/documents/{doc_id}/publication",
                            json={
                                "publication_status": "rejected",
                                "publication_note": "rejected from admin review queue",
                            },
                            use_admin_token=True,
                        )
                        st.session_state.loaded_document_status = updated_payload
                        st.session_state.pending_doc_lookup_id_update = updated_payload.get("doc_id")
                        st.success(f"Đã chuyển {doc_id} sang rejected.")
                        st.rerun()
                    except BackendApiError as exc:
                        st.error(str(exc))


def render_benchmarks_page() -> None:
    render_page_header(
        "Benchmark artifact",
        "Xem nhanh metric retrieval/answer hiện có từ các report benchmark đã sinh trong thư mục artifacts.",
        "Benchmarks",
    )

    panel_start(
        "Chọn benchmark report",
        "Trang này đọc trực tiếp report benchmark thông qua backend artifact endpoints.",
    )
    left_col, right_col = st.columns([1, 1], gap="large")
    with left_col:
        dataset_key = st.selectbox(
            "Dataset",
            options=[CHAT_BACKEND_TVPL, CHAT_BACKEND_ZALO],
            index=[CHAT_BACKEND_TVPL, CHAT_BACKEND_ZALO].index(
                str(st.session_state.get("benchmark_dataset_mode") or CHAT_BACKEND_TVPL)
            ),
            format_func=lambda key: CHAT_BACKEND_LABELS.get(key, key),
        )
    with right_col:
        try:
            report_summaries = fetch_artifact_benchmark_reports(dataset_key)
        except BackendApiError as exc:
            st.error(str(exc))
            report_summaries = []

        report_dirs = [str(item.get("report_dir") or "") for item in report_summaries if item.get("report_dir")]
        preferred_report = str(st.session_state.get("benchmark_report_dir") or "")
        if preferred_report not in report_dirs:
            preferred_report = report_dirs[0] if report_dirs else ""
        report_dir = st.selectbox(
            "Report",
            options=report_dirs or [""],
            index=(report_dirs.index(preferred_report) if preferred_report in report_dirs else 0),
            disabled=not report_dirs,
        )

    st.session_state.benchmark_dataset_mode = dataset_key
    st.session_state.benchmark_report_dir = report_dir

    if report_summaries:
        st.caption("Các report hiện có")
        st.dataframe(report_summaries, use_container_width=True, hide_index=True)
    panel_end()

    if not report_dir:
        st.info("Chưa có benchmark report nào cho dataset này.")
        return

    try:
        report_payload = fetch_artifact_benchmark_report(dataset_key, report_dir)
    except BackendApiError as exc:
        st.error(str(exc))
        return

    benchmark = dict(report_payload.get("benchmark") or {})
    best = dict(report_payload.get("best") or {})
    pipelines = list(report_payload.get("pipelines") or [])

    info_col1, info_col2, info_col3 = st.columns(3)
    info_col1.metric("Queries", int(benchmark.get("benchmark_size") or 0))
    info_col2.metric(
        "Best Recall@5",
        f"{float((best.get('retrieval_by_recall@5') or {}).get('recall@5') or 0.0):.4f}",
        delta=(best.get("retrieval_by_recall@5") or {}).get("pipeline") or "-",
    )
    info_col3.metric(
        "Best MRR@10",
        f"{float((best.get('retrieval_by_mrr@10') or {}).get('mrr@10') or 0.0):.4f}",
        delta=(best.get("retrieval_by_mrr@10") or {}).get("pipeline") or "-",
    )

    panel_start(
        "Best pipelines",
        "Tóm tắt các pipeline đang thắng theo metric chính.",
    )
    st.json(best)
    panel_end()

    panel_start(
        "Unified leaderboard",
        "Kết hợp retrieval metrics và answer grounding metrics trong cùng một bảng.",
    )
    st.dataframe(pipelines, use_container_width=True, hide_index=True)
    panel_end()

    config_name = str(benchmark.get("config_name") or "")
    benchmark_size = int(benchmark.get("benchmark_size") or 0)
    output_name = report_dir.removesuffix("_report")
    command_lines = [
        f"python .\\scripts\\run_artifact_benchmark_suite.py --config .\\artifacts\\benchmark_artifacts\\{dataset_key}\\{config_name}",
        f"Get-Content .\\artifacts\\benchmark_artifacts\\{dataset_key}\\{report_dir}\\report.md",
    ]
    if benchmark_size and "full" not in config_name.lower():
        command_lines.append(
            f"# Nếu muốn chạy lớn hơn, build config mới hoặc dùng experiment.full.yaml của {dataset_key}"
        )
    panel_start(
        "Lệnh tương ứng",
        "Dùng lại đúng config đang xem để tái chạy benchmark suite.",
    )
    st.code("\n".join(command_lines), language="powershell")
    st.caption(f"Output hiện tại: artifacts/benchmark_artifacts/{dataset_key}/{output_name}")
    panel_end()


def render_admin_page() -> None:
    apply_pending_admin_updates()

    render_page_header(
        "Quản trị tài liệu",
        "Flow mới: đọc thử file trước, admin chỉnh metadata nếu cần, rồi mới đưa file vào queue ingest. Task chỉ là công việc nền để worker xử lý file.",
        "Admin",
    )

    render_admin_security_panel()

    left_col, right_col = st.columns([1.65, 1.35], gap="large")

    with left_col:
        panel_start(
            "Preview và upload tài liệu",
            "Bước 1 đọc thử file để tách thông tin. Bước 2 admin xem lại, sửa nếu cần. Bước 3 mới thêm vào queue ingest.",
        )
        with st.form("preview_upload_form"):
            uploaded_file = st.file_uploader("Chọn file", type=["txt", "pdf", "docx"])
            upload_law_type = st.selectbox("Nhóm luật", options=["labor", "general"], index=0)
            preview_submitted = st.form_submit_button("Đọc và phân tích file", use_container_width=True)

        if preview_submitted:
            if not uploaded_file:
                st.warning("Cần chọn file trước khi preview.")
            else:
                try:
                    with st.spinner("Đang đọc và phân tích file..."):
                        preview = preview_document(uploaded_file, upload_law_type)
                    st.session_state.admin_preview = preview
                    st.session_state.staged_upload = {
                        "name": uploaded_file.name,
                        "bytes": uploaded_file.getvalue(),
                        "mime": uploaded_file.type,
                        "law_type": upload_law_type,
                    }
                    st.session_state.pending_preview_prefill = preview
                    st.rerun()
                except BackendApiError as exc:
                    st.error(str(exc))

        render_pre_ingest_editor()
        panel_end()

        panel_start(
            "Task và document status",
            "Upload thành công chỉ mới tạo task. Worker sẽ xử lý nền, rồi bạn dùng khu này để theo dõi kết quả.",
        )
        lookup_col1, lookup_col2, lookup_col3 = st.columns([1, 1, 1])
        with lookup_col1:
            st.text_input("Task ID cần kiểm tra", key="admin_task_lookup_input")
        with lookup_col2:
            st.text_input("Doc ID cần kiểm tra", key="admin_doc_lookup_input")
        with lookup_col3:
            if st.button("Tra task", use_container_width=True):
                task_id = str(st.session_state.admin_task_lookup_input or "").strip()
                if task_id:
                    try:
                        payload = request_json("GET", f"/ingestion/tasks/{task_id}")
                        st.session_state.last_task = payload
                    except BackendApiError as exc:
                        st.error(str(exc))
                else:
                    st.warning("Cần nhập Task ID.")

            if st.button("Tra document", use_container_width=True):
                doc_id = str(st.session_state.admin_doc_lookup_input or "").strip()
                if doc_id:
                    try:
                        payload = request_json("GET", f"/ingestion/documents/{doc_id}", use_admin_token=True)
                        st.session_state.loaded_document_status = payload
                    except BackendApiError as exc:
                        st.error(str(exc))
                else:
                    st.warning("Cần nhập Doc ID.")

        if st.session_state.last_upload_response:
            st.markdown("#### Upload gần nhất")
            st.json(st.session_state.last_upload_response)

        if st.session_state.last_task:
            st.markdown("#### Task gần nhất")
            st.json(st.session_state.last_task)
            task_id = st.session_state.last_task.get("task_id")
            if task_id and st.button("Làm mới task gần nhất", use_container_width=True):
                try:
                    st.session_state.last_task = request_json("GET", f"/ingestion/tasks/{task_id}")
                    st.rerun()
                except BackendApiError as exc:
                    st.error(str(exc))

            task_result = st.session_state.last_task.get("result") or {}
            task_doc_id = task_result.get("doc_id")
            if task_doc_id and st.button("Mở document từ task gần nhất", use_container_width=True):
                open_document(str(task_doc_id))
                st.rerun()

        if st.session_state.loaded_document_status:
            st.markdown("#### Document status")
            st.json(st.session_state.loaded_document_status)
            loaded_doc_id = st.session_state.loaded_document_status.get("doc_id")
            if loaded_doc_id and st.button("Mở document đang tra", use_container_width=True):
                open_document(str(loaded_doc_id))
                st.rerun()
        panel_end()

    with right_col:
        panel_start(
            "Lifecycle và ý nghĩa chức năng",
            "Task = job nền cho worker ingest file. Patch lifecycle = cập nhật metadata vòng đời của document đã tồn tại, không phải bước parse file mới.",
        )
        tab_pre, tab_patch, tab_publish, tab_review = st.tabs(
            ["Trước khi ingest", "Patch lifecycle", "Patch publication", "Review queue"]
        )
        with tab_pre:
            st.write(
                "Khu bên trái sẽ tự động điền metadata sau khi preview file. "
                "Admin có thể sửa lại rồi mới bấm “Thêm vào database”."
            )
            preview = st.session_state.get("admin_preview")
            if preview:
                st.markdown(lifecycle_badge(preview.get("lifecycle_status")), unsafe_allow_html=True)
                st.markdown(publication_badge(preview.get("publication_status")), unsafe_allow_html=True)
                st.caption(
                    f"Preview: {preview.get('title')} · "
                    f"{preview.get('official_code') or preview.get('doc_code')} · "
                    f"doc_role={preview.get('doc_role') or '-'}"
                )
            else:
                st.info("Chưa có file preview nào.")
        with tab_patch:
            render_existing_lifecycle_form()
        with tab_publish:
            render_existing_publication_form()
        with tab_review:
            render_review_queue()
        panel_end()


def render_status_strip() -> None:
    payload = st.session_state.loaded_document_status
    if not payload:
        return
    st.markdown(
        f"""
        <div class="panel" style="margin-top: 1rem;">
            <div class="panel-title">Document status vừa nạp</div>
            <div class="panel-copy">{escape_text(payload.get('title') or payload.get('doc_id'))}</div>
            <div class="status-inline">
                Doc ID: {escape_text(payload.get('doc_id'))}
                · Mã chính thức: {escape_text(payload.get('official_code') or '-')}
                · Lifecycle: {escape_text(payload.get('lifecycle_status') or 'active')}
                · Publication: {escape_text(payload.get('publication_status') or 'review_pending')}
                · Status: {escape_text(payload.get('status') or 'unknown')}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Legal Center",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    inject_styles()
    render_sidebar()

    if st.session_state.page == PAGE_CHAT:
        render_chat_page()
    elif st.session_state.page == PAGE_DOCUMENTS:
        render_documents_page()
    elif st.session_state.page == PAGE_BENCHMARKS:
        render_benchmarks_page()
    else:
        render_admin_page()

    render_status_strip()


if __name__ == "__main__":
    main()
