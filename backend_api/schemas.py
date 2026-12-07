# FILE MAP — backend_api/schemas.py
#
# Vai trò: hợp đồng dữ liệu Pydantic giữa frontend, backend và các service.
# Đây là file cần đọc trước router vì tên field ở đây quyết định request/response
# thực tế và các giá trị mặc định.
#
# Nhóm schema:
# - Health/root: `HealthResponse`, `RootResponse`.
# - Ingestion: upload accepted, task status, preview, review queue, document
#   status/detail, publication/lifecycle update.
# - Document: article/clause, search item, facet, library và artifact report.
# - RAG: `RagQueryRequest` chứa query, law_type, top_k, synthesize, artifact
#   retrieval/graph options và debug; `RagQueryResponse` chứa answer, citations,
#   grounding_context, synthesis, warnings và trace tùy debug.
# - Chat: session summary/detail/create/update và turn create/response.
# - Auth: login, user, session status/response.
#
# Các trạng thái nghiệp vụ được biểu diễn dạng string (không phải enum cứng):
# - publication: `draft`, `review_pending`, `published`, `rejected`.
# - lifecycle: `active`, `expired`, `superseded`, `draft`.
# - task/job: queued/processing/ready/failed qua các field status/stage.
# Vì vậy cần đối chiếu router để biết transition nào thực sự được phép.

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str


class RootResponse(BaseModel):
    service: str
    status: str
    phase: str


class UploadAcceptedResponse(BaseModel):
    task_id: str
    filename: str
    stored_path: str
    law_type: str
    task_status_url: str
    initial_publication_status: str | None = None
    requested_overrides: dict[str, Any] | None = None


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    job_status: str | None = None
    stage: str | None = None
    doc_id: str | None = None
    filename: str | None = None
    stored_path: str | None = None
    law_type: str | None = None
    publication_status: str | None = None
    created_at: str | None = None
    queued_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    result: dict[str, object] | None = None
    error: str | None = None


class DocumentStatusResponse(BaseModel):
    doc_id: str
    status: str = Field(default="unknown")
    doc_code: str | None = None
    title: str | None = None
    law_type: str | None = None
    legal_domain: str | None = None
    doc_role: str | None = None
    official_code: str | None = None
    doc_type: str | None = None
    issuing_body: str | None = None
    issued_date: str | None = None
    collection_title: str | None = None
    collection_key: str | None = None
    article_count: int | None = None
    clause_count: int | None = None
    minio_url: str | None = None
    minio_download_url: str | None = None
    effective_date: str | None = None
    expiry_date: str | None = None
    lifecycle_status: str | None = Field(default="active")
    publication_status: str | None = Field(default="review_pending")
    publication_note: str | None = None
    publication_updated_at: str | None = None
    published_at: str | None = None
    replaced_by_doc_id: str | None = None
    replaces_doc_ids: list[str] = Field(default_factory=list)
    version_group: str | None = None
    error_message: str | None = None
    storage_stage: str | None = None
    processed_at: str | None = None


class RelatedDocumentSummaryResponse(BaseModel):
    doc_id: str
    title: str | None = None
    official_code: str | None = None
    doc_code: str | None = None
    lifecycle_status: str | None = Field(default="active")
    publication_status: str | None = Field(default="review_pending")
    issued_date: str | None = None
    relation: str


class DocumentRelatedResponse(BaseModel):
    doc_id: str
    version_group: str | None = None
    replaced_by: RelatedDocumentSummaryResponse | None = None
    replaces: list[RelatedDocumentSummaryResponse] = Field(default_factory=list)
    versions: list[RelatedDocumentSummaryResponse] = Field(default_factory=list)


class DocumentLifecycleUpdateRequest(BaseModel):
    lifecycle_status: str | None = None
    effective_date: str | None = None
    expiry_date: str | None = None
    replaced_by_doc_id: str | None = None
    replaces_doc_ids: list[str] | None = None
    version_group: str | None = None
    update_reason: str | None = None


class DocumentPublicationUpdateRequest(BaseModel):
    publication_status: str
    publication_note: str | None = None


class DocumentPreviewResponse(BaseModel):
    filename: str
    law_type: str
    doc_id: str
    doc_code: str
    title: str
    doc_type: str | None = None
    issuing_body: str | None = None
    issued_date: str | None = None
    legal_domain: str | None = None
    collection_title: str | None = None
    collection_key: str | None = None
    doc_role: str | None = None
    official_code: str | None = None
    official_title: str | None = None
    lifecycle_status: str = Field(default="active")
    publication_status: str = Field(default="draft")
    effective_date: str | None = None
    expiry_date: str | None = None
    replaced_by_doc_id: str | None = None
    replaces_doc_ids: list[str] = Field(default_factory=list)
    version_group: str | None = None
    article_count: int = 0
    clause_count: int = 0
    text_excerpt: str | None = None
    content_preview: str | None = None
    markdown_preview: str | None = None
    preview_source: str | None = None
    ocr_status: str | None = None
    graph_candidate_summary: dict[str, Any] | None = None
    graph_candidate_payload: dict[str, Any] | None = None


class ReviewQueueItemResponse(DocumentStatusResponse):
    text_excerpt: str | None = None


class ReviewQueueResponse(BaseModel):
    publication_status: str | None = None
    query: str = ""
    total: int
    items: list[ReviewQueueItemResponse] = Field(default_factory=list)


class ClauseDetailResponse(BaseModel):
    clause_id: str
    clause_number: str
    text: str
    order: int


class ArticleDetailResponse(BaseModel):
    article_id: str
    article_number: str
    title: str
    content: str
    order: int
    clauses: list[ClauseDetailResponse] = Field(default_factory=list)


class DocumentDetailResponse(DocumentStatusResponse):
    source_path: str | None = None
    raw_text: str | None = None
    articles: list[ArticleDetailResponse] = Field(default_factory=list)


class DocumentSearchItemResponse(BaseModel):
    doc_id: str
    doc_code: str | None = None
    title: str | None = None
    law_type: str | None = None
    legal_domain: str | None = None
    doc_role: str | None = None
    official_code: str | None = None
    doc_type: str | None = None
    issuing_body: str | None = None
    issued_date: str | None = None
    collection_title: str | None = None
    collection_key: str | None = None
    effective_date: str | None = None
    expiry_date: str | None = None
    lifecycle_status: str | None = Field(default="active")
    publication_status: str | None = Field(default="review_pending")
    version_group: str | None = None
    snippet: str | None = None
    highlight: str | None = None
    document_status_url: str | None = None
    document_detail_url: str | None = None


class SearchFacetBucketResponse(BaseModel):
    value: str
    count: int


class DocumentSearchFacetsResponse(BaseModel):
    collection_titles: list[SearchFacetBucketResponse] = Field(default_factory=list)
    doc_types: list[SearchFacetBucketResponse] = Field(default_factory=list)
    lifecycle_statuses: list[SearchFacetBucketResponse] = Field(default_factory=list)
    issuing_bodies: list[SearchFacetBucketResponse] = Field(default_factory=list)


class DocumentFilterOptionsResponse(BaseModel):
    collection_titles: list[str] = Field(default_factory=list)
    doc_types: list[str] = Field(default_factory=list)
    issuing_bodies: list[str] = Field(default_factory=list)
    lifecycle_statuses: list[str] = Field(default_factory=list)


class DocumentSearchResponse(BaseModel):
    query: str
    law_type: str | None = None
    total: int
    facets: DocumentSearchFacetsResponse | None = None
    results: list[DocumentSearchItemResponse] = Field(default_factory=list)


class LibrarySectionResponse(BaseModel):
    doc_type: str
    total: int
    items: list[DocumentSearchItemResponse] = Field(default_factory=list)


class LibraryCollectionResponse(BaseModel):
    collection_title: str
    collection_key: str | None = None
    legal_domain: str | None = None
    total: int
    sections: list[LibrarySectionResponse] = Field(default_factory=list)


class LibraryBrowseResponse(BaseModel):
    artifact_dataset: str | None = None
    law_type: str | None = None
    total_collections: int
    collections: list[LibraryCollectionResponse] = Field(default_factory=list)


class ArtifactBenchmarkReportSummary(BaseModel):
    dataset_key: str
    report_dir: str
    config_name: str
    benchmark_size: int
    benchmark_path: str
    retrieval_best_pipeline: str | None = None
    retrieval_best_recall_at_5: float | None = None
    retrieval_best_mrr_pipeline: str | None = None
    retrieval_best_mrr_at_10: float | None = None
    answer_best_pipeline: str | None = None
    answer_best_citation_recall_at_5: float | None = None
    answer_best_top_hit_pipeline: str | None = None
    answer_best_top_citation_hit: float | None = None


class ArtifactBenchmarkReportListResponse(BaseModel):
    dataset_key: str
    total: int
    reports: list[ArtifactBenchmarkReportSummary] = Field(default_factory=list)


class ArtifactBenchmarkReportResponse(BaseModel):
    dataset_key: str
    report_dir: str
    report: dict[str, Any] = Field(default_factory=dict)


class RagQueryRequest(BaseModel):
    query: str
    law_type: str | None = None
    collection_title: str | None = None
    seed_doc_id: str | None = None
    seed_collection_title: str | None = None
    seed_official_code: str | None = None
    top_k: int | None = None
    synthesize: bool | None = None
    include_debug: bool = False
    artifact_dataset: str | None = None
    artifact_retrieval_mode: str = "bm25"
    artifact_use_graph: bool = False
    artifact_graph_hops: int = 1
    artifact_graph_limit: int = 10
    artifact_graph_profile: str = "balanced"
    artifact_rerank: bool = False
    artifact_rerank_depth: int = 20


class RagQueryResponse(BaseModel):
    query: str
    law_type: str
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    grounding_context: dict[str, Any] = Field(default_factory=dict)
    synthesis: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    retrieval_trace: str | None = None
    vector_hits: list[dict[str, Any]] | None = None
    graph_expansion: dict[str, Any] | None = None


class ChatSessionSummaryResponse(BaseModel):
    session_id: str
    client_id: str
    title: str
    backend_mode: str | None = None
    created_at: str
    updated_at: str
    turn_count: int = 0
    archived_at: str | None = None


class ChatTurnResponse(BaseModel):
    turn_id: str
    query: str
    response: dict[str, Any] = Field(default_factory=dict)
    backend_mode: str | None = None
    request_payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ChatSessionDetailResponse(ChatSessionSummaryResponse):
    turns: list[ChatTurnResponse] = Field(default_factory=list)


class ChatSessionCreateRequest(BaseModel):
    client_id: str
    title: str | None = None
    backend_mode: str | None = None


class ChatSessionCreateResponse(BaseModel):
    session: ChatSessionSummaryResponse


class ChatSessionUpdateRequest(BaseModel):
    title: str


class ChatTurnCreateRequest(BaseModel):
    client_id: str
    query: str
    response: dict[str, Any] = Field(default_factory=dict)
    request_payload: dict[str, Any] = Field(default_factory=dict)
    backend_mode: str | None = None


class AuthLoginRequest(BaseModel):
    username: str
    password: str


class AuthUserResponse(BaseModel):
    username: str
    role: str
    display_name: str | None = None
    auth_mode: str = "session"


class AuthSessionResponse(BaseModel):
    session_token: str
    expires_at: str
    user: AuthUserResponse


class AuthSessionStatusResponse(BaseModel):
    authenticated: bool
    auth_enabled: bool
    user: AuthUserResponse | None = None
    expires_at: str | None = None
