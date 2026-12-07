/* FILE MAP — frontend_web/app.js
 *
 * Vai trò: state, event handler, HTTP client và rendering của frontend product
 * hiện tại. File được Nginx serve trực tiếp; mọi request API dùng prefix
 * `/api/v1` và được proxy tới service backend.
 *
 * State chính: authSessionToken/adminToken/clientId; page; chatConfig,
 * pendingChatQuery, chatHistory, latestRag; search; viewer; benchmark; admin.
 * `latestRag` là response RAG dùng để render answer/citation/debug.
 *
 * Luồng chat: UI submit -> `api("/rag/query")` -> render response -> append turn
 * vào `/chat/sessions/{id}/turns`. Retrieval không chạy trong browser.
 * Luồng upload: `/ingestion/preview` -> metadata/OCR/candidate ->
 * `/ingestion/upload` -> poll task -> review/publish.
 *
 * UI có loading/error/success; backend publication có draft/review_pending/
 * published/rejected và lifecycle có active/expired/superseded/draft. Label ở
 * đầu file chỉ để hiển thị; transition thật nằm ở backend.
 */

const API_PREFIX = "/api/v1";
const ROOT_PAGES = {
  chat: "Hỏi đáp pháp luật",
  documents: "Văn bản pháp luật",
  admin: "Quản trị tài liệu",
};
const TVPL_DEMO_COLLECTION_TITLE = "TVPL seed corpus";
const DEFAULT_PAGE = "chat";
const DEFAULT_CHAT_QUERY =
  "Người sử dụng lao động không sơ cứu, cấp cứu người lao động bị tai nạn lao động thì bị xử phạt như thế nào?";
const CHAT_BACKEND_LABEL = "TVPL demo graph";
const BENCHMARK_DATASET = "greennode_tvpl_retrieval_vn";
const PUBLICATION_OPTIONS = ["draft", "review_pending", "published", "rejected"];
const LIFECYCLE_OPTIONS = ["active", "expired", "superseded", "draft"];
const DOC_ROLE_OPTIONS = ["labor_related", "labor_code", "sanction_decree", "general"];
const FLASH_AUTO_DISMISS_MS = 3200;
const flashTimers = new Map();

const DOC_TYPE_LABELS = {
  bo_luat: "Bộ luật",
  luat: "Luật",
  nghi_dinh: "Nghị định",
  thong_tu: "Thông tư",
  quyet_dinh: "Quyết định",
  nghi_quyet: "Nghị quyết",
  hien_phap: "Hiến pháp",
  phap_lenh: "Pháp lệnh",
  lenh: "Lệnh",
};

const LAW_TYPE_LABELS = {
  auto: "Tự động",
  labor: "Lao động",
  general: "Tổng quát",
};

const DOC_ROLE_LABELS = {
  labor_related: "Liên quan lao động",
  labor_code: "Bộ luật lao động",
  sanction_decree: "Nghị định xử phạt",
  general: "Tổng quát",
};

const LIFECYCLE_LABELS = {
  active: "Còn hiệu lực",
  expired: "Hết hiệu lực",
  superseded: "Bị thay thế",
  draft: "Bản nháp",
};

const PUBLICATION_LABELS = {
  draft: "Bản nháp",
  review_pending: "Chờ duyệt",
  published: "Đã xuất bản",
  rejected: "Từ chối",
};

const state = {
  page: Object.hasOwn(ROOT_PAGES, location.hash.replace("#", ""))
    ? location.hash.replace("#", "")
    : DEFAULT_PAGE,
  flashes: [],
  healthStatus: null,
  authStatus: null,
  authSessionToken: localStorage.getItem("auth_session_token") || "",
  adminToken: localStorage.getItem("admin_token") || "",
  clientId: localStorage.getItem("client_id") || crypto.randomUUID(),
  sessionSearch: "",
  chatSessions: [],
  activeChatSessionId: "",
  chatHistory: [],
  latestRag: null,
  chatLoading: false,
  chatConfig: {
    topK: 8,
    synthesize: true,
    lawType: "auto",
  },
  pendingChatQuery: "",
  chatSeedDocument: null,
  search: {
    query: "",
    lawType: "general",
    limit: 8,
    collectionTitle: TVPL_DEMO_COLLECTION_TITLE,
    issuingBody: "",
    docType: "",
    lifecycleStatus: "",
    sortBy: "relevance",
    filterOptions: null,
    resultsPayload: null,
    libraryPayload: null,
    loading: false,
    activeTab: "search",
  },
  viewer: {
    docId: "",
    detail: null,
    related: null,
    activeTab: "overview",
    selectedArticleIndex: 0,
    loading: false,
  },
  benchmark: {
    dataset: BENCHMARK_DATASET,
    reports: [],
    reportDir: "",
    report: null,
    loading: false,
  },
  admin: {
    reviewStatus: "review_pending",
    reviewQuery: "",
    reviewLawType: "",
    reviewCollectionTitle: "",
    reviewLimit: 20,
    reviewPayload: null,
    reviewLoading: false,
    previewLoading: false,
    uploadLoading: false,
    selectedFile: null,
    preview: null,
    previewMetadata: null,
    previewLawType: "general",
    uploadResponse: null,
    taskLookupId: "",
    taskLookupResult: null,
    docLookupId: "",
    docLookupResult: null,
    lifecycleForm: {
      docId: "",
      lifecycleStatus: "",
      effectiveDate: "",
      expiryDate: "",
      replacedByDocId: "",
      replacesDocIds: "",
      versionGroup: "",
      updateReason: "",
    },
    publicationForm: {
      docId: "",
      publicationStatus: "review_pending",
      publicationNote: "",
    },
  },
};

localStorage.setItem("client_id", state.clientId);

function humanizeSnakeCase(value) {
  const normalized = String(value || "").trim();
  if (!normalized) return "-";
  return normalized
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function displayDocType(value) {
  if (!value) return "-";
  return DOC_TYPE_LABELS[value] || humanizeSnakeCase(value);
}

function displayLawType(value) {
  if (!value) return "-";
  return LAW_TYPE_LABELS[value] || humanizeSnakeCase(value);
}

function displayDocRole(value) {
  if (!value) return "-";
  return DOC_ROLE_LABELS[value] || humanizeSnakeCase(value);
}

function displayLifecycleStatus(value) {
  if (!value) return "-";
  return LIFECYCLE_LABELS[value] || humanizeSnakeCase(value);
}

function displayPublicationStatus(value) {
  if (!value) return "-";
  return PUBLICATION_LABELS[value] || humanizeSnakeCase(value);
}

function displayTaskField(value) {
  if (!value) return "-";
  return humanizeSnakeCase(String(value).trim().toLowerCase());
}

function displaySelectOptionByField(id, value) {
  if (!value) return "Tất cả";
  if (id.includes("doc-role")) return displayDocRole(value);
  if (id.includes("doc-type")) return displayDocType(value);
  if (id.includes("law-type")) return displayLawType(value);
  if (id.includes("publication-status")) return displayPublicationStatus(value);
  if (id.includes("lifecycle-status") || id.includes("lifecycle")) return displayLifecycleStatus(value);
  return humanizeSnakeCase(value);
}

function showFatalError(message) {
  const target = document.getElementById("app");
  if (!target) return;
  target.innerHTML = `
    <div class="boot-screen">
      <div class="boot-card">
        <h1>Frontend gặp lỗi</h1>
        <p>${escapeHtml(message)}</p>
        <p class="boot-note">Hãy hard refresh lại trang. Nếu lỗi vẫn còn, gửi lại nội dung này để tiếp tục sửa.</p>
      </div>
    </div>
  `;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function shortText(value, limit = 180) {
  const normalized = String(value ?? "").trim().replace(/\s+/g, " ");
  if (normalized.length <= limit) return normalized;
  return `${normalized.slice(0, limit - 3).trim()}...`;
}

function humanDate(value) {
  if (!value) return "-";
  return String(value).replace("T", " ").slice(0, 19);
}

function toDate(value) {
  const date = new Date(value || "");
  return Number.isNaN(date.getTime()) ? null : date;
}

function bucketSessionByTime(value) {
  const date = toDate(value);
  if (!date) return "older";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const startOfTarget = new Date(date.getFullYear(), date.getMonth(), date.getDate());
  const diffDays = Math.floor((startOfToday - startOfTarget) / 86400000);
  if (diffDays <= 0) return "today";
  if (diffDays <= 7) return "week";
  return "older";
}

function sessionBucketLabel(bucket) {
  if (bucket === "today") return "Hôm nay";
  if (bucket === "week") return "7 ngày qua";
  return "Cũ hơn";
}

function groupSessionsByBucket(sessions) {
  const groups = { today: [], week: [], older: [] };
  (sessions || []).forEach((item) => {
    groups[bucketSessionByTime(item.updated_at)].push(item);
  });
  return [
    { key: "today", label: sessionBucketLabel("today"), items: groups.today },
    { key: "week", label: sessionBucketLabel("week"), items: groups.week },
    { key: "older", label: sessionBucketLabel("older"), items: groups.older },
  ].filter((group) => group.items.length);
}

function pushFlash(type, message) {
  const id = crypto.randomUUID();
  state.flashes.unshift({ id, type, message });
  state.flashes = state.flashes.slice(0, 6);
  if (flashTimers.has(id)) {
    clearTimeout(flashTimers.get(id));
  }
  flashTimers.set(
    id,
    setTimeout(() => {
      clearFlash(id);
      flashTimers.delete(id);
    }, FLASH_AUTO_DISMISS_MS)
  );
  render();
}

function clearFlash(id) {
  state.flashes = state.flashes.filter((item) => item.id !== id);
  if (flashTimers.has(id)) {
    clearTimeout(flashTimers.get(id));
    flashTimers.delete(id);
  }
  render();
}

function pageTitle() {
  return ROOT_PAGES[state.page] || ROOT_PAGES[DEFAULT_PAGE];
}

function pageSubtitle() {
  switch (state.page) {
    case "documents":
      return "Tìm, đọc và tải văn bản.";
    case "benchmarks":
      return "Xem nhanh các báo cáo đánh giá.";
    case "admin":
      return "Preview, ingest và duyệt tài liệu.";
    case "chat":
    default:
      return "Hỏi đáp pháp luật có căn cứ.";
  }
}

function systemStatusLabel() {
  const status = String(state.healthStatus?.status || "").toLowerCase();
  if (status === "ok") return { label: "Trực tuyến", tone: "ok" };
  if (status === "loading") return { label: "Đang kết nối", tone: "loading" };
  return { label: "Kiểm tra hệ thống", tone: "warn" };
}

function friendlyApiErrorMessage(status, detail, path) {
  const normalizedDetail = String(detail || "").trim();
  const normalizedPath = String(path || "");

  if (status === 401) {
    if (normalizedPath === "/auth/login") {
      return "Sai tên đăng nhập hoặc mật khẩu.";
    }
    return "Vui lòng đăng nhập để sử dụng tính năng này.";
  }
  if (status === 403) {
    return "Bạn chưa có quyền sử dụng tính năng này.";
  }
  if (status === 404) {
    return normalizedDetail || "Không tìm thấy dữ liệu cần truy cập.";
  }
  return normalizedDetail || `Lỗi API (${status}).`;
}

function setPage(page) {
  if (!Object.hasOwn(ROOT_PAGES, page)) return;
  if (page === "chat") {
    state.pendingChatQuery = "";
  }
  state.page = page;
  location.hash = page;
  render();
  if (page === "admin") {
    void loadReviewQueue();
  }
}

async function api(path, options = {}) {
  const url = `${API_PREFIX}${path}`;
  const headers = new Headers(options.headers || {});
  if (state.authSessionToken) {
    headers.set("Authorization", `Bearer ${state.authSessionToken}`);
  }
  if (options.admin && state.adminToken) {
    headers.set("x-admin-token", state.adminToken);
  }

  const fetchOptions = {
    method: options.method || "GET",
    headers,
  };
  if (options.body instanceof FormData) {
    fetchOptions.body = options.body;
  } else if (options.body !== undefined) {
    headers.set("Content-Type", "application/json");
    fetchOptions.body = JSON.stringify(options.body);
  }

  const response = await fetch(url, fetchOptions);
  if (response.status === 401 && state.authSessionToken) {
    state.authSessionToken = "";
    localStorage.removeItem("auth_session_token");
  }

  const text = await response.text();
  let payload = {};
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = { detail: text };
    }
  }
  if (!response.ok) {
    throw new Error(friendlyApiErrorMessage(response.status, payload.detail || text, path));
  }
  return payload;
}

async function fetchRootAndHealth() {
  try {
    const healthRes = await fetch("/health");
    state.healthStatus = await healthRes.json();
  } catch (error) {
    state.healthStatus = { status: "unavailable" };
    pushFlash("warning", "Không tải được trạng thái hệ thống. Backend có thể chưa sẵn sàng.");
  } finally {
    render();
  }
}

async function fetchAuthStatus() {
  try {
    state.authStatus = await api("/auth/session");
  } catch (error) {
    pushFlash("error", `Không tải được auth status: ${error.message}`);
  } finally {
    render();
  }
}

async function login(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const username = form.username.value.trim();
  const password = form.password.value;
  try {
    const payload = await api("/auth/login", {
      method: "POST",
      body: { username, password },
    });
    state.authSessionToken = payload.session_token || "";
    localStorage.setItem("auth_session_token", state.authSessionToken);
    pushFlash("success", "Đăng nhập thành công.");
    await fetchAuthStatus();
  } catch (error) {
    pushFlash("error", error.message);
  }
}

async function logout() {
  try {
    await api("/auth/logout", { method: "POST" });
  } catch (error) {
    pushFlash("warning", error.message);
  } finally {
    state.authSessionToken = "";
    localStorage.removeItem("auth_session_token");
    await fetchAuthStatus();
  }
}

function saveAdminToken(value) {
  state.adminToken = value.trim();
  if (state.adminToken) {
    localStorage.setItem("admin_token", state.adminToken);
    pushFlash("success", "Đã lưu admin token cho phiên hiện tại.");
  } else {
    localStorage.removeItem("admin_token");
    pushFlash("info", "Đã xóa admin token khỏi phiên hiện tại.");
  }
  render();
}

async function loadChatSessions() {
  try {
    const query = state.sessionSearch.trim();
    const payload = await api(`/chat/sessions?client_id=${encodeURIComponent(state.clientId)}&limit=50${query ? `&q=${encodeURIComponent(query)}` : ""}`);
    state.chatSessions = Array.isArray(payload) ? payload : [];
  } catch (error) {
    pushFlash("error", `Không tải được lịch sử hội thoại: ${error.message}`);
  } finally {
    render();
  }
}

async function createSessionIfNeeded(title, backendMode) {
  if (state.activeChatSessionId) return state.activeChatSessionId;
  const payload = await api("/chat/sessions", {
    method: "POST",
    body: {
      client_id: state.clientId,
      title: shortText(title, 80) || "Hội thoại mới",
      backend_mode: backendMode,
    },
  });
  state.activeChatSessionId = payload?.session?.session_id || "";
  await loadChatSessions();
  return state.activeChatSessionId;
}

async function openSession(sessionId) {
  try {
    const payload = await api(`/chat/sessions/${sessionId}?client_id=${encodeURIComponent(state.clientId)}`);
    state.activeChatSessionId = payload.session_id;
    state.chatHistory = (payload.turns || []).map((turn) => ({
      id: turn.turn_id,
      query: turn.query,
      response: turn.response || {},
    }));
    state.latestRag = state.chatHistory.length ? state.chatHistory[state.chatHistory.length - 1].response : null;
    setPage("chat");
    await loadChatSessions();
  } catch (error) {
    pushFlash("error", error.message);
  }
}

async function renameSession(sessionId, title) {
  try {
    await api(`/chat/sessions/${sessionId}?client_id=${encodeURIComponent(state.clientId)}`, {
      method: "PATCH",
      body: { title },
    });
    pushFlash("success", "Đã đổi tên hội thoại.");
    await loadChatSessions();
  } catch (error) {
    pushFlash("error", error.message);
  }
}

async function archiveSession(sessionId) {
  try {
    await api(`/chat/sessions/${sessionId}?client_id=${encodeURIComponent(state.clientId)}`, {
      method: "DELETE",
    });
    if (state.activeChatSessionId === sessionId) {
      clearChatHistory();
    }
    pushFlash("success", "Đã lưu trữ hội thoại.");
    await loadChatSessions();
  } catch (error) {
    pushFlash("error", error.message);
  }
}

function clearChatHistory() {
  state.chatHistory = [];
  state.latestRag = null;
  state.activeChatSessionId = "";
  state.chatSeedDocument = null;
  state.pendingChatQuery = "";
  render();
}

function clearSelectedDocument() {
  state.viewer = {
    docId: "",
    detail: null,
    related: null,
    activeTab: "overview",
    selectedArticleIndex: 0,
    loading: false,
  };
  render();
}

async function runChatQuery(query, { useSeed = true } = {}) {
  if (!query.trim() || state.chatLoading) return;
  state.chatLoading = true;
  state.pendingChatQuery = "";
  render();
  const payload = {
    query: query.trim(),
    top_k: Number(state.chatConfig.topK) || 8,
    synthesize: Boolean(state.chatConfig.synthesize),
    include_debug: true,
    // collection_title: TVPL_DEMO_COLLECTION_TITLE,
  };
  if (state.chatConfig.lawType && state.chatConfig.lawType !== "auto") {
    payload.law_type = state.chatConfig.lawType;
  }
  if (useSeed && state.chatSeedDocument) {
    payload.seed_doc_id = state.chatSeedDocument.doc_id || null;
    // payload.seed_collection_title = TVPL_DEMO_COLLECTION_TITLE;
    payload.seed_official_code = state.chatSeedDocument.official_code || null;
  }

  try {
    const response = await api("/rag/query", {
      method: "POST",
      body: payload,
    });
    response._backend_mode = "system";
    response._ui_request_id = crypto.randomUUID();
    const entry = {
      id: response._ui_request_id,
      query: query.trim(),
      response,
    };
    state.chatHistory.push(entry);
    state.latestRag = response;
    const sessionId = await createSessionIfNeeded(query.trim(), "system");
    if (sessionId) {
      await api(`/chat/sessions/${sessionId}/turns`, {
        method: "POST",
        body: {
          client_id: state.clientId,
          query: query.trim(),
          response,
          request_payload: payload,
          backend_mode: "system",
        },
      });
      await loadChatSessions();
    }
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    state.chatLoading = false;
    render();
  }
}

function seedDocumentForChat(item) {
  state.chatSeedDocument = {
    doc_id: item.doc_id,
    title: item.title,
    official_code: item.official_code || item.doc_code || "",
    collection_title: item.collection_title || TVPL_DEMO_COLLECTION_TITLE,
  };
  setPage("chat");
}

async function loadSearchFilterOptions() {
  try {
    const params = new URLSearchParams({ law_type: "general", collection_title: TVPL_DEMO_COLLECTION_TITLE });
    state.search.filterOptions = await api(`/search/filter-options?${params.toString()}`);
  } catch (error) {
    pushFlash("warning", `Không tải được bộ lọc: ${error.message}`);
  } finally {
    render();
  }
}

async function runDocumentSearch() {
  state.search.loading = true;
  render();
  try {
    const params = new URLSearchParams({
      q: state.search.query || "",
      law_type: "general",
      limit: String(state.search.limit),
      collection_title: TVPL_DEMO_COLLECTION_TITLE,
      sort_by: state.search.sortBy,
    });
    if (state.search.issuingBody) params.set("issuing_body", state.search.issuingBody);
    if (state.search.docType) params.set("doc_type", state.search.docType);
    if (state.search.lifecycleStatus) params.set("lifecycle_status", state.search.lifecycleStatus);
    state.search.resultsPayload = await api(`/search/documents?${params.toString()}`);
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    state.search.loading = false;
    render();
  }
}

async function loadLibraryBrowse() {
  try {
    const params = new URLSearchParams({
      law_type: "general",
      collection_title: TVPL_DEMO_COLLECTION_TITLE,
      collection_limit: "12",
      limit_per_group: "6",
    });
    if (state.search.issuingBody) params.set("issuing_body", state.search.issuingBody);
    if (state.search.docType) params.set("doc_type", state.search.docType);
    if (state.search.lifecycleStatus) params.set("lifecycle_status", state.search.lifecycleStatus);
    state.search.libraryPayload = await api(`/libraries/browse?${params.toString()}`);
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    render();
  }
}

async function openDocument(docId) {
  state.viewer.docId = docId;
  state.viewer.loading = true;
  state.viewer.activeTab = "overview";
  state.viewer.selectedArticleIndex = 0;
  render();
  try {
    const [detail, related] = await Promise.all([
      api(`/ingestion/documents/${docId}/detail?include_raw_text=true&include_articles=true`),
      api(`/ingestion/documents/${docId}/related`),
    ]);
    state.viewer.detail = detail;
    state.viewer.related = related;
    const viewArticles = getRenderableArticles(detail);
    if (viewArticles.length > 1 || getViewerClauseCount(viewArticles) > 0) {
      state.viewer.activeTab = "articles";
    }
    setPage("documents");
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    state.viewer.loading = false;
    render();
  }
}

async function loadBenchmarkReports() {
  if (state.benchmark.loading) return;
  state.benchmark.loading = true;
  render();
  try {
    const payload = await api(`/artifacts/${BENCHMARK_DATASET}/benchmark-reports`);
    state.benchmark.reports = payload.reports || [];
    if (!state.benchmark.reportDir && state.benchmark.reports.length) {
      state.benchmark.reportDir = state.benchmark.reports[0].report_dir;
    }
    if (state.benchmark.reportDir) {
      await loadBenchmarkReport(state.benchmark.reportDir, false);
    }
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    state.benchmark.loading = false;
    render();
  }
}

async function loadBenchmarkReport(reportDir, rerender = true) {
  try {
    const payload = await api(`/artifacts/${BENCHMARK_DATASET}/benchmark-reports/${encodeURIComponent(reportDir)}`);
    state.benchmark.reportDir = reportDir;
    state.benchmark.report = payload.report || {};
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    if (rerender) render();
  }
}

async function loadReviewQueue() {
  state.admin.reviewLoading = true;
  render();
  try {
    const params = new URLSearchParams({
      publication_status: state.admin.reviewStatus,
      q: state.admin.reviewQuery,
      limit: "20",
    });
    if (state.admin.reviewLawType) params.set("law_type", state.admin.reviewLawType);
    if (state.admin.reviewCollectionTitle) params.set("collection_title", state.admin.reviewCollectionTitle);
    state.admin.reviewPayload = await api(`/ingestion/review-queue?${params.toString()}`, { admin: true });
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    state.admin.reviewLoading = false;
    render();
  }
}

async function updatePublication(docId, publicationStatus, publicationNote = "") {
  try {
    const payload = await api(`/ingestion/documents/${docId}/publication`, {
      method: "PATCH",
      admin: true,
      body: {
        publication_status: publicationStatus,
        publication_note: publicationNote || null,
      },
    });
    state.admin.docLookupResult = payload;
    pushFlash("success", `Đã cập nhật publication cho ${docId}.`);
    await Promise.all([loadReviewQueue(), state.viewer.docId === docId ? openDocument(docId) : Promise.resolve()]);
  } catch (error) {
    pushFlash("error", error.message);
  }
}

async function updateLifecycle() {
  const form = state.admin.lifecycleForm;
  if (!form.docId.trim()) {
    pushFlash("warning", "Cần Doc ID để cập nhật lifecycle.");
    return;
  }
  const payload = {};
  if (form.lifecycleStatus) payload.lifecycle_status = form.lifecycleStatus;
  if (form.effectiveDate) payload.effective_date = form.effectiveDate;
  if (form.expiryDate) payload.expiry_date = form.expiryDate;
  if (form.replacedByDocId) payload.replaced_by_doc_id = form.replacedByDocId;
  if (form.replacesDocIds) payload.replaces_doc_ids = form.replacesDocIds.split(",").map((item) => item.trim()).filter(Boolean);
  if (form.versionGroup) payload.version_group = form.versionGroup;
  if (form.updateReason) payload.update_reason = form.updateReason;
  try {
    const response = await api(`/ingestion/documents/${encodeURIComponent(form.docId)}/lifecycle`, {
      method: "PATCH",
      admin: true,
      body: payload,
    });
    state.admin.docLookupResult = response;
    pushFlash("success", "Đã cập nhật lifecycle.");
    if (state.viewer.docId === form.docId) {
      await openDocument(form.docId);
    } else {
      render();
    }
  } catch (error) {
    pushFlash("error", error.message);
  }
}

async function lookupTask(taskId) {
  const normalizedTaskId = taskId.trim().split(/\s+/)[0] || "";
  if (!normalizedTaskId) return;
  try {
    state.admin.taskLookupId = normalizedTaskId;
    state.admin.taskLookupResult = await api(`/ingestion/tasks/${encodeURIComponent(normalizedTaskId)}`, { admin: true });
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    render();
  }
}

async function lookupDocument(docId) {
  if (!docId.trim()) return;
  try {
    state.admin.docLookupResult = await api(`/ingestion/documents/${encodeURIComponent(docId)}`, { admin: true });
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    render();
  }
}

async function previewUpload() {
  if (!state.admin.selectedFile) {
    pushFlash("warning", "Cần chọn file trước khi preview.");
    return;
  }
  const formData = new FormData();
  formData.append("file", state.admin.selectedFile);
  formData.append("law_type", state.admin.previewLawType);
  state.admin.previewLoading = true;
  render();
  try {
    const preview = await api("/ingestion/preview", {
      method: "POST",
      admin: true,
      body: formData,
    });
    state.admin.preview = preview;
    state.admin.previewMetadata = {
      title: preview.title || "",
      official_code: preview.official_code || "",
      doc_type: preview.doc_type || "",
      issuing_body: preview.issuing_body || "",
      issued_date: preview.issued_date || "",
      legal_domain: preview.legal_domain || "",
      collection_title: preview.collection_title || "",
      collection_key: preview.collection_key || "",
      doc_role: preview.doc_role || "general",
      lifecycle_status: preview.lifecycle_status || "active",
      effective_date: preview.effective_date || "",
      expiry_date: preview.expiry_date || "",
      replaced_by_doc_id: preview.replaced_by_doc_id || "",
      replaces_doc_ids: (preview.replaces_doc_ids || []).join(", "),
      version_group: preview.version_group || "",
    };
    pushFlash("success", "Đã đọc và phân tích file thành công.");
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    state.admin.previewLoading = false;
    render();
  }
}

async function uploadPreviewedDocument() {
  if (!state.admin.selectedFile || !state.admin.previewMetadata) {
    pushFlash("warning", "Cần preview thành công trước khi thêm vào database.");
    return;
  }
  const meta = state.admin.previewMetadata;
  const formData = new FormData();
  formData.append("file", state.admin.selectedFile);
  formData.append("law_type", state.admin.previewLawType);
  Object.entries(meta).forEach(([key, value]) => {
    if (value !== undefined && value !== null && String(value).trim() !== "") {
      formData.append(key, String(value));
    }
  });
  if (state.admin.preview?.graph_candidate_payload) {
    formData.append("graph_candidate_payload_json", JSON.stringify(state.admin.preview.graph_candidate_payload));
  }
  state.admin.uploadLoading = true;
  render();
  try {
    const response = await api("/ingestion/upload", {
      method: "POST",
      admin: true,
      body: formData,
    });
    state.admin.uploadResponse = response;
    state.admin.taskLookupId = response.task_id || "";
    state.admin.preview = null;
    state.admin.previewMetadata = null;
    state.admin.selectedFile = null;
    pushFlash("success", "Đã tạo task ingest.");
    await lookupTask(state.admin.taskLookupId);
  } catch (error) {
    pushFlash("error", error.message);
  } finally {
    state.admin.uploadLoading = false;
    render();
  }
}

function lifecycleBadge(status) {
  const value = String(status || "active").toLowerCase();
  return `<span class="status-chip ${escapeHtml(value)}">${escapeHtml(displayLifecycleStatus(value))}</span>`;
}

function publicationBadge(status) {
  const value = String(status || "review_pending").toLowerCase();
  return `<span class="status-chip ${escapeHtml(value)}">${escapeHtml(displayPublicationStatus(value))}</span>`;
}

function renderFlashes() {
  return `
    <div class="toast-stack">
      ${state.flashes
        .map(
          (item) => `
            <div class="toast ${escapeHtml(item.type)}">
              <div>${escapeHtml(item.message)}</div>
              <div class="inline-actions">
                <button class="small-button" data-action="dismiss-flash" data-id="${escapeHtml(item.id)}">Đóng</button>
              </div>
            </div>
          `
        )
        .join("")}
    </div>
  `;
}

function renderAuthPanel() {
  const auth = state.authStatus;
  if (!auth) {
    return `
      <div class="auth-loading">Đang tải…</div>
    `;
  }

  if (!auth.auth_enabled) {
    return `
      <div class="auth-loading">Khách</div>
    `;
  }

  if (auth.authenticated && auth.user) {
    return `
      <details class="auth-menu">
        <summary class="auth-summary auth-summary-user">
          <span class="auth-avatar">${escapeHtml((auth.user.display_name || auth.user.username || "U").slice(0, 1).toUpperCase())}</span>
          <span>${escapeHtml(auth.user.display_name || auth.user.username)}</span>
        </summary>
        <div class="auth-popover">
          <div class="auth-popover-head">
            <strong>${escapeHtml(auth.user.display_name || auth.user.username)}</strong>
            <span class="muted">${escapeHtml(auth.user.role)}</span>
          </div>
          <button class="ghost-button" data-action="logout">Đăng xuất</button>
        </div>
      </details>
    `;
  }

  return `
    <details class="auth-menu">
      <summary class="auth-summary">Đăng nhập</summary>
      <div class="auth-popover">
        <form id="login-form" class="auth-popover-form">
          <label>
            Tài khoản
            <input name="username" type="text" autocomplete="username" placeholder="Tên đăng nhập" />
          </label>
          <label>
            Mật khẩu
            <input name="password" type="password" autocomplete="current-password" placeholder="Mật khẩu" />
          </label>
          <button class="primary-button compact" type="submit">Vào hệ thống</button>
        </form>
      </div>
    </details>
  `;
}

function renderAdminTokenPanel() {
  return `
    <div class="admin-token-box">
      <h3>Admin token tương thích</h3>
      <label>
        Token
        <input id="admin-token-input" type="password" value="${escapeHtml(state.adminToken)}" />
      </label>
      <div class="button-row">
        <button class="ghost-button" data-action="save-admin-token">Lưu token</button>
        <button class="ghost-button" data-action="clear-admin-token">Xóa token</button>
      </div>
      <p class="footer-note">Dùng cho tương thích quản trị cũ.</p>
    </div>
  `;
}

function renderNavigation() {
  return `
    <div class="sidebar-section">
      <h3>Menu</h3>
      <div class="nav-list">
        ${Object.entries(ROOT_PAGES)
          .map(
            ([key, label]) => `
              <button class="nav-button ${state.page === key ? "active" : ""}" data-action="set-page" data-page="${key}">
                ${escapeHtml(label)}
              </button>
            `
          )
          .join("")}
      </div>
    </div>
  `;
}

function renderQuickActions() {
  return `
    <div class="sidebar-section">
      <h3>Tiện ích nhanh</h3>
      <div class="quick-list">
        <button class="ghost-button" data-action="clear-chat-history">Xóa lịch sử chat</button>
        <button class="ghost-button" data-action="clear-selected-document">Bỏ chọn văn bản đang mở</button>
      </div>
    </div>
  `;
}

function renderSessionSidebar() {
  const groupedSessions = groupSessionsByBucket(state.chatSessions);
  return `
    <div class="sidebar-section">
      <h3>Lịch sử hội thoại</h3>
      <div class="toolbar-inline">
        <button class="small-button" data-action="new-session">Mới</button>
        <button class="small-button" data-action="refresh-sessions">Làm mới</button>
      </div>
      <label>
        <input id="session-search-input" type="search" value="${escapeHtml(state.sessionSearch)}" placeholder="Tìm hội thoại..." />
      </label>
      <div class="session-list">
        ${groupedSessions.length
          ? groupedSessions
              .map(
                (group) => `
                  <div class="session-group">
                    <div class="session-group-title">${escapeHtml(group.label)}</div>
                    <div class="session-group-list">
                      ${group.items
                        .map(
                          (item) => `
                            <div class="session-row ${state.activeChatSessionId === item.session_id ? "active" : ""}">
                              <button class="session-row-main" data-action="open-session" data-session-id="${escapeHtml(item.session_id)}">
                                <span class="session-row-title">${escapeHtml(item.title || "Hội thoại mới")}</span>
                                <span class="session-row-meta">${escapeHtml(String(item.turn_count || 0))} lượt · ${escapeHtml(humanDate(item.updated_at))}</span>
                              </button>
                              <div class="session-row-actions">
                                <button class="small-button" data-action="rename-session-prompt" data-session-id="${escapeHtml(item.session_id)}" data-title="${escapeHtml(item.title || "")}">Đổi tên</button>
                                <button class="small-button" data-action="archive-session" data-session-id="${escapeHtml(item.session_id)}">Lưu trữ</button>
                              </div>
                            </div>
                          `
                        )
                        .join("")}
                    </div>
                  </div>
                `
              )
              .join("")
          : `<div class="empty-state">Chưa có hội thoại đã lưu.</div>`}
      </div>
    </div>
  `;
}

function renderSidebar() {
  const showChatSessions = state.page === "chat";
  return `
    <aside class="sidebar">
      <div class="brand">
        <h1>Legal Center</h1>
        <p>Tra cứu, hỏi đáp và quản trị văn bản pháp luật.</p>
      </div>
      ${renderNavigation()}
      ${showChatSessions ? renderSessionSidebar() : ""}
      ${"" /* Tạm ẩn Tiện ích nhanh theo yêu cầu hiện tại. Khi cần có thể bật lại renderQuickActions(). */}
    </aside>
  `;
}

function renderTopbar() {
  const systemStatus = systemStatusLabel();
  return `
    <div class="topbar">
      <div class="page-title">
        <h2>${escapeHtml(pageTitle())}</h2>
        <p>${escapeHtml(pageSubtitle())}</p>
      </div>
      <div class="topbar-actions">
        <div class="status-pill ${escapeHtml(systemStatus.tone)}">${escapeHtml(systemStatus.label)}</div>
        ${renderAuthPanel()}
      </div>
    </div>
  `;
}

function renderChatMessages() {
  if (!state.chatHistory.length) {
    return `
      <div class="chat-welcome">
        <div class="chat-welcome-card">
          <div class="chat-welcome-avatar">LC</div>
          <div class="chat-welcome-body">
            <h3>Xin chào, tôi là Legal Center.</h3>
            <p>Tôi có thể hỗ trợ bạn tra cứu, tóm tắt và phân tích văn bản pháp luật bằng tiếng Việt.</p>
            <div class="chat-suggestion-row">
              <button class="small-button" data-action="chat-suggestion" data-query="Xe máy chạy quá tốc độ bị phạt bao nhiêu?">Mức phạt giao thông</button>
              <button class="small-button" data-action="chat-suggestion" data-query="Người sử dụng lao động không sơ cứu, cấp cứu người lao động bị tai nạn lao động thì bị xử phạt như thế nào?">Tai nạn lao động</button>
              <button class="small-button" data-action="chat-suggestion" data-query="Người lao động bị tai nạn lao động được bồi thường như thế nào?">Bồi thường tai nạn lao động</button>
            </div>
          </div>
        </div>
      </div>
    `;
  }
  return `
    <div class="message-list">
      ${state.chatHistory
        .map(
          (item, index) => `
            <div class="message user">
              <strong>Người dùng</strong>
              <div class="answer-text">${escapeHtml(item.query)}</div>
            </div>
            <div class="message assistant">
              <strong>Trợ lý</strong>
              <div class="answer-text">${escapeHtml(item.response?.answer || "")}</div>
              ${"" /* Tạm ẩn warning kỹ thuật trong khu vực chat để giao diện gọn như chat app thông thường. */}
              ${renderCitationDetails(item.response?.citations || [], `turn-${index + 1}`)}
            </div>
          `
        )
        .join("")}
    </div>
  `;
}

function renderCitationDetails(citations, prefix) {
  if (!citations.length) return "";
  return `
    <details>
      <summary>Căn cứ tham khảo</summary>
      <div class="citation-list">
        ${citations
          .slice(0, 5)
          .map(
            (citation, index) => `
              <div class="citation-card">
                <h4>${escapeHtml(citation.doc_title || citation.doc_id || `Căn cứ ${index + 1}`)}</h4>
                <div class="meta-line">
                  <span>${escapeHtml(citation.official_code || citation.doc_code || "-")}</span>
                  <span>${escapeHtml(displayDocType(citation.doc_type || "-"))}</span>
                  <span>${escapeHtml(citation.collection_title || TVPL_DEMO_COLLECTION_TITLE)}</span>
                </div>
                ${citation.article_title ? `<p class="muted">${escapeHtml(citation.article_title)}</p>` : ""}
                ${citation.snippet ? `<div class="snippet">${escapeHtml(shortText(citation.snippet, 320))}</div>` : ""}
                ${
                  citation.doc_id
                    ? `<div class="inline-actions"><button class="small-button" data-action="open-document" data-doc-id="${escapeHtml(citation.doc_id)}">Mở văn bản</button></div>`
                    : ""
                }
              </div>
            `
          )
          .join("")}
      </div>
    </details>
  `;
}

function renderPenaltySidebar() {
  const rag = state.latestRag;
  if (!rag) {
    return `
      <div class="panel sticky">
        <div class="panel-header">
          <h2>Căn cứ</h2>
        </div>
        <div class="empty-state">Căn cứ sẽ hiện sau khi có câu trả lời.</div>
      </div>
    `;
  }
  const groups = rag.grounding_context?.top_penalty_groups || [];
  return `
    <div class="panel sticky">
      <div class="panel-header">
        <h2>Căn cứ</h2>
      </div>
      ${
        groups.length
          ? `<div class="metric-list">
              ${groups
                .slice(0, 4)
                .map((group, index) => {
                  const primary = group.primary || {};
                  return `
                    <div class="citation-card">
                      <h4>${index + 1}. Điều ${escapeHtml(primary.article_number || "?")}</h4>
                      <div class="muted">${escapeHtml(primary.article_title || "Không rõ tiêu đề")}</div>
                      <div class="meta-line">
                        <span>Mức phạt: ${escapeHtml(primary.fine_min || "?")} - ${escapeHtml(primary.fine_max || "?")}</span>
                      </div>
                      ${primary.snippet ? `<div class="snippet">${escapeHtml(shortText(primary.snippet, 220))}</div>` : ""}
                    </div>
                  `;
                })
                .join("")}
            </div>`
          : ``
      }
      ${renderCitationDetails(rag.citations || [], "latest")}
    </div>
  `;
}

function renderChatPage() {
  const seed = state.chatSeedDocument;
  return `
    <div class="chat-page">
      <div class="chat-workspace">
        <div class="chat-header-bar">
          <div>
            <p>Đặt câu hỏi hoặc dùng một văn bản làm ngữ cảnh.</p>
          </div>
          <details class="chat-settings">
            <summary>Tùy chọn</summary>
            <div class="chat-settings-card">
              <div class="grid-3">
                <label>
                  Top K
                  <input id="chat-top-k" type="number" min="3" max="20" value="${escapeHtml(state.chatConfig.topK)}" />
                </label>
                <label>
                  Nhóm luật
                  <select id="chat-law-type">
                    ${["auto", "labor", "general"]
                      .map((value) => `<option value="${value}" ${state.chatConfig.lawType === value ? "selected" : ""}>${displayLawType(value)}</option>`)
                      .join("")}
                  </select>
                </label>
                <label>
                  Synthesize
                  <select id="chat-synthesize">
                    <option value="true" ${state.chatConfig.synthesize ? "selected" : ""}>Bật</option>
                    <option value="false" ${!state.chatConfig.synthesize ? "selected" : ""}>Tắt</option>
                  </select>
                </label>
              </div>
            </div>
          </details>
        </div>

        ${
          seed
            ? `
              <div class="seed-strip chat-seed-strip">
                <div class="meta-line">
                  <span class="chip">Đang dùng văn bản</span>
                  <span>${escapeHtml(seed.title || seed.doc_id)}</span>
                </div>
                <div class="inline-actions" style="margin-top:12px;">
                  <button class="small-button" data-action="summarize-seed">Tóm tắt</button>
                  <button class="small-button" data-action="analyze-seed">Phân tích</button>
                  <button class="small-button" data-action="clear-seed">Bỏ chọn</button>
                </div>
              </div>
            `
            : ""
        }

        <div class="chat-thread">
          ${renderChatMessages()}
        </div>

        <form id="chat-form" class="chat-composer-dock">
          <div class="chat-composer-shell">
            <textarea id="chat-query-input" placeholder="Nhập câu hỏi pháp luật bằng tiếng Việt...">${escapeHtml(state.pendingChatQuery)}</textarea>
            <div class="chat-composer-actions">
              <div class="muted">${state.chatLoading ? "Đang xử lý..." : ""}</div>
              <button class="primary-button chat-send-button" type="submit" ${state.chatLoading ? "disabled" : ""}>Gửi</button>
            </div>
          </div>
        </form>
      </div>
    </div>
  `;
}

function renderDocumentCards(items) {
  if (!items.length) {
    return `<div class="empty-state">Chưa có văn bản phù hợp.</div>`;
  }
  return items
    .map(
      (item, index) => `
        <div class="result-card">
          <div class="meta-line">
            <span>${escapeHtml(item.official_code || item.doc_code || "-")}</span>
            <span>${escapeHtml(displayDocType(item.doc_type || "-"))}</span>
            <span>${escapeHtml(item.issued_date || "-")}</span>
          </div>
          <h4>${escapeHtml(item.title || item.doc_id || `Văn bản ${index + 1}`)}</h4>
          <div class="meta-line">
            <span>${escapeHtml(item.collection_title || TVPL_DEMO_COLLECTION_TITLE)}</span>
            <span>${escapeHtml(item.issuing_body || "-")}</span>
          </div>
          <div class="snippet">${escapeHtml(item.highlight || item.snippet || "Chưa có mô tả ngắn.")}</div>
          <div class="meta-line" style="margin-top:10px;">
            ${lifecycleBadge(item.lifecycle_status)}
            ${publicationBadge(item.publication_status)}
          </div>
          <div class="inline-actions">
            <button class="small-button" data-action="open-document" data-doc-id="${escapeHtml(item.doc_id)}">Xem văn bản</button>
            <button class="small-button" data-action="seed-document" data-doc-id="${escapeHtml(item.doc_id)}">Dùng cho chat</button>
          </div>
        </div>
      `
    )
    .join("");
}

function renderLibraryBrowse() {
  const payload = state.search.libraryPayload;
  if (!payload?.collections?.length) {
    return `<div class="empty-state">Chưa có kho văn bản để hiển thị.</div>`;
  }
  return `
    <div class="library-list">
      ${payload.collections
        .map(
          (collection) => `
            <details>
              <summary>${escapeHtml(collection.collection_title)} (${escapeHtml(String(collection.total || 0))})</summary>
              <div class="muted" style="margin:8px 0 12px;">${escapeHtml(collection.legal_domain || "general")} · ${escapeHtml(String(collection.total || 0))} văn bản</div>
              ${(collection.sections || [])
                .map(
                  (section) => `
                    <div class="citation-card" style="margin-bottom:10px;">
                      <h4>${escapeHtml(displayDocType(section.doc_type || "Khác"))}</h4>
                      ${(section.items || [])
                        .map(
                          (item) => `
                            <div class="version-card" style="margin-top:10px;">
                              <div><strong>${escapeHtml(item.title || item.doc_id)}</strong></div>
                              <div class="meta-line">
                                <span>${escapeHtml(item.official_code || item.doc_code || "-")}</span>
                                <span>${escapeHtml(item.issued_date || "-")}</span>
                                <span>${escapeHtml(displayLifecycleStatus(item.lifecycle_status || "active"))}</span>
                              </div>
                              <div class="inline-actions">
                                <button class="small-button" data-action="open-document" data-doc-id="${escapeHtml(item.doc_id)}">Mở</button>
                                <button class="small-button" data-action="seed-document" data-doc-id="${escapeHtml(item.doc_id)}">Dùng cho chat</button>
                              </div>
                            </div>
                          `
                        )
                        .join("")}
                    </div>
                  `
                )
                .join("")}
            </details>
          `
        )
        .join("")}
    </div>
  `;
}

function articleLooksSynthetic(article) {
  const number = String(article?.article_number || "").trim();
  const title = String(article?.title || "").trim().toLowerCase();
  return number === "0" || title === "toan van van ban" || title === "toàn văn văn bản";
}

function deriveArticlesFromRawText(rawText) {
  const source = String(rawText || "").replace(/\r/g, "");
  const articleRegex = /(^|\n)\s*Điều\s+(\d+[A-Za-z]?)(?:[.:)\-]|\s)\s*(.*)$/gim;
  const matches = [...source.matchAll(articleRegex)];
  if (!matches.length) return [];

  return matches.map((match, index) => {
    const articleNumber = String(match[2] || "").trim();
    const title = String(match[3] || "").trim();
    const start = match.index + match[0].length;
    const end = index + 1 < matches.length ? matches[index + 1].index : source.length;
    const content = source.slice(start, end).trim();
    const clauseRegex = /(^|\n)\s*(\d+)\.\s+(.*)$/gim;
    const clauseMatches = [...content.matchAll(clauseRegex)];
    const clauses = clauseMatches.map((clauseMatch, clauseIndex) => {
      const clauseStart = clauseMatch.index + clauseMatch[0].length;
      const clauseEnd = clauseIndex + 1 < clauseMatches.length ? clauseMatches[clauseIndex + 1].index : content.length;
      return {
        clause_number: String(clauseMatch[2] || "").trim(),
        text: content.slice(clauseStart, clauseEnd).trim(),
      };
    });
    return {
      article_number: articleNumber,
      title,
      content,
      clauses,
      derived: true,
    };
  });
}

function getRenderableArticles(detail) {
  const apiArticles = Array.isArray(detail?.articles) ? detail.articles : [];
  if (!apiArticles.length) return [];
  if (apiArticles.length === 1 && articleLooksSynthetic(apiArticles[0])) {
    const derived = deriveArticlesFromRawText(detail?.raw_text || "");
    return derived.length ? derived : apiArticles;
  }
  return apiArticles;
}

function formatArticleHeading(article, index) {
  if (articleLooksSynthetic(article)) {
    return "Toàn văn văn bản";
  }
  const articleNumber = String(article?.article_number || "").trim();
  const articleTitle = String(article?.title || "").trim();
  const prefix = articleNumber ? `Điều ${articleNumber}` : `Điều ${index + 1}`;
  return articleTitle ? `${prefix}. ${articleTitle}` : prefix;
}

function getViewerClauseCount(articles) {
  return (articles || []).reduce((total, article) => total + (article?.clauses?.length || 0), 0);
}

function clampArticleIndex(index, articles) {
  if (!articles.length) return 0;
  const numeric = Number(index) || 0;
  return Math.max(0, Math.min(numeric, articles.length - 1));
}

function renderSelectedArticle(article, index) {
  if (!article) {
    return `<div class="empty-state">Chưa có cấu trúc điều/khoản.</div>`;
  }
  return `
    <div class="article-block">
      <h4>${escapeHtml(formatArticleHeading(article, index))}</h4>
      <div class="snippet">${escapeHtml(article.content || "")}</div>
      ${(article.clauses || [])
        .map(
          (clause) => `
            <div class="clause-block">
              <strong>Khoản ${escapeHtml(clause.clause_number || "?")}</strong>
              <div class="snippet">${escapeHtml(clause.text || "")}</div>
            </div>
          `
        )
        .join("")}
    </div>
  `;
}

function renderViewer() {
  const detail = state.viewer.detail;
  if (state.viewer.loading) {
    return `<div class="panel sticky"><div class="empty-state">Đang tải document viewer...</div></div>`;
  }
  if (!detail) {
    return `
      <div class="panel sticky">
        <div class="panel-header">
          <h2>Trình xem văn bản</h2>
          <p>Chọn một văn bản từ danh sách bên trái để xem chi tiết.</p>
        </div>
        <div class="empty-state">Chưa có văn bản nào được chọn.</div>
      </div>
    `;
  }
  const related = state.viewer.related || {};
  const rawText = detail.raw_text || "";
  const viewerTab = state.viewer.activeTab;
  const viewArticles = getRenderableArticles(detail);
  const selectedArticleIndex = clampArticleIndex(state.viewer.selectedArticleIndex, viewArticles);
  const selectedArticle = viewArticles[selectedArticleIndex] || null;
  const syntheticOnly = detail.articles?.length === 1 && articleLooksSynthetic(detail.articles[0]) && viewArticles.length === 1;
  const derivedFromRaw =
    detail.articles?.length === 1 &&
    articleLooksSynthetic(detail.articles[0]) &&
    viewArticles.length > 1;
  const totalClauseCount = getViewerClauseCount(viewArticles);
  return `
    <div class="panel sticky">
      <div class="panel-header">
        <h2>Trình xem văn bản</h2>
        <p>${escapeHtml(detail.title || detail.doc_id)}</p>
      </div>
      <div class="meta-line">
        <span>${escapeHtml(detail.official_code || detail.doc_code || "-")}</span>
        <span>Điều: ${escapeHtml(String(viewArticles.length || detail.article_count || 0))}</span>
        <span>Khoản: ${escapeHtml(String(totalClauseCount || detail.clause_count || 0))}</span>
      </div>
      <div class="meta-line" style="margin-top:10px;">
        ${lifecycleBadge(detail.lifecycle_status)}
        ${publicationBadge(detail.publication_status)}
        <span class="chip">Nhóm phiên bản: ${escapeHtml(detail.version_group || "-")}</span>
      </div>
      <div class="viewer-toolbar">
        <a class="ghost-button" href="/api/v1/ingestion/documents/${escapeHtml(detail.doc_id)}/export.docx" target="_blank" rel="noopener">Xuất DOCX</a>
        <a class="ghost-button" href="/api/v1/ingestion/documents/${escapeHtml(detail.doc_id)}/export.pdf" target="_blank" rel="noopener">Xuất PDF</a>
        ${"" /* Tạm ẩn nút tải file gốc vì lane TVPL hiện không gắn file nguồn thực tế cho phần lớn tài liệu demo. */}
        <button class="ghost-button" data-action="seed-current-document">Dùng cho chat</button>
      </div>
      <div class="tabs">
        <button class="tab-button ${viewerTab === "overview" ? "active" : ""}" data-action="set-viewer-tab" data-tab="overview">Tổng quan</button>
        <button class="tab-button ${viewerTab === "articles" ? "active" : ""}" data-action="set-viewer-tab" data-tab="articles">Điều / Khoản</button>
        <button class="tab-button ${viewerTab === "raw" ? "active" : ""}" data-action="set-viewer-tab" data-tab="raw">Toàn văn</button>
      </div>
      ${
        viewerTab === "overview"
          ? `
            <div class="metric-grid">
              <div class="metric-card"><strong>${escapeHtml(displayLifecycleStatus(detail.lifecycle_status || "active"))}</strong><span>Hiệu lực</span></div>
              <div class="metric-card"><strong>${escapeHtml(displayPublicationStatus(detail.publication_status || "review_pending"))}</strong><span>Xuất bản</span></div>
              <div class="metric-card"><strong>${escapeHtml(displayDocRole(detail.doc_role || "-"))}</strong><span>Vai trò</span></div>
            </div>
            <div class="meta-line" style="margin-top:14px;">
              <span>${escapeHtml(detail.collection_title || "-")}</span>
              <span>${escapeHtml(displayDocType(detail.doc_type || "-"))}</span>
              <span>${escapeHtml(detail.issuing_body || "-")}</span>
              <span>${escapeHtml(detail.issued_date || "-")}</span>
            </div>
            ${detail.expiry_date ? `<div class="flash warning" style="margin-top:14px;">Hết hiệu lực vào: ${escapeHtml(detail.expiry_date)}</div>` : ""}
            ${
              derivedFromRaw
                ? `<div class="flash info" style="margin-top:14px;">Giao diện đang tự chia nội dung theo từng điều để bạn đọc thuận tiện hơn.</div>`
                : syntheticOnly
                ? `<div class="flash info" style="margin-top:14px;">Nội dung đang được hiển thị theo dạng toàn văn để giữ đầy đủ thông tin.</div>`
                : ""
            }
            ${renderRelatedDocuments(related)}
          `
          : ""
      }
      ${
        viewerTab === "articles"
          ? viewArticles.length
            ? `
              <div class="article-selector-block">
                <label>
                  Chọn điều để xem
                  <select id="viewer-article-select">
                    ${viewArticles
                      .map(
                        (article, index) => `
                          <option value="${index}" ${selectedArticleIndex === index ? "selected" : ""}>
                            ${escapeHtml(formatArticleHeading(article, index))}
                          </option>
                        `
                      )
                      .join("")}
                  </select>
                </label>
                <div class="footer-note">Đang xem điều ${escapeHtml(String(selectedArticleIndex + 1))} / ${escapeHtml(String(viewArticles.length))}</div>
              </div>
              ${renderSelectedArticle(selectedArticle, selectedArticleIndex)}
            `
            : `<div class="empty-state">Chưa có cấu trúc điều/khoản.</div>`
          : ""
      }
      ${
        viewerTab === "raw"
          ? `<div class="raw-text">${escapeHtml(rawText || "Chưa có raw text.")}</div>`
          : ""
      }
    </div>
  `;
}

function renderRelatedDocuments(related) {
  const versions = related.versions || [];
  const replaces = related.replaces || [];
  const replacedBy = related.replaced_by;
  if (!versions.length && !replaces.length && !replacedBy) return "";
  return `
    <div style="margin-top:16px;">
      <h3>Điều hướng version / lifecycle</h3>
      ${replacedBy ? renderRelatedCard(replacedBy, "Bị thay thế bởi") : ""}
      ${replaces.map((item) => renderRelatedCard(item, "Thay thế")).join("")}
      ${versions.map((item) => renderRelatedCard(item, "Cùng nhóm phiên bản")).join("")}
    </div>
  `;
}

function renderRelatedCard(item, label) {
  return `
    <div class="version-card">
      <div class="meta-line">
        <span class="chip">${escapeHtml(label)}</span>
        <span>${escapeHtml(item.official_code || item.doc_code || "-")}</span>
      </div>
      <h4>${escapeHtml(item.title || item.doc_id)}</h4>
      <div class="meta-line">
        <span>${escapeHtml(displayLifecycleStatus(item.lifecycle_status || "active"))}</span>
        <span>${escapeHtml(displayPublicationStatus(item.publication_status || "review_pending"))}</span>
        <span>${escapeHtml(item.issued_date || "-")}</span>
      </div>
      <div class="inline-actions">
        <button class="small-button" data-action="open-document" data-doc-id="${escapeHtml(item.doc_id)}">Mở văn bản</button>
      </div>
    </div>
  `;
}

function renderDocumentsPage() {
  const payload = state.search.resultsPayload;
  const facets = payload?.facets;
  return `
    <div class="layout-docs">
      <div class="panel">
        <div class="panel-header">
          <h2>Văn bản pháp luật</h2>
        </div>
        <form id="document-search-form" class="search-box">
          <label>
            Từ khóa
            <input id="search-query-input" type="search" value="${escapeHtml(state.search.query)}" placeholder="Tìm theo tiêu đề, mã chính thức, doc code..." />
          </label>
          <details>
            <summary>Tìm kiếm nâng cao</summary>
            <div class="form-grid" style="margin-top:12px;">
              ${"" /* Tạm ẩn khỏi UI: Số kết quả / Kho demo / Nhóm luật vì demo mode đã cố định các giá trị này. */}
              <div class="grid-4">
                <label>
                  Loại văn bản
                  <select id="search-doc-type">
                    <option value="">Tất cả</option>
                    ${(state.search.filterOptions?.doc_types || []).map((value) => `<option value="${escapeHtml(value)}" ${state.search.docType === value ? "selected" : ""}>${escapeHtml(displayDocType(value))}</option>`).join("")}
                  </select>
                </label>
                <label>
                  Cơ quan ban hành
                  <select id="search-issuing-body">
                    <option value="">Tất cả</option>
                    ${(state.search.filterOptions?.issuing_bodies || []).map((value) => `<option value="${escapeHtml(value)}" ${state.search.issuingBody === value ? "selected" : ""}>${escapeHtml(value)}</option>`).join("")}
                  </select>
                </label>
                <label>
                  Vòng đời hiệu lực
                  <select id="search-lifecycle">
                    <option value="">Tất cả</option>
                    ${(state.search.filterOptions?.lifecycle_statuses || []).map((value) => `<option value="${escapeHtml(value)}" ${state.search.lifecycleStatus === value ? "selected" : ""}>${escapeHtml(displayLifecycleStatus(value))}</option>`).join("")}
                  </select>
                </label>
                <label>
                  Sắp xếp
                  <select id="search-sort">
                    ${[
                      ["recent_activity", "Mới cập nhật"],
                      ["relevance", "Độ liên quan"],
                      ["issued_date_desc", "Ngày ban hành mới nhất"],
                      ["issued_date_asc", "Ngày ban hành cũ nhất"],
                      ["title_asc", "Tiêu đề A-Z"],
                    ]
                      .map(([value, label]) => `<option value="${value}" ${state.search.sortBy === value ? "selected" : ""}>${label}</option>`)
                      .join("")}
                  </select>
                </label>
              </div>
            </div>
          </details>
          <div class="button-row">
            <button class="primary-button" type="submit">${state.search.loading ? "Đang tìm..." : "Tìm văn bản"}</button>
            <button class="ghost-button" type="button" data-action="refresh-library">Làm mới kho văn bản</button>
          </div>
        </form>

        <div class="tabs" style="margin-top:16px;">
          <button class="tab-button ${state.search.activeTab === "search" ? "active" : ""}" data-action="set-doc-tab" data-tab="search">Kết quả tìm kiếm</button>
          <button class="tab-button ${state.search.activeTab === "library" ? "active" : ""}" data-action="set-doc-tab" data-tab="library">Kho văn bản</button>
        </div>

        ${
          state.search.activeTab === "search"
            ? `
              ${
                payload
                  ? `<div class="meta-line subtle-line" style="margin-bottom:12px;">
                       <span>${escapeHtml(String(payload.total || 0))} kết quả</span>
                     </div>`
                  : ""
              }
              ${
                facets
                  ? `
                    <details style="margin-bottom:12px;">
                      <summary>Facet nhanh</summary>
                      <div class="metric-list" style="margin-top:10px;">
                        ${renderFacetList("Kho", facets.collection_titles || [])}
                        ${renderFacetList("Loại", facets.doc_types || [])}
                        ${renderFacetList("Hiệu lực", facets.lifecycle_statuses || [])}
                        ${renderFacetList("Cơ quan", facets.issuing_bodies || [])}
                      </div>
                    </details>
                  `
                  : ""
              }
              ${renderDocumentCards(payload?.results || [])}
            `
            : renderLibraryBrowse()
        }
      </div>
      ${renderViewer()}
    </div>
  `;
}

function renderFacetList(title, buckets) {
  if (!buckets.length) return "";
  return `
    <div class="citation-card">
      <h4>${escapeHtml(title)}</h4>
      <div class="meta-line">
        ${buckets
          .map((bucket) => {
            const displayValue =
              title === "Loại"
                ? displayDocType(bucket.value)
                : title === "Hiệu lực"
                  ? displayLifecycleStatus(bucket.value)
                  : bucket.value;
            return `<span>${escapeHtml(displayValue)} (${escapeHtml(String(bucket.count))})</span>`;
          })
          .join("")}
      </div>
    </div>
  `;
}

function renderBenchmarkPage() {
  const report = state.benchmark.report || {};
  const reports = state.benchmark.reports || [];
  const leaderboard = report.pipelines || [];
  return `
    <div class="layout-two">
      <div class="panel">
        <div class="panel-header">
          <h2>Benchmark artifact</h2>
          <p>Xem nhanh kết quả đánh giá.</p>
        </div>
        <div class="grid-2">
          <label>
            Dataset
            <input type="text" value="TVPL artifact" disabled />
          </label>
          <label>
            Report directory
            <select id="benchmark-report-select">
              ${reports.map((item) => `<option value="${escapeHtml(item.report_dir)}" ${state.benchmark.reportDir === item.report_dir ? "selected" : ""}>${escapeHtml(item.report_dir)}</option>`).join("")}
            </select>
          </label>
        </div>
        <div class="button-row" style="margin-top:12px;">
          <button class="ghost-button" data-action="refresh-benchmark">Làm mới benchmark</button>
        </div>
        ${
          report.benchmark
            ? `
              <div class="metric-grid" style="margin-top:16px;">
                <div class="metric-card"><strong>${escapeHtml(String(report.benchmark.benchmark_size || 0))}</strong><span>Queries</span></div>
                <div class="metric-card"><strong>${escapeHtml(report.best?.["retrieval_by_recall@5"]?.pipeline || "-")}</strong><span>Best retrieval</span></div>
                <div class="metric-card"><strong>${escapeHtml(report.best?.["answer_by_citation_recall@5"]?.pipeline || "-")}</strong><span>Best answer</span></div>
              </div>
            `
            : `<div class="empty-state" style="margin-top:16px;">Chưa có report benchmark được chọn.</div>`
        }
      </div>
      <div class="panel">
        <div class="panel-header">
          <h2>Unified leaderboard</h2>
          <p>Tóm tắt retrieval và answer metrics của các pipeline đang có trong report đã chọn.</p>
        </div>
        ${
          leaderboard.length
            ? `
              <div style="overflow:auto;">
                <table>
                  <thead>
                    <tr>
                      <th>Pipeline</th>
                      <th>Retrieval R@5</th>
                      <th>MRR@10</th>
                      <th>Answer Cite R@5</th>
                      <th>Top cite hit</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${leaderboard
                      .map(
                        (row) => `
                          <tr>
                            <td>${escapeHtml(row.pipeline)}</td>
                            <td>${escapeHtml(String(row["retrieval_recall@5"] ?? ""))}</td>
                            <td>${escapeHtml(String(row["retrieval_mrr@10"] ?? ""))}</td>
                            <td>${escapeHtml(String(row["answer_citation_recall@5"] ?? ""))}</td>
                            <td>${escapeHtml(String(row["answer_top_citation_hit"] ?? ""))}</td>
                          </tr>
                        `
                      )
                      .join("")}
                  </tbody>
                </table>
              </div>
              <div class="footer-note">Report path: ${escapeHtml(report.artifacts?.combined_json || "-")}</div>
            `
            : `<div class="empty-state">Chưa có leaderboard để hiển thị.</div>`
        }
      </div>
    </div>
  `;
}

function getAdminCollectionOptions() {
  const options = new Set(["", TVPL_DEMO_COLLECTION_TITLE]);
  (state.search.filterOptions?.collection_titles || []).forEach((value) => {
    if (value) options.add(value);
  });
  (state.admin.reviewPayload?.items || []).forEach((item) => {
    if (item.collection_title) options.add(item.collection_title);
  });
  if (state.admin.reviewCollectionTitle) options.add(state.admin.reviewCollectionTitle);
  return Array.from(options);
}

function renderAdminPage() {
  const preview = state.admin.preview;
  const previewMeta = state.admin.previewMetadata || {};
  const reviewItems = state.admin.reviewPayload?.items || [];
  const reviewCollectionOptions = getAdminCollectionOptions();
  const previewContent = preview?.markdown_preview || preview?.content_preview || preview?.text_excerpt || "";
  const previewSourceLabel =
    preview?.preview_source === "llamaparse_markdown"
      ? "OCR markdown"
      : preview?.preview_source === "local_extract"
      ? "Parser nội bộ"
      : "Preview";
  return `
    <div class="layout-admin">
      <div class="panel">
        <div class="panel-header">
          <h2>Quản trị tài liệu</h2>
          <p>Preview, ingest và duyệt tài liệu.</p>
        </div>
        <details open>
          <summary>Preview file và ingest</summary>
          <div class="form-grid" style="margin-top:12px;">
            <div class="grid-2">
              <label>
                Nhóm luật
                File văn bản
                <input id="admin-file-input" type="file" accept=".docx,.pdf,.txt" />
              </label>
              <label>
                Nhóm luật
                <select id="admin-preview-law-type">
                  <option value="general" ${state.admin.previewLawType === "general" ? "selected" : ""}>${displayLawType("general")}</option>
                  <option value="labor" ${state.admin.previewLawType === "labor" ? "selected" : ""}>${displayLawType("labor")}</option>
                </select>
              </label>
            </div>
            <div class="button-row">
              <button class="ghost-button" type="button" data-action="preview-upload" ${state.admin.previewLoading ? "disabled" : ""}>${state.admin.previewLoading ? "Đang phân tích file..." : "Đọc và phân tích file"}</button>
              <button class="ghost-button" type="button" data-action="clear-preview" ${state.admin.previewLoading || state.admin.uploadLoading ? "disabled" : ""}>Hủy file đang chờ</button>
            </div>
            ${
              state.admin.previewLoading
                ? `<div class="inline-progress-card">
                    <strong>Đang phân tích file</strong>
                    <span>Hệ thống đang gọi OCR, trích nội dung markdown và dựng metadata/điều khoản sơ bộ. Vui lòng chờ trong giây lát.</span>
                  </div>`
                : ""
            }
            ${
              preview
                ? `
                  <div class="citation-card">
                    <h4>${escapeHtml(preview.title || preview.doc_id)}</h4>
                    <div class="meta-line">
                      <span>${escapeHtml(preview.doc_id)}</span>
                      <span>${escapeHtml(preview.doc_code)}</span>
                      <span>Điều: ${escapeHtml(String(preview.article_count || 0))}</span>
                      <span>Khoản: ${escapeHtml(String(preview.clause_count || 0))}</span>
                    </div>
                    <div class="meta-line" style="margin-top:8px;">
                      <span class="chip">${escapeHtml(previewSourceLabel)}</span>
                      <span>${escapeHtml(preview?.ocr_status || "disabled")}</span>
                    </div>
                    <div class="preview-text">${escapeHtml(preview.text_excerpt || "")}</div>
                  </div>
                  <div class="grid-3">
                    ${renderAdminMetadataInput("preview-title", "Tiêu đề", previewMeta.title || "")}
                    ${renderAdminMetadataInput("preview-official-code", "Mã chính thức", previewMeta.official_code || "")}
                    ${renderAdminMetadataSelect("preview-doc-role", "Vai trò tài liệu", DOC_ROLE_OPTIONS, previewMeta.doc_role || "general")}
                    ${renderAdminMetadataInput("preview-doc-type", "Loại văn bản", previewMeta.doc_type || "")}
                    ${renderAdminMetadataInput("preview-issuing-body", "Cơ quan ban hành", previewMeta.issuing_body || "")}
                    ${renderAdminMetadataInput("preview-issued-date", "Ngày ban hành", previewMeta.issued_date || "")}
                    ${renderAdminMetadataInput("preview-collection-title", "Kho / bộ luật", previewMeta.collection_title || "")}
                    ${renderAdminMetadataInput("preview-legal-domain", "Miền pháp lý", previewMeta.legal_domain || "")}
                    ${renderAdminMetadataInput("preview-collection-key", "Khóa bộ sưu tập", previewMeta.collection_key || "")}
                    ${renderAdminMetadataSelect("preview-lifecycle-status", "Trạng thái hiệu lực", LIFECYCLE_OPTIONS, previewMeta.lifecycle_status || "active")}
                    ${renderAdminMetadataInput("preview-effective-date", "Hiệu lực từ", previewMeta.effective_date || "")}
                    ${renderAdminMetadataInput("preview-expiry-date", "Hết hiệu lực", previewMeta.expiry_date || "")}
                    ${renderAdminMetadataInput("preview-replaced-by", "Bị thay thế bởi", previewMeta.replaced_by_doc_id || "")}
                    ${renderAdminMetadataInput("preview-replaces", "Danh sách văn bản bị thay thế", previewMeta.replaces_doc_ids || "")}
                    ${renderAdminMetadataInput("preview-version-group", "Nhóm phiên bản", previewMeta.version_group || "")}
                  </div>
                  <div class="button-row">
                    <button class="primary-button" type="button" data-action="ingest-previewed-document" ${state.admin.uploadLoading ? "disabled" : ""}>${state.admin.uploadLoading ? "Đang tạo task ingest..." : "Thêm vào database"}</button>
                  </div>
                `
                : `<div class="empty-state">Bước này sẽ hiện sau khi bấm “Đọc và phân tích file”.</div>`
            }
          </div>
        </details>

        <details style="margin-top:14px;" open>
          <summary>Review queue</summary>
          <div class="form-grid" style="margin-top:12px;">
            <div class="grid-4">
              <label>
                Trạng thái xuất bản
                <select id="admin-review-status">
                  ${PUBLICATION_OPTIONS.map((value) => `<option value="${value}" ${state.admin.reviewStatus === value ? "selected" : ""}>${displayPublicationStatus(value)}</option>`).join("")}
                </select>
              </label>
              <label>
                Tìm theo tiêu đề / mã
                <input id="admin-review-query" type="search" value="${escapeHtml(state.admin.reviewQuery)}" />
              </label>
              <label>
                Nhóm luật
                <select id="admin-review-law-type">
                  <option value="">Tất cả</option>
                  <option value="general" ${state.admin.reviewLawType === "general" ? "selected" : ""}>${displayLawType("general")}</option>
                  <option value="labor" ${state.admin.reviewLawType === "labor" ? "selected" : ""}>${displayLawType("labor")}</option>
                </select>
              </label>
              <label>
                Kho / bộ sưu tập
                <select id="admin-review-collection">
                  ${reviewCollectionOptions
                    .map((value) => `<option value="${escapeHtml(value)}" ${state.admin.reviewCollectionTitle === value ? "selected" : ""}>${escapeHtml(value || "Tất cả")}</option>`)
                    .join("")}
                </select>
              </label>
            </div>
            <div class="button-row">
              <button class="ghost-button" type="button" data-action="refresh-review-queue">${state.admin.reviewLoading ? "Đang tải..." : "Làm mới review queue"}</button>
            </div>
            <div class="review-list">
              ${
                reviewItems.length
                  ? reviewItems
                      .map(
                        (item) => `
                          <div class="queue-card">
                            <h4>${escapeHtml(item.title || item.doc_id)}</h4>
                            <div class="meta-line">
                              <span>${escapeHtml(item.official_code || item.doc_code || "-")}</span>
                              <span>${escapeHtml(item.collection_title || "-")}</span>
                              <span>${escapeHtml(displayDocType(item.doc_type || "-"))}</span>
                            </div>
                            <div class="snippet">${escapeHtml(shortText(item.text_excerpt || "", 260))}</div>
                            <div class="meta-line" style="margin-top:10px;">
                              ${lifecycleBadge(item.lifecycle_status)}
                              ${publicationBadge(item.publication_status)}
                            </div>
                            <div class="inline-actions">
                              <button class="small-button" data-action="open-document" data-doc-id="${escapeHtml(item.doc_id)}">Mở viewer</button>
                              <button class="small-button" data-action="publish-document" data-doc-id="${escapeHtml(item.doc_id)}">Publish</button>
                              <button class="small-button" data-action="reject-document" data-doc-id="${escapeHtml(item.doc_id)}">Reject</button>
                            </div>
                          </div>
                        `
                      )
                      .join("")
                  : `<div class="empty-state">Chưa có item nào trong review queue.</div>`
              }
            </div>
          </div>
        </details>
      </div>

      <div class="panel sticky">
        <div class="panel-header">
          <h2>Xem trước & theo dõi</h2>
        </div>

        <details open>
          <summary>Nội dung xem trước</summary>
          <div class="form-grid" style="margin-top:12px;">
            ${
              preview
                ? `
                  <div class="meta-line">
                    <span class="chip">${escapeHtml(previewSourceLabel)}</span>
                    <span>${escapeHtml(preview?.ocr_status === "completed" ? "Sẵn sàng" : preview?.ocr_status || "")}</span>
                  </div>
                  <div class="code-block" style="white-space:pre-wrap;">${escapeHtml(previewContent || "Chưa có nội dung preview.")}</div>
                `
                : `<div class="empty-state">Chưa có bản xem trước.</div>`
            }
          </div>
        </details>

        <details style="margin-top:12px;" open>
          <summary>Theo dõi</summary>
          <div class="form-grid" style="margin-top:12px;">
            ${renderAdminMetadataInput("task-lookup-id", "Task ID", state.admin.taskLookupId)}
            <div class="footer-note">Chỉ cần nhập Task ID. Nếu lỡ dán kèm tên file, giao diện sẽ tự lấy phần ID đầu tiên.</div>
            <button class="ghost-button" type="button" data-action="lookup-task">Tra task</button>
            ${state.admin.taskLookupResult ? renderTaskLookupCard(state.admin.taskLookupResult) : ""}
            ${renderAdminMetadataInput("doc-lookup-id", "Doc ID", state.admin.docLookupId)}
            <button class="ghost-button" type="button" data-action="lookup-document">Tra document</button>
            ${state.admin.docLookupResult ? renderDocumentLookupCard(state.admin.docLookupResult) : ""}
          </div>
        </details>
      </div>
    </div>
  `;
}

function renderAdminMetadataInput(id, label, value) {
  return `
    <label>
      ${escapeHtml(label)}
      <input id="${escapeHtml(id)}" type="text" value="${escapeHtml(value || "")}" />
    </label>
  `;
}

function renderAdminMetadataSelect(id, label, options, selected) {
  return `
    <label>
      ${escapeHtml(label)}
      <select id="${escapeHtml(id)}">
        ${options.map((value) => `<option value="${escapeHtml(value)}" ${selected === value ? "selected" : ""}>${escapeHtml(displaySelectOptionByField(id, value))}</option>`).join("")}
      </select>
    </label>
  `;
}

function renderTaskLookupCard(task) {
  if (!task) return "";
  const resultPreview = task.result ? JSON.stringify(task.result, null, 2) : "";
  return `
    <div class="lookup-card">
      <div class="meta-line">
        <span class="chip">Task</span>
        <span>${escapeHtml(task.task_id || "-")}</span>
      </div>
      <div class="metric-grid" style="margin-top:12px;">
        <div class="metric-card"><strong>${escapeHtml(displayTaskField(task.status))}</strong><span>Celery</span></div>
        <div class="metric-card"><strong>${escapeHtml(displayTaskField(task.job_status))}</strong><span>Job</span></div>
        <div class="metric-card"><strong>${escapeHtml(displayTaskField(task.stage))}</strong><span>Giai đoạn</span></div>
      </div>
      <div class="lookup-grid">
        <div class="lookup-item"><span>Tên file</span><strong>${escapeHtml(task.filename || "-")}</strong></div>
        <div class="lookup-item"><span>Doc ID</span><strong>${escapeHtml(task.doc_id || "-")}</strong></div>
        <div class="lookup-item"><span>Nhóm luật</span><strong>${escapeHtml(displayLawType(task.law_type || ""))}</strong></div>
        <div class="lookup-item"><span>Xuất bản</span><strong>${escapeHtml(displayPublicationStatus(task.publication_status || ""))}</strong></div>
        <div class="lookup-item"><span>Tạo lúc</span><strong>${escapeHtml(humanDate(task.created_at))}</strong></div>
        <div class="lookup-item"><span>Xếp hàng</span><strong>${escapeHtml(humanDate(task.queued_at))}</strong></div>
        <div class="lookup-item"><span>Bắt đầu</span><strong>${escapeHtml(humanDate(task.started_at))}</strong></div>
        <div class="lookup-item"><span>Hoàn tất</span><strong>${escapeHtml(humanDate(task.completed_at))}</strong></div>
      </div>
      ${task.error ? `<div class="flash error" style="margin-top:12px;">${escapeHtml(task.error)}</div>` : ""}
      ${resultPreview ? `<details style="margin-top:12px;"><summary>Kết quả chi tiết</summary><div class="code-block" style="margin-top:10px;">${escapeHtml(resultPreview)}</div></details>` : ""}
    </div>
  `;
}

function renderDocumentLookupCard(doc) {
  if (!doc) return "";
  return `
    <div class="lookup-card">
      <div class="meta-line">
        <span class="chip">Document</span>
        <span>${escapeHtml(doc.doc_id || "-")}</span>
      </div>
      <h4>${escapeHtml(doc.title || doc.doc_id || "Tài liệu")}</h4>
      <div class="meta-line">
        <span>${escapeHtml(doc.official_code || doc.doc_code || "-")}</span>
        <span>${escapeHtml(displayDocType(doc.doc_type || ""))}</span>
        <span>${escapeHtml(doc.issued_date || "-")}</span>
      </div>
      <div class="meta-line" style="margin-top:10px;">
        ${lifecycleBadge(doc.lifecycle_status)}
        ${publicationBadge(doc.publication_status)}
      </div>
      <div class="lookup-grid">
        <div class="lookup-item"><span>Trạng thái</span><strong>${escapeHtml(displayTaskField(doc.status))}</strong></div>
        <div class="lookup-item"><span>Nhóm luật</span><strong>${escapeHtml(displayLawType(doc.law_type || ""))}</strong></div>
        <div class="lookup-item"><span>Miền pháp lý</span><strong>${escapeHtml(doc.legal_domain || "-")}</strong></div>
        <div class="lookup-item"><span>Vai trò</span><strong>${escapeHtml(displayDocRole(doc.doc_role || ""))}</strong></div>
        <div class="lookup-item"><span>Điều</span><strong>${escapeHtml(String(doc.article_count ?? "-"))}</strong></div>
        <div class="lookup-item"><span>Khoản</span><strong>${escapeHtml(String(doc.clause_count ?? "-"))}</strong></div>
        <div class="lookup-item"><span>Kho / bộ sưu tập</span><strong>${escapeHtml(doc.collection_title || "-")}</strong></div>
        <div class="lookup-item"><span>Storage stage</span><strong>${escapeHtml(doc.storage_stage || "-")}</strong></div>
        <div class="lookup-item"><span>Hiệu lực từ</span><strong>${escapeHtml(doc.effective_date || "-")}</strong></div>
        <div class="lookup-item"><span>Hết hiệu lực</span><strong>${escapeHtml(doc.expiry_date || "-")}</strong></div>
        <div class="lookup-item"><span>Nhóm phiên bản</span><strong>${escapeHtml(doc.version_group || "-")}</strong></div>
        <div class="lookup-item"><span>Xử lý lúc</span><strong>${escapeHtml(humanDate(doc.processed_at))}</strong></div>
      </div>
      ${doc.error_message ? `<div class="flash error" style="margin-top:12px;">${escapeHtml(doc.error_message)}</div>` : ""}
    </div>
  `;
}

function renderPageContent() {
  switch (state.page) {
    case "documents":
      return renderDocumentsPage();
    case "admin":
      return renderAdminPage();
    case "chat":
    default:
      return renderChatPage();
  }
}

function render() {
  try {
    const target = document.getElementById("app");
    if (!target) {
      throw new Error("Không tìm thấy phần tử #app để render.");
    }
    target.innerHTML = `
      <div class="app-shell">
        ${renderSidebar()}
        <main class="main ${state.page === "chat" ? "chat-main" : ""}">
          ${renderTopbar()}
          ${state.flashes.length ? renderFlashes() : ""}
          ${renderPageContent()}
        </main>
      </div>
    `;
    bindEvents();
  } catch (error) {
    console.error(error);
    showFatalError(error?.message || "Lỗi render không xác định.");
  }
}

function bindEvents() {
  document.querySelectorAll("[data-action='dismiss-flash']").forEach((button) => {
    button.addEventListener("click", () => clearFlash(button.dataset.id));
  });
  document.querySelectorAll("[data-action='set-page']").forEach((button) => {
    button.addEventListener("click", () => setPage(button.dataset.page));
  });
  document.querySelector("[data-action='clear-chat-history']")?.addEventListener("click", () => {
    clearChatHistory();
    pushFlash("success", "Đã xóa lịch sử chat.");
  });
  document.querySelector("[data-action='clear-selected-document']")?.addEventListener("click", () => {
    clearSelectedDocument();
    pushFlash("info", "Đã bỏ chọn văn bản đang mở.");
  });
  document.getElementById("session-search-input")?.addEventListener("input", (event) => {
    state.sessionSearch = event.target.value;
  });
  document.getElementById("session-search-input")?.addEventListener("change", () => loadChatSessions());
  document.querySelector("[data-action='refresh-sessions']")?.addEventListener("click", () => loadChatSessions());
  document.querySelector("[data-action='new-session']")?.addEventListener("click", () => {
    clearChatHistory();
    pushFlash("info", "Đã tạo hội thoại mới.");
  });
  document.querySelectorAll("[data-action='open-session']").forEach((button) => {
    button.addEventListener("click", () => openSession(button.dataset.sessionId));
  });
  document.querySelectorAll("[data-action='rename-session-prompt']").forEach((button) => {
    button.addEventListener("click", async () => {
      const nextTitle = prompt("Tên hội thoại mới", button.dataset.title || "");
      if (nextTitle) await renameSession(button.dataset.sessionId, nextTitle);
    });
  });
  document.querySelectorAll("[data-action='archive-session']").forEach((button) => {
    button.addEventListener("click", () => archiveSession(button.dataset.sessionId));
  });
  document.getElementById("login-form")?.addEventListener("submit", login);
  document.querySelector("[data-action='logout']")?.addEventListener("click", logout);
  document.querySelector("[data-action='save-admin-token']")?.addEventListener("click", () => {
    const value = document.getElementById("admin-token-input")?.value || "";
    saveAdminToken(value);
  });
  document.querySelector("[data-action='clear-admin-token']")?.addEventListener("click", () => saveAdminToken(""));

  document.getElementById("chat-top-k")?.addEventListener("change", (event) => {
    state.chatConfig.topK = Number(event.target.value) || 8;
  });
  document.getElementById("chat-law-type")?.addEventListener("change", (event) => {
    state.chatConfig.lawType = event.target.value;
  });
  document.getElementById("chat-synthesize")?.addEventListener("change", (event) => {
    state.chatConfig.synthesize = event.target.value === "true";
  });
  document.getElementById("chat-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const value = document.getElementById("chat-query-input")?.value || "";
    await runChatQuery(value);
  });
  document.getElementById("chat-query-input")?.addEventListener("input", (event) => {
    state.pendingChatQuery = event.target.value;
  });
  document.getElementById("chat-query-input")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      document.getElementById("chat-form")?.requestSubmit();
    }
  });
  document.querySelector("[data-action='smoke-test']")?.addEventListener("click", () => runChatQuery(DEFAULT_CHAT_QUERY));
  document.querySelector("[data-action='summarize-seed']")?.addEventListener("click", () => {
    if (!state.chatSeedDocument) return;
    const prompt = `Hãy tóm tắt nội dung chính của văn bản ${state.chatSeedDocument.official_code || state.chatSeedDocument.title}`;
    void runChatQuery(prompt);
  });
  document.querySelector("[data-action='analyze-seed']")?.addEventListener("click", () => {
    if (!state.chatSeedDocument) return;
    const prompt = `Phân tích nhanh các nội dung đáng chú ý của văn bản ${state.chatSeedDocument.official_code || state.chatSeedDocument.title}`;
    void runChatQuery(prompt);
  });
  document.querySelector("[data-action='clear-seed']")?.addEventListener("click", () => {
    state.chatSeedDocument = null;
    render();
  });
  document.querySelectorAll("[data-action='chat-suggestion']").forEach((button) => {
    button.addEventListener("click", async () => {
      const query = button.dataset.query || "";
      if (!query) return;
      await runChatQuery(query);
    });
  });

  document.getElementById("document-search-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    state.search.query = document.getElementById("search-query-input")?.value || "";
    state.search.limit = Number(document.getElementById("search-limit-input")?.value || 8);
    state.search.docType = document.getElementById("search-doc-type")?.value || "";
    state.search.issuingBody = document.getElementById("search-issuing-body")?.value || "";
    state.search.lifecycleStatus = document.getElementById("search-lifecycle")?.value || "";
    state.search.sortBy = document.getElementById("search-sort")?.value || "relevance";
    state.search.activeTab = "search";
    await runDocumentSearch();
  });
  document.querySelector("[data-action='refresh-library']")?.addEventListener("click", () => loadLibraryBrowse());
  document.querySelectorAll("[data-action='set-doc-tab']").forEach((button) => {
    button.addEventListener("click", () => {
      state.search.activeTab = button.dataset.tab;
      render();
    });
  });
  document.querySelectorAll("[data-action='open-document']").forEach((button) => {
    button.addEventListener("click", () => openDocument(button.dataset.docId));
  });
  document.querySelectorAll("[data-action='seed-document']").forEach((button) => {
    button.addEventListener("click", () => {
      const item = findDocumentById(button.dataset.docId);
      if (item) seedDocumentForChat(item);
    });
  });
  document.querySelector("[data-action='seed-current-document']")?.addEventListener("click", () => {
    if (state.viewer.detail) seedDocumentForChat(state.viewer.detail);
  });
  document.querySelectorAll("[data-action='set-viewer-tab']").forEach((button) => {
    button.addEventListener("click", () => {
      state.viewer.activeTab = button.dataset.tab;
      render();
    });
  });
  document.getElementById("viewer-article-select")?.addEventListener("change", (event) => {
    state.viewer.selectedArticleIndex = Number(event.target.value) || 0;
    render();
  });

  document.getElementById("benchmark-report-select")?.addEventListener("change", (event) => {
    void loadBenchmarkReport(event.target.value);
  });
  document.querySelector("[data-action='refresh-benchmark']")?.addEventListener("click", () => loadBenchmarkReports());

  document.getElementById("admin-review-status")?.addEventListener("change", (event) => {
    state.admin.reviewStatus = event.target.value;
  });
  document.getElementById("admin-review-query")?.addEventListener("input", (event) => {
    state.admin.reviewQuery = event.target.value;
  });
  document.getElementById("admin-review-law-type")?.addEventListener("change", (event) => {
    state.admin.reviewLawType = event.target.value;
  });
  document.getElementById("admin-review-collection")?.addEventListener("change", (event) => {
    state.admin.reviewCollectionTitle = event.target.value;
  });
  document.querySelector("[data-action='refresh-review-queue']")?.addEventListener("click", () => loadReviewQueue());
  document.querySelectorAll("[data-action='publish-document']").forEach((button) => {
    button.addEventListener("click", () => updatePublication(button.dataset.docId, "published", "Published from HTML admin"));
  });
  document.querySelectorAll("[data-action='reject-document']").forEach((button) => {
    button.addEventListener("click", () => updatePublication(button.dataset.docId, "rejected", "Rejected from HTML admin"));
  });

  document.getElementById("admin-file-input")?.addEventListener("change", (event) => {
    state.admin.selectedFile = event.target.files?.[0] || null;
  });
  document.getElementById("admin-preview-law-type")?.addEventListener("change", (event) => {
    state.admin.previewLawType = event.target.value;
  });
  document.querySelector("[data-action='preview-upload']")?.addEventListener("click", () => previewUpload());
  document.querySelector("[data-action='clear-preview']")?.addEventListener("click", () => {
    state.admin.preview = null;
    state.admin.previewMetadata = null;
    state.admin.selectedFile = null;
    render();
  });
  document.querySelector("[data-action='ingest-previewed-document']")?.addEventListener("click", () => {
    syncPreviewMetadataFromInputs();
    void uploadPreviewedDocument();
  });

  document.querySelector("[data-action='submit-lifecycle']")?.addEventListener("click", () => {
    syncLifecycleFormFromInputs();
    void updateLifecycle();
  });
  document.querySelector("[data-action='submit-publication']")?.addEventListener("click", () => {
    state.admin.publicationForm.docId = document.getElementById("publication-doc-id")?.value || "";
    state.admin.publicationForm.publicationStatus = document.getElementById("publication-status")?.value || "review_pending";
    state.admin.publicationForm.publicationNote = document.getElementById("publication-note")?.value || "";
    void updatePublication(
      state.admin.publicationForm.docId,
      state.admin.publicationForm.publicationStatus,
      state.admin.publicationForm.publicationNote
    );
  });
  document.querySelector("[data-action='lookup-task']")?.addEventListener("click", () => {
    state.admin.taskLookupId = document.getElementById("task-lookup-id")?.value || "";
    void lookupTask(state.admin.taskLookupId);
  });
  document.querySelector("[data-action='lookup-document']")?.addEventListener("click", () => {
    state.admin.docLookupId = document.getElementById("doc-lookup-id")?.value || "";
    void lookupDocument(state.admin.docLookupId);
  });
}

function syncPreviewMetadataFromInputs() {
  if (!state.admin.previewMetadata) return;
  const ids = {
    title: "preview-title",
    official_code: "preview-official-code",
    doc_role: "preview-doc-role",
    doc_type: "preview-doc-type",
    issuing_body: "preview-issuing-body",
    issued_date: "preview-issued-date",
    collection_title: "preview-collection-title",
    legal_domain: "preview-legal-domain",
    collection_key: "preview-collection-key",
    lifecycle_status: "preview-lifecycle-status",
    effective_date: "preview-effective-date",
    expiry_date: "preview-expiry-date",
    replaced_by_doc_id: "preview-replaced-by",
    replaces_doc_ids: "preview-replaces",
    version_group: "preview-version-group",
  };
  Object.entries(ids).forEach(([key, elementId]) => {
    state.admin.previewMetadata[key] = document.getElementById(elementId)?.value || "";
  });
}

function syncLifecycleFormFromInputs() {
  state.admin.lifecycleForm = {
    docId: document.getElementById("lifecycle-doc-id")?.value || "",
    lifecycleStatus: document.getElementById("lifecycle-status")?.value || "",
    effectiveDate: document.getElementById("lifecycle-effective")?.value || "",
    expiryDate: document.getElementById("lifecycle-expiry")?.value || "",
    replacedByDocId: document.getElementById("lifecycle-replaced-by")?.value || "",
    replacesDocIds: document.getElementById("lifecycle-replaces")?.value || "",
    versionGroup: document.getElementById("lifecycle-version-group")?.value || "",
    updateReason: document.getElementById("lifecycle-reason")?.value || "",
  };
}

function findDocumentById(docId) {
  const resultHit = state.search.resultsPayload?.results?.find((item) => item.doc_id === docId);
  if (resultHit) return resultHit;
  for (const collection of state.search.libraryPayload?.collections || []) {
    for (const section of collection.sections || []) {
      const item = (section.items || []).find((entry) => entry.doc_id === docId);
      if (item) return item;
    }
  }
  if (state.viewer.detail?.doc_id === docId) return state.viewer.detail;
  return { doc_id: docId, title: docId, official_code: "", collection_title: TVPL_DEMO_COLLECTION_TITLE };
}

async function bootstrap() {
  try {
    if (!Object.hasOwn(ROOT_PAGES, location.hash.replace("#", "") || DEFAULT_PAGE)) {
      location.hash = DEFAULT_PAGE;
    }
    render();
    await Promise.all([
      fetchRootAndHealth(),
      fetchAuthStatus(),
      loadChatSessions(),
      loadSearchFilterOptions(),
      runDocumentSearch(),
      loadLibraryBrowse(),
    ]);
    if (state.page === "admin") {
      await loadReviewQueue();
    }
  } catch (error) {
    console.error(error);
    showFatalError(error?.message || "Lỗi khởi động giao diện.");
  }
}

window.addEventListener("hashchange", () => {
  const hashPage = location.hash.replace("#", "") || DEFAULT_PAGE;
  if (!Object.hasOwn(ROOT_PAGES, hashPage)) {
    location.hash = DEFAULT_PAGE;
    return;
  }
  if (hashPage !== state.page) {
    if (hashPage === "chat") {
      state.pendingChatQuery = "";
    }
    state.page = hashPage;
    render();
  }
});

window.addEventListener("error", (event) => {
  showFatalError(event.message || "Frontend gặp lỗi JavaScript.");
});

window.addEventListener("unhandledrejection", (event) => {
  const reason = event.reason;
  const message =
    typeof reason === "string"
      ? reason
      : reason?.message || "Frontend gặp lỗi Promise chưa được xử lý.";
  showFatalError(message);
});

bootstrap();
