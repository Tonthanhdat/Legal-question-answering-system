# FILE MAP — backend_api/routers/chat.py
#
# Vai trò: lưu lịch sử hội thoại, không thực hiện retrieval hay sinh câu trả lời.
# Câu trả lời RAG được tạo ở `/rag/query`; router này chỉ nhận response đã tạo và
# lưu turn để frontend tải lại.
#
# Endpoint:
# - GET `/chat/sessions`: liệt kê session theo `client_id`, query và limit.
# - POST `/chat/sessions`: tạo session mới với UUID, title, backend_mode.
# - GET `/chat/sessions/{id}`: lấy summary và toàn bộ turns của đúng client.
# - POST `/chat/sessions/{id}/turns`: append query/response/request_payload và
#   tăng `turn_count`/`updated_at`.
# - PATCH session: đổi title.
# - DELETE session: archive/xóa theo implementation và client ownership.
#
# Trạng thái session cần theo dõi: created -> active (có turn) -> renamed hoặc
# archived; `turn_count` là số turn đã lưu, không phải số lần gọi RAG.

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend_api.dependencies import get_mongo_handler
from backend_api.schemas import (
    ChatSessionCreateRequest,
    ChatSessionCreateResponse,
    ChatSessionDetailResponse,
    ChatSessionSummaryResponse,
    ChatSessionUpdateRequest,
    ChatTurnCreateRequest,
    ChatTurnResponse,
)


router = APIRouter(prefix="/chat", tags=["chat"])


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _session_summary(document: dict) -> ChatSessionSummaryResponse:
    return ChatSessionSummaryResponse(
        session_id=str(document["session_id"]),
        client_id=str(document["client_id"]),
        title=str(document.get("title") or "Hoi thoai moi"),
        backend_mode=document.get("backend_mode"),
        created_at=str(document.get("created_at") or ""),
        updated_at=str(document.get("updated_at") or ""),
        turn_count=int(document.get("turn_count") or 0),
    )


def _turn_payload(document: dict) -> ChatTurnResponse:
    return ChatTurnResponse(
        turn_id=str(document["turn_id"]),
        query=str(document.get("query") or ""),
        response=dict(document.get("response") or {}),
        backend_mode=document.get("backend_mode"),
        request_payload=dict(document.get("request_payload") or {}),
        created_at=str(document.get("created_at") or ""),
    )


@router.get("/sessions", response_model=list[ChatSessionSummaryResponse])
def list_chat_sessions(
    client_id: str = Query(..., min_length=1),
    q: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    mongo_handler=Depends(get_mongo_handler),
):
    filters: list[dict[str, object]] = [
        {"client_id": client_id},
        {"archived_at": {"$exists": False}},
    ]
    normalized_query = " ".join(str(q or "").split()).strip()
    if normalized_query:
        filters.append({"title": {"$regex": normalized_query, "$options": "i"}})

    cursor = (
        mongo_handler.chat_session_collection.find({"$and": filters}, {"_id": 0})
        .sort("updated_at", -1)
        .limit(limit)
    )
    return [_session_summary(item) for item in cursor]


@router.post("/sessions", response_model=ChatSessionCreateResponse, status_code=status.HTTP_201_CREATED)
def create_chat_session(payload: ChatSessionCreateRequest, mongo_handler=Depends(get_mongo_handler)):
    now = _utc_now_iso()
    title = (payload.title or "").strip() or "Hoi thoai moi"
    session_doc = {
        "session_id": uuid4().hex,
        "client_id": payload.client_id.strip(),
        "title": title,
        "backend_mode": payload.backend_mode,
        "created_at": now,
        "updated_at": now,
        "turn_count": 0,
    }
    mongo_handler.chat_session_collection.insert_one(session_doc)
    return ChatSessionCreateResponse(session=_session_summary(session_doc))


@router.get("/sessions/{session_id}", response_model=ChatSessionDetailResponse)
def get_chat_session(session_id: str, client_id: str = Query(..., min_length=1), mongo_handler=Depends(get_mongo_handler)):
    session_doc = mongo_handler.chat_session_collection.find_one(
        {"session_id": session_id, "client_id": client_id, "archived_at": {"$exists": False}},
        {"_id": 0},
    )
    if not session_doc:
        raise HTTPException(status_code=404, detail=f"Chat session not found: {session_id}")

    turns = list(
        mongo_handler.chat_turn_collection.find(
            {"session_id": session_id, "client_id": client_id},
            {"_id": 0},
        ).sort("created_at", 1)
    )
    summary = _session_summary(session_doc)
    return ChatSessionDetailResponse(**summary.model_dump(), turns=[_turn_payload(turn) for turn in turns])


@router.post("/sessions/{session_id}/turns", response_model=ChatTurnResponse, status_code=status.HTTP_201_CREATED)
def append_chat_turn(session_id: str, payload: ChatTurnCreateRequest, mongo_handler=Depends(get_mongo_handler)):
    session_doc = mongo_handler.chat_session_collection.find_one(
        {"session_id": session_id, "client_id": payload.client_id.strip(), "archived_at": {"$exists": False}},
        {"_id": 0},
    )
    if not session_doc:
        raise HTTPException(status_code=404, detail=f"Chat session not found: {session_id}")

    now = _utc_now_iso()
    turn_doc = {
        "turn_id": uuid4().hex,
        "session_id": session_id,
        "client_id": payload.client_id.strip(),
        "query": payload.query,
        "response": payload.response,
        "request_payload": payload.request_payload,
        "backend_mode": payload.backend_mode,
        "created_at": now,
    }
    mongo_handler.chat_turn_collection.insert_one(turn_doc)
    mongo_handler.chat_session_collection.update_one(
        {"session_id": session_id},
        {
            "$set": {
                "updated_at": now,
                "backend_mode": payload.backend_mode or session_doc.get("backend_mode"),
                "title": session_doc.get("title") or payload.query[:80],
            },
            "$inc": {"turn_count": 1},
        },
        upsert=False,
    )
    return _turn_payload(turn_doc)


@router.patch("/sessions/{session_id}", response_model=ChatSessionSummaryResponse)
def rename_chat_session(
    session_id: str,
    payload: ChatSessionUpdateRequest,
    client_id: str = Query(..., min_length=1),
    mongo_handler=Depends(get_mongo_handler),
):
    title = " ".join(payload.title.split()).strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title must not be empty.")

    now = _utc_now_iso()
    result = mongo_handler.chat_session_collection.update_one(
        {"session_id": session_id, "client_id": client_id, "archived_at": {"$exists": False}},
        {"$set": {"title": title[:120], "updated_at": now}},
        upsert=False,
    )
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail=f"Chat session not found: {session_id}")

    session_doc = mongo_handler.chat_session_collection.find_one(
        {"session_id": session_id, "client_id": client_id},
        {"_id": 0},
    )
    if not session_doc:
        raise HTTPException(status_code=404, detail=f"Chat session not found: {session_id}")
    return _session_summary(session_doc)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def archive_chat_session(
    session_id: str,
    client_id: str = Query(..., min_length=1),
    mongo_handler=Depends(get_mongo_handler),
):
    now = _utc_now_iso()
    result = mongo_handler.chat_session_collection.update_one(
        {"session_id": session_id, "client_id": client_id, "archived_at": {"$exists": False}},
        {"$set": {"archived_at": now, "updated_at": now}},
        upsert=False,
    )
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail=f"Chat session not found: {session_id}")
    mongo_handler.chat_turn_collection.update_many(
        {"session_id": session_id, "client_id": client_id},
        {"$set": {"archived_at": now}},
    )
