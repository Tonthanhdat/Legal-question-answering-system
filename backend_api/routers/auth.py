from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status

from backend_api.dependencies import (
    AuthenticatedUser,
    get_backend_settings,
    get_mongo_handler,
    get_optional_current_user,
    require_authenticated_user,
)
from backend_api.schemas import (
    AuthLoginRequest,
    AuthSessionResponse,
    AuthSessionStatusResponse,
    AuthUserResponse,
)


router = APIRouter(prefix="/auth", tags=["auth"])


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _user_response(user: AuthenticatedUser) -> AuthUserResponse:
    return AuthUserResponse(
        username=user.username,
        role=user.role,
        display_name=user.display_name,
        auth_mode=user.auth_mode,
    )


@router.get("/session", response_model=AuthSessionStatusResponse)
def get_auth_session_status(
    user: AuthenticatedUser | None = Depends(get_optional_current_user),
):
    settings = get_backend_settings()
    expose_user = user if user and user.auth_mode != "open" else None
    return AuthSessionStatusResponse(
        authenticated=expose_user is not None,
        auth_enabled=settings.auth_enabled,
        user=_user_response(expose_user) if expose_user else None,
        expires_at=expose_user.expires_at if expose_user else None,
    )


@router.post("/login", response_model=AuthSessionResponse)
def login(payload: AuthLoginRequest, mongo_handler=Depends(get_mongo_handler)):
    settings = get_backend_settings()
    if not settings.auth_enabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Auth login is not configured for this deployment.",
        )

    username = payload.username.strip()
    password = payload.password
    matched_user = next(
        (
            user
            for user in settings.auth_users
            if user.username == username and user.password == password
        ),
        None,
    )
    if matched_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    now = _utc_now()
    expires_at = now + timedelta(hours=settings.auth_session_ttl_hours)
    session_token = uuid4().hex
    mongo_handler.auth_session_collection.insert_one(
        {
            "session_id": uuid4().hex,
            "session_token": session_token,
            "username": matched_user.username,
            "role": matched_user.role,
            "display_name": matched_user.display_name,
            "created_at": now.isoformat(),
            "last_used_at": now.isoformat(),
            "expires_at": expires_at.isoformat(),
        }
    )

    user = AuthenticatedUser(
        username=matched_user.username,
        role=matched_user.role,
        display_name=matched_user.display_name,
        auth_mode="session",
        expires_at=expires_at.isoformat(),
    )
    return AuthSessionResponse(
        session_token=session_token,
        expires_at=expires_at.isoformat(),
        user=_user_response(user),
    )


@router.post("/logout", response_model=AuthSessionStatusResponse)
def logout(
    user: AuthenticatedUser = Depends(require_authenticated_user),
    mongo_handler=Depends(get_mongo_handler),
):
    if user.auth_mode == "session":
        mongo_handler.auth_session_collection.update_many(
            {
                "username": user.username,
                "revoked_at": {"$exists": False},
            },
            {
                "$set": {
                    "revoked_at": _utc_now().isoformat(),
                    "revoked_reason": "user_logout",
                }
            },
        )
    settings = get_backend_settings()
    return AuthSessionStatusResponse(
        authenticated=False,
        auth_enabled=settings.auth_enabled,
        user=None,
        expires_at=None,
    )
