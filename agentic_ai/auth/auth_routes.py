"""Auth API routes: register, login, refresh, IdP exchange, usage."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .auth_service import (
    auth_enabled,
    bearer_from_request,
    build_usage_dashboard,
    exchange_idp_token,
    log_request_usage,
    login_local,
    logout,
    refresh_tokens,
    register_local,
    resolve_current_user,
    user_public,
)
from .auth_store import UserRow

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=8, max_length=128)
    display_name: Optional[str] = Field(None, max_length=200)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh: str = Field(..., min_length=10)


class IdPExchangeRequest(BaseModel):
    provider: str = Field(..., description="entra_work | entra_external")
    id_token: str = Field(..., min_length=20)


class LogoutRequest(BaseModel):
    refresh: str = Field(..., min_length=10)


def _current_user_dep(request: Request) -> UserRow:
    return resolve_current_user(request)


@router.post("/register")
async def auth_register(body: RegisterRequest) -> Dict[str, Any]:
    if not auth_enabled():
        raise HTTPException(status_code=503, detail="Registration is disabled.")
    return register_local(body.email, body.password, body.display_name)


@router.post("/token/login")
async def auth_login(body: LoginRequest) -> Dict[str, Any]:
    return login_local(body.email, body.password)


@router.post("/token/exchange")
async def auth_exchange(body: IdPExchangeRequest) -> Dict[str, Any]:
    return exchange_idp_token(body.provider, body.id_token)


@router.post("/token/refresh")
async def auth_refresh(body: RefreshRequest) -> Dict[str, Any]:
    return refresh_tokens(body.refresh)


@router.post("/logout")
async def auth_logout(request: Request, body: LogoutRequest) -> Dict[str, str]:
    logout(body.refresh, access=bearer_from_request(request))
    return {"status": "ok"}


@router.get("/me")
async def auth_me(user: UserRow = Depends(_current_user_dep)) -> Dict[str, Any]:
    return user_public(user)


@router.get("/usage/dashboard")
async def auth_usage_dashboard(
    user: UserRow = Depends(_current_user_dep),
    range: str = Query("7d", alias="range"),
) -> Dict[str, Any]:
    """Billing-style token usage for the signed-in user."""
    return build_usage_dashboard(range, user_id=user.id)
