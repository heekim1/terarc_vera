"""Admin API: superuser-only CRUD for users and usage events."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from auth.auth_service import (
    _hash_password,
    build_usage_dashboard,
    group_public,
    issue_access_token_admin,
    login_local,
    resolve_ingest_curator,
    resolve_superuser,
    user_public_admin,
)
from auth.auth_store import (
    UserRow,
    count_access_tokens,
    count_active_users,
    count_groups,
    count_refresh_tokens,
    count_token_usage_records,
    count_usage_events,
    count_users,
    create_group,
    create_local_user,
    delete_group,
    delete_usage_event,
    delete_user,
    get_group_by_id,
    get_user_by_email,
    get_user_by_id,
    list_access_tokens,
    list_groups,
    list_refresh_tokens,
    list_usage_events,
    list_users,
    revoke_access_token,
    revoke_all_user_access_tokens,
    revoke_all_user_refresh_tokens,
    revoke_refresh_token,
    set_user_groups,
    set_group_corpus_scopes,
    update_group,
    update_user_admin,
    usage_totals_by_user,
)

router = APIRouter(prefix="/admin/api", tags=["admin"])


class AdminLoginRequest(BaseModel):
    email: str
    password: str


class AdminUserCreate(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=8, max_length=128)
    display_name: Optional[str] = Field(None, max_length=200)
    is_superuser: bool = False
    is_curator: bool = False
    is_active: bool = True
    group_ids: Optional[List[str]] = None


class AdminUserUpdate(BaseModel):
    email: Optional[str] = Field(None, min_length=3, max_length=320)
    display_name: Optional[str] = Field(None, max_length=200)
    password: Optional[str] = Field(None, min_length=8, max_length=128)
    is_superuser: Optional[bool] = None
    is_curator: Optional[bool] = None
    is_active: Optional[bool] = None
    group_ids: Optional[List[str]] = None


class AdminGroupCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    display_name: Optional[str] = Field(None, max_length=200)
    description: Optional[str] = Field(None, max_length=2000)


class AdminGroupUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=64)
    display_name: Optional[str] = Field(None, max_length=200)
    description: Optional[str] = Field(None, max_length=2000)


class AdminUserGroupsUpdate(BaseModel):
    group_ids: List[str] = Field(default_factory=list)


class AdminGroupScopesUpdate(BaseModel):
    """Replace corpus ACL scopes for a group (resource_type required; category optional)."""

    scopes: List[Dict[str, Any]] = Field(default_factory=list)


class AdminAccessTokenCreate(BaseModel):
    expires_in_minutes: int = Field(60, ge=1, le=60 * 24 * 365)
    label: Optional[str] = Field(None, max_length=120)


def _superuser_dep(request: Request) -> UserRow:
    return resolve_superuser(request)


def _ingest_curator_dep(request: Request) -> UserRow:
    return resolve_ingest_curator(request)


@router.post("/login")
async def admin_login(body: AdminLoginRequest) -> Dict[str, Any]:
    """Login; returns tokens for superuser or curator accounts."""
    pair = login_local(body.email, body.password)
    user = get_user_by_id(str(pair["user"]["id"]))
    if not user or not (user.is_superuser or user.is_curator):
        raise HTTPException(status_code=403, detail="This account is not an administrator or curator.")
    pair["user"] = user_public_admin(user)
    return pair


@router.get("/me")
async def admin_me(user: UserRow = Depends(_superuser_dep)) -> Dict[str, Any]:
    return user_public_admin(user)


@router.get("/stats")
async def admin_stats(user: UserRow = Depends(_superuser_dep)) -> Dict[str, Any]:
    from system_capacity import system_capacity_report

    return {
        "total_users": count_users(),
        "active_users": count_active_users(),
        "active_access_tokens": count_access_tokens(active_only=True),
        "active_refresh_tokens": count_refresh_tokens(active_only=True),
        "total_usage_events": count_usage_events(),
        "total_billed_requests": count_token_usage_records(),
        "capacity": system_capacity_report(),
    }


def _token_status(expires_at: str, revoked_at: Optional[str]) -> str:
    if revoked_at:
        return "revoked"
    from datetime import datetime, timezone

    exp = datetime.strptime(expires_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) >= exp:
        return "expired"
    return "active"


def _enrich_access_token(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **row,
        "token_type": "access",
        "status": _token_status(str(row["expires_at"]), row.get("revoked_at")),
    }


def _enrich_refresh_token(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **row,
        "token_type": "refresh",
        "status": _token_status(str(row["expires_at"]), row.get("revoked_at")),
    }


@router.get("/users")
async def admin_list_users(
    user: UserRow = Depends(_superuser_dep),
    limit: int = Query(200, ge=1, le=500),
    offset: int = Query(0, ge=0),
    search: Optional[str] = Query(None, min_length=1, max_length=128),
) -> Dict[str, Any]:
    rows = list_users(limit=limit, offset=offset, search=search)
    return {
        "total": count_users(search=search),
        "items": [user_public_admin(u) for u in rows],
    }


@router.post("/users", status_code=201)
async def admin_create_user(
    body: AdminUserCreate,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    if get_user_by_email(body.email):
        raise HTTPException(status_code=400, detail="Email already registered.")
    try:
        created = create_local_user(
            body.email,
            _hash_password(body.password),
            body.display_name,
            is_superuser=body.is_superuser,
            is_curator=body.is_curator,
        )
        if body.is_active is False:
            update_user_admin(created.id, is_active=False)
            created = get_user_by_id(created.id) or created
        if body.group_ids is not None:
            set_user_groups(created.id, body.group_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return user_public_admin(created)


@router.get("/users/{user_id}")
async def admin_get_user(user_id: str, user: UserRow = Depends(_superuser_dep)) -> Dict[str, Any]:
    row = get_user_by_id(user_id)
    if not row:
        raise HTTPException(status_code=404, detail="User not found.")
    return user_public_admin(row)


@router.patch("/users/{user_id}")
async def admin_update_user(
    user_id: str,
    body: AdminUserUpdate,
    admin: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    if user_id == admin.id and body.is_superuser is False:
        raise HTTPException(status_code=400, detail="You cannot remove your own superuser flag.")
    if user_id == admin.id and body.is_curator is False and not admin.is_superuser:
        raise HTTPException(status_code=400, detail="You cannot remove your own curator flag.")
    if user_id == admin.id and body.is_active is False:
        raise HTTPException(status_code=400, detail="You cannot deactivate your own account.")
    ph = _hash_password(body.password) if body.password else None
    try:
        updated = update_user_admin(
            user_id,
            email=body.email,
            display_name=body.display_name,
            is_active=body.is_active,
            is_superuser=body.is_superuser,
            is_curator=body.is_curator,
            password_hash=ph,
        )
        if body.group_ids is not None:
            set_user_groups(user_id, body.group_ids)
            updated = get_user_by_id(user_id) or updated
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="User not found.")
    return user_public_admin(updated)


@router.put("/users/{user_id}/groups")
async def admin_set_user_groups(
    user_id: str,
    body: AdminUserGroupsUpdate,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    if not get_user_by_id(user_id):
        raise HTTPException(status_code=404, detail="User not found.")
    try:
        set_user_groups(user_id, body.group_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    row = get_user_by_id(user_id)
    assert row is not None
    return user_public_admin(row)


@router.get("/groups")
async def admin_list_groups(
    user: UserRow = Depends(_superuser_dep),
    limit: int = Query(200, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    rows = list_groups(limit=limit, offset=offset)
    return {
        "total": count_groups(),
        "items": [group_public(g) for g in rows],
    }


@router.post("/groups", status_code=201)
async def admin_create_group(
    body: AdminGroupCreate,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    try:
        created = create_group(body.name, body.display_name, body.description)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return group_public(created)


@router.get("/groups/{group_id}")
async def admin_get_group(group_id: str, user: UserRow = Depends(_superuser_dep)) -> Dict[str, Any]:
    row = get_group_by_id(group_id)
    if not row:
        raise HTTPException(status_code=404, detail="Group not found.")
    return group_public(row)


@router.patch("/groups/{group_id}")
async def admin_update_group(
    group_id: str,
    body: AdminGroupUpdate,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    try:
        updated = update_group(
            group_id,
            name=body.name,
            display_name=body.display_name,
            description=body.description if "description" in body.model_fields_set else ...,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Group not found.")
    return group_public(updated)


@router.delete("/groups/{group_id}")
async def admin_delete_group(group_id: str, user: UserRow = Depends(_superuser_dep)) -> Dict[str, str]:
    if not delete_group(group_id):
        raise HTTPException(status_code=404, detail="Group not found.")
    return {"status": "deleted", "group_id": group_id}


@router.put("/groups/{group_id}/corpus-scopes")
async def admin_set_group_corpus_scopes(
    group_id: str,
    body: AdminGroupScopesUpdate,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    row = get_group_by_id(group_id)
    if not row:
        raise HTTPException(status_code=404, detail="Group not found.")
    try:
        set_group_corpus_scopes(group_id, body.scopes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    refreshed = get_group_by_id(group_id)
    assert refreshed is not None
    return group_public(refreshed)


@router.get("/corpus-scope-options")
async def admin_corpus_scope_options(user: UserRow = Depends(_superuser_dep)) -> Dict[str, Any]:
    from corpus.corpus_acl import list_scopeable_resource_types, public_builtin_scopes

    builtins = [s.resource_type for s in public_builtin_scopes()]
    builtin_set = set(builtins)
    # Admins grant *additional* private types; builtins are always public.
    extras = [rt for rt in list_scopeable_resource_types() if rt not in builtin_set]
    return {"resource_types": extras, "public_builtins": builtins}


@router.delete("/users/{user_id}")
async def admin_delete_user(user_id: str, admin: UserRow = Depends(_superuser_dep)) -> Dict[str, str]:
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="You cannot delete your own account.")
    if not delete_user(user_id):
        raise HTTPException(status_code=404, detail="User not found.")
    return {"status": "deleted", "user_id": user_id}


@router.get("/usage/dashboard")
async def admin_usage_dashboard(
    user: UserRow = Depends(_superuser_dep),
    range: str = Query("7d", alias="range"),
    user_id: Optional[str] = Query(None),
    by_user_limit: int = Query(15, ge=1, le=100),
    by_user_offset: int = Query(0, ge=0),
    by_user_models_limit: int = Query(15, ge=1, le=100),
    by_user_models_offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    if user_id and not get_user_by_id(user_id):
        raise HTTPException(status_code=404, detail="User not found.")
    return build_usage_dashboard(
        range,
        user_id=user_id,
        include_by_user=user_id is None,
        by_user_limit=by_user_limit,
        by_user_offset=by_user_offset,
        by_user_models_limit=by_user_models_limit,
        by_user_models_offset=by_user_models_offset,
    )


@router.post("/usage/backfill")
async def admin_backfill_usage(
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    """Import token usage from saved chat room history (idempotent)."""
    import os

    from usage.token_usage_backfill import backfill_token_usage_from_chat_rooms

    chat_root = os.getenv("CHAT_ROOMS_ROOT") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "chat_rooms"
    )
    stats = backfill_token_usage_from_chat_rooms(chat_root)
    return {"status": "ok", **stats}


@router.get("/usage/events")
async def admin_list_usage(
    user: UserRow = Depends(_superuser_dep),
    user_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    items = list_usage_events(user_id=user_id, limit=limit, offset=offset)
    return {
        "total": count_usage_events(user_id),
        "items": items,
    }


@router.get("/usage/summary")
async def admin_usage_summary(
    user: UserRow = Depends(_superuser_dep),
    limit: int = Query(100, ge=1, le=500),
) -> Dict[str, Any]:
    return {"items": usage_totals_by_user(limit=limit)}


@router.delete("/usage/events/{event_id}")
async def admin_delete_usage(
    event_id: int,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, str]:
    if not delete_usage_event(event_id):
        raise HTTPException(status_code=404, detail="Usage event not found.")
    return {"status": "deleted", "event_id": str(event_id)}


@router.get("/users/{user_id}/tokens")
async def admin_list_user_tokens(
    user_id: str,
    user: UserRow = Depends(_superuser_dep),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    if not get_user_by_id(user_id):
        raise HTTPException(status_code=404, detail="User not found.")
    access = [_enrich_access_token(r) for r in list_access_tokens(user_id=user_id, limit=limit, offset=offset)]
    refresh = [_enrich_refresh_token(r) for r in list_refresh_tokens(user_id=user_id, limit=limit, offset=offset)]
    return {
        "access_total": count_access_tokens(user_id=user_id),
        "refresh_total": count_refresh_tokens(user_id=user_id),
        "access_tokens": access,
        "refresh_tokens": refresh,
    }


@router.post("/users/{user_id}/tokens", status_code=201)
async def admin_issue_access_token(
    user_id: str,
    body: AdminAccessTokenCreate,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    return issue_access_token_admin(
        user_id,
        expires_minutes=body.expires_in_minutes,
        label=body.label,
    )


@router.delete("/access-tokens/{jti}")
async def admin_revoke_access_token(
    jti: str,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, str]:
    if not revoke_access_token(jti):
        raise HTTPException(status_code=404, detail="Access token not found or already revoked.")
    return {"status": "revoked", "jti": jti}


@router.post("/users/{user_id}/tokens/revoke-all")
async def admin_revoke_all_user_tokens(
    user_id: str,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    if not get_user_by_id(user_id):
        raise HTTPException(status_code=404, detail="User not found.")
    access_count = revoke_all_user_access_tokens(user_id)
    refresh_count = revoke_all_user_refresh_tokens(user_id)
    return {
        "status": "revoked",
        "user_id": user_id,
        "access_tokens_revoked": access_count,
        "refresh_tokens_revoked": refresh_count,
    }


@router.delete("/refresh-tokens/{token_id}")
async def admin_revoke_refresh_token(
    token_id: str,
    user: UserRow = Depends(_superuser_dep),
) -> Dict[str, str]:
    from auth.auth_store import get_refresh_row

    if not get_refresh_row(token_id):
        raise HTTPException(status_code=404, detail="Refresh token not found.")
    revoke_refresh_token(token_id)
    return {"status": "revoked", "token_id": token_id}
