"""JWT access/refresh tokens (Djoser-style) and auth orchestration."""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

import bcrypt
import jwt
from fastapi import HTTPException, Request

from .auth_idp import claims_to_profile, validate_entra_external_id_token, validate_entra_work_id_token
from .auth_store import (
    UserRow,
    auth_db_path,
    create_local_user,
    get_password_hash,
    get_user_by_email,
    get_user_by_id,
    init_auth_db,
    is_access_token_active,
    list_group_names_for_user,
    list_groups_for_user,
    record_usage,
    record_token_usage,
    revoke_access_token,
    revoke_all_user_access_tokens,
    revoke_all_user_refresh_tokens,
    revoke_refresh_token,
    store_access_token,
    store_refresh_token,
    touch_user,
    upsert_idp_user,
    usage_dashboard_data,
    usage_summary_for_user,
)
from usage.usage_ranges import resolve_usage_range

logger = logging.getLogger("vera.auth")

JWT_ALG = "HS256"


def auth_enabled() -> bool:
    return (os.getenv("AUTH_ENABLED") or "true").strip().lower() in ("1", "true", "yes", "on")


def _jwt_secret_raw() -> str:
    return (os.getenv("JWT_SECRET_KEY") or os.getenv("AUTH_JWT_SECRET") or "").strip()


def auth_required() -> bool:
    return auth_enabled() and bool(_jwt_secret_raw())


def _jwt_secret() -> str:
    secret = _jwt_secret_raw()
    if not secret:
        if auth_enabled():
            raise HTTPException(
                status_code=503,
                detail="AUTH is enabled but JWT_SECRET_KEY is not set on the server.",
            )
        return ""
    return secret


def _access_minutes() -> int:
    return int(os.getenv("JWT_ACCESS_MINUTES", "60"))


def _refresh_days() -> int:
    return int(os.getenv("JWT_REFRESH_DAYS", "7"))


def _hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def _hash_refresh(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _issue_access_token(
    user: UserRow,
    *,
    expires_minutes: Optional[int] = None,
    label: Optional[str] = None,
) -> Tuple[str, str, datetime]:
    """Returns (jwt, jti, expires_at)."""
    secret = _jwt_secret()
    now = datetime.now(timezone.utc)
    minutes = expires_minutes if expires_minutes is not None else _access_minutes()
    if minutes < 1:
        raise HTTPException(status_code=400, detail="expires_in_minutes must be at least 1.")
    access_exp = now + timedelta(minutes=minutes)
    jti = str(uuid.uuid4())
    access = jwt.encode(
        {
            "sub": user.id,
            "email": user.email,
            "type": "access",
            "jti": jti,
            "exp": int(access_exp.timestamp()),
            "iat": int(now.timestamp()),
        },
        secret,
        algorithm=JWT_ALG,
    )
    if isinstance(access, bytes):
        access = access.decode("utf-8")
    store_access_token(
        jti,
        user.id,
        access_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        label=label,
    )
    return access, jti, access_exp


def _token_pair(
    user: UserRow,
    *,
    access_expires_minutes: Optional[int] = None,
    access_label: Optional[str] = None,
) -> Dict[str, Any]:
    # One concurrent session per user: a new login/refresh replaces all prior tokens.
    revoke_all_user_access_tokens(user.id)
    revoke_all_user_refresh_tokens(user.id)

    access, _jti, access_exp = _issue_access_token(
        user,
        expires_minutes=access_expires_minutes,
        label=access_label,
    )
    now = datetime.now(timezone.utc)
    refresh_raw = secrets.token_urlsafe(48)
    refresh_id = str(uuid.uuid4())
    refresh_exp = now + timedelta(days=_refresh_days())
    store_refresh_token(
        refresh_id,
        user.id,
        _hash_refresh(refresh_raw),
        refresh_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    touch_user(user.id)
    return {
        "access": access,
        "refresh": f"{refresh_id}.{refresh_raw}",
        "token_type": "Bearer",
        "expires_in": int((access_exp - now).total_seconds()),
        "access_expires_at": access_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user": user_public(user),
    }


def issue_access_token_admin(
    user_id: str,
    *,
    expires_minutes: int,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    if not user.is_active:
        raise HTTPException(status_code=400, detail="User account is disabled.")
    access, jti, access_exp = _issue_access_token(
        user,
        expires_minutes=expires_minutes,
        label=label,
    )
    touch_user(user.id)
    return {
        "jti": jti,
        "access": access,
        "token_type": "Bearer",
        "expires_at": access_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_in": expires_minutes * 60,
        "user_id": user.id,
        "label": label,
    }


def user_public(user: UserRow) -> Dict[str, Any]:
    return {
        "id": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "auth_provider": user.auth_provider,
        "groups": list_group_names_for_user(user.id),
    }


def user_public_admin(user: UserRow) -> Dict[str, Any]:
    groups = list_groups_for_user(user.id)
    return {
        **user_public(user),
        "is_active": user.is_active,
        "is_superuser": user.is_superuser,
        "is_curator": user.is_curator,
        "created_at": user.created_at,
        "last_seen_at": user.last_seen_at,
        "group_ids": [g.id for g in groups],
        "group_details": [
            {
                "id": g.id,
                "name": g.name,
                "display_name": g.display_name,
            }
            for g in groups
        ],
    }


def group_public(group) -> Dict[str, Any]:
    from .auth_store import list_group_corpus_scopes

    return {
        "id": group.id,
        "name": group.name,
        "display_name": group.display_name,
        "description": group.description,
        "created_at": group.created_at,
        "member_count": getattr(group, "member_count", 0) or 0,
        "corpus_scopes": list_group_corpus_scopes(group.id),
    }


def resolve_superuser(request: Request) -> UserRow:
    user = resolve_current_user(request)
    if not user.is_superuser:
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return user


def resolve_ingest_curator(request: Request) -> UserRow:
    """Superusers and curators may use corpus ingest admin APIs."""
    user = resolve_current_user(request)
    if not (user.is_superuser or user.is_curator):
        raise HTTPException(status_code=403, detail="Ingest administrator access required.")
    return user


def register_local(email: str, password: str, display_name: Optional[str]) -> Dict[str, Any]:
    if len(password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")
    try:
        user = create_local_user(email, _hash_password(password), display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _token_pair(user)


def login_local(email: str, password: str) -> Dict[str, Any]:
    user = get_user_by_email(email)
    if not user or user.auth_provider != "local":
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is disabled.")
    ph = get_password_hash(user.id)
    if not ph or not verify_password(password, ph):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return _token_pair(user)


def exchange_idp_token(provider: str, id_token: str) -> Dict[str, Any]:
    provider = (provider or "").strip().lower()
    if provider in ("entra_work", "work", "microsoft_work"):
        claims = validate_entra_work_id_token(id_token)
        auth_provider = "entra_work"
    elif provider in ("entra_external", "b2c", "external"):
        claims = validate_entra_external_id_token(id_token)
        auth_provider = "entra_external"
    else:
        raise HTTPException(status_code=400, detail="provider must be entra_work or entra_external.")

    prof = claims_to_profile(claims)
    if not prof["idp_subject"] or not prof["idp_issuer"]:
        raise HTTPException(status_code=401, detail="Token missing subject or issuer.")

    user = upsert_idp_user(
        auth_provider=auth_provider,
        issuer=prof["idp_issuer"] or "",
        subject=prof["idp_subject"] or "",
        email=prof["email"],
        display_name=prof["display_name"],
    )
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is disabled.")
    return _token_pair(user)


def refresh_tokens(refresh: str) -> Dict[str, Any]:
    parts = (refresh or "").strip().split(".", 1)
    if len(parts) != 2:
        raise HTTPException(status_code=401, detail="Invalid refresh token format.")
    token_id, raw = parts[0], parts[1]
    from .auth_store import get_refresh_row  # local import

    row = get_refresh_row(token_id)
    if not row:
        raise HTTPException(status_code=401, detail="Invalid refresh token.")
    if row["revoked_at"]:
        raise HTTPException(status_code=401, detail="Refresh token revoked.")
    exp = datetime.strptime(str(row["expires_at"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) >= exp:
        raise HTTPException(status_code=401, detail="Refresh token expired.")
    if row["token_hash"] != _hash_refresh(raw):
        raise HTTPException(status_code=401, detail="Invalid refresh token.")

    user = get_user_by_id(str(row["user_id"]))
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive.")

    revoke_refresh_token(token_id)
    return _token_pair(user)


def logout(refresh: str, access: Optional[str] = None) -> None:
    parts = (refresh or "").strip().split(".", 1)
    if len(parts) == 2:
        revoke_refresh_token(parts[0])
    if access:
        try:
            payload = jwt.decode(
                access,
                _jwt_secret(),
                algorithms=[JWT_ALG],
                options={"require": ["sub"], "verify_exp": False},
            )
        except jwt.exceptions.PyJWTError:
            return
        if payload.get("type") == "access" and payload.get("jti"):
            revoke_access_token(str(payload["jti"]))


def decode_access_token(token: str) -> Dict[str, Any]:
    secret = _jwt_secret()
    if not secret:
        raise HTTPException(status_code=503, detail="JWT not configured.")
    try:
        payload = jwt.decode(token, secret, algorithms=[JWT_ALG], options={"require": ["exp", "sub"]})
    except jwt.exceptions.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired access token.") from exc
    if payload.get("type") != "access":
        raise HTTPException(status_code=401, detail="Invalid token type.")
    jti = payload.get("jti")
    if jti and not is_access_token_active(str(jti)):
        raise HTTPException(
            status_code=401,
            detail="Session ended. This account is signed in elsewhere or was logged out.",
        )
    return payload


def bearer_from_request(request: Request) -> Optional[str]:
    raw = (request.headers.get("authorization") or "").strip()
    if raw.lower().startswith("bearer "):
        return raw[7:].strip()
    # Browser <a href> downloads cannot send Authorization; allow query token on /source-file only.
    path = (request.url.path or "").rstrip("/")
    if path.endswith("/source-file") or path == "source-file":
        q = (request.query_params.get("access_token") or "").strip()
        if q:
            return q
    return None


def resolve_current_user(request: Request) -> UserRow:
    token = bearer_from_request(request)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")
    payload = decode_access_token(token)
    user = get_user_by_id(str(payload.get("sub", "")))
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive.")
    touch_user(user.id)
    return user


def resolve_user_id_optional(request: Request, query_user_id: Optional[str] = None) -> str:
    """When auth is enabled, user id comes from JWT only; otherwise legacy query param."""
    if auth_required():
        return resolve_current_user(request).id
    if not query_user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")
    return query_user_id.strip().lower()[:256]


def log_request_usage(request: Request, user_id: str) -> None:
    try:
        record_usage(user_id, request.url.path, request.method)
    except Exception as exc:
        logger.warning("usage log failed: %s", exc)


def persist_token_billing(
    user_id: str,
    usage: Optional[Dict[str, Any]],
    *,
    model: Optional[str] = None,
    stack_id: Optional[str] = None,
    endpoint: Optional[str] = None,
    mode: Optional[str] = None,
    source_key: Optional[str] = None,
    created_at: Optional[str] = None,
) -> None:
    if not usage or not user_id:
        return
    try:
        record_token_usage(
            user_id,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            llm_calls=int(usage.get("llm_calls") or 0),
            query_tokens=int(usage.get("query_tokens") or 0),
            answer_tokens=int(usage.get("answer_tokens") or 0),
            model=model,
            stack_id=stack_id,
            endpoint=endpoint,
            mode=mode,
            source_key=source_key,
            created_at=created_at,
        )
    except Exception as exc:
        logger.warning("token billing persist failed: %s", exc)


def build_usage_dashboard(
    preset: str,
    *,
    user_id: Optional[str] = None,
    include_by_user: bool = False,
    by_user_limit: int = 15,
    by_user_offset: int = 0,
    by_user_models_limit: int = 15,
    by_user_models_offset: int = 0,
) -> Dict[str, Any]:
    bounds = resolve_usage_range(preset)
    data = usage_dashboard_data(
        start_iso=bounds["start"],
        end_iso=bounds["end"],
        user_id=user_id,
        include_by_user=include_by_user,
        by_user_limit=by_user_limit,
        by_user_offset=by_user_offset,
        by_user_models_limit=by_user_models_limit,
        by_user_models_offset=by_user_models_offset,
    )
    return {
        "range": bounds["preset"],
        "range_label": bounds["label"],
        "start": bounds["start"],
        "end": bounds["end"],
        **data,
    }


def startup_auth() -> None:
    init_auth_db()
    if auth_enabled() and not (os.getenv("JWT_SECRET_KEY") or os.getenv("AUTH_JWT_SECRET")):
        logger.warning(
            "AUTH_ENABLED but JWT_SECRET_KEY is unset — set a strong secret in production."
        )
    else:
        logger.info("Auth database ready at %s (enabled=%s)", auth_db_path(), auth_enabled())
    try:
        from usage.token_usage_backfill import backfill_token_usage_from_chat_rooms

        chat_root = os.getenv("CHAT_ROOMS_ROOT") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chat_rooms"
        )
        backfill_token_usage_from_chat_rooms(chat_root)
    except Exception as exc:
        logger.warning("token usage backfill on startup failed: %s", exc)
