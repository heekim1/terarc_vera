"""Validate Microsoft Entra / B2C ID tokens for token exchange."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import jwt
from fastapi import HTTPException
from jwt import PyJWKClient

logger = logging.getLogger("predsciquery.auth_idp")


def _work_issuer(tenant_id: str) -> str:
    return f"https://login.microsoftonline.com/{tenant_id}/v2.0"


def _b2c_issuer(tenant_id: str) -> str:
    # External ID / B2C v2 issuer pattern (also try ciamlogin.com variant via env)
    custom = (os.getenv("AZURE_B2C_ISSUER") or "").strip()
    if custom:
        return custom.rstrip("/")
    return f"https://{tenant_id}.ciamlogin.com/{tenant_id}/v2.0"


def _audiences(client_id: str) -> List[str]:
    out = [client_id, f"api://{client_id}"]
    extra = (os.getenv("AZURE_API_AUDIENCE") or "").strip()
    if extra and extra not in out:
        out.append(extra)
    return out


def _decode_with_jwks(
    token: str,
    *,
    issuer: str,
    audiences: List[str],
    jwks_url: str,
) -> Dict[str, Any]:
    try:
        client = PyJWKClient(jwks_url, cache_keys=True)
        key = client.get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            audience=audiences,
            issuer=issuer,
            leeway=30,
            options={"verify_aud": True, "verify_iss": True, "require": ["exp", "sub"]},
        )
    except jwt.exceptions.PyJWTError as exc:
        logger.warning("ID token validation failed: %s", exc)
        raise HTTPException(
            status_code=401,
            detail=f"Invalid identity token ({exc.__class__.__name__}). Check tenant/client IDs match the SPA app.",
        ) from exc


def _env(*keys: str) -> str:
    for key in keys:
        val = (os.getenv(key) or "").strip()
        if val:
            return val
    return ""


def validate_entra_work_id_token(id_token: str) -> Dict[str, Any]:
    tenant = _env("AZURE_WORK_TENANT_ID", "AZURE_TENANT_ID", "VITE_AZURE_TENANT_ID")
    client = _env("AZURE_WORK_CLIENT_ID", "AZURE_CLIENT_ID", "VITE_AZURE_CLIENT_ID")
    if not tenant or not client:
        raise HTTPException(
            status_code=503,
            detail=(
                "Work Entra is not configured. Set AZURE_WORK_TENANT_ID and AZURE_WORK_CLIENT_ID "
                "(or VITE_AZURE_TENANT_ID / VITE_AZURE_CLIENT_ID) on the API server."
            ),
        )
    issuer = _work_issuer(tenant)
    jwks = f"https://login.microsoftonline.com/{tenant}/discovery/v2.0/keys"
    return _decode_with_jwks(id_token, issuer=issuer, audiences=_audiences(client), jwks_url=jwks)


def validate_entra_external_id_token(id_token: str) -> Dict[str, Any]:
    tenant = (os.getenv("AZURE_B2C_TENANT_ID") or "").strip()
    client = (os.getenv("AZURE_B2C_CLIENT_ID") or "").strip()
    if not tenant or not client:
        raise HTTPException(
            status_code=503,
            detail="External Entra (B2C) is not configured (AZURE_B2C_TENANT_ID / AZURE_B2C_CLIENT_ID).",
        )
    issuer = _b2c_issuer(tenant)
    jwks = (os.getenv("AZURE_B2C_JWKS_URL") or "").strip()
    if not jwks:
        jwks = f"{issuer}/.well-known/openid-configuration"
        # PyJWKClient needs keys URL; fetch from discovery is heavy — use standard B2C keys path
        jwks = f"https://{tenant}.b2clogin.com/{tenant}/discovery/v2.0/keys"
        policy = (os.getenv("AZURE_B2C_POLICY") or "").strip()
        if policy:
            jwks = f"https://{tenant}.b2clogin.com/{tenant}/{policy}/discovery/v2.0/keys"
    return _decode_with_jwks(id_token, issuer=issuer, audiences=_audiences(client), jwks_url=jwks)


def claims_to_profile(claims: Dict[str, Any]) -> Dict[str, Optional[str]]:
    email = (
        claims.get("email")
        or claims.get("preferred_username")
        or claims.get("upn")
    )
    name = claims.get("name") or claims.get("given_name")
    sub = str(claims.get("oid") or claims.get("sub") or "")
    iss = str(claims.get("iss") or "")
    return {
        "email": str(email).strip() if email else None,
        "display_name": str(name).strip() if name else None,
        "idp_subject": sub,
        "idp_issuer": iss,
    }
