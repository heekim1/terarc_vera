"""One concurrent session per user: new login revokes prior tokens."""

from __future__ import annotations

import os

import pytest


@pytest.fixture()
def auth_env(tmp_path, monkeypatch):
    db = tmp_path / "auth.sqlite"
    monkeypatch.setenv("AUTH_DB_PATH", str(db))
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-single-session")
    from auth.auth_store import init_auth_db

    init_auth_db()
    return db


def test_second_login_revokes_first_session(auth_env):
    from auth.auth_service import decode_access_token, login_local, refresh_tokens, register_local
    from fastapi import HTTPException

    register_local("solo@example.com", "password123", "Solo")
    first = login_local("solo@example.com", "password123")
    second = login_local("solo@example.com", "password123")

    assert first["access"] != second["access"]
    assert first["refresh"] != second["refresh"]

    with pytest.raises(HTTPException) as expired:
        decode_access_token(first["access"])
    assert expired.value.status_code == 401
    assert "elsewhere" in str(expired.value.detail).lower() or "session" in str(expired.value.detail).lower()

    decode_access_token(second["access"])  # current session still valid

    with pytest.raises(HTTPException) as refresh_blocked:
        refresh_tokens(first["refresh"])
    assert refresh_blocked.value.status_code == 401

    rotated = refresh_tokens(second["refresh"])
    decode_access_token(rotated["access"])
    with pytest.raises(HTTPException):
        decode_access_token(second["access"])


def test_logout_revokes_access_and_refresh(auth_env):
    from auth.auth_service import decode_access_token, login_local, logout, register_local, refresh_tokens
    from fastapi import HTTPException

    register_local("out@example.com", "password123", "Out")
    pair = login_local("out@example.com", "password123")
    logout(pair["refresh"], access=pair["access"])

    with pytest.raises(HTTPException):
        decode_access_token(pair["access"])
    with pytest.raises(HTTPException):
        refresh_tokens(pair["refresh"])
