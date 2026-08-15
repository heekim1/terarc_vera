"""Curator role: ingest-only admin access."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request

from auth.auth_service import resolve_ingest_curator, resolve_superuser, user_public_admin
from auth.auth_store import UserRow, create_curator_local, init_auth_db


def _user_row(**overrides) -> UserRow:
    base = dict(
        id="u1",
        email="c@example.com",
        display_name="Curator",
        auth_provider="local",
        idp_issuer=None,
        idp_subject=None,
        is_active=True,
        is_superuser=False,
        is_curator=True,
        created_at="2026-01-01T00:00:00Z",
        last_seen_at="2026-01-01T00:00:00Z",
    )
    base.update(overrides)
    return UserRow(**base)


class CuratorAuthTests(unittest.TestCase):
    def test_user_public_admin_includes_curator(self) -> None:
        pub = user_public_admin(_user_row())
        self.assertTrue(pub["is_curator"])
        self.assertFalse(pub["is_superuser"])

    def test_resolve_ingest_curator_allows_curator(self) -> None:
        req = Request({"type": "http", "headers": []})
        with patch("auth.auth_service.resolve_current_user", return_value=_user_row()):
            user = resolve_ingest_curator(req)
        self.assertEqual(user.id, "u1")

    def test_resolve_ingest_curator_blocks_regular_user(self) -> None:
        req = Request({"type": "http", "headers": []})
        with patch(
            "auth.auth_service.resolve_current_user",
            return_value=_user_row(is_curator=False),
        ):
            with self.assertRaises(HTTPException) as ctx:
                resolve_ingest_curator(req)
        self.assertEqual(ctx.exception.status_code, 403)

    def test_resolve_ingest_curator_allows_superuser(self) -> None:
        req = Request({"type": "http", "headers": []})
        with patch(
            "auth.auth_service.resolve_current_user",
            return_value=_user_row(is_superuser=True, is_curator=False),
        ):
            user = resolve_ingest_curator(req)
        self.assertTrue(user.is_superuser)

    def test_resolve_superuser_blocks_curator(self) -> None:
        req = Request({"type": "http", "headers": []})
        with patch("auth.auth_service.resolve_current_user", return_value=_user_row()):
            with self.assertRaises(HTTPException) as ctx:
                resolve_superuser(req)
        self.assertEqual(ctx.exception.status_code, 403)

    def test_create_curator_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "auth.sqlite")
            with patch.dict(os.environ, {"AUTH_DB_PATH": db_path}, clear=False):
                init_auth_db()
                user = create_curator_local("curator@test.com", "hash", "Curator")
            self.assertTrue(user.is_curator)
            self.assertFalse(user.is_superuser)


if __name__ == "__main__":
    unittest.main()
