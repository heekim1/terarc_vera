import json
from pathlib import Path

import pytest

from auth.auth_store import init_auth_db, usage_dashboard_data
from usage.token_usage_backfill import backfill_token_usage_from_chat_rooms


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_auth.sqlite")
    monkeypatch.setenv("AUTH_DB_PATH", db_path)
    init_auth_db()
    return db_path


def _create_user(email: str):
    from auth.auth_service import _hash_password
    from auth.auth_store import create_local_user

    return create_local_user(email, _hash_password("password123"), "Test User")


def test_backfill_imports_chat_history(auth_db, tmp_path):
    user = _create_user("alice@example.com")
    rooms_root = tmp_path / "chat_rooms"
    import hashlib

    digest = hashlib.sha256(user.id.encode("utf-8")).hexdigest()[:20]
    room_dir = rooms_root / f"user-{digest}"
    room_dir.mkdir(parents=True)
    room_payload = {
        "id": "demo-room",
        "topic": "Demo",
        "created_at": "2026-06-08T10:00:00Z",
        "updated_at": "2026-06-08T10:05:00Z",
        "messages": [
            {
                "id": "msg-assistant-1",
                "role": "assistant",
                "content": "answer",
                "mode": "combined",
                "timestamp": "2026-06-08T10:05:00Z",
                "token_usage": {
                    "input_tokens": 100,
                    "output_tokens": 25,
                    "total_tokens": 125,
                    "llm_calls": 2,
                },
            }
        ],
    }
    (room_dir / "demo-room.json").write_text(json.dumps(room_payload), encoding="utf-8")

    stats = backfill_token_usage_from_chat_rooms(str(rooms_root))
    assert stats["inserted"] == 1

    data = usage_dashboard_data(
        start_iso="2026-06-08T00:00:00Z",
        end_iso="2026-06-08T23:59:59Z",
        user_id=user.id,
    )
    assert data["totals"]["total_tokens"] == 125
    assert data["series"][0]["date"] == "2026-06-08"

    stats_again = backfill_token_usage_from_chat_rooms(str(rooms_root))
    assert stats_again["inserted"] == 0
    assert stats_again["skipped_dup"] >= 1
