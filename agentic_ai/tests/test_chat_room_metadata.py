"""Chat room message metadata hydration and API records."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from server import (
    ChatMessageRecord,
    _chat_message_record_from_stored,
    _hydrate_assistant_message_metadata,
    _hydrate_chat_room_message_metadata,
    _token_usage_info,
)


def test_chat_message_record_from_stored_includes_metadata():
    msg = {
        "id": "abc123",
        "role": "assistant",
        "content": "hello",
        "mode": "combined",
        "timestamp": "2026-06-11T12:00:00Z",
        "model": "claude-sonnet-4-20250514",
        "stack_id": "anthropic:sonnet",
        "token_usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "query_tokens": 4,
            "answer_tokens": 3,
            "llm_calls": 1,
        },
    }
    record = _chat_message_record_from_stored(msg)
    assert isinstance(record, ChatMessageRecord)
    assert record.model == "claude-sonnet-4-20250514"
    assert record.stack_id == "anthropic:sonnet"
    assert record.token_usage is not None
    assert record.token_usage.total_tokens == 15


@patch("auth.auth_store.get_token_usage_by_source_key")
def test_hydrate_assistant_message_metadata_from_billing(mock_lookup):
    mock_lookup.return_value = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "query_tokens": 40,
        "answer_tokens": 30,
        "llm_calls": 1,
        "model": "claude-haiku-4-5-20251001",
        "stack_id": "anthropic:haiku",
    }
    msg = {
        "id": "msg1",
        "role": "assistant",
        "content": "answer",
        "timestamp": "2026-06-11T12:00:00Z",
    }
    changed = _hydrate_assistant_message_metadata(msg, room_id="room-1")
    assert changed is True
    assert msg["model"] == "claude-haiku-4-5-20251001"
    assert msg["stack_id"] == "anthropic:haiku"
    assert _token_usage_info(msg["token_usage"]).total_tokens == 150
    mock_lookup.assert_called_once_with("chat:room-1:msg1")


@patch("auth.auth_store.get_token_usage_by_source_key")
def test_hydrate_chat_room_message_metadata_persists_shape(mock_lookup):
    mock_lookup.return_value = None
    payload = {
        "id": "room-1",
        "messages": [
            {"id": "u1", "role": "user", "content": "q", "timestamp": "2026-06-11T12:00:00Z"},
            {
                "id": "a1",
                "role": "assistant",
                "content": "a",
                "timestamp": "2026-06-11T12:01:00Z",
                "token_usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
            },
        ],
    }
    assert _hydrate_chat_room_message_metadata(payload) is False
    record = _chat_message_record_from_stored(payload["messages"][1])
    assert record.token_usage is not None
    assert record.token_usage.total_tokens == 3
