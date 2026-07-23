"""Delete selected messages from a chat room."""

from server import _new_chat_room_payload, _remove_room_messages


def test_remove_room_messages_drops_matching_ids():
    payload = _new_chat_room_payload("demo")
    payload["messages"] = [
        {"id": "u1", "role": "user", "content": "q1", "timestamp": "2026-06-11T12:00:00Z"},
        {"id": "a1", "role": "assistant", "content": "a1", "timestamp": "2026-06-11T12:01:00Z"},
        {"id": "u2", "role": "user", "content": "q2", "timestamp": "2026-06-11T12:02:00Z"},
        {"id": "a2", "role": "assistant", "content": "a2", "timestamp": "2026-06-11T12:03:00Z"},
    ]
    removed = _remove_room_messages(payload, ["u1", "a1"])
    assert removed == 2
    assert [m["id"] for m in payload["messages"]] == ["u2", "a2"]


def test_remove_room_messages_noop_when_ids_missing():
    payload = _new_chat_room_payload("demo")
    payload["messages"] = [
        {"id": "u1", "role": "user", "content": "q1", "timestamp": "2026-06-11T12:00:00Z"},
    ]
    assert _remove_room_messages(payload, ["missing"]) == 0
    assert len(payload["messages"]) == 1
