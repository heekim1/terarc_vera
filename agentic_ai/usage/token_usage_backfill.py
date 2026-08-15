"""Backfill token_usage_records from saved chat room JSON history."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional

from auth.auth_store import (
    list_users,
    record_token_usage,
    token_usage_heuristic_exists,
    token_usage_source_exists,
)

logger = logging.getLogger(__name__)


def _user_rooms_root(chat_rooms_root: str, user_id: str) -> str:
    digest = hashlib.sha256(user_id.strip().lower().encode("utf-8")).hexdigest()[:20]
    return os.path.join(chat_rooms_root, f"user-{digest}")


def _usage_from_message(msg: Dict[str, Any]) -> Optional[Dict[str, int]]:
    if msg.get("role") != "assistant":
        return None
    raw = msg.get("token_usage")
    if not isinstance(raw, dict):
        return None
    total = int(raw.get("total_tokens") or 0)
    input_tokens = int(raw.get("input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    if total <= 0 and input_tokens <= 0 and output_tokens <= 0:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total or (input_tokens + output_tokens),
        "llm_calls": int(raw.get("llm_calls") or 0),
        "query_tokens": int(raw.get("query_tokens") or 0),
        "answer_tokens": int(raw.get("answer_tokens") or 0),
    }


def backfill_token_usage_from_chat_rooms(
    chat_rooms_root: str,
    *,
    dry_run: bool = False,
) -> Dict[str, int]:
    """Import historical token usage embedded in chat room assistant messages."""
    stats = {
        "rooms_scanned": 0,
        "messages_scanned": 0,
        "inserted": 0,
        "skipped_dup": 0,
        "skipped_no_usage": 0,
        "errors": 0,
    }
    root = (chat_rooms_root or "").strip()
    if not root or not os.path.isdir(root):
        logger.info("token usage backfill skipped: chat rooms root missing (%r)", root)
        return stats

    users = list_users(limit=10_000)
    for user in users:
        user_root = _user_rooms_root(root, user.id)
        if not os.path.isdir(user_root):
            continue
        for fname in sorted(os.listdir(user_root)):
            if not fname.endswith(".json"):
                continue
            room_id = fname[:-5]
            path = os.path.join(user_root, fname)
            stats["rooms_scanned"] += 1
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
            except Exception as exc:
                stats["errors"] += 1
                logger.warning("backfill read failed %s: %s", path, exc)
                continue
            if not isinstance(payload, dict):
                continue
            for msg in payload.get("messages") or []:
                if not isinstance(msg, dict):
                    continue
                stats["messages_scanned"] += 1
                usage = _usage_from_message(msg)
                if not usage:
                    stats["skipped_no_usage"] += 1
                    continue
                msg_id = str(msg.get("id") or "").strip()
                source_key = f"chat:{room_id}:{msg_id}" if msg_id else f"chat:{room_id}:{stats['messages_scanned']}"
                created_at = str(msg.get("timestamp") or payload.get("updated_at") or "").strip()
                if not created_at:
                    continue
                if token_usage_source_exists(source_key) or token_usage_heuristic_exists(
                    user.id,
                    created_at=created_at,
                    total_tokens=usage["total_tokens"],
                ):
                    stats["skipped_dup"] += 1
                    continue
                if dry_run:
                    stats["inserted"] += 1
                    continue
                if record_token_usage(
                    user.id,
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    total_tokens=usage["total_tokens"],
                    llm_calls=usage["llm_calls"],
                    query_tokens=usage["query_tokens"],
                    answer_tokens=usage["answer_tokens"],
                    model=None,
                    stack_id=None,
                    endpoint=f"/chat-rooms/{room_id}/messages",
                    mode=str(msg.get("mode") or "") or None,
                    source_key=source_key,
                    created_at=created_at,
                ):
                    stats["inserted"] += 1
                else:
                    stats["skipped_dup"] += 1

    logger.info(
        "token usage backfill complete rooms=%s inserted=%s skipped_dup=%s no_usage=%s errors=%s",
        stats["rooms_scanned"],
        stats["inserted"],
        stats["skipped_dup"],
        stats["skipped_no_usage"],
        stats["errors"],
    )
    return stats
