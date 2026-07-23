"""Backward-compatible re-exports; prefer model_registry for new code."""

from __future__ import annotations

from typing import Optional

from model_registry import (
    STACKS,
    ModelStack,
    default_stack_id,
    max_tokens_for_chat,
    resolve_stack,
    stacks_for_api,
)

# Legacy Anthropic-only helpers
AVAILABLE_MODELS = [
    {
        "id": s.chat_model,
        "label": s.label,
        "description": s.description,
        "tier": "flagship",
    }
    for s in STACKS
    if s.provider == "anthropic"
]

ALLOWED_MODEL_IDS = frozenset(m["id"] for m in AVAILABLE_MODELS)


def default_model_id() -> str:
    return resolve_stack(default_stack_id()).chat_model


def resolve_model_id(model: Optional[str] = None) -> str:
    return resolve_stack(model=model).chat_model


def max_tokens_for_model(model_id: str) -> int:
    stack = resolve_stack(model=model_id)
    return max_tokens_for_chat(stack.provider, stack.chat_model)


def models_for_api() -> list:
    """Legacy flat list (Anthropic only). Use stacks_for_api() instead."""
    default_chat = default_model_id()
    out = []
    for m in AVAILABLE_MODELS:
        row = dict(m)
        row["default"] = m["id"] == default_chat
        row["max_tokens"] = max_tokens_for_model(m["id"])
        out.append(row)
    return out
