"""Anthropic retired model id aliases (June 15, 2026)."""

from model_registry import (
    CHAT_MODEL_TO_STACK,
    STACK_BY_ID,
    resolve_anthropic_chat_model,
    resolve_stack,
)


def test_resolve_anthropic_chat_model_aliases():
    assert resolve_anthropic_chat_model("claude-sonnet-4-20250514") == "claude-sonnet-4-6"
    assert resolve_anthropic_chat_model("claude-opus-4-20250514") == "claude-opus-4-8"
    assert resolve_anthropic_chat_model("claude-sonnet-4-6") == "claude-sonnet-4-6"
    assert resolve_anthropic_chat_model("claude-haiku-4-5-20251001") == "claude-haiku-4-5-20251001"


def test_legacy_chat_model_maps_to_stack_with_current_id():
    legacy = "claude-sonnet-4-20250514"
    assert legacy in CHAT_MODEL_TO_STACK
    stack = CHAT_MODEL_TO_STACK[legacy]
    assert stack.id == "anthropic:sonnet"
    assert stack.chat_model == "claude-sonnet-4-6"


def test_resolve_stack_by_legacy_model_uses_current_chat_model():
    stack = resolve_stack(model="claude-opus-4-20250514")
    assert stack.id == "anthropic:opus"
    assert stack.chat_model == "claude-opus-4-8"


def test_stack_by_id_uses_current_models():
    assert STACK_BY_ID["anthropic:sonnet"].chat_model == "claude-sonnet-4-6"
    assert STACK_BY_ID["anthropic:sonnet-5"].chat_model == "claude-sonnet-5"
    assert STACK_BY_ID["anthropic:opus"].chat_model == "claude-opus-4-8"


def test_opus_models_omit_sampling_params():
    from model_registry import is_anthropic_no_sampling_model

    assert is_anthropic_no_sampling_model("claude-opus-4-8") is True
    assert is_anthropic_no_sampling_model("claude-opus-4-7") is True
    assert is_anthropic_no_sampling_model("claude-opus-4-20250514") is True
    assert is_anthropic_no_sampling_model("claude-opus-4-6") is False
    assert is_anthropic_no_sampling_model("claude-sonnet-4-6") is False
    assert is_anthropic_no_sampling_model("claude-sonnet-5") is True
    assert is_anthropic_no_sampling_model("claude-haiku-4-5-20251001") is False
