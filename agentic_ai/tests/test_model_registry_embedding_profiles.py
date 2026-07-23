"""Embedding profiles exposed by model stacks and ingest."""

from model_registry import (
    EMBEDDING_PROFILES,
    STACKS,
    ingest_profiles_to_run,
    resolve_stack,
)


def test_only_supported_embedding_profiles_are_ingested() -> None:
    assert set(EMBEDDING_PROFILES) == {"huggingface", "openai-small"}
    assert ingest_profiles_to_run("all") == ["huggingface", "openai-small"]


def test_openai_stacks_always_use_small_embeddings() -> None:
    openai_stacks = [stack for stack in STACKS if stack.provider == "openai"]
    assert openai_stacks
    assert all(stack.embedding_profile == "openai-small" for stack in openai_stacks)

    # Request-level overrides cannot move OpenAI stacks to another index.
    resolved = resolve_stack(
        "openai:gpt-4o",
        embedding_profile="huggingface",
    )
    assert resolved.embedding_profile == "openai-small"
