"""Corpus reload stamp is applied before chat/query search."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from corpus.corpus_reload import (
    ensure_corpus_fresh,
    mark_corpus_reload,
    register_corpus_reload_hook,
    sync_corpus_stamp_seen,
)


def test_ensure_corpus_fresh_invokes_hook_after_mark(tmp_path, monkeypatch):
    stamp = tmp_path / ".corpus_reload_stamp"
    monkeypatch.setattr("corpus.corpus_reload.reload_stamp_path", lambda: stamp)
    # Reset module state
    import corpus.corpus_reload as cr

    cr._stamp_seen = 0.0
    cr._reload_hook = None

    called = {"n": 0}

    def _hook() -> None:
        called["n"] += 1

    register_corpus_reload_hook(_hook)
    sync_corpus_stamp_seen()
    assert ensure_corpus_fresh() is False
    assert called["n"] == 0

    mark_corpus_reload()
    assert ensure_corpus_fresh() is True
    assert called["n"] == 1
    # Second call with same stamp is a no-op
    assert ensure_corpus_fresh() is False
    assert called["n"] == 1


def test_drop_vector_stores_clears_chroma_system_cache():
    """Stale SharedSystemClient must be dropped or Error finding id persists."""
    from agent import UnifiedDataAgent

    agent = UnifiedDataAgent.__new__(UnifiedDataAgent)
    agent._vector_stores = {"huggingface": object()}
    agent.vector_store = object()
    agent.retriever = object()
    agent._bound_embedding_profile = "huggingface"

    with patch(
        "chromadb.api.shared_system_client.SharedSystemClient.clear_system_cache"
    ) as clear_cache:
        agent.drop_vector_stores(reset_chroma_system=True)

    clear_cache.assert_called_once_with()
    assert agent._vector_stores == {}
    assert agent.vector_store is None
    assert agent.retriever is None
    assert agent._bound_embedding_profile is None


def test_reopen_vector_store_resets_system_then_loads():
    from agent import UnifiedDataAgent

    agent = UnifiedDataAgent.__new__(UnifiedDataAgent)
    agent._vector_stores = {"huggingface": object()}
    agent.vector_store = object()
    agent.retriever = object()
    agent._bound_embedding_profile = "huggingface"
    fake_vs = MagicMock()
    fake_ret = MagicMock()
    agent._make_retriever = MagicMock(return_value=fake_ret)

    with patch.object(UnifiedDataAgent, "reset_chroma_process_clients") as reset:
        with patch.object(agent, "load_vector_store", return_value=fake_vs) as load:
            out = agent.reopen_vector_store("huggingface")

    reset.assert_called_once_with()
    load.assert_called_once_with("huggingface")
    assert out is fake_vs
    assert agent.vector_store is fake_vs
    assert agent.retriever is fake_ret
    assert agent._bound_embedding_profile == "huggingface"
