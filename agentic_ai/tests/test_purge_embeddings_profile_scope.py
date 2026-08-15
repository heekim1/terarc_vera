"""Re-embed purge must not delete chunks from other embedding profiles."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from poster_pipeline import _purge_embeddings_before_reembed


def test_purge_before_reembed_only_touches_active_profile(monkeypatch):
    deleted_profiles: list[str] = []

    def _fake_purge(agent, *, document_id, source_path, embedding_profiles=None):
        deleted_profiles.extend(embedding_profiles or [])
        return 0

    monkeypatch.setattr(
        "corpus.corpus_purge.purge_corpus_document_embeddings",
        _fake_purge,
    )
    inp = SimpleNamespace(
        document_id="Predicine_Bioinformatics_FAQ_v1.1",
        app_source_path="/app/resources/Guideline/Internal-only/doc/Predicine_Bioinformatics_FAQ_v1.1.docx",
    )
    _purge_embeddings_before_reembed(
        MagicMock(),
        inp,
        embedding_profile="openai-small",
    )
    assert deleted_profiles == ["openai-small"]
