"""Corpus retrieval includes custom resource types (e.g. Test1 / test1_pdf)."""

from __future__ import annotations

from agent import UnifiedDataAgent


def test_corpus_content_types_includes_custom_slug():
    types = UnifiedDataAgent._corpus_content_types()
    assert "test1_pdf" in types
    assert "poster_pdf" in types
    assert "flyer_pdf" in types


def test_publication_chroma_filter_includes_test1():
    filt = UnifiedDataAgent.publication_chroma_filter()
    assert "test1_pdf" in filt["content_type"]["$in"]


def test_is_publication_metadata_accepts_test1_chunk():
    meta = {
        "content_type": "test1_pdf",
        "resource_type": "Test1",
        "document_id": "delfi_lung",
        "source": "/app/resources/Test1/Test1-cata1/pdf/delfi_lung.pdf",
    }
    assert UnifiedDataAgent._is_publication_metadata(meta) is True
