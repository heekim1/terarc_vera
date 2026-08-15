"""Delete single uploaded file purges index and removes disk file."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from corpus.corpus_admin import delete_uploaded_file


def test_delete_uploaded_file_removes_disk_and_purges(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("corpus.corpus_reload.mark_corpus_reload", lambda: 0.0)
    monkeypatch.setattr(
        "corpus.corpus_purge.purge_corpus_input_artifacts",
        lambda *a, **k: {
            "removed_chunks": 3,
            "tracker_removed": 0,
            "out_dir_removed": True,
        },
    )
    monkeypatch.setattr("corpus.corpus_purge.ensure_document_purged_from_chroma", lambda *a, **k: 1)
    monkeypatch.setattr("corpus.corpus_purge.remove_tracker_keys", lambda tracked, keys: 0)
    monkeypatch.setattr("corpus.corpus_purge._load_embedding_tracker", lambda path: {"version": 1, "files": {}})
    monkeypatch.setattr("corpus.corpus_purge._save_embedding_tracker", lambda *a, **k: None)
    monkeypatch.setattr("corpus.corpus_purge.clear_llm_cache", lambda: 0)
    monkeypatch.setattr("corpus.corpus_purge.prune_orphan_catalog_scanned_paths", lambda root: 0)
    monkeypatch.setattr("catalog.catalog_sqlite.delete_catalog_document_ids", lambda ids: len(ids))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        pdf_dir = root / rt / cat / "pdf"
        pdf_dir.mkdir(parents=True)
        pdf = pdf_dir / "note.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        out_dir = root / rt / cat / "out" / "pdf" / "note"
        out_dir.mkdir(parents=True)
        (out_dir / "extracted_text.md").write_text("hello", encoding="utf-8")

        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            stats = delete_uploaded_file(
                rt,
                cat,
                "pdf",
                "note.pdf",
                agent_instance=MagicMock(),
            )
            assert stats["file_removed"] is True
            assert stats["document_id"] == "note"
            assert stats["removed_chunks"] == 4
            assert stats["catalog_documents_removed"] == 1
            assert not pdf.is_file()
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_locked_category_blocks_file_delete(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        pdf_dir = root / rt / cat / "pdf"
        pdf_dir.mkdir(parents=True)
        (pdf_dir / "note.pdf").write_bytes(b"%PDF")
        (root / rt / cat / ".admin_lock").write_text("locked\n", encoding="utf-8")
        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            with pytest.raises(ValueError, match="locked"):
                delete_uploaded_file(
                    rt,
                    cat,
                    "pdf",
                    "note.pdf",
                    agent_instance=MagicMock(),
                )
        finally:
            os.environ.pop("RESOURCES_ROOT", None)
