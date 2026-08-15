"""Orphan purge when categories/resource types are removed."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from corpus.corpus_admin import delete_category, delete_resource_type
from corpus.corpus_purge import purge_corpus_scope
from poster_pipeline import process_resources_incrementally
from corpus.resources_layout import (
    CLASSIFIER_JSON_NAME,
    discover_tracker_groups_with_entries,
    tracker_filename_matches_embedding_profile,
)


def test_tracker_filename_matches_embedding_profile():
    assert tracker_filename_matches_embedding_profile(
        ".posters_pdf_embedded_files.json", embedding_profile="huggingface"
    )
    assert not tracker_filename_matches_embedding_profile(
        ".posters_pdf_embedded_files.openai.json", embedding_profile="huggingface"
    )
    assert tracker_filename_matches_embedding_profile(
        ".posters_pdf_embedded_files.openai.json", embedding_profile="openai-small"
    )


def test_discover_tracker_groups_with_entries_without_source_files(tmp_path: Path):
    root = tmp_path / "resources"
    root.mkdir()
    tracker_path = root / ".guideline_pdf_embedded_files.json"
    tracker_path.write_text(
        json.dumps(
            {
                "version": 1,
                "files": {
                    "Guideline|Gone-Cat|policy.pdf": {
                        "stamp": "1-1",
                        "category": "Gone-Cat",
                        "resource_type": "Guideline",
                        "document_id": "policy",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    groups = discover_tracker_groups_with_entries(str(root), embedding_profile="huggingface")
    assert ("Guideline", "pdf") in groups


def test_process_resources_incrementally_purges_orphan_category_trackers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = tmp_path / "resources"
    root.mkdir()
    rt = "Guideline"
    cat = "Removed-Cat"
    key = f"{rt}|{cat}|file.pdf"
    tracker_path = root / ".guideline_pdf_embedded_files.json"
    tracker_path.write_text(
        json.dumps(
            {
                "version": 1,
                "files": {
                    key: {
                        "stamp": "1-1",
                        "category": cat,
                        "resource_type": rt,
                        "document_id": "file",
                        "source_path": f"/app/resources/{rt}/{cat}/pdf/file.pdf",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    out_dir = root / rt / cat / "out" / "pdf" / "file"
    out_dir.mkdir(parents=True)
    (out_dir / "extracted_text.md").write_text("orphan", encoding="utf-8")

    removed_docs: list[str] = []

    def fake_purge(agent, *, document_id, source_path, **kwargs):
        removed_docs.append(document_id)
        return 2

    monkeypatch.setattr("corpus.corpus_purge.purge_corpus_document_embeddings", fake_purge)

    _docs, stats = process_resources_incrementally(
        str(root),
        str(root),
        chunk_size=400,
        chunk_overlap=40,
        agent_instance=object(),
    )

    tracker = json.loads(tracker_path.read_text(encoding="utf-8"))
    assert key not in tracker.get("files", {})
    assert not out_dir.exists()
    assert "file" in removed_docs
    assert stats.get("purged_older_versions", 0) >= 1


def test_purge_corpus_scope_removes_category_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "resources"
    rt = "MyReports"
    cat = "Batch-2026"
    pdf_dir = root / rt / cat / "pdf"
    pdf_dir.mkdir(parents=True)
    pdf = pdf_dir / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    out_dir = root / rt / cat / "out" / "pdf" / "report"
    out_dir.mkdir(parents=True)
    (out_dir / CLASSIFIER_JSON_NAME).write_text("{}", encoding="utf-8")

    key = f"{rt}|{cat}|report.pdf"
    tracker_path = root / ".myreports_pdf_embedded_files.json"
    tracker_path.write_text(
        json.dumps(
            {
                "version": 1,
                "files": {
                    key: {
                        "stamp": "1-1",
                        "category": cat,
                        "resource_type": rt,
                        "document_id": "report",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "corpus.corpus_purge.purge_corpus_document_embeddings",
        lambda *args, **kwargs: 4,
    )
    monkeypatch.setattr(
        "corpus.corpus_purge.ensure_document_purged_from_chroma",
        lambda *args, **kwargs: 4,
    )
    monkeypatch.setattr("corpus.corpus_purge._delete_chroma_where", lambda *a, **k: 0)

    stats = purge_corpus_scope(
        MagicMock(),
        resources_root=str(root),
        tracker_dir=str(root),
        resource_type=rt,
        category=cat,
    )
    tracker = json.loads(tracker_path.read_text(encoding="utf-8"))
    assert key not in tracker.get("files", {})
    assert stats["purged_documents"] == 1
    assert stats["removed_chunks"] == 4


def test_delete_category_purges_and_removes_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "resources"
    rt = "Guideline"
    cat = "Temp-Cat"
    cat_dir = root / rt / cat
    (cat_dir / "pdf").mkdir(parents=True)
    (cat_dir / "pdf" / "one.pdf").write_bytes(b"%PDF")

    key = f"{rt}|{cat}|one.pdf"
    tracker_path = root / ".guideline_pdf_embedded_files.json"
    tracker_path.write_text(
        json.dumps({"version": 1, "files": {key: {"stamp": "1", "category": cat, "document_id": "one"}}}),
        encoding="utf-8",
    )

    os.environ["RESOURCES_ROOT"] = str(root)
    monkeypatch.setattr("corpus.corpus_purge.purge_corpus_document_embeddings", lambda *a, **k: 1)
    monkeypatch.setattr("corpus.corpus_purge.ensure_document_purged_from_chroma", lambda *a, **k: 1)
    monkeypatch.setattr("corpus.corpus_purge._delete_chroma_where", lambda *a, **k: 0)
    monkeypatch.setattr("corpus.corpus_reload.mark_corpus_reload", lambda: 0.0)
    try:
        result = delete_category(rt, cat, agent_instance=MagicMock())
        assert result["removed_dir"] is True
        assert not cat_dir.exists()
        tracker = json.loads(tracker_path.read_text(encoding="utf-8"))
        assert key not in tracker.get("files", {})
    finally:
        os.environ.pop("RESOURCES_ROOT", None)


def test_delete_resource_type_rejects_builtin(tmp_path: Path):
    root = tmp_path / "resources"
    root.mkdir()
    os.environ["RESOURCES_ROOT"] = str(root)
    try:
        with pytest.raises(ValueError, match="built-in"):
            delete_resource_type("Poster", agent_instance=MagicMock())
    finally:
        os.environ.pop("RESOURCES_ROOT", None)


def test_purge_orphaned_corpus_index_removed_custom_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from catalog.catalog_sqlite import build_catalog_database, catalog_document_ids_in_scope
    from corpus.corpus_purge import purge_orphaned_corpus_index

    root = tmp_path / "resources"
    root.mkdir()
    tracker_path = root / ".other_pdf_embedded_files.json"
    tracker_path.write_text(
        json.dumps(
            {
                "version": 1,
                "files": {
                    "Other|Batch|gone.pdf": {
                        "stamp": "1",
                        "category": "Batch",
                        "resource_type": "Other",
                        "document_id": "gone",
                        "source_path": "/app/resources/Other/Batch/pdf/gone.pdf",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    catalog_dir = tmp_path / "Catalog"
    catalog_dir.mkdir()
    catalog_json = catalog_dir / "catalog.json"
    catalog_json.write_text(
        json.dumps(
            [
                {
                    "document_id": "gone",
                    "source_path": "/app/resources/Other/Batch/pdf/gone.pdf",
                    "resource_type": "Other",
                    "category": "Batch",
                    "title": "Gone",
                }
            ]
        ),
        encoding="utf-8",
    )
    build_catalog_database(json_path=str(catalog_json), sqlite_path=str(catalog_dir / "catalog.sqlite"), overwrite=True)

    chroma_calls: list[str] = []

    monkeypatch.setenv("RESOURCES_ROOT", str(root))
    monkeypatch.setenv("CATALOG_DIR", str(catalog_dir))
    monkeypatch.setattr("corpus.corpus_purge.purge_corpus_document_embeddings", lambda *a, **k: 2)
    monkeypatch.setattr(
        "corpus.corpus_purge.ensure_document_purged_from_chroma",
        lambda agent, *, document_id, **kwargs: chroma_calls.append(document_id) or 1,
    )
    monkeypatch.setattr("corpus.corpus_purge._delete_chroma_where", lambda *a, **k: 0)

    stats = purge_orphaned_corpus_index(MagicMock())

    assert stats["tracker_purged_documents"] >= 1
    assert "Other" in stats["removed_resource_types"]
    assert catalog_document_ids_in_scope("Other", sqlite_path=str(catalog_dir / "catalog.sqlite")) == []
    assert json.loads(tracker_path.read_text(encoding="utf-8")).get("files") == {}


def test_purge_corpus_scope_removes_catalog_and_chroma_without_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from catalog.catalog_sqlite import (
        build_catalog_database,
        catalog_document_ids_in_scope,
    )

    root = tmp_path / "resources"
    rt = "Other"
    (root / rt / "Batch" / "pdf").mkdir(parents=True)

    catalog_dir = tmp_path / "Catalog"
    catalog_dir.mkdir()
    catalog_json = catalog_dir / "catalog.json"
    catalog_json.write_text(
        json.dumps(
            [
                {
                    "document_id": "orphan-doc",
                    "source_path": f"/app/resources/{rt}/Batch/pdf/file.pdf",
                    "resource_type": rt,
                    "category": "Batch",
                    "title": "Orphan",
                },
                {
                    "document_id": "keep-doc",
                    "source_path": "/app/resources/Publication/journal/pdf/stay.pdf",
                    "resource_type": "Publication",
                    "category": "journal",
                    "title": "Keep",
                },
            ]
        ),
        encoding="utf-8",
    )
    build_catalog_database(json_path=str(catalog_json), sqlite_path=str(catalog_dir / "catalog.sqlite"), overwrite=True)

    chroma_calls: list[str] = []

    def fake_ensure(agent, *, document_id, **kwargs):
        chroma_calls.append(document_id)
        return 3

    monkeypatch.setenv("CATALOG_DIR", str(catalog_dir))
    monkeypatch.setattr("corpus.corpus_purge.ensure_document_purged_from_chroma", fake_ensure)
    monkeypatch.setattr("corpus.corpus_purge._delete_chroma_where", lambda *a, **k: 0)

    stats = purge_corpus_scope(
        MagicMock(),
        resources_root=str(root),
        tracker_dir=str(root),
        resource_type=rt,
    )

    assert stats["catalog_sqlite_removed"] == 1
    assert stats["catalog_json_removed"] == 1
    assert "orphan-doc" in chroma_calls
    assert catalog_document_ids_in_scope(rt, sqlite_path=str(catalog_dir / "catalog.sqlite")) == []
    remaining = json.loads(catalog_json.read_text(encoding="utf-8"))
    assert len(remaining) == 1
    assert remaining[0]["document_id"] == "keep-doc"
