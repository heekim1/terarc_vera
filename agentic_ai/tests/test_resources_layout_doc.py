"""Tests for Word (.docx) corpus layout under resources/{type}/{category}/doc/."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from corpus.resources_layout import (
    CLASSIFIER_JSON_NAME,
    create_category_dirs,
    discover_resources,
    embedding_tracker_filename,
    media_tracker_bucket,
)


def test_media_tracker_bucket_docx_maps_to_doc():
    assert media_tracker_bucket("docx") == "doc"
    assert media_tracker_bucket("doc") == "doc"


def test_create_category_dirs_includes_doc():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        root.mkdir()
        create_category_dirs(str(root), "Publication", "journal")
        base = root / "Publication" / "journal"
        assert (base / "pdf").is_dir()
        assert (base / "png").is_dir()
        assert (base / "doc").is_dir()


def test_discover_resources_finds_docx_files():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        cat = root / "Guideline" / "Internal-only"
        (cat / "doc").mkdir(parents=True)
        docx = cat / "doc" / "policy.docx"
        docx.write_bytes(b"not-a-real-docx")

        found = discover_resources(str(root))
        doc_inputs = [i for i in found if i.media_format == "docx"]
        assert len(doc_inputs) == 1
        inp = doc_inputs[0]
        assert inp.resource_type == "Guideline"
        assert inp.category == "Internal-only"
        assert inp.content_type == "guideline_docx"
        assert inp.out_dir == (cat / "out" / "doc" / "policy").resolve()


def test_stem_document_id_keeps_hangul_and_cjk():
    from corpus.resources_layout import safe_document_id_from_name

    assert safe_document_id_from_name("1-01창세기.pdf") == "1-01창세기"
    assert safe_document_id_from_name("1-02출애굽기.pdf") == "1-02출애굽기"
    assert safe_document_id_from_name("临床报告.pdf") == "临床报告"


def test_embedding_tracker_filename_for_doc_bucket():
    assert embedding_tracker_filename("Publication", "docx") == ".publications_doc_embedded_files.json"
    assert embedding_tracker_filename("Poster", "docx") == ".posters_doc_embedded_files.json"


def test_process_resources_incrementally_ingests_docx(tmp_path, monkeypatch):
    """End-to-end: extract text, write classifier.json, update doc tracker."""
    from poster_pipeline import process_resources_incrementally

    root = tmp_path / "resources"
    cat = root / "Publication" / "notes"
    (cat / "doc").mkdir(parents=True)
    docx_path = cat / "doc" / "summary.docx"

    # Minimal valid docx (python-docx)
    from docx import Document

    doc = Document()
    doc.add_paragraph("Predicine assay overview for ingest test.")
    doc.save(str(docx_path))

    monkeypatch.setenv("INGEST_CLASSIFIER_USE_LLM", "false")

    docs, stats = process_resources_incrementally(
        str(root),
        str(root),
        chunk_size=400,
        chunk_overlap=40,
        defer_tracker_commit=True,
    )
    assert stats["processed"] == 1
    assert stats["failed"] == 0
    assert len(docs) >= 1

    out_dir = cat / "out" / "doc" / "summary"
    assert (out_dir / "extracted_text.md").is_file()
    md = (out_dir / "extracted_text.md").read_text(encoding="utf-8")
    assert "Predicine assay overview" in md
    assert (out_dir / CLASSIFIER_JSON_NAME).is_file()

    tracker_path = root / ".publications_doc_embedded_files.json"
    assert tracker_path.is_file()
    tracker = json.loads(tracker_path.read_text(encoding="utf-8"))
    assert any("summary.docx" in k for k in tracker.get("files", {}))
