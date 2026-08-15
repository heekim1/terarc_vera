"""Tests for corpus admin layout helpers."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from corpus.corpus_admin import (
    _safe_filename,
    create_category,
    create_resource_type,
    list_resources_layout,
    save_uploads,
    validate_new_resource_type_name,
)
from corpus.resources_layout import (
    CLASSIFIER_JSON_NAME,
    category_has_ingested_files,
    discover_resources,
    list_all_resource_types,
    list_category_dirs,
    list_pending_ingest_files,
    pending_ingest_file_count,
    validate_category_name,
    validate_resource_type_name,
)


def test_validate_resource_type_name_pascal_case():
    assert validate_resource_type_name("ClinicalReport") == "ClinicalReport"
    with pytest.raises(ValueError):
        validate_resource_type_name("lowercase")


def test_safe_filename_keeps_hangul_and_cjk():
    assert _safe_filename("2-27요한계시록.pdf") == "2-27요한계시록.pdf"
    assert _safe_filename("2-26유다서.pdf") == "2-26유다서.pdf"
    assert _safe_filename("临床报告-摘要.pdf") == "临床报告-摘要.pdf"
    # macOS often sends NFD Hangul; normalize to NFC for stable names.
    import unicodedata

    nfd_name = unicodedata.normalize("NFD", "2-27요한계시록.pdf")
    assert _safe_filename(nfd_name) == "2-27요한계시록.pdf"
    assert _safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert _safe_filename("report (final).pdf") == "report_final.pdf"


def test_validate_resource_type_name_hangul_and_cjk():
    assert validate_resource_type_name("임상보고서") == "임상보고서"
    assert validate_resource_type_name("临床报告") == "临床报告"
    assert validate_resource_type_name("임상_Report") == "임상_Report"
    with pytest.raises(ValueError):
        validate_resource_type_name("임상 보고서")  # spaces not allowed
    with pytest.raises(ValueError):
        validate_resource_type_name("123보고서")  # must start with a letter


def test_validate_category_name():
    assert validate_category_name("AACR-2025") == "AACR-2025"
    assert validate_category_name("Test1-cata1") == "Test1-cata1"
    assert validate_category_name("학술대회-2025") == "학술대회-2025"
    assert validate_category_name("会议-2025") == "会议-2025"
    with pytest.raises(ValueError):
        validate_category_name("out")


def test_tracker_basename_for_unicode_resource_type():
    from corpus.resources_layout import tracker_basename_for_resource_type

    a = tracker_basename_for_resource_type("임상보고서", "pdf")
    b = tracker_basename_for_resource_type("临床报告", "pdf")
    c = tracker_basename_for_resource_type("임상보고서", "pdf")
    assert a.startswith(".rt") and a.endswith("_pdf_embedded_files.json")
    assert b.startswith(".rt") and b.endswith("_pdf_embedded_files.json")
    assert a != b
    assert a == c
    assert tracker_basename_for_resource_type("MyReports", "png") == ".myreports_png_embedded_files.json"


def test_create_type_and_category_on_disk():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        root.mkdir()
        import os

        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            rt = create_resource_type("MyReports")
            assert rt["resource_type"] == "MyReports"
            cat = create_category("MyReports", "Batch-2026")
            assert cat["category"] == "Batch-2026"
            assert (root / "MyReports" / "Batch-2026" / "pdf").is_dir()
            assert (root / "MyReports" / "Batch-2026" / "doc").is_dir()
            layout = list_resources_layout()
            types = [t["resource_type"] for t in layout["resource_types"]]
            assert "MyReports" in types
            assert list_all_resource_types(str(root))[-1] == "MyReports"
            assert "Batch-2026" in list_category_dirs(str(root), "MyReports")
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_validate_new_resource_type_rejects_duplicate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        (root / "Test1").mkdir(parents=True)
        import os

        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            with pytest.raises(ValueError, match="already exists"):
                validate_new_resource_type_name("Test1")
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


@pytest.mark.asyncio
async def test_save_uploads_allows_additional_files_on_ingested_category():
    from unittest.mock import AsyncMock

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        out_dir = root / rt / cat / "out" / "doc1"
        out_dir.mkdir(parents=True)
        (out_dir / CLASSIFIER_JSON_NAME).write_text("{}", encoding="utf-8")
        pdf_dir = root / rt / cat / "pdf"
        pdf_dir.mkdir(parents=True)

        import os

        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            assert category_has_ingested_files(str(root), rt, cat)
            upload = AsyncMock()
            upload.filename = "extra.pdf"
            upload.read = AsyncMock(return_value=b"%PDF-1.4 test")
            result = await save_uploads(rt, cat, "pdf", [upload])
            assert result["saved"] == ["extra.pdf"]
            assert (pdf_dir / "extra.pdf").is_file()
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def _write_pdf_tracker(root: Path, rt: str, cat: str, pdf_path: Path) -> None:
    import json

    from corpus.resources_layout import corpus_tracker_key, tracker_basename_for_resource_type

    tracker_path = root / tracker_basename_for_resource_type(rt, "pdf")
    tracked = {corpus_tracker_key(rt, cat, str(pdf_path.resolve())): {"stamp": "done"}}
    tracker_path.write_text(json.dumps({"version": 1, "files": tracked}), encoding="utf-8")


def test_pending_ingest_detects_new_upload_in_ingested_category():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        out_dir = root / rt / cat / "out" / "pdf" / "existing"
        pdf_dir = root / rt / cat / "pdf"
        pdf_dir.mkdir(parents=True)
        existing = pdf_dir / "existing.pdf"
        existing.write_bytes(b"%PDF-1.4 old")
        out_dir.mkdir(parents=True)
        (out_dir / CLASSIFIER_JSON_NAME).write_text("{}", encoding="utf-8")
        (out_dir / "extracted_text.md").write_text("done", encoding="utf-8")
        (pdf_dir / "new_upload.pdf").write_bytes(b"%PDF-1.4 new")
        _write_pdf_tracker(root, rt, cat, existing)

        import os
        import time

        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            # Classifier newer than already-ingested source; only the new upload is pending.
            future = time.time() + 60
            os.utime(out_dir / CLASSIFIER_JSON_NAME, (future, future))
            os.utime(out_dir / "extracted_text.md", (future, future))
            assert category_has_ingested_files(str(root), rt, cat)
            assert pending_ingest_file_count(str(root)) == 1
            pending = list_pending_ingest_files(str(root))
            assert len(pending) == 1
            assert pending[0]["filename"] == "new_upload.pdf"
            assert pending[0]["resource_type"] == rt
            assert pending[0]["category"] == cat

            layout = list_resources_layout()
            assert layout["pending_ingest_count"] == 1
            rt_block = next(t for t in layout["resource_types"] if t["resource_type"] == rt)
            cat_block = next(c for c in rt_block["categories"] if c["category"] == cat)
            by_name = {f["name"]: f for f in cat_block["pdf_files"]}
            assert by_name["new_upload.pdf"]["pending_ingest"] is True
            assert by_name["existing.pdf"]["pending_ingest"] is False
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_pending_ingest_until_tracker_written():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        pdf_dir = root / rt / cat / "pdf"
        out_dir = root / rt / cat / "out" / "pdf" / "NHEB"
        pdf_dir.mkdir(parents=True)
        pdf = pdf_dir / "NHEB.pdf"
        pdf.write_bytes(b"%PDF-1.4 bible")
        out_dir.mkdir(parents=True)
        (out_dir / CLASSIFIER_JSON_NAME).write_text("{}", encoding="utf-8")
        (out_dir / "extracted_text.md").write_text("extracted", encoding="utf-8")

        import os
        import time

        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            future = time.time() + 60
            os.utime(out_dir / CLASSIFIER_JSON_NAME, (future, future))
            os.utime(out_dir / "extracted_text.md", (future, future))
            pending = list_pending_ingest_files(str(root))
            assert [p["filename"] for p in pending] == ["NHEB.pdf"]

            _write_pdf_tracker(root, rt, cat, pdf)
            assert list_pending_ingest_files(str(root)) == []
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_pending_ingest_frozen_while_ingest_job_running():
    from unittest import mock

    from ingest_jobs.ingest_job_store import write_job

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        catalog = Path(tmp) / "Catalog"
        catalog.mkdir()
        rt = "Guideline"
        cat = "Internal-only"
        pdf_dir = root / rt / cat / "pdf"
        out_dir = root / rt / cat / "out" / "pdf" / "NHEB"
        pdf_dir.mkdir(parents=True)
        pdf = pdf_dir / "NHEB.pdf"
        pdf.write_bytes(b"%PDF-1.4 bible")
        out_dir.mkdir(parents=True)
        (out_dir / CLASSIFIER_JSON_NAME).write_text("{}", encoding="utf-8")
        (out_dir / "extracted_text.md").write_text("extracted", encoding="utf-8")
        _write_pdf_tracker(root, rt, cat, pdf)

        import os
        import time

        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            future = time.time() + 60
            os.utime(out_dir / CLASSIFIER_JSON_NAME, (future, future))
            os.utime(out_dir / "extracted_text.md", (future, future))
            with mock.patch("ingest_jobs.ingest_job_store.get_catalog_dir", return_value=str(catalog)):
                assert list_pending_ingest_files(str(root)) == []
                write_job(
                    "job1",
                    status="queued",
                    message="running",
                    pending_files=[
                        {
                            "resource_type": rt,
                            "category": cat,
                            "filename": "NHEB.pdf",
                            "media_format": "pdf",
                            "document_id": "NHEB",
                        }
                    ],
                )
                pending = list_pending_ingest_files(str(root))
                assert [p["filename"] for p in pending] == ["NHEB.pdf"]
                layout = list_resources_layout()
                rt_block = next(t for t in layout["resource_types"] if t["resource_type"] == rt)
                cat_block = next(c for c in rt_block["categories"] if c["category"] == cat)
                by_name = {f["name"]: f for f in cat_block["pdf_files"]}
                assert by_name["NHEB.pdf"]["pending_ingest"] is True

                write_job("job1", status="completed", message="done")
                assert list_pending_ingest_files(str(root)) == []
        finally:
            os.environ.pop("RESOURCES_ROOT", None)
