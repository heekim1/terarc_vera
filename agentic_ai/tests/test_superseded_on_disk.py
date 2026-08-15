"""Superseded / purged-on-disk flags for admin layout."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from corpus.corpus_admin import list_resources_layout
from corpus.resources_layout import (
    CLASSIFIER_JSON_NAME,
    corpus_tracker_key,
    list_purged_on_disk_files,
    list_superseded_on_disk_files,
    tracker_basename_for_resource_type,
)


def _write_classifier(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CLASSIFIER_JSON_NAME).write_text("{}", encoding="utf-8")
    (out_dir / "extracted_text.md").write_text("# doc", encoding="utf-8")


def test_list_superseded_on_disk_files_marks_older_versions():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        doc_dir = root / rt / cat / "doc"
        doc_dir.mkdir(parents=True)
        (doc_dir / "Predicine_Bioinformatics_FAQ_v1.0b.docx").write_bytes(b"old")
        (doc_dir / "Predicine_Bioinformatics_FAQ_v1.3.docx").write_bytes(b"new")

        os.environ["RESOURCES_ROOT"] = str(root)
        os.environ["INGEST_KEEP_LATEST_VERSION"] = "true"
        try:
            superseded = list_superseded_on_disk_files(str(root))
            assert (rt, cat, "doc", "Predicine_Bioinformatics_FAQ_v1.0b.docx") in superseded
            assert (rt, cat, "doc", "Predicine_Bioinformatics_FAQ_v1.3.docx") not in superseded
        finally:
            os.environ.pop("RESOURCES_ROOT", None)
            os.environ.pop("INGEST_KEEP_LATEST_VERSION", None)


def test_purged_badge_only_after_newer_version_ingested():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        doc_dir = root / rt / cat / "doc"
        doc_dir.mkdir(parents=True)
        old_path = doc_dir / "Predicine_Bioinformatics_FAQ_v1.0b.docx"
        new_path = doc_dir / "Predicine_Bioinformatics_FAQ_v1.3.docx"
        old_path.write_bytes(b"old")
        new_path.write_bytes(b"new")

        old_out = doc_dir.parent / "out" / "doc" / "Predicine_Bioinformatics_FAQ_v1.0b"
        _write_classifier(old_out)

        os.environ["RESOURCES_ROOT"] = str(root)
        os.environ["INGEST_KEEP_LATEST_VERSION"] = "true"
        try:
            layout = list_resources_layout()
            rt_block = next(t for t in layout["resource_types"] if t["resource_type"] == rt)
            cat_block = next(c for c in rt_block["categories"] if c["category"] == cat)
            by_name = {f["name"]: f for f in cat_block["doc_files"]}
            assert by_name["Predicine_Bioinformatics_FAQ_v1.0b.docx"]["purged"] is False
            assert by_name["Predicine_Bioinformatics_FAQ_v1.3.docx"]["pending_ingest"] is True

            new_out = doc_dir.parent / "out" / "doc" / "Predicine_Bioinformatics_FAQ_v1.3"
            _write_classifier(new_out)

            tracker_name = tracker_basename_for_resource_type(rt, "doc")
            tracker_path = root / tracker_name
            tracked = {
                corpus_tracker_key(rt, cat, str(new_path.resolve())): {"stamp": "new"},
            }
            tracker_path.write_text(json.dumps({"version": 1, "files": tracked}), encoding="utf-8")

            import shutil

            shutil.rmtree(old_out)

            purged = list_purged_on_disk_files(str(root))
            assert (rt, cat, "doc", "Predicine_Bioinformatics_FAQ_v1.0b.docx") in purged

            layout = list_resources_layout()
            rt_block = next(t for t in layout["resource_types"] if t["resource_type"] == rt)
            cat_block = next(c for c in rt_block["categories"] if c["category"] == cat)
            by_name = {f["name"]: f for f in cat_block["doc_files"]}
            assert by_name["Predicine_Bioinformatics_FAQ_v1.0b.docx"]["purged"] is True
            assert by_name["Predicine_Bioinformatics_FAQ_v1.3.docx"]["purged"] is False
        finally:
            os.environ.pop("RESOURCES_ROOT", None)
            os.environ.pop("INGEST_KEEP_LATEST_VERSION", None)
