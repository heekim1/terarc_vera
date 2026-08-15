"""Purge removes full out/ dirs including extracted_text.md and classifier.json."""

from __future__ import annotations

from pathlib import Path

from corpus.corpus_purge import remove_corpus_out_dir
from corpus.resources_layout import CLASSIFIER_JSON_NAME


def test_remove_corpus_out_dir_deletes_extract_and_classifier(tmp_path: Path):
    out = tmp_path / "out" / "pdf" / "delfi_lung"
    out.mkdir(parents=True)
    (out / "extracted_text.md").write_text("old text", encoding="utf-8")
    (out / CLASSIFIER_JSON_NAME).write_text("{}", encoding="utf-8")
    (out / "images").mkdir()
    (out / "images" / "page1.png").write_bytes(b"png")

    assert remove_corpus_out_dir(out)
    assert not out.exists()
