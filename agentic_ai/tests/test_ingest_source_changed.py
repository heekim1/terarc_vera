"""Ingest skip overrides: version upgrades and PDF content changes."""

from __future__ import annotations

from poster_pipeline import (
    _corpus_source_changed_since_indexed,
    _stamp_size_changed,
    _version_series_key,
)


def test_version_series_key_groups_delfi_filenames():
    assert _version_series_key("Delfi", "delfi_lung") == ("Delfi", "delfi_lung")
    assert _version_series_key("Delfi", "delfi_lung_v1.0") == ("Delfi", "delfi_lung")
    assert _version_series_key("Delfi", "delfi_lung_v2.0") == ("Delfi", "delfi_lung")


def test_version_series_key_different_categories_differ():
    assert _version_series_key("Delfi", "delfi_lung_v1.0") != _version_series_key(
        "Other", "delfi_lung_v1.0"
    )


def test_stamp_size_changed_ignores_mtime_only():
    assert not _stamp_size_changed("100-5000", "200-5000")
    assert _stamp_size_changed("100-5000", "200-6000")


def test_source_changed_only_on_size_not_mtime():
    changed, reason = _corpus_source_changed_since_indexed(
        saved_stamp="100-5000",
        current_stamp="200-5000",
    )
    assert not changed
    assert reason == ""

    changed, reason = _corpus_source_changed_since_indexed(
        saved_stamp="100-5000",
        current_stamp="200-6000",
    )
    assert changed
    assert reason == "PDF size changed"
