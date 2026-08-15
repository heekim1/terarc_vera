"""Keep-only-newest logic for versioned corpus filenames (FAQ_v1.0b → FAQ_v1.1)."""

from __future__ import annotations

from pathlib import Path

from corpus.resources_layout import (
    CorpusInput,
    filename_version_sort_key,
    logical_document_series,
    partition_corpus_inputs_by_latest,
    partition_corpus_inputs_by_latest_grouped,
    pick_latest_version_inputs,
)


def _inp(
    *,
    category: str,
    stem: str,
    resource_type: str = "Guideline",
) -> CorpusInput:
    p = Path(f"/tmp/{stem}.docx")
    return CorpusInput(
        abs_path=p,
        resource_type=resource_type,
        category=category,
        conference=None,
        year=None,
        media_format="docx",
        content_type="guideline_docx",
        document_id=stem,
        out_dir=Path(f"/tmp/out/{stem}"),
        app_source_path=f"/app/resources/{resource_type}/{category}/doc/{stem}.docx",
    )


def test_logical_document_series_strips_version_suffix():
    assert logical_document_series("Predicine_Bioinformatics_FAQ_v1.0b") == "Predicine_Bioinformatics_FAQ"
    assert logical_document_series("report_v2") == "report"
    assert logical_document_series("no_version_here") == "no_version_here"


def test_filename_version_sort_key_orders_versions():
    assert filename_version_sort_key("doc_v1.0b") < filename_version_sort_key("doc_v1.1")
    assert filename_version_sort_key("doc_v1.1") < filename_version_sort_key("doc_v2.0")


def test_pick_latest_version_inputs_keeps_newest_only():
    old = _inp(category="Internal-only", stem="Predicine_Bioinformatics_FAQ_v1.0b")
    new = _inp(category="Internal-only", stem="Predicine_Bioinformatics_FAQ_v1.1")
    other = _inp(category="Internal-only", stem="Unrelated_Guide_v1.0")
    active, older_versions = pick_latest_version_inputs([old, new, other])
    assert {i.document_id for i in active} == {
        "Predicine_Bioinformatics_FAQ_v1.1",
        "Unrelated_Guide_v1.0",
    }
    assert [i.document_id for i in older_versions] == ["Predicine_Bioinformatics_FAQ_v1.0b"]


def test_partition_corpus_inputs_by_latest_three_faq_versions():
    v0 = _inp(category="Internal-only", stem="Predicine_Bioinformatics_FAQ_v1.0b")
    v1 = _inp(category="Internal-only", stem="Predicine_Bioinformatics_FAQ_v1.1")
    v3 = _inp(category="Internal-only", stem="Predicine_Bioinformatics_FAQ_v1.3")
    active, older = partition_corpus_inputs_by_latest([v0, v1, v3])
    assert [i.document_id for i in active] == ["Predicine_Bioinformatics_FAQ_v1.3"]
    assert {i.document_id for i in older} == {
        "Predicine_Bioinformatics_FAQ_v1.0b",
        "Predicine_Bioinformatics_FAQ_v1.1",
    }


def test_partition_corpus_inputs_by_latest_grouped():
    v1 = _inp(category="Internal-only", stem="Predicine_Bioinformatics_FAQ_v1.1")
    v3 = _inp(category="Internal-only", stem="Predicine_Bioinformatics_FAQ_v1.3")
    active_grouped, older_grouped = partition_corpus_inputs_by_latest_grouped([v1, v3])
    key = ("Guideline", "doc")
    assert [i.document_id for i in active_grouped[key]] == ["Predicine_Bioinformatics_FAQ_v1.3"]
    assert [i.document_id for i in older_grouped[key]] == ["Predicine_Bioinformatics_FAQ_v1.1"]


def test_unversioned_defil_not_purged_alongside_delfi_v1():
    """Unversioned defil_fragmentomic is not an older version of delfi_lung_v1.0."""
    defil = _inp(
        category="Delfi",
        stem="defil_fragmentomic",
        resource_type="Other",
    )
    delfi_old = _inp(category="Delfi", stem="delfi_lung", resource_type="Other")
    delfi_new = _inp(category="Delfi", stem="delfi_lung_v1.0", resource_type="Other")
    active, older = pick_latest_version_inputs([defil, delfi_old, delfi_new])
    assert {i.document_id for i in active} == {"defil_fragmentomic", "delfi_lung_v1.0"}
    assert [i.document_id for i in older] == ["delfi_lung"]


def test_unversioned_base_purged_when_versioned_winner_exists():
    base = _inp(category="Delfi", stem="delfi_lung", resource_type="Other")
    v1 = _inp(category="Delfi", stem="delfi_lung_v1.0", resource_type="Other")
    active, older = pick_latest_version_inputs([base, v1])
    assert [i.document_id for i in active] == ["delfi_lung_v1.0"]
    assert [i.document_id for i in older] == ["delfi_lung"]

