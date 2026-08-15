"""Tests for Guideline venue label and version ingest helpers."""

from corpus.resources_layout import logical_document_series, venue_label_from_layout


def test_guideline_internal_only_venue_is_internal():
    assert (
        venue_label_from_layout(
            resource_type="Guideline",
            category="Internal-only",
        )
        == "INTERNAL"
    )


def test_logical_series_groups_faq_versions():
    assert logical_document_series("Predicine_Bioinformatics_FAQ_v1.0b") == (
        "Predicine_Bioinformatics_FAQ"
    )
    assert logical_document_series("Predicine_Bioinformatics_FAQ_v1.1") == (
        "Predicine_Bioinformatics_FAQ"
    )
