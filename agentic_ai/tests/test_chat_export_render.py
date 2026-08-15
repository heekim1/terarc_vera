"""Chat export markdown table rendering."""

from __future__ import annotations

from chat.chat_export_render import (
    _inline_md_to_pdf_markup,
    build_pdf_table_flowable,
    build_pdf_text_flowables,
    message_content_to_html,
    message_content_to_plain,
    pdf_table_column_widths,
    render_table_html,
    split_export_blocks,
)
from server import _export_chat_room_pdf, _room_transcript_html, _room_transcript_text


SAMPLE_TABLE = """RUO (Research Use Only) Assays

| Assay Name | Sample Type | Regulatory Status | Key Features |
|---|---|---|---|
| PredicineALERT™ | Blood/Plasma, Urine | RUO | Methylation-based MRD |
| PredicineSCORE™ | Urine, CSF | RUO | Low-pass WGS |
"""

FFPE_SAMPLE = """## Predicine FFPE Sample Requirements

### Slide Thickness & Number

| Parameter | Requirement |
| --- | --- |
| **Slide thickness** | **5 µm** |
| **Number of slides/curls** | **5 – 10 FFPE slides or curls** |

> ⚠️ *A corresponding H&E section from the same tissue block used for nucleic acid extraction is used to assess sample adequacy.*
"""


def test_split_export_blocks_finds_table() -> None:
    blocks = split_export_blocks(SAMPLE_TABLE)
    assert len(blocks) == 2
    assert blocks[0].lines[0].startswith("RUO")
    assert blocks[1].header[0] == "Assay Name"
    assert len(blocks[1].rows) == 2


def test_message_content_to_html_renders_table_tags() -> None:
    html_out = message_content_to_html(SAMPLE_TABLE)
    assert "<table class=\"export-table\">" in html_out
    assert "<th>Assay Name</th>" in html_out
    assert "PredicineALERT™" in html_out
    assert "<td>RUO</td>" in html_out
    assert "|---|" not in html_out


def test_message_content_to_plain_formats_table_columns() -> None:
    plain = message_content_to_plain(SAMPLE_TABLE)
    assert "Assay Name" in plain
    assert "PredicineALERT™" in plain
    assert "|" in plain
    assert "---" in plain
    assert "|---|" not in plain


def test_message_content_to_plain_strips_markdown_from_ffpe_sample() -> None:
    plain = message_content_to_plain(FFPE_SAMPLE)
    assert "Predicine FFPE Sample Requirements" in plain
    assert "Slide Thickness & Number" in plain
    assert "Slide thickness" in plain
    assert "5 µm" in plain
    assert "**" not in plain
    assert "###" not in plain
    assert "####" not in plain
    assert "»" in plain
    assert "A corresponding H&E section" in plain


def test_message_content_to_html_renders_sources_header() -> None:
    content = "📚 **Sources:**\n1. European Urology: Combined cfDNA study (Page 2)\n"
    html_out = message_content_to_html(content)
    assert "sources-header" in html_out
    assert "<strong>Sources:</strong>" in html_out
    assert "**Sources:**" not in html_out
    assert "European Urology" in html_out


def test_message_content_to_html_renders_h4_and_blockquote() -> None:
    content = "#### Finding 1: ACE Inhibitor\n\n> Residual oxidative stress persists.\n"
    html_out = message_content_to_html(content)
    assert "<h5>Finding 1: ACE Inhibitor</h5>" in html_out
    assert "export-blockquote" in html_out
    assert "Residual oxidative stress persists." in html_out
    assert "####" not in html_out


def test_room_transcript_html_includes_rendered_table() -> None:
    payload = {
        "topic": "Assays",
        "id": "room-1",
        "created_at": "2026-06-08T00:00:00Z",
        "updated_at": "2026-06-08T00:00:00Z",
        "messages": [
            {
                "role": "assistant",
                "content": SAMPLE_TABLE,
                "timestamp": "2026-06-08T00:01:00Z",
            }
        ],
    }
    html_doc = _room_transcript_html(payload)
    assert "<table class=\"export-table\">" in html_doc
    assert "<pre>" not in html_doc


def test_room_transcript_text_formats_table() -> None:
    payload = {
        "topic": "Assays",
        "id": "room-1",
        "created_at": "2026-06-08T00:00:00Z",
        "updated_at": "2026-06-08T00:00:00Z",
        "messages": [
            {
                "role": "assistant",
                "content": SAMPLE_TABLE,
                "timestamp": "2026-06-08T00:01:00Z",
            }
        ],
    }
    text = _room_transcript_text(payload)
    assert "PredicineALERT™" in text
    assert "|---|" not in text


def test_render_table_html_escapes_script() -> None:
    html_out = render_table_html(["Col"], [["<script>alert(1)</script>"]])
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out


def test_build_pdf_table_flowable_renders_bold_cells(tmp_path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate

    out = tmp_path / "bold-table.pdf"
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out), pagesize=letter)
    header = ["Parameter", "Requirement"]
    rows = [
        ["**Collection tubes**", "EDTA, Streck, or equivalent"],
        ["**Shipment conditions**", "Frozen on dry ice"],
    ]
    flowable = build_pdf_table_flowable(header, rows, doc.width, styles)
    # Inspect generated cell markup before PDF build.
    assert flowable._cellvalues[1][0].text == "<b>Collection tubes</b>"
    doc.build([flowable])
    assert out.is_file()


def test_build_pdf_table_flowable_smoke(tmp_path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate

    out = tmp_path / "table.pdf"
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out), pagesize=letter)
    header = ["Assay Name", "Sample Type", "Regulatory Status", "Key Features"]
    rows = [
        ["PredicineALERT™", "Blood/Plasma, Urine", "RUO", "Methylation-based MRD; personalized panel"],
        ["PredicineSCORE™", "Urine, Urine Supernatant, CSF", "RUO", "Low-pass WGS; CNA, CNL, CNB, TF"],
        ["PredicineEPIC™", "Blood/Plasma, Urine, CSF", "RUO", "Whole-genome DNA methylation"],
        ["PredicineRNA™", "Blood/Plasma", "RUO", "cfRNA; SNV, Fusion, Splicing"],
    ]
    flowable = build_pdf_table_flowable(header, rows, doc.width, styles)
    doc.build([flowable])
    assert out.is_file()
    assert out.stat().st_size > 500


def test_pdf_table_column_widths_fit_page() -> None:
    header = ["Assay Name", "Sample Type", "Regulatory Status", "Key Features"]
    rows = [
        ["PredicineALERT™", "Blood/Plasma, Urine", "RUO", "Methylation-based MRD; personalized panel"],
        ["PredicineSCORE™", "Urine, Urine Supernatant, CSF", "RUO", "Low-pass WGS; CNA, CNL, CNB, TF"],
    ]
    widths = pdf_table_column_widths(header, rows, available_width=500.0)
    assert len(widths) == 4
    assert sum(widths) <= 500.01


def test_pdf_inline_markup_handles_bold_and_heading_text() -> None:
    markup = _inline_md_to_pdf_markup("**RUO** (Research Use Only)")
    assert "<b>RUO</b>" in markup
    assert "**" not in markup


def test_build_pdf_text_flowables_heading_and_bold() -> None:
    from reportlab.lib.styles import getSampleStyleSheet

    styles = getSampleStyleSheet()
    flowables = build_pdf_text_flowables(
        ["### RUO (Research Use Only) Assays", "Status: **RUO** only."],
        styles,
    )
    assert len(flowables) == 2
    assert flowables[0].text == "RUO (Research Use Only) Assays"
    assert "<b>RUO</b>" in flowables[1].text


def test_export_chat_room_pdf_renders_markdown(tmp_path) -> None:
    out = tmp_path / "markdown.pdf"
    payload = {
        "topic": "Assays",
        "id": "room-md",
        "created_at": "2026-06-08T00:00:00Z",
        "updated_at": "2026-06-08T00:00:00Z",
        "messages": [
            {
                "role": "assistant",
                "content": "### RUO Assays\n\n**PredicineALERT™** is RUO.",
                "timestamp": "2026-06-08T00:01:00Z",
            }
        ],
    }
    _export_chat_room_pdf(payload, str(out))
    assert out.is_file()
    assert out.stat().st_size > 500


def test_export_chat_room_pdf_preserves_cjk(tmp_path) -> None:
    """Helvetica cannot draw Hangul/Han; export must use a Unicode font."""
    out = tmp_path / "cjk.pdf"
    ko = "한글 테스트: FlowInit 작업을 시작합니다."
    zh = "中文测试：启动 FlowInit 任务。"
    payload = {
        "topic": "FAQ-CJK",
        "id": "room-cjk",
        "created_at": "2026-07-17T00:00:00Z",
        "updated_at": "2026-07-17T00:00:00Z",
        "messages": [
            {"role": "user", "content": ko, "timestamp": "2026-07-17T00:01:00Z"},
            {"role": "assistant", "content": zh, "timestamp": "2026-07-17T00:02:00Z"},
        ],
    }
    _export_chat_room_pdf(payload, str(out))
    assert out.is_file()
    assert out.stat().st_size > 500

    import fitz  # PyMuPDF

    text = "".join(page.get_text() for page in fitz.open(str(out)))
    assert "한글" in text
    assert "中文" in text
    assert "FlowInit" in text
