"""FAQ docx chunking keeps each Q&A block intact for retrieval."""

from __future__ import annotations

from poster_pipeline import _build_documents, _faq_markdown_sections


SAMPLE_FAQ = """\
LEGEND
1. Variant Calling
Q1: First question here?
Answer: First answer here with enough text to matter.
Q2: Were copy number values (DNA CNV) updated to normalized copy numbers, including prior batches? Why do some QC-passing samples have no alterations or QC summary details?
Answer: The Variant_Value field description has been updated to reflect normalized copy number for CNV. All DNA CNV variant values, including specimens from prior batches, have been updated accordingly.
Samples passing library QC with no alterations reported: A sample may pass library QC (sufficient DNA input, library yield, and on-target rate) yet fail downstream NGS QC (e.g., insufficient unique read depth after deduplication) or yield no detected alterations above reporting thresholds. Where NGS QC failure is the reason no alterations are reported, this must be explicitly flagged in the QC Summary column. Samples where this distinction is unclear have been escalated for review.
Q3: Third question?
Answer: Third answer.
"""


def test_faq_markdown_sections_splits_on_q_blocks():
    sections = _faq_markdown_sections(SAMPLE_FAQ)
    assert sections is not None
    assert any(s.strip().startswith("Q2:") for s in sections)


def test_faq_q2_answer_not_split_across_chunks():
    docs = _build_documents(
        source_path="FAQ.docx",
        poster_id="Predicine_Bioinformatics_FAQ_v1.1",
        page_texts=[{"page": 1, "markdown": SAMPLE_FAQ}],
        page_image_urls={},
        chunk_size=1000,
        chunk_overlap=200,
        content_type="guideline_docx",
    )
    q2_chunks = [d for d in docs if "Q2:" in d.page_content]
    assert len(q2_chunks) == 1
    text = q2_chunks[0].page_content
    assert "library QC" in text
    assert "NGS QC" in text
    assert "QC Summary" in text
    assert "escalated" in text
