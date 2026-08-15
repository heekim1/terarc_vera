"""Chat attachment helpers."""

from chat.chat_attachments import (
    is_attachment_direct_query,
    truncate_attachment_block_for_direct_llm,
)


def test_is_attachment_direct_query_summarize_with_file():
    assert is_attachment_direct_query("summarize", has_attachments=True) is True
    assert is_attachment_direct_query("", has_attachments=True) is True
    assert is_attachment_direct_query("summarize", has_attachments=False) is False


def test_is_attachment_direct_query_any_prompt_without_corpus_intent():
    assert (
        is_attachment_direct_query(
            "What are the main conclusions in this paper about PTEN loss?",
            has_attachments=True,
        )
        is True
    )


def test_is_attachment_direct_query_skips_corpus_intent():
    assert (
        is_attachment_direct_query(
            "compare this to Predicine publications in the catalog",
            has_attachments=True,
        )
        is False
    )


def test_truncate_attachment_block_for_direct_llm():
    raw = "A" * 1000
    out = truncate_attachment_block_for_direct_llm(raw, max_chars=200)
    assert len(out) < len(raw)
    assert "omitted" in out
