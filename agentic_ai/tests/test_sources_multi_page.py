"""Sources appendix lists documents without page numbers."""

from types import SimpleNamespace

from agent import UnifiedDataAgent


def test_format_sources_compact_omits_page():
    doc = SimpleNamespace(
        page_content="facilitation payments are prohibited",
        metadata={
            "source": "/app/resources/Hr/Internal-only/pdf/Anti_Corruption_Policy.pdf",
            "title": "Anti-Corruption Policy",
            "resource_type": "Hr",
            "category": "Internal-only",
            "page": 3,
            "document_id": "Anti_Corruption_Policy",
        },
    )
    answer = (
        "근거:\n"
        "— Personalis Anti-Corruption Policy, Page 3\n"
        "— Personalis Anti-Corruption Policy, Page 4~5\n"
    )
    block = UnifiedDataAgent._format_sources_compact([doc], answer=answer)
    assert "Anti-Corruption Policy" in block
    assert "Page " not in block
    assert "Attachment" not in block
    assert block.count("\n") <= 1 or block.strip().count("\n") == 0 or len([ln for ln in block.splitlines() if ln.strip()]) == 1
