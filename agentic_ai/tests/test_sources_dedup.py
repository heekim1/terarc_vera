from agent import UnifiedDataAgent


def test_strip_sources_header_with_closing_bold_markers():
    answer = (
        "Answer body about mPDAC.\n\n"
        "📚 **Sources:**\n"
        "1. Nature Communications: DNA Repair study (Page 1)\n"
        "2. Frontiers in Medicine: KRAS ctDNA paper (Page 18)"
    )
    stripped = UnifiedDataAgent._strip_all_sources_blocks(answer)
    assert "📚" not in stripped
    assert "Nature Communications" not in stripped
    assert "Answer body" in stripped


def test_duplicate_sources_collapsed_before_appendix():
    llm_block = (
        "Answer body.\n\n"
        "📚 **Sources:**\n"
        "1. Nature Communications: DNA Repair study (Page 1)\n"
        "2. Frontiers in Medicine: KRAS ctDNA paper (Page 18)"
    )
    appendix = (
        "📚 **Sources:**\n"
        "1. [Nature Communications](/source-file?name=pa7.pdf&page=2)\n"
        "2. [Nature Communications trial](/source-file?name=pa7-trial.pdf&page=0)"
    )
    cleaned = UnifiedDataAgent._strip_llm_authored_sources_block(llm_block)
    merged = f"{cleaned.rstrip()}\n\n{appendix}"
    final = UnifiedDataAgent._ensure_single_sources_appendix(merged)
    assert final.count("📚") == 1
    assert "/source-file?" in final
    assert "Frontiers in Medicine" not in final


def test_ensure_single_sources_prefers_canonical_block():
    answer = (
        "Body.\n\n"
        "📚 **Sources:**\n"
        "1. LLM citation (Page 1)\n\n"
        "📚 **Sources:**\n"
        "1. [Canonical](/source-file?name=study.pdf&page=0)"
    )
    final = UnifiedDataAgent._ensure_single_sources_appendix(answer)
    assert final.count("📚") == 1
    assert "/source-file?" in final
    assert "LLM citation" not in final
