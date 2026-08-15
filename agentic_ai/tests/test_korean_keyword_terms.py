"""Korean keyword hygiene for corpus search (조사 stripping)."""

from agent import UnifiedDataAgent


def test_strip_josa_from_airosolution_query():
    assert UnifiedDataAgent._strip_korean_josa("에이아이로솔루션에") == "에이아이로솔루션"
    assert UnifiedDataAgent._strip_korean_josa("에이아이로솔루션") == "에이아이로솔루션"


def test_keyword_variants_include_stem_and_lowercase():
    variants = UnifiedDataAgent._keyword_term_variants("에이아이로솔루션에")
    assert "에이아이로솔루션에" in variants
    assert "에이아이로솔루션" in variants
    assert "AiroSolution".lower() in UnifiedDataAgent._keyword_term_variants("AiroSolution")


def test_lexical_terms_include_josa_stem():
    terms = UnifiedDataAgent._extract_query_terms("에이아이로솔루션에 대하여 설명해줘")
    assert "에이아이로솔루션" in terms
