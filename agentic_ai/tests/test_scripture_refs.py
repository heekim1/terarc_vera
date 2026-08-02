"""Tests for scripture reference → in-corpus marker expansion."""

from scripture_refs import scripture_keyword_terms, scripture_query_expansions


def test_korean_peter_verse_range_expands_to_markers():
    q = "베드로전서 1장 10절에서 20절은"
    terms = scripture_keyword_terms(q)
    assert "벧전1:10" in terms
    assert "벧전1:" in terms
    assert "벧전" in terms
    assert scripture_query_expansions(q)[0] == "벧전1:10"


def test_full_book_name_alone_still_gets_abbrev():
    terms = scripture_keyword_terms("베드로전서")
    assert terms == ["벧전"]


def test_english_1_peter_reference():
    terms = scripture_keyword_terms("1 Peter 1:10-20")
    assert "벧전1:10" in terms
    assert "벧전1:" in terms
