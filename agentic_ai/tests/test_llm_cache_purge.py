"""LLM cache invalidation helpers for corpus changes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from corpus.corpus_purge import (
    clear_llm_cache,
    llm_cache_terms_for_document,
    purge_llm_cache_matching,
)


def test_llm_cache_terms_include_version_series():
    terms = llm_cache_terms_for_document(
        document_id="Predicine_Bioinformatics_FAQ_v2.0b",
        filename="Predicine_Bioinformatics_FAQ_v2.0b.docx",
        source_path="/app/resources/Guideline/Internal-only/doc/Predicine_Bioinformatics_FAQ_v2.0b.docx",
    )
    assert "Predicine_Bioinformatics_FAQ_v2.0b" in terms
    assert "Predicine_Bioinformatics_FAQ" in terms
    assert "Predicine_Bioinformatics_FAQ_v2.0b.docx" in terms


def test_clear_llm_cache_removes_all_rows(tmp_path, monkeypatch):
    cache = tmp_path / ".langchain_cache.db"
    conn = sqlite3.connect(str(cache))
    conn.execute(
        "CREATE TABLE full_llm_cache (prompt TEXT, response TEXT, idx INTEGER)"
    )
    conn.execute(
        "INSERT INTO full_llm_cache (prompt, response, idx) VALUES (?, ?, 0)",
        ("G12C artifact?", "I don't have specific information"),
    )
    conn.execute(
        "INSERT INTO full_llm_cache (prompt, response, idx) VALUES (?, ?, 1)",
        ("other", "ok"),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr("corpus.corpus_purge._llm_cache_db_path", lambda: cache)
    removed = clear_llm_cache()
    assert removed == 2
    conn = sqlite3.connect(str(cache))
    assert conn.execute("SELECT COUNT(*) FROM full_llm_cache").fetchone()[0] == 0
    conn.close()


def test_purge_llm_cache_matching_series_term(tmp_path, monkeypatch):
    cache = tmp_path / ".langchain_cache.db"
    conn = sqlite3.connect(str(cache))
    conn.execute(
        "CREATE TABLE full_llm_cache (prompt TEXT, response TEXT, idx INTEGER)"
    )
    conn.execute(
        "INSERT INTO full_llm_cache (prompt, response, idx) VALUES (?, ?, 0)",
        ("Q", "See Predicine_Bioinformatics_FAQ_v1.0b.docx"),
    )
    conn.execute(
        "INSERT INTO full_llm_cache (prompt, response, idx) VALUES (?, ?, 1)",
        ("Q2", "unrelated answer"),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr("corpus.corpus_purge._llm_cache_db_path", lambda: cache)
    terms = llm_cache_terms_for_document(
        document_id="Predicine_Bioinformatics_FAQ_v2.0b",
        filename="Predicine_Bioinformatics_FAQ_v2.0b.docx",
    )
    removed = purge_llm_cache_matching(terms)
    assert removed == 1
    conn = sqlite3.connect(str(cache))
    left = conn.execute("SELECT response FROM full_llm_cache").fetchall()
    conn.close()
    assert left == [("unrelated answer",)]
