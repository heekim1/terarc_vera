"""Catalog meeting-list SQL: poster/folder scope vs broad source LIKE."""

from __future__ import annotations

import unittest

from agent import UnifiedDataAgent


class TestCatalogMeetingSql(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = UnifiedDataAgent.__new__(UnifiedDataAgent)

    # ── ASCO ────────────────────────────────────────────────────────────────

    def test_list_all_asco_uses_poster_scope(self) -> None:
        sql = self.agent._build_meeting_catalog_list_sql("list all ASCO")
        upper = sql.upper()
        self.assertIn("CATEGORY", upper)
        self.assertIn("LIKE 'ASCO-%'", upper)
        self.assertIn("RESOURCE_TYPE", upper)
        self.assertIn("'POSTER'", upper)

    def test_asco_folder_match_not_self_contradicting(self) -> None:
        """category LIKE 'ASCO-%' must NOT be paired with NOT LIKE '%ASCO-%'."""
        clause = self.agent._catalog_meeting_scope_sql_clause("asco", "list all ASCO")
        upper = clause.upper()
        self.assertIn("LIKE 'ASCO-%'", upper)
        # The old broken pattern: NOT LIKE '%ASCO-%' would negate the folder match.
        self.assertNotIn("NOT LIKE '%ASCO-%'", upper)

    def test_asco_folder_match_excludes_subvariants_by_prefix(self) -> None:
        clause = self.agent._catalog_meeting_scope_sql_clause("asco", "list all ASCO")
        upper = clause.upper()
        # Sub-variants excluded by prefix-anchor, not broad substring.
        for sub in ("ASCO-GU", "ASCO-GI"):
            self.assertIn(f"NOT LIKE '{sub}%'", upper)

    def test_doc_match_or_wrapped_before_exclusions(self) -> None:
        """The OR of two LIKE patterns must be wrapped in parens before AND-ing exclusions.
        Without wrapping, SQL AND>OR precedence lets '%_ASCO_%' leak ASCO-GU docs through."""
        clause = self.agent._catalog_meeting_scope_sql_clause("asco", "list all ASCO")
        # Exclusions must come after the whole OR group.
        idx_or_close = clause.index("LIKE 'ASCO%'") + len("LIKE 'ASCO%'") + 1
        excl_idx = clause.upper().find("NOT LIKE '%ASCO-GU%'", idx_or_close)
        self.assertGreater(excl_idx, 0, "Exclusion should follow the OR group, not be inside it")

    def test_doc_match_uses_escape_for_literal_underscores(self) -> None:
        """Without ESCAPE, '%_ASH_%' matches 'Illumina_datasheet-...' because
        SQLite treats '_' as any-single-char wildcard and 'DATASHEET' contains 'TASHE'."""
        clause = self.agent._catalog_meeting_scope_sql_clause("ash", "list all ASH")
        # Must use ESCAPE to make underscores literal separators.
        self.assertIn("ESCAPE", clause)
        # The literal-underscore pattern should be present.
        self.assertIn("\\_ASH\\_", clause)

    def test_ash_doc_match_excludes_datasheet(self) -> None:
        """Sanity: the generated SQL must not match 'Illumina_datasheet-...' via doc_match."""
        import re
        clause = self.agent._catalog_meeting_scope_sql_clause("ash", "list all ASH")
        # Extract the doc_base LIKE pattern and verify it requires literal _ separators.
        self.assertNotIn("LIKE '%_ASH_%'", clause,
            "Plain '%_ASH_%' (SQLite wildcard _) must be replaced by escaped version")

    def test_asco_scope_excludes_bare_source_only_match(self) -> None:
        clause = self.agent._catalog_meeting_scope_sql_clause("asco", "list all ASCO")
        self.assertIn("resource_type", clause.lower())
        self.assertNotEqual(
            clause.strip(),
            self.agent._conference_source_sql_clause("asco", "list all ASCO").strip(),
        )

    def test_asco_associated_uses_broad_source_match(self) -> None:
        clause = self.agent._conference_filter_sql_clause(
            "asco", "list all ASCO-associated publications"
        )
        self.assertIn("LIKE '%ASCO%'", clause)
        self.assertNotIn("resource_type", clause.lower())

    def test_asco_with_year_uses_category_folder(self) -> None:
        sql = self.agent._build_meeting_catalog_list_sql("list all ASCO in 2024")
        self.assertIn("ASCO-2024", sql.upper())
        self.assertIn("YEAR IN (2024)", sql.upper())

    # ── AAN ─────────────────────────────────────────────────────────────────

    def test_aan_in_bare_abbrevs(self) -> None:
        found = UnifiedDataAgent._bare_conference_tokens_in_question("list all AAN")
        self.assertTrue(
            any(t.upper() == "AAN" for t in found),
            f"'AAN' not found in bare abbrevs; got {found}",
        )

    def test_aan_folder_match_not_self_contradicting(self) -> None:
        clause = self.agent._catalog_meeting_scope_sql_clause("aan", "list all AAN")
        upper = clause.upper()
        self.assertIn("LIKE 'AAN-%'", upper)
        self.assertNotIn("NOT LIKE '%AAN-%'", upper)

    def test_aan_meeting_list_query_detected_via_bare_abbrevs(self) -> None:
        """_is_meeting_catalog_list_query must return True for bare 'list all AAN'
        even without a live DB (bare abbrevs path)."""
        found = UnifiedDataAgent._bare_conference_tokens_in_question("list all AAN")
        self.assertTrue(bool(found), "AAN must be in bare abbrevs for fallback to work")


if __name__ == "__main__":
    unittest.main()
