"""Catalog resource-type list SQL fast path (publications, journals, posters, flyers)."""

from __future__ import annotations

import unittest

from agent import UnifiedDataAgent


class TestCatalogResourceTypeSql(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = UnifiedDataAgent.__new__(UnifiedDataAgent)
        self.agent.db = None

    def test_journal_maps_to_publication_resource_type(self) -> None:
        self.assertEqual(
            UnifiedDataAgent._resource_type_in_question("list all journal"),
            "Publication",
        )
        self.assertEqual(
            UnifiedDataAgent._resource_type_in_question("list all journals"),
            "Publication",
        )

    def test_list_all_journal_is_resource_type_catalog_query(self) -> None:
        self.assertTrue(self.agent._is_resource_type_catalog_list_query("list all journal"))
        self.assertTrue(self.agent._is_resource_type_catalog_list_query("list all journals"))
        self.assertTrue(
            self.agent._is_resource_type_catalog_list_query("list all publications")
        )

    def test_list_all_journal_sql_matches_publications(self) -> None:
        sql_journal = self.agent._build_resource_type_catalog_list_sql("list all journal")
        sql_publications = self.agent._build_resource_type_catalog_list_sql(
            "list all publications"
        )
        self.assertEqual(sql_journal, sql_publications)
        self.assertIn("resource_type = 'Publication'", sql_journal)

    def test_journal_display_noun(self) -> None:
        self.assertEqual(
            UnifiedDataAgent._catalog_list_display_noun("list all journal", 69, "Publication"),
            "journals",
        )
        self.assertEqual(
            UnifiedDataAgent._catalog_list_display_noun(
                "list all publications", 69, "Publication"
            ),
            "publications",
        )


if __name__ == "__main__":
    unittest.main()
