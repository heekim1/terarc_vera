"""Catalog list intent vs evidence/content questions."""

from __future__ import annotations

import unittest

from agent import UnifiedDataAgent

GENE_FUSION_Q = (
    "Which gene fusion was detected in the AACR 2020 Merck/Predicine "
    "colorectal cancer cfDNA+cfRNA study?"
)


class TestCatalogListIntent(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = UnifiedDataAgent.__new__(UnifiedDataAgent)
        self.agent.db = None

    def test_gene_fusion_question_is_evidence_not_catalog_list(self) -> None:
        self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(GENE_FUSION_Q))
        self.assertFalse(UnifiedDataAgent._wants_catalog_list(GENE_FUSION_Q))
        self.assertFalse(UnifiedDataAgent._is_document_listing_query(GENE_FUSION_Q))
        self.assertFalse(self.agent._is_meeting_catalog_list_query(GENE_FUSION_Q))
        self.assertFalse(self.agent._is_resource_type_catalog_list_query(GENE_FUSION_Q))

    def test_list_queries_still_detected(self) -> None:
        for q in (
            "list all AACR 2020 posters",
            "list all journal",
            "list all publications",
            "show all ASCO posters",
            "get all AACR in 2024",
            "find all ASCO",
            "find all ASCO posters",
            "find all ASH",
            "find all posters in 2011",
            "which publications are from AACR 2020",
            "what are all the posters from ASCO 2026",
        ):
            with self.subTest(q=q):
                self.assertTrue(
                    UnifiedDataAgent._wants_catalog_list(q),
                    f"expected list intent for {q!r}",
                )
                self.assertFalse(
                    UnifiedDataAgent._is_catalog_evidence_question(q),
                    f"did not expect evidence block for {q!r}",
                )

    def test_meeting_list_still_detected(self) -> None:
        self.assertTrue(self.agent._is_meeting_catalog_list_query("list all AACR 2020"))

    def test_which_documents_is_list_not_evidence(self) -> None:
        q = "which documents do we have from AACR 2025"
        self.assertFalse(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertTrue(UnifiedDataAgent._wants_catalog_list(q))

    def test_find_all_asco_uses_document_listing_and_meeting_path(self) -> None:
        q = "find all ASCO"
        self.assertFalse(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertTrue(UnifiedDataAgent._wants_catalog_list(q))
        self.assertTrue(UnifiedDataAgent._is_document_listing_query(q))
        self.assertTrue(self.agent._is_meeting_catalog_list_query(q))

    def test_find_all_ash_uses_meeting_catalog_path(self) -> None:
        q = "find all ASH"
        self.assertTrue(UnifiedDataAgent._wants_catalog_list(q))
        self.assertTrue(UnifiedDataAgent._is_document_listing_query(q))
        self.assertTrue(self.agent._is_meeting_catalog_list_query(q))
        sql = self.agent._build_meeting_catalog_list_sql(q)
        self.assertIn("ASH", sql.upper())

    def test_find_all_posters_in_year_uses_resource_type_path(self) -> None:
        q = "find all posters in 2011"
        self.assertTrue(UnifiedDataAgent._wants_catalog_list(q))
        self.assertTrue(UnifiedDataAgent._is_document_listing_query(q))
        self.assertTrue(self.agent._is_resource_type_catalog_list_query(q))
        self.assertFalse(self.agent._is_meeting_catalog_list_query(q))
        sql = self.agent._build_resource_type_catalog_list_sql(q)
        self.assertIn("resource_type = 'Poster'", sql)
        self.assertIn("year IN (2011)", sql)

    def test_find_without_all_still_lists_catalog(self) -> None:
        for q in ("find ASH", "find posters in 2011", "find ASH posters"):
            with self.subTest(q=q):
                self.assertTrue(UnifiedDataAgent._wants_catalog_list(q))
                self.assertTrue(UnifiedDataAgent._is_document_listing_query(q))

    def test_find_gene_content_stays_evidence(self) -> None:
        q = "find gene fusion in the AACR 2020 poster"
        self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertFalse(UnifiedDataAgent._wants_catalog_list(q))

    def test_validate_blocks_catalog_sql(self) -> None:
        for q in (
            "validate",
            "validate\n\nSome pasted answer with targeted therapy and associated outcomes.",
            "please validate this answer against the corpus",
            "verify whether this summary is accurate",
            "check if my answer is correct",
        ):
            with self.subTest(q=q):
                self.assertTrue(UnifiedDataAgent._is_validation_or_verification_question(q))
                self.assertFalse(UnifiedDataAgent._wants_catalog_list(q))
                self.assertFalse(UnifiedDataAgent._is_document_listing_query(q))

    def test_benchmark_rubric_not_catalog_sql(self) -> None:
        q = (
            'in the given query "How was PredicineCARE used to monitor glioma via CSF cfDNA?", '
            "the expected results should be like Methods from CCR brief. "
            "Expected source: 47GliomaPredicineSCOREPredicineCARECSF_CCR2024. "
            "Pass if answer cites: Ommaya reservoirs; 41/47 samples (87.2%). "
            "which answer is better"
        )
        self.assertTrue(UnifiedDataAgent._is_answer_evaluation_question(q))
        self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertFalse(UnifiedDataAgent._wants_catalog_list(q))

    def test_how_was_method_question_is_evidence(self) -> None:
        q = (
            "How was PredicineCARE and PredicineSCORE used to monitor glioma patients "
            "via longitudinal cerebrospinal fluid cfDNA?"
        )
        self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertFalse(UnifiedDataAgent._wants_catalog_list(q))

    def test_compared_does_not_trigger_comparative_mode(self) -> None:
        q = "tumor fraction decreased compared to pre-treatment samples"
        self.assertFalse(UnifiedDataAgent._is_comparative_query(q))

    def test_scientific_prose_with_filename_tokens_not_catalog_list(self) -> None:
        """Structural guards: no list intent from targeted/associated/paper-in-prose/filename tokens."""
        q = (
            "The paper states FGFR fusions were associated with response. "
            "FGFR-targeted therapy. 32CCRPredicineBEACONurine.pdf"
        )
        self.assertFalse(UnifiedDataAgent._wants_catalog_list(q))

    def test_guideline_internal_only_category_uses_catalog_sql_not_search(self) -> None:
        agent = UnifiedDataAgent.__new__(UnifiedDataAgent)
        agent.db = object()
        q = (
            "How many Guideline documents are in the Internal-only category? "
            "List them with titles."
        )
        self.assertFalse(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertTrue(UnifiedDataAgent._wants_catalog_list(q))
        self.assertTrue(UnifiedDataAgent._is_document_listing_query(q))
        self.assertTrue(agent._is_resource_type_catalog_list_query(q))
        self.assertEqual(UnifiedDataAgent._category_in_question(q), "Internal-only")
        self.assertEqual(UnifiedDataAgent._resource_type_in_question(q), "Guideline")
        sql = agent._build_resource_type_catalog_list_sql(q)
        self.assertIn("resource_type = 'Guideline'", sql)
        self.assertIn("category = 'Internal-only'", sql)

    def test_internal_only_category_list_all_documents_uses_category_sql(self) -> None:
        agent = UnifiedDataAgent.__new__(UnifiedDataAgent)
        agent.db = object()
        q = "list all documents in the Internal-only category"
        self.assertTrue(UnifiedDataAgent._wants_catalog_list(q))
        self.assertTrue(UnifiedDataAgent._is_document_listing_query(q))
        self.assertFalse(agent._is_resource_type_catalog_list_query(q))
        self.assertFalse(agent._is_meeting_catalog_list_query(q))
        self.assertTrue(agent._is_category_catalog_list_query(q))
        sql = agent._build_category_catalog_list_sql(q)
        self.assertIn("category = 'Internal-only'", sql)
        self.assertNotIn("resource_type", sql)

    def test_guidelines_plural_maps_to_guideline_resource_type(self) -> None:
        self.assertEqual(
            UnifiedDataAgent._resource_type_in_question(
                "list all guidelines in Internal-only category"
            ),
            "Guideline",
        )

    def test_keyword_in_text_list_uses_evidence_not_sql(self) -> None:
        q = (
            "list all posters and publications "
            "that include the term KRAS"
        )
        self.assertTrue(UnifiedDataAgent._is_catalog_keyword_in_text_query(q))
        self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertFalse(UnifiedDataAgent._is_document_listing_query(q))
        self.assertIsNone(self.agent._try_catalog_list_fast_path(q))

    def test_keyword_in_text_any_term_routes_to_evidence_search(self) -> None:
        """Body-text keyword queries must not use SQL catalog fast path (term-agnostic)."""
        for q in (
            "list publications containing EGFR",
            "which documents mention divarasib",
            "find posters discussing sample shipping and TAT",
            "publications that reference BRAF V600E",
            "search for FGFR fusions in the corpus",
            "list all documents mentioning PredicineBEACON",
            "show publications about 6-day turnaround",
        ):
            with self.subTest(q=q):
                self.assertTrue(
                    UnifiedDataAgent._is_catalog_keyword_in_text_query(q),
                    f"expected keyword-in-text for {q!r}",
                )
                self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(q))
                self.assertFalse(UnifiedDataAgent._is_document_listing_query(q))
                self.assertIsNone(self.agent._try_catalog_list_fast_path(q))

    def test_metadata_catalog_list_still_uses_sql(self) -> None:
        """Pure metadata lists (no body-text keyword) still use SQL."""
        for q in (
            "list all publications",
            "list all AACR 2024 posters",
            "show all publications from ASCO-GU 2026",
        ):
            with self.subTest(q=q):
                self.assertFalse(UnifiedDataAgent._is_catalog_keyword_in_text_query(q))
                self.assertTrue(UnifiedDataAgent._is_document_listing_query(q))

    def test_targeted_does_not_trigger_get_list_verb(self) -> None:
        q = "FGFR-targeted therapy such as erdafitinib"
        self.assertFalse(UnifiedDataAgent._has_catalog_list_verb(q))

    def test_faq_cnv_question_is_evidence_not_catalog_list(self) -> None:
        q = (
            "Were copy number values (DNA CNV) updated to normalized copy numbers, "
            "including prior batches? Why do some QC-passing samples have no alterations "
            "or QC summary details?"
        )
        self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(q))
        self.assertFalse(UnifiedDataAgent._is_document_listing_query(q))
        self.assertIsNone(self.agent._try_catalog_list_fast_path(q))

    def test_corpus_search_abstention_triggers_fallback(self) -> None:
        q = (
            "Were copy number values (DNA CNV) updated to normalized copy numbers, "
            "including prior batches?"
        )
        abstain = (
            "I don't have immediate access to documents in the corpus that specifically "
            "address your questions about CNV normalization procedures."
        )
        self.assertTrue(UnifiedDataAgent._should_force_corpus_search(q, abstain))
        self.assertTrue(
            UnifiedDataAgent._should_force_corpus_search(q, abstain, used_chroma_corpus_search=False)
        )
        self.assertFalse(
            UnifiedDataAgent._should_force_corpus_search(q, abstain, used_chroma_corpus_search=True)
        )
        good = "Yes — per Predicine_Bioinformatics_FAQ_v1.0b.docx, all DNA CNV values were updated."
        self.assertTrue(
            UnifiedDataAgent._should_force_corpus_search(q, good, used_chroma_corpus_search=False)
        )
        self.assertFalse(
            UnifiedDataAgent._should_force_corpus_search(q, good, used_chroma_corpus_search=True)
        )

    def test_scripture_question_forces_corpus_search(self) -> None:
        q = "베드로전서 1장 10절에서 20절은"
        self.assertTrue(UnifiedDataAgent._is_scripture_or_passage_question(q))
        refuse = (
            "죄송하지만, 저는 성경 구절을 직접 제공할 수 없습니다. "
            "제 역할은 이 앱에 수집된 문서 자료(Predicine 출판물, 경쟁사 자료, 회사 정책 등)를 "
            "검색하고 분석하는 것입니다."
        )
        self.assertTrue(UnifiedDataAgent._looks_like_corpus_search_abstention(refuse))
        self.assertTrue(
            UnifiedDataAgent._should_force_corpus_search(q, refuse, used_chroma_corpus_search=False)
        )
        # Retry even after a weak tool call that led to a scope refusal.
        self.assertTrue(
            UnifiedDataAgent._should_force_corpus_search(q, refuse, used_chroma_corpus_search=True)
        )

    def test_policy_scenario_forces_corpus_search_for_sources(self) -> None:
        q = (
            "Scenario: An employee is attempting to obtain a mandatory clinical inspection "
            "certificate in a foreign market. A local government official hints that paying "
            'a $200 cash "processing fee" directly to them will guarantee a favorable outcome, '
            "noting that this is common practice in the region.\n\n"
            "Question: Can the employee make this payment using personal funds so that it "
            "doesn't appear on the company's books?"
        )
        self.assertTrue(UnifiedDataAgent._is_policy_compliance_question(q))
        self.assertTrue(UnifiedDataAgent._is_catalog_evidence_question(q))
        confident = (
            "No. Paying a government official a cash fee to obtain a certificate is a "
            "prohibited facilitation payment / bribe, even if paid from personal funds."
        )
        self.assertTrue(
            UnifiedDataAgent._should_force_corpus_search(
                q, confident, used_chroma_corpus_search=False
            )
        )
        self.assertFalse(
            UnifiedDataAgent._should_force_corpus_search(
                q, confident, used_chroma_corpus_search=True
            )
        )

    def test_korean_chinese_list_queries_detected(self) -> None:
        for q in (
            "학술대회 목록",
            "모든 문서 보여줘",
            "문서 목록 알려줘",
            "포스터 나열해줘",
            "출판물 리스트",
            "列出所有文档",
            "显示所有海报",
            "学术大会 列表",
            "有哪些文档",
            "文档列表",
            "list all 학술대회",
            "list documents in 학술대회 category",
            "Hr 카테고리 Internal-only 목록",
        ):
            with self.subTest(q=q):
                self.assertTrue(
                    UnifiedDataAgent._wants_catalog_list(q),
                    f"expected list intent for {q!r}",
                )
                self.assertTrue(
                    UnifiedDataAgent._is_document_listing_query(q),
                    f"expected document listing for {q!r}",
                )

    def test_korean_chinese_builtins_map_to_resource_types(self) -> None:
        self.assertEqual(UnifiedDataAgent._resource_type_in_question("포스터 목록"), "Poster")
        self.assertEqual(UnifiedDataAgent._resource_type_in_question("列出所有海报"), "Poster")
        self.assertEqual(UnifiedDataAgent._resource_type_in_question("출판물 보여줘"), "Publication")
        self.assertEqual(UnifiedDataAgent._resource_type_in_question("所有文献"), "Publication")

    def test_korean_category_phrase(self) -> None:
        self.assertEqual(
            UnifiedDataAgent._category_in_question("Internal-only 카테고리 문서 목록"),
            "Internal-only",
        )
        self.assertEqual(
            UnifiedDataAgent._category_in_question("分类 Internal-only 的文档列表"),
            "Internal-only",
        )


if __name__ == "__main__":
    unittest.main()
