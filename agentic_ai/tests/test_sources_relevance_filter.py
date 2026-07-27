"""Sources appendix should drop weak keyword-only matches."""

from types import SimpleNamespace

from agent import UnifiedDataAgent


def _doc(source: str, text: str, *, title: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        page_content=text,
        metadata={"source": source, "title": title},
    )


def _agent() -> UnifiedDataAgent:
    # Avoid full __init__ (API keys / vector store). Ranking helpers need no state.
    return UnifiedDataAgent.__new__(UnifiedDataAgent)


def test_source_rank_query_terms_keeps_product_token():
    terms = UnifiedDataAgent._source_rank_query_terms("tell me about airo solution")
    assert "airo" in terms
    assert "tell" not in terms
    assert "about" not in terms
    assert "solution" not in terms


def test_source_rank_query_terms_keeps_korean_tokens():
    terms = UnifiedDataAgent._source_rank_query_terms(
        "질문: 이 직원이 회사의 장부에 기록되지 않도록 개인 자금을 사용하여 이 금액을 지불할 수 있나요?"
    )
    assert any(t.startswith("장부") or t.startswith("자금") or t.startswith("지불") for t in terms)
    assert "질문" not in terms
    assert "직원" not in terms


def test_rank_sources_drops_unrelated_hr_policies():
    agent = _agent()
    query = "tell me about airo solution"
    docs = [
        _doc(
            "/app/resources/학술대회/AIRO/pdf/airo_platform.pdf",
            "AIRO is an AI-powered senior healthcare platform transforming lives.",
            title="AI-Powered Senior Healthcare Platform",
        ),
        _doc(
            "/app/resources/Hr/pdf/insider_trading_policy.pdf",
            "This policy describes solutions for insider trading compliance.",
            title="Insider Trading Policy",
        ),
        _doc(
            "/app/resources/Hr/pdf/employee_handbook.pdf",
            "Employee handbook solutions and workplace guidelines.",
            title="Personalis Employee Handbook",
        ),
        _doc(
            "/app/resources/Hr/pdf/corporate_disclosure_policy.pdf",
            "Corporate disclosure policy and reporting solutions.",
            title="Corporate Disclosure Policy",
        ),
        _doc(
            "/app/resources/Hr/pdf/whistleblower_policy.pdf",
            "Whistleblower policy for accounting and auditing matters.",
            title="Whistleblower Policy",
        ),
    ]

    ranked = agent._rank_publication_docs_for_sources(query, "", docs, max_sources=8)
    names = [d.metadata["source"].rsplit("/", 1)[-1] for d in ranked]
    assert names == ["airo_platform.pdf"]


def test_korean_query_english_corpus_still_returns_sources():
    """KO answer that cites an EN policy keeps only that referenced document."""
    agent = _agent()
    query = (
        "시나리오: 한 직원이 해외 시장에서 필수 임상 점검 증명서를 취득하려고 합니다. "
        "질문: 이 직원이 회사의 장부에 기록되지 않도록 개인 자금을 사용하여 이 금액을 지불할 수 있나요?"
    )
    docs = [
        _doc(
            "/app/resources/Hr/pdf/Anti_Corruption_Policy.pdf",
            "Employees must not pay bribes or facilitation payments to government officials.",
            title="Anti-Corruption Policy",
        ),
        _doc(
            "/app/resources/Hr/pdf/insider_trading_policy.pdf",
            "Insider trading is prohibited for all employees and contractors.",
            title="Insider Trading Policy",
        ),
        _doc(
            "/app/resources/Hr/pdf/employee_handbook.pdf",
            "General workplace conduct and benefits overview.",
            title="Personalis Employee Handbook",
        ),
        _doc(
            "/app/resources/Hr/pdf/related_person_transactions_policy.pdf",
            "Related person transactions require approval.",
            title="Related Person Transactions Policy",
        ),
    ]
    answer = (
        "아니요. Personalis Anti-Corruption Policy, Page 3에 따르면 "
        "개인 자금으로 지불해도 금지됩니다."
    )
    ranked = agent._rank_publication_docs_for_sources(query, answer, docs, max_sources=8)
    names = [d.metadata["source"].rsplit("/", 1)[-1] for d in ranked]
    assert names == ["Anti_Corruption_Policy.pdf"]


def test_filter_docs_drops_unreferenced_hr_neighbors():
    docs = [
        _doc(
            "/app/resources/Hr/pdf/Anti_Corruption_Policy.pdf",
            "anti bribery text",
            title="Anti-Corruption Policy",
        ),
        _doc(
            "/app/resources/Hr/pdf/employee_handbook.pdf",
            "handbook text",
            title="Personalis Employee Handbook",
        ),
        _doc(
            "/app/resources/Hr/pdf/code_of_conduct.pdf",
            "code text",
            title="Code of Business Conduct and Ethics",
        ),
    ]
    answer = (
        "❌ 아니요\n"
        "— Personalis Anti-Corruption Policy, Page 3\n"
        "— Personalis Anti-Corruption Policy, Page 1\n"
    )
    filtered = UnifiedDataAgent._filter_docs_referenced_in_answer(docs, answer)
    names = [d.metadata["source"].rsplit("/", 1)[-1] for d in filtered]
    assert names == ["Anti_Corruption_Policy.pdf"]


def test_appendix_from_candidates_prefers_distinctive_hits():
    agent = _agent()
    query = "tell me about airo solution"
    answer = "AIRO is a senior healthcare platform."
    candidates = "\n".join(
        [
            "1. [AIRO Platform](/source-file?name=airo_platform.pdf&page=8)",
            "2. [Insider Trading Policy](/source-file?name=insider_trading_policy.pdf&page=4)",
            "3. [Employee Handbook](/source-file?name=employee_handbook.pdf&page=15)",
        ]
    )
    appendix = agent._appendix_from_candidate_sources(
        candidates,
        query=query,
        answer=answer,
        comparative=False,
        prefer_all_candidates=False,
    )
    assert "airo_platform.pdf" in appendix
    assert "insider_trading_policy.pdf" not in appendix
    assert "employee_handbook.pdf" not in appendix
