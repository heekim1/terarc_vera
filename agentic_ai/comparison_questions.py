"""
10 Document Questions to Compare OpenAI vs Anthropic — Agentic AI
==================================================================
Run against both backends and compare answer quality, accuracy,
completeness, and filename fidelity.

Data sources:
  - Documents: 36 files in ChromaDB (PredicineCARE™ regulatory docs,
    FDA guidance, SBOM, cybersecurity plans, test protocols, etc.)

Scoring (3-tier):
  1. Keyword Recall  — FREE  (fraction of expected keywords in answer)
  2. Embedding Sim.  — FREE  (HuggingFace local cosine similarity)
  3. LLM Judge       — Anthropic Claude rates 1–10

Usage:
    python comparison_questions.py          # Print questions
    python comparison_questions.py --run    # Run against API and save results
"""

import json
import os
import time
from pathlib import Path

# ── 10 Document Comparison Questions ─────────────────────────────────────
# Each has: question, mode (always "document"), and what to look for.

QUESTIONS = [
    {
        "id": 1,
        "question": "List all documents associated with Il-Jin Kim and his role in each.",
        "mode": "document",
        "category": "Person Search — Large Result Set",
        "expected": (
            "Il-Jin Kim appears in 27 documents. "
            "Typically as VP, Clinical Development in approver/reviewer roles. "
            "Must list EXACT full filenames with .docx/.pdf extensions. "
            "Tests: completeness (all 27), filename accuracy (no truncation)."
        ),
    },
    {
        "id": 2,
        "question": "What are the main cybersecurity risks identified in the Cybersecurity Management Plan?",
        "mode": "document",
        "category": "Content Comprehension",
        "expected": (
            "Should reference REC-92000827 Cybersecurity Management Plan. "
            "Expect specific risk categories: unauthorized access, data integrity, "
            "network threats, software vulnerabilities, etc. "
            "Tests: depth of understanding, accurate citation."
        ),
    },
    {
        "id": 3,
        "question": "What software subsystems are part of the PredicineCARE system? List each subsystem and its purpose.",
        "mode": "document",
        "category": "System Architecture",
        "expected": (
            "Should identify: DeepSEA (bioinformatics/variant calling), "
            "Raven (web UI), Report Generation, Data Pipeline Configuration/Control/Monitoring, "
            "BioLIMS. Should reference architecture doc REC-92000245 and/or requirements docs."
        ),
    },
    {
        "id": 4,
        "question": "What SOUP components had critical or high vulnerabilities according to the SOUP Vulnerability Assessment Report?",
        "mode": "document",
        "category": "Specific Detail Extraction",
        "expected": (
            "Should reference REC-92001168 SOUP Vulnerability Assessment Report. "
            "Expect specific library names, CVE numbers, and remediation actions. "
            "Tests: precision in extracting tabular/detailed data from documents."
        ),
    },
    {
        "id": 5,
        "question": "List all documents where Hee-Shin Kim is an author (not just a reviewer).",
        "mode": "document",
        "category": "Role Filtering",
        "expected": (
            "Hee-Shin Kim authored: Data Pipeline Configuration test reports/protocols, "
            "DeepSEA test reports. Should distinguish author vs reviewer roles. "
            "Appears in ~7-9 docs total but is author on a subset. "
            "Tests: role discrimination, not just name matching."
        ),
    },
    {
        "id": 6,
        "question": "What FDA guidance documents are in the system, and what are their key recommendations for software in medical devices?",
        "mode": "document",
        "category": "Regulatory Guidance",
        "expected": (
            "Should identify: Guidance-Device-Cybersecurity-Premarket.pdf, "
            "General-Principles-of-Software-Validation.pdf, "
            "Premarket-Software-Functions-Guidance.pdf, "
            "AAMI+TIR45-2012 (Agile Development). "
            "Expect summaries of key recommendations from each. "
            "Tests: breadth of search, summarization quality."
        ),
    },
    {
        "id": 7,
        "question": "List all documents associated with Xiaochun Lu and her role in each.",
        "mode": "document",
        "category": "Person Search — Largest Result Set",
        "expected": (
            "Xiaochun Lu appears in 31 documents. "
            "Typically as Director, Quality Assurance / Global Quality Assurance. "
            "Must list EXACT full filenames. "
            "Tests: completeness (all 31), handling the largest person result set."
        ),
    },
    {
        "id": 8,
        "question": "What are the key components listed in the Software Bill of Materials (SBOM)? List any vulnerabilities and their remediation status.",
        "mode": "document",
        "category": "SBOM Detail Extraction",
        "expected": (
            "Should reference REC-92001096 Software Bill of Materials (SBOM). "
            "Expect specific software components, versions, CVE numbers, "
            "remediation actions (e.g. updated urllib3). "
            "Tests: ability to extract structured data from PDF tables."
        ),
    },
    {
        "id": 9,
        "question": "What is the cybersecurity post-market monitoring strategy described in the Post-Market Monitoring and Response Plan?",
        "mode": "document",
        "category": "Post-Market Cybersecurity",
        "expected": (
            "Should reference REC-920000860 Cybersecurity Post-Market Monitoring and Response Plan. "
            "Expect: monitoring approach, incident response procedures, "
            "vulnerability disclosure process, patch management strategy. "
            "Tests: comprehension of regulatory process documents."
        ),
    },
    {
        "id": 10,
        "question": "List all documents where Feng Xie appears and describe his role in each document.",
        "mode": "document",
        "category": "Person Search — Medium Result Set",
        "expected": (
            "Feng Xie appears in 12 documents. "
            "Typically as Bioinformatics Scientist — author/test executor on DeepSEA-related docs. "
            "Must list EXACT full filenames. "
            "Tests: completeness (all 12), role accuracy, filename fidelity."
        ),
    },
]


def print_questions():
    """Pretty-print all 10 questions for manual testing."""
    print("=" * 80)
    print("  10 Document Questions to Compare OpenAI vs Anthropic — Agentic AI")
    print("=" * 80)

    for q in QUESTIONS:
        print(f"\n{'─' * 80}")
        print(f"  Q{q['id']}  {q['category']}")
        print(f"{'─' * 80}")
        print(f"  Question:  {q['question']}")
        print(f"  Expected:  {q['expected']}")
    print(f"\n{'=' * 80}")
    print("  Copy each question into the UI (or use the API) on both")
    print("  OpenAI and Anthropic backends, then compare:")
    print("    ✓ Accuracy — Are facts correct?")
    print("    ✓ Completeness — Are all results included (e.g. all 27 docs)?")
    print("    ✓ Filename Fidelity — Are document names exact or truncated?")
    print("    ✓ Role Discrimination — Does it distinguish author vs reviewer?")
    print("    ✓ Detail Extraction — Can it pull specific CVEs, versions, etc.?")
    print("    ✓ Response Time — How fast is each model?")
    print(f"{'=' * 80}\n")


# ── Scoring helpers ──────────────────────────────────────────────────────

def _extract_entities(expected: str) -> set:
    """
    Extract key entities from the expected string:
      - Document IDs (REC-NNNNN…)
      - Person names (capitalized multi-word sequences)
      - Technical terms (multi-word phrases like "Data Pipeline")
      - Important single terms (nouns, proper nouns)
    Returns a set of lowercase strings for matching.
    """
    import re

    entities = set()

    # 1. Document IDs: REC-NNNNN...
    for m in re.finditer(r'REC-\d{5,}', expected):
        entities.add(m.group().lower())

    # 2. Filenames: *.pdf, *.docx
    for m in re.finditer(r'[\w+\-.\s]+\.(?:pdf|docx)\b', expected, re.IGNORECASE):
        name = m.group().strip().lower()
        if len(name) > 5:
            entities.add(name)

    # 3. Person names: "Il-Jin Kim", "Hee-Shin Kim", "Feng Xie", etc.
    for m in re.finditer(r'[A-Z][a-z]+(?:[-\s][A-Z][a-z]+)+', expected):
        entities.add(m.group().lower())

    # 4. Technical terms and roles (capitalized phrases 2+ words)
    TECH_PATTERNS = [
        r'VP,?\s+Clinical\s+Development',
        r'Director,?\s+(?:Quality\s+Assurance|Global\s+Quality)',
        r'Bioinformatics\s+Scientist',
        r'Senior\s+Software\s+Engineer',
        r'unauthorized\s+access',
        r'data\s+integrity',
        r'network\s+threats',
        r'software\s+vulnerabilities',
        r'DeepSEA',
        r'Raven',
        r'Report\s+Generation',
        r'Data\s+Pipeline\s+Configuration',
        r'BioLIMS',
        r'AAMI\+?TIR45',
        r'CVE[\s-]\d+',
        r'urllib3',
        r'monitoring\s+approach',
        r'incident\s+response',
        r'vulnerability\s+disclosure',
        r'patch\s+management',
    ]
    for pat in TECH_PATTERNS:
        for m in re.finditer(pat, expected, re.IGNORECASE):
            entities.add(m.group().lower())

    # 5. Numbers that indicate expected counts (e.g., "27 documents", "31 documents")
    for m in re.finditer(r'(\d+)\s+document', expected):
        entities.add(m.group(1))  # just the number

    return entities


def _keyword_recall(expected: str, answer: str) -> float:
    """
    Entity-based recall — fraction of key entities (doc IDs, person names,
    technical terms) from expected that appear in the answer.
    Returns 0.0–1.0.
    """
    entities = _extract_entities(expected)
    if not entities:
        return 1.0

    answer_lower = answer.lower()
    found = sum(1 for ent in entities if ent in answer_lower)
    return round(found / len(entities), 3)


def _embedding_similarity(expected: str, answer: str) -> float:
    """
    FREE — cosine similarity using local HuggingFace embeddings (all-MiniLM-L6-v2).
    No API call, no cost. Returns 0.0–1.0.
    No truncation — mirrors the OpenAI version for equal comparison.
    """
    import math
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vec_a = embeddings.embed_query(expected)
    vec_b = embeddings.embed_query(answer)

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return round(dot / (norm_a * norm_b), 3)


def _summarize_for_judge(answer: str, api_key: str, model: str = "claude-3-5-haiku-20241022") -> str:
    """
    Summarize a long answer into a concise digest so the LLM judge sees
    the full picture (document count, key findings) instead of a truncated excerpt.
    Only called when answer > 4000 chars.
    """
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=800,
        system=(
            "Summarize the following answer in ≤500 words. Preserve:\n"
            "- Total number of documents/items listed\n"
            "- All person names, roles, and document IDs mentioned\n"
            "- Key facts, findings, and conclusions\n"
            "- Any specific technical details (CVE numbers, library names, etc.)\n"
            "Do NOT add commentary — just condense the original."
        ),
        messages=[
            {"role": "user", "content": answer},
        ],
    )
    raw = resp.content[0].text if resp.content else ""
    return raw.strip() if raw else answer[:4000]


def _llm_judge(question: str, expected: str, answer: str, api_key: str, model: str = "claude-3-5-haiku-20241022") -> dict:
    """
    Most accurate — Anthropic Claude rates the answer on a 1–10 rubric.
    Long answers are summarized first so the judge sees the full picture.
    Returns {"score": int, "reasoning": str}.
    """
    from anthropic import Anthropic

    # For long answers, summarize so the judge doesn't miss content
    if len(answer) > 4000:
        try:
            answer_for_judge = _summarize_for_judge(answer, api_key, model)
        except Exception:
            answer_for_judge = answer[:6000]
    else:
        answer_for_judge = answer

    client = Anthropic(api_key=api_key)
    rubric = (
        "You are an expert evaluator. Score the ANSWER on a 1–10 scale based on "
        "how well it satisfies the EXPECTED criteria.\n\n"
        "Rubric:\n"
        "  10 = Perfect — all expected information present, accurate, well-structured\n"
        "  7-9 = Good — most expected info present, minor gaps or inaccuracies\n"
        "  4-6 = Partial — some expected info, significant gaps\n"
        "  1-3 = Poor — mostly wrong, missing, or irrelevant\n\n"
        "Respond in EXACTLY this JSON format (no markdown, no extra text):\n"
        '{"score": <int 1-10>, "reasoning": "<one sentence>"}'
    )
    resp = client.messages.create(
        model=model,
        max_tokens=200,
        temperature=0.0,
        system=rubric,
        messages=[
            {"role": "user", "content": (
                f"QUESTION: {question}\n\n"
                f"EXPECTED: {expected}\n\n"
                f"ANSWER: {answer_for_judge}"
            )},
        ],
    )
    raw = resp.content[0].text if resp.content else ""
    if not raw:
        return {"score": 0, "reasoning": "Empty response from judge model"}

    text = raw.strip()
    # Strip markdown code fences if the model wraps its response
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]           # drop opening ```json line
        text = text.rsplit("```", 1)[0].strip()   # drop closing ```
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last-resort: extract first {...} block
        import re
        m = re.search(r'\{[^}]+\}', text)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        print(f"    🔍 Judge raw output: {text[:200]}")
        return {"score": 0, "reasoning": f"Parse error: {text[:100]}"}


# ── Main runner ──────────────────────────────────────────────────────────
def run_automated(base_url: str = "http://localhost:8001"):
    """
    Run all 10 questions against the API, score each answer, and save results.
    Scoring: keyword recall (free) + embedding similarity (free) + LLM judge.
    """
    import requests
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
    except Exception:
        # Continue with existing environment if python-dotenv isn't installed.
        pass
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip("'\"")
    judge_model = os.getenv("JUDGE_MODEL", "claude-haiku-4-5-20251001")

    if not api_key:
        print("⚠️  ANTHROPIC_API_KEY not set — LLM judge will be skipped")

    results = []
    total_keyword = 0.0
    total_embed = 0.0
    total_judge = 0
    total_time = 0.0

    for q in QUESTIONS:
        print(f"\n⏳ Q{q['id']} [{q['category']}]: {q['question'][:60]}...")
        start = time.time()
        token_usage: dict = {}
        try:
            resp = requests.post(
                f"{base_url}/query",
                json={"question": q["question"], "mode": q["mode"]},
                timeout=180,
            )
            elapsed = round(time.time() - start, 2)
            data = resp.json()
            answer = data.get("answer", data.get("detail", str(data)))
            token_usage = data.get("token_usage") or {}
            print(f"  ✅ {elapsed}s — {len(answer)} chars")
            if token_usage:
                print(
                    f"  📊 tokens in={token_usage.get('input_tokens', 0)} "
                    f"out={token_usage.get('output_tokens', 0)} "
                    f"total={token_usage.get('total_tokens', 0)}"
                )
        except Exception as e:
            elapsed = round(time.time() - start, 2)
            answer = f"ERROR: {e}"
            print(f"  ❌ {elapsed}s — {answer}")

        total_time += elapsed

        # ── Score the answer ──
        kw_score = _keyword_recall(q["expected"], answer)
        total_keyword += kw_score

        # Embedding similarity (local, free)
        embed_score = 0.0
        if not answer.startswith("ERROR"):
            try:
                embed_score = _embedding_similarity(q["expected"], answer)
            except Exception as e:
                print(f"  ⚠️ Embedding score failed: {e}")
        total_embed += embed_score

        # LLM judge (Anthropic Claude)
        judge_result = {"score": 0, "reasoning": "skipped"}
        if api_key and not answer.startswith("ERROR"):
            try:
                judge_result = _llm_judge(q["question"], q["expected"], answer, api_key, judge_model)
            except Exception as e:
                judge_result = {"score": 0, "reasoning": f"Error: {e}"}
                print(f"  ⚠️ LLM judge failed: {e}")
        total_judge += judge_result.get("score", 0)

        print(
            f"  📊 Keyword: {kw_score:.1%}  |  Embedding: {embed_score:.1%}"
            f"  |  LLM Judge: {judge_result.get('score', 0)}/10"
            f"  — {judge_result.get('reasoning', '')}"
        )

        results.append({
            "id": q["id"],
            "category": q["category"],
            "mode": q["mode"],
            "question": q["question"],
            "expected": q["expected"],
            "answer": answer,
            "time_seconds": elapsed,
            "token_usage": token_usage,
            "scores": {
                "keyword_recall": kw_score,
                "embedding_similarity": embed_score,
                "llm_judge_score": judge_result.get("score", 0),
                "llm_judge_reasoning": judge_result.get("reasoning", ""),
            },
        })

    # ── Summary ──
    n = len(QUESTIONS)
    print(f"\n{'=' * 70}")
    print(f"  SUMMARY  ({n} questions, {total_time:.1f}s total)")
    print(f"{'=' * 70}")
    print(f"  Keyword Recall (avg):       {total_keyword / n:.1%}")
    print(f"  Embedding Similarity (avg): {total_embed / n:.1%}")
    print(f"  LLM Judge (avg):            {total_judge / n:.1f} / 10")
    print(f"  Avg Response Time:          {total_time / n:.1f}s")
    print(f"{'=' * 70}")

    # Save to JSON
    out_file = Path(__file__).parent / "comparison_results_anthropic.json"
    with open(out_file, "w") as f:
        json.dump({
            "model": judge_model,
            "backend": "anthropic",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "summary": {
                "questions": n,
                "avg_keyword_recall": round(total_keyword / n, 3),
                "avg_embedding_similarity": round(total_embed / n, 3),
                "avg_llm_judge_score": round(total_judge / n, 1),
                "avg_response_time_s": round(total_time / n, 1),
                "total_time_s": round(total_time, 1),
            },
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n📄 Results saved to {out_file}")
    return results


if __name__ == "__main__":
    import sys

    if "--run" in sys.argv:
        url = sys.argv[sys.argv.index("--run") + 1] if len(sys.argv) > sys.argv.index("--run") + 1 else "http://localhost:8001"
        run_automated(url)
    else:
        print_questions()
