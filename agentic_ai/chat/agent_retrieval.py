"""Mixin extracted from UnifiedDataAgent (keep `from agent import UnifiedDataAgent`)."""
from __future__ import annotations

import ast
import json
import os
import re
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import quote

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent, SQLDatabaseToolkit
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.callbacks import BaseCallbackHandler
from sqlalchemy import text
from types import SimpleNamespace

from model_registry import ModelStack, normalize_embedding_profile, resolve_stack
from usage.token_usage import TokenUsageTracker
from chat.agent_common import _APP_DIR

class AgentRetrievalMixin:
    @staticmethod
    def _flyers_data_root() -> str:
        return os.path.join(_APP_DIR, "resources", "Flyer")

    @staticmethod
    def _corpus_content_types() -> List[str]:
        """All Chroma content_type values for ingested corpus (built-in + custom resource types)."""
        types = {
            "poster_pdf",
            "poster_png",
            "poster_docx",
            "flyer_pdf",
            "flyer_png",
            "flyer_docx",
            "publication_pdf",
            "publication_png",
            "publication_docx",
        }
        try:
            from corpus.resources_layout import content_type_for, list_all_resource_types, resolve_resources_root

            root = resolve_resources_root()
            for rt in list_all_resource_types(root):
                for mf in ("pdf", "png", "jpg", "jpeg", "webp", "docx"):
                    types.add(content_type_for(rt, mf))
        except Exception:
            pass
        return sorted(types)

    @staticmethod
    def publication_chroma_filter() -> dict:
        """Chroma filter: all ingested corpus PDF/PNG chunks (including custom resource types)."""
        return {"content_type": {"$in": UnifiedDataAgent._corpus_content_types()}}

    def _request_acl(self):
        from corpus.corpus_acl import CorpusAcl

        return getattr(self, "_request_corpus_acl", None) or CorpusAcl(unrestricted=True)

    def _publication_filter_for_request(self, chroma_filter: Optional[dict] = None) -> Optional[dict]:
        """Merge publication base filter with request ACL (single Chroma where)."""
        from corpus.corpus_acl import chroma_where_for_acl

        base = chroma_filter or UnifiedDataAgent.publication_chroma_filter()
        return chroma_where_for_acl(self._request_acl(), base=base)

    @staticmethod
    def _is_publication_metadata(metadata: Optional[dict]) -> bool:
        """True for any ingested corpus chunk (publications, flyers, posters, custom types)."""
        meta = metadata or {}
        ctype = str(meta.get("content_type", "") or "").lower()
        if ctype in UnifiedDataAgent._corpus_content_types():
            return True
        if meta.get("resource_type") and meta.get("document_id"):
            return True
        if any(ctype.endswith(suffix) for suffix in ("_pdf", "_png", "_jpg", "_jpeg", "_webp")):
            return True
        src = str(meta.get("source", "") or "").lower().replace("\\", "/")
        if "/resources/" in src:
            return True
        return any(
            tok in src
            for tok in ("/publications/", "/publication/", "/flyers/", "/flyer/", "/posters/", "/poster/")
        )

    @staticmethod
    def _is_docs_association_query(query: str) -> bool:
        q = (query or "").strip().lower()
        if not q:
            return False
        return (
            ("associated with" in q and ("doc" in q or "document" in q or "publication" in q or "paper" in q))
            or ("find" in q and "associated with" in q)
            or ("list" in q and "associated with" in q)
        )

    @staticmethod
    def _is_comparative_query(query: str) -> bool:
        q = (query or "").strip().lower()
        if not q:
            return False
        patterns = (
            r"\bcompare\b",
            r"\bcomparison\b",
            r"\bversus\b",
            r"\bvs\.?\b",
            r"\bcompetitors?\b",
            r"\bcompetitive\b",
        )
        return any(re.search(p, q) for p in patterns)

    @staticmethod
    def _is_policy_compliance_question(question: str) -> bool:
        """
        Policy / ethics / employee-conduct questions that must be grounded in corpus docs
        (guidelines, handbooks, anti-bribery policies), not answered from general knowledge.
        """
        raw = (question or "").strip()
        if not raw:
            return False
        q = raw.lower()
        if re.search(r"\bscenario\s*:", q) or re.search(r"시나리오\s*:", raw):
            return True
        en_patterns = (
            r"\b(?:bribe|bribery|facilitation\s+payments?|kickbacks?|corrupt(?:ion)?|fcpa|anti-?bribery|anti-?corruption)\b",
            r"\b(?:personal\s+funds|company(?:['’]?s)?\s+books|off[\s-]?books)\b",
            r"\b(?:processing\s+fee|cash\s+[\"']?fee|government\s+official)\b",
            r"\b(?:code\s+of\s+conduct|compliance\s+polic(?:y|ies)|insider\s+trading\s+polic)\b",
            r"\bcan (?:the|an|this) employee\b",
            r"\bshould (?:the|an|this) employee\b",
            r"\b(?:is|are) (?:this|the\s+payment|the\s+employee) (?:allowed|permitted|prohibited|okay|ok)\b",
            r"\bmake this payment\b",
            r"\busing personal funds\b",
        )
        if any(re.search(p, q) for p in en_patterns):
            return True
        ko_patterns = (
            r"뇌물",
            r"수수료",
            r"장부",
            r"개인\s*자금",
            r"지불할\s*수",
            r"공무원",
            r"현금",
            r"회사의\s*장부",
        )
        return any(re.search(p, raw) for p in ko_patterns)

    @staticmethod
    def _is_catalog_evidence_question(question: str) -> bool:
        """True when the user asks about content inside documents, not a catalog listing."""
        q = (question or "").strip().lower()
        if not q:
            return False
        if UnifiedDataAgent._is_catalog_metadata_inventory_query(question):
            return False
        if UnifiedDataAgent._is_policy_compliance_question(question):
            return True
        if UnifiedDataAgent._is_catalog_keyword_in_text_query(question):
            return True
        if UnifiedDataAgent._is_validation_or_verification_question(question):
            return True
        if UnifiedDataAgent._is_answer_evaluation_question(question):
            return True
        patterns = (
            r"\bwhich (?:gene|genes|mutation|mutations|fusion|fusions|biomarker|biomarkers|variant|variants|alteration|alterations|pathway|target|drug|therapy|treatment|result|results|finding|findings)\b",
            r"\bwhat (?:gene|genes|mutation|mutations|fusion|fusions|biomarker|biomarkers|variant|variants)\b",
            r"\bwhat (?:was|were|did)\b",
            r"\bhow (?:was|were|is|are|did|does|do)\b",
            r"\b(?:was|were) (?:detected|observed|reported|found|identified|shown|demonstrated|used|monitored)\b",
            r"\bw(?:as|ere)\s+(?:\([^)]+\)\s+|\w+\s+){0,12}updated\b",
            r"\bwhy (?:do|does|did|are|is|would|might|can)\b",
            r"\bhow (?:many|much|effective|sensitive|specific|accurate)\b",
            r"\bwhat did (?:the|this|that)\b",
            r"\b(?:describe|summarize|explain)\s+(?:the|what|how)\b",
            r"\bevidence (?:for|of|that|showing)\b",
            r"\bfind (?:gene|genes|mutation|mutations|fusion|fusions|biomarker|biomarkers|evidence|information about|details on|out about)\b",
            r"\bcompare\b",
            r"\bdifference between\b",
        )
        return any(re.search(p, q) for p in patterns)

    @staticmethod
    def _is_scripture_or_passage_question(question: str) -> bool:
        """True for Bible / chapter-verse style requests that must use corpus search."""
        raw = (question or "").strip()
        if not raw:
            return False
        q = raw.lower()
        if re.search(
            r"\b(?:bible|scripture|gospel|psalm|genesis|exodus|leviticus|numbers|deuteronomy|"
            r"matthew|mark|luke|john|acts|romans|corinthians|galatians|ephesians|philippians|"
            r"colossians|thessalonians|timothy|titus|philemon|hebrews|james|peter|jude|"
            r"revelation)\b",
            q,
        ):
            return True
        if re.search(r"\b\d+\s*:\s*\d+(?:\s*[-–—~]\s*\d+)?\b", q):
            return True
        # Korean book names / 장·절 (and common abbreviations like 벧전)
        if re.search(
            r"(성경|창세기|출애굽기|레위기|민수기|신명기|여호수아|사사기|룻기|사무엘|"
            r"열왕기|역대|에스라|느헤미야|에스더|욥기|시편|잠언|전도서|아가|"
            r"이사야|예레미야|애굽|에스겔|다니엘|호세아|요엘|아모스|오바댜|요나|"
            r"미가|나훔|하박국|스바냐|학개|스가랴|말라기|"
            r"마태|마가|누가|요한|사도행전|로마서|고린도|갈라디아|에베소|빌립보|"
            r"골로새|데살로니가|디모데|디도|빌레몬|히브리|야고보|베드로|유다|요한계시록|"
            r"벧전|벧후|요일|요이|요삼)",
            raw,
        ):
            return True
        return bool(re.search(r"\d+\s*장|\d+\s*절", raw))

    @staticmethod
    def _looks_like_corpus_search_abstention(answer: str) -> bool:
        """True when the model answered without corpus evidence it could have retrieved."""
        a = (answer or "").strip().lower()
        if not a:
            return True
        needles = (
            "don't have immediate access",
            "don't have a specific document",
            "don't have access to documents",
            "don't have specific information",
            "could not find",
            "encountering a technical issue with the search",
            "technical issue with the search",
            "i searched the corpus",
            "but the results returned do not contain",
            "but the results do not contain",
            "unable to search",
            "cannot search the",
            "could you provide",
            "could you share",
            "please share",
            "please provide",
            "to help you find",
            "once i have that context",
            "once you provide",
            "if you have a specific document",
            # Invented narrow-scope / "go look elsewhere" refusals
            "cannot provide bible",
            "can't provide bible",
            "not included in this corpus",
            "not in this corpus",
            "outside the scope",
            "beyond the scope",
            "outside my role",
            "not my role",
            "bible.com",
            "youversion",
        )
        if any(n in a for n in needles):
            return True
        raw = (answer or "").strip()
        ko_needles = (
            "성경 구절을 직접 제공",
            "성경 내용은 이 코퍼스",
            "코퍼스에 포함되어 있지",
            "범위를 벗어나",
            "성경 앱",
            "갓피플",
            "대한성서공회",
            "수집된 문서 자료",
            "출판물, 경쟁사",
            "회사 정책",
        )
        return any(n in raw for n in ko_needles)

    @staticmethod
    def _should_force_corpus_search(
        question: str,
        answer: str,
        *,
        used_chroma_corpus_search: bool = False,
    ) -> bool:
        """Retry with direct corpus search when the agent skipped chroma_corpus_search."""
        if UnifiedDataAgent._is_catalog_metadata_inventory_query(question):
            return False
        scripture = UnifiedDataAgent._is_scripture_or_passage_question(question)
        abstained = UnifiedDataAgent._looks_like_corpus_search_abstention(answer)
        # Scripture requests: always ground in corpus. If the model refused after a weak
        # search, retry once with the deterministic retrieval path.
        if scripture and (not used_chroma_corpus_search or abstained):
            return True
        if used_chroma_corpus_search:
            return False
        if UnifiedDataAgent._is_catalog_evidence_question(question):
            return True
        if not abstained:
            return False
        raw_ans = answer or ""
        a = raw_ans.strip().lower()
        # Invented "out of scope / go look elsewhere" refusals — force even without '?'.
        scope_refusal = any(
            n in a
            for n in (
                "cannot provide bible",
                "can't provide bible",
                "not included in this corpus",
                "not in this corpus",
                "outside the scope",
                "beyond the scope",
                "outside my role",
                "not my role",
                "bible.com",
                "youversion",
                "competitor materials",
            )
        ) or any(
            n in raw_ans
            for n in (
                "성경 구절을 직접 제공",
                "성경 내용은 이 코퍼스",
                "코퍼스에 포함되어 있지",
                "범위를 벗어나",
                "성경 앱",
                "수집된 문서 자료",
                "출판물, 경쟁사",
            )
        )
        if scope_refusal:
            return True
        q = (question or "").strip().lower()
        if "?" not in q and "?" not in (question or ""):
            return False
        if re.search(r"\bwhy (?:do|does|did|are|is|would|might|can)\b", q):
            return True
        if re.search(r"\bw(?:as|ere)\s+(?:\([^)]+\)\s+|\w+\s+){0,12}updated\b", q):
            return True
        return bool(
            re.search(
                r"\b(qc|cnv|copy number|variant|mutation|sample|batch|normaliz|assay|pipeline|threshold|alteration)\b",
                q,
            )
        )

    def _keyword_search(self, query: str, k: int = 32):
        """
        Search ChromaDB by keyword (exact text match).
        Catches names, IDs, and specific terms that vector search might miss.
        Handles hyphen/space variations (e.g. "Hee-Shin" ↔ "Hee Shin").
        Prioritises specific terms (proper nouns, hyphenated, IDs) over common words.
        """
        # Common stop words to skip — these match too many chunks
        STOP_WORDS = {
            "the", "and", "for", "are", "but", "not", "you", "all", "any",
            "can", "had", "her", "was", "one", "our", "out", "has", "his",
            "how", "its", "may", "new", "now", "old", "see", "way", "who",
            "did", "get", "let", "say", "she", "too", "use", "with", "from",
            "that", "this", "what", "when", "where", "which", "will", "about",
            "after", "before", "could", "every", "first", "found", "given",
            "have", "into", "just", "like", "list", "make", "many", "more",
            "most", "much", "must", "name", "only", "over", "such", "take",
            "than", "them", "then", "they", "very", "been", "each", "does",
            "also", "some", "find", "show", "tell", "give", "document",
            "documents", "associated", "related", "involved", "search",
        }

        try:
            from langchain_core.documents import Document
            collection = self.vector_store._collection

            # Extract words, strip punctuation
            words = [w.strip(".,;:!?\"'()") for w in query.split() if len(w.strip(".,;:!?\"'()")) >= 2]
            if not words:
                return []

            # ── Step 1: Normalise name tokens ──────────────────────────
            # Split hyphenated words into atomic parts so that both
            # "Il-Jin Kim" and "Il Jin Kim" produce the SAME set of
            # name parts: ["Il", "Jin", "Kim"].
            name_parts = []   # individual capitalised tokens
            other_words = []  # everything else
            for w in words:
                if "-" in w:
                    # e.g. "Il-Jin" → ["Il", "Jin"]
                    for part in w.split("-"):
                        part = part.strip()
                        if part:
                            if part[0].isupper():
                                name_parts.append(part)
                            else:
                                other_words.append(part)
                elif w[0].isupper():
                    name_parts.append(w)
                else:
                    other_words.append(w)

            # ── Step 2: Build canonical phrase variants ────────────────
            # From name_parts ["Il", "Jin", "Kim"] generate ALL useful
            # phrase combinations so both input forms produce identical
            # search terms.
            priority_terms = []  # (priority, term)

            if len(name_parts) >= 2:
                # Full space-separated: "Il Jin Kim"
                full_space = " ".join(name_parts)
                priority_terms.append((0, full_space))
                # Full hyphenated: "Il-Jin-Kim"
                full_hyphen = "-".join(name_parts)
                priority_terms.append((0, full_hyphen))
                # Selective hyphenation for every adjacent pair
                # e.g. ["Il","Jin","Kim"] → "Il-Jin Kim", "Il Jin-Kim"
                for i in range(len(name_parts) - 1):
                    merged = (name_parts[:i]
                              + [name_parts[i] + "-" + name_parts[i + 1]]
                              + name_parts[i + 2:])
                    priority_terms.append((0, " ".join(merged)))

            # Individual name parts (high priority)
            for part in name_parts:
                if len(part) >= 2 and part.lower() not in STOP_WORDS:
                    priority_terms.append((1, part))

            # Non-name words (low priority, skip stop words)
            for w in other_words:
                if len(w) >= 2 and w.lower() not in STOP_WORDS:
                    variants = UnifiedDataAgent._keyword_term_variants(w)
                    stem = UnifiedDataAgent._strip_korean_josa(w)
                    hangul_stem = stem != w and bool(stem)
                    for variant in variants:
                        # Hangul stems (에이아이로솔루션) are high-precision; search first.
                        prio = 0 if hangul_stem and variant == stem else 2
                        priority_terms.append((prio, variant))
            for w in name_parts:
                for variant in UnifiedDataAgent._keyword_term_variants(w):
                    if variant != w and variant.lower() not in STOP_WORDS:
                        priority_terms.append((1, variant))

            # Scripture markers (개역개정 uses 벧전1:10, not 베드로전서)
            try:
                from scripture_refs import scripture_keyword_terms

                for term in scripture_keyword_terms(query):
                    priority_terms.append((0, term))
            except Exception:
                pass

            # Deduplicate while preserving priority order
            seen_terms = set()
            ordered_terms = []  # list of (priority, term)
            for prio, term in sorted(priority_terms, key=lambda x: x[0]):
                if term not in seen_terms and len(term) >= 2:
                    seen_terms.add(term)
                    ordered_terms.append((prio, term))

            # ── Step 3: Search ChromaDB in priority order ─────────────
            # Phase A: search with phrase-level terms (priority 0) first.
            #          These define the "true" set of source files.
            # Phase B: search individual tokens (priority 1+) but ONLY
            #          accept chunks from sources already found in Phase A.
            #          This prevents false positives from broad "Kim" matches.
            FETCH_PER_TERM = max(k * 3, 100)
            phrase_sources = set()   # sources found by phrase-level terms
            seen_chunks = set()      # (source, text[:100]) to avoid dropping cross-source dupes

            # source → best chunk (prefer chunks containing a phrase term)
            best_chunk_per_source = {}
            extra_chunks = []

            # First pass: process all priority-0 (phrase) terms to populate phrase_sources
            # Second pass: process priority-1+ terms with filtering
            all_term_results = []  # (prio, term, matches_docs, matches_metas)
            for prio, term in ordered_terms:
                try:
                    matches = collection.get(
                        where_document={"$contains": term},
                        limit=FETCH_PER_TERM,
                        include=["documents", "metadatas"]
                    )
                    if matches and matches["documents"]:
                        all_term_results.append((prio, term, matches["documents"], matches["metadatas"]))
                        # Eagerly collect phrase sources
                        if prio == 0:
                            for meta in matches["metadatas"]:
                                phrase_sources.add(meta.get("source", "") if meta else "")
                except Exception:
                    continue

            # Now process all results with proper filtering
            for prio, term, docs_list, metas_list in all_term_results:
                for doc_text, metadata in zip(docs_list, metas_list):
                    source = metadata.get("source", "") if metadata else ""
                    # Include source in key so identical text from different
                    # documents (e.g. shared approval tables) is not dropped
                    chunk_key = (source, doc_text[:100])
                    if chunk_key in seen_chunks:
                        continue
                    seen_chunks.add(chunk_key)

                    if prio == 0:
                        # Phrase-level match — always accept
                        pass
                    elif len(name_parts) >= 2:
                        # Individual token — accept if EITHER:
                        #  a) source was confirmed by a phrase-level match, OR
                        #  b) chunk has co-occurrence of ≥2 name parts as whole words
                        #     (catches spelling variants like "Hee-Shim" for "Hee-Shin")
                        in_phrase_sources = phrase_sources and source in phrase_sources
                        if not in_phrase_sources:
                            import re
                            # Verify the triggering term itself is a whole word
                            # (ChromaDB $contains is substring; "Jin" in "Jinhua" isn't a name match)
                            if not re.search(r'\b' + re.escape(term) + r'\b', doc_text, re.IGNORECASE):
                                continue
                            # Also require at least one OTHER name part as a whole word
                            other_parts = [p for p in name_parts if p.lower() != term.lower()]
                            if not any(re.search(r'\b' + re.escape(p) + r'\b', doc_text, re.IGNORECASE)
                                       for p in other_parts):
                                continue

                    doc = Document(page_content=doc_text, metadata=metadata or {})

                    # Track best chunk per source: prefer phrase-containing chunks
                    if source not in best_chunk_per_source:
                        best_chunk_per_source[source] = (prio, doc)
                    else:
                        existing_prio, _ = best_chunk_per_source[source]
                        if prio < existing_prio:
                            # This chunk matched a more specific term — swap
                            extra_chunks.append(best_chunk_per_source[source][1])
                            best_chunk_per_source[source] = (prio, doc)
                        else:
                            extra_chunks.append(doc)
                        

            # Return: one best chunk per source first, then extras, capped at k
            final = [doc for _, doc in best_chunk_per_source.values()] + extra_chunks
            from corpus.corpus_acl import filter_documents

            return filter_documents(final[: k * 3], self._request_acl())[:k]
        except Exception:
            return []

    def _expand_sources(self, query: str, initial_docs: list, max_extra: int = 30) -> list:
        """
        Given an initial set of retrieved documents, fetch additional chunks
        from the same source files to provide more context.
        """
        if not self.vector_store:
            return initial_docs

        # Identify unique source files from initial results
        source_files = {d.metadata.get("source") for d in initial_docs if d.metadata.get("source")}
        if not source_files:
            return initial_docs

        expanded_docs = list(initial_docs)
        seen_content = {
            (doc.metadata.get("source", ""), doc.page_content[:100])
            for doc in initial_docs
        }

        for source_file in sorted(source_files):
            extra_chunks = self.vector_store.similarity_search(
                query,
                k=max_extra,
                filter={"source": source_file}
            )
            for doc in extra_chunks:
                key = (doc.metadata.get("source", ""), doc.page_content[:100])
                if key not in seen_content:
                    expanded_docs.append(doc)
                    seen_content.add(key)

        return expanded_docs

    @staticmethod
    def _extract_high_recall_terms(query: str) -> List[str]:
        """Extract robust lexical terms for fallback source sweep."""
        import re

        terms = set()
        q = query.strip()
        if not q:
            return []

        # REC IDs are high-signal.
        for m in re.finditer(r"REC-\d{5,}", q, re.IGNORECASE):
            terms.add(m.group())

        # Name-like phrases (e.g. Il-Jin Kim, Hee-Shin Kim, Feng Xie).
        for m in re.finditer(r"[A-Z][a-z]+(?:[-\s][A-Z][a-z]+)+", q):
            phrase = m.group().strip()
            terms.add(phrase)
            if "-" in phrase:
                terms.add(phrase.replace("-", " "))
            if " " in phrase:
                terms.add(phrase.replace(" ", "-"))
            # Also include individual name parts.
            for part in re.split(r"[-\s]+", phrase):
                if len(part) >= 2:
                    terms.add(part)

        # Quoted phrases.
        for m in re.finditer(r'"([^"]+)"', q):
            phrase = m.group(1).strip()
            if len(phrase) >= 3:
                terms.add(phrase)

        # Important generic terms from query.
        STOP = {
            "list", "all", "where", "what", "which", "with", "from", "that",
            "this", "those", "these", "is", "are", "was", "were", "and", "for",
            "the", "not", "just", "documents", "document", "associated", "related",
        }
        for token in re.findall(r"[A-Za-z0-9\-]{3,}", q):
            if token.lower() not in STOP:
                terms.add(token)

        # Longer terms first (more specific).
        return sorted(terms, key=lambda s: (-len(s), s.lower()))

    def _high_recall_source_sweep(self, query: str, fetch_per_term: int = 200):
        """
        Lexical fallback to reduce misses:
        scans Chroma chunks by high-signal terms and keeps best chunk per source.
        """
        if not self.vector_store:
            return []
        try:
            from langchain_core.documents import Document
            collection = self.vector_store._collection
            terms = self._extract_high_recall_terms(query)
            if not terms:
                return []

            best_chunk_per_source = {}
            for term in terms:
                try:
                    matches = collection.get(
                        where_document={"$contains": term},
                        limit=fetch_per_term,
                        include=["documents", "metadatas"],
                    )
                except Exception:
                    continue
                if not matches or not matches.get("documents"):
                    continue

                for doc_text, metadata in zip(matches["documents"], matches["metadatas"]):
                    meta = metadata or {}
                    source = meta.get("source", "")
                    if not source:
                        continue
                    doc = Document(page_content=doc_text, metadata=meta)
                    # Keep first hit per source (terms are already sorted by specificity).
                    if source not in best_chunk_per_source:
                        best_chunk_per_source[source] = doc

            return list(best_chunk_per_source.values())
        except Exception:
            return []

    @staticmethod
    def _extract_person_from_author_query(query: str) -> Optional[str]:
        """Extract target person from queries like '... where NAME is an author ...'."""
        import re
        m = re.search(r"where\s+(.+?)\s+is\s+an?\s+author", query, re.IGNORECASE)
        if not m:
            return None
        person = m.group(1).strip(" ,.")
        return person if person else None

    @staticmethod
    def _extract_person_from_association_query(query: str) -> Optional[str]:
        """Extract target person from queries like 'associated with NAME ...'."""
        import re
        patterns = [
            r"associated with\s+(.+?)\s+and\s+",
            r"associated with\s+(.+?)\s*$",
            r"where\s+(.+?)\s+appears",
        ]
        for pat in patterns:
            m = re.search(pat, query, re.IGNORECASE)
            if m:
                person = m.group(1).strip(" ,.")
                if person:
                    return person
        return None

    @staticmethod
    def _has_author_role_signal(doc_text: str, person: Optional[str]) -> bool:
        """
        Hard role filter for author-only queries.
        Keeps chunks where author/co-author/test-executor appears for the target person.
        """
        import re

        text = doc_text.lower()
        author_terms = ("author", "co-author", "coauthor", "test executor", "executed by")
        reviewer_terms = ("reviewer", "approver")

        has_author = any(t in text for t in author_terms)
        if not has_author:
            return False

        if not person:
            # If no explicit person extracted, at least reject reviewer-only chunks.
            return has_author and not any(t in text for t in reviewer_terms)

        p = person.lower()
        if p not in text:
            return False

        # Check a local window around the person's name to avoid cross-table leakage.
        for m in re.finditer(re.escape(p), text):
            start = max(0, m.start() - 180)
            end = min(len(text), m.end() + 180)
            window = text[start:end]
            window_has_author = any(t in window for t in author_terms)
            window_has_reviewer = any(t in window for t in reviewer_terms)
            if window_has_author and not window_has_reviewer:
                return True
            if window_has_author:
                # Still allow if author signal is present near the person.
                return True

        return False

    @staticmethod
    def _infer_role_for_person(doc_text: str, person: Optional[str]) -> str:
        """Best-effort role inference near a person's mention in a chunk."""
        import re
        text = (doc_text or "").lower()
        if not text:
            return "mentioned"

        windows = [text]
        if person:
            p = person.lower()
            variants = [p]
            if "-" in p:
                variants.append(p.replace("-", " "))
            if " " in p:
                variants.append(p.replace(" ", "-"))
            pos = -1
            for v in variants:
                pos = text.find(v)
                if pos >= 0:
                    break
            if pos >= 0:
                windows = [text[max(0, pos - 220):min(len(text), pos + 220)]]

        role_keywords = [
            ("author", ("co-author", "coauthor", "author(s)", "author")),
            ("reviewer", ("reviewer(s)", "reviewer")),
            ("approver", ("approver(s)", "approver")),
            ("test executor", ("test executor", "executed by")),
        ]
        for win in windows:
            for role, kws in role_keywords:
                if any(k in win for k in kws):
                    return role
        return "mentioned"

    def _generate_sub_queries(
        self,
        query: str,
        llm: Optional[ChatAnthropic] = None,
        usage_tracker: Optional[TokenUsageTracker] = None,
    ) -> list:
        """
        Generate 2-3 rephrased sub-queries to improve retrieval depth.
        Different phrasings help find chunks that a single query might miss
        (e.g., metadata pages vs. content sections).
        """
        try:
            messages = [
                SystemMessage(content=(
                    "You are a search query generator for a document retrieval system.\n"
                    "Given a user question, generate 2-3 alternative search queries that:\n"
                    "  - Rephrase the question to target DIFFERENT sections of documents\n"
                    "  - One query should target specific details/content\n"
                    "  - One query should target broader context/summary\n"
                    "Return ONLY the queries, one per line, no numbering or bullets."
                )),
                HumanMessage(content=query),
            ]
            invoke_cfg = (
                {"callbacks": usage_tracker.callbacks()}
                if usage_tracker is not None
                else None
            )
            response = (llm or self.llm).invoke(messages, config=invoke_cfg)
            result = self._ensure_str(response.content).strip()
            sub_queries = [q.strip() for q in result.split("\n") if q.strip()]
            return sub_queries[:3]  # cap at 3
        except Exception:
            return []  # fall back to single query on any failure

    @staticmethod
    def _lexical_term_stopwords() -> set:
        """Filler words stripped from query/answer lexical terms (EN/KO/ZH)."""
        return {
            "with",
            "from",
            "that",
            "this",
            "what",
            "which",
            "where",
            "when",
            "poster",
            "study",
            "tell",
            "about",
            "please",
            "give",
            "more",
            "some",
            "your",
            "into",
            "have",
            "does",
            "will",
            "would",
            "could",
            "should",
            "there",
            "their",
            "them",
            "they",
            "than",
            "then",
            "also",
            "just",
            "only",
            "like",
            "make",
            "made",
            "know",
            "want",
            "need",
            "help",
            "show",
            "find",
            "list",
            "detail",
            "details",
            "information",
            "describe",
            "explain",
            "summary",
            "summarize",
            "overview",
            # Korean fillers / framing words
            "시나리오",
            "질문",
            "답변",
            "직원",
            "회사",
            "자신",
            "직접",
            "금액",
            "사용",
            "하여",
            "해서",
            "하는",
            "합니다",
            "인가요",
            "있는가",
            "있는지",
            "대한",
            "대해",
            "관련",
            "경우",
            "다음",
            "이것",
            "그것",
            "저것",
            "여기",
            "거기",
            "그리고",
            "그러나",
            "하지만",
            "또는",
            "및",
            "등",
            "수",
            "것",
            "수있나요",
            "있나요",
            "합니까",
            "하려고",
            "언급",
            "합니다",
            # Chinese fillers
            "什么",
            "怎么",
            "如何",
            "请问",
            "这个",
            "那个",
            "一个",
            "可以",
            "是否",
            "关于",
            "问题",
            "场景",
            "员工",
            "公司",
            "使用",
        }

    _HANGUL_JOSA_SUFFIXES: Tuple[str, ...] = (
        "에서부터",
        "에게서",
        "에서",
        "에게",
        "한테",
        "께서",
        "으로서",
        "으로써",
        "으로",
        "로서",
        "로써",
        "부터",
        "까지",
        "처럼",
        "보다",
        "라고",
        "이라는",
        "이란",
        "이나",
        "은",
        "는",
        "이",
        "가",
        "을",
        "를",
        "의",
        "에",
        "와",
        "과",
        "도",
        "만",
        "로",
    )

    @staticmethod
    def _strip_korean_josa(token: str) -> str:
        """Drop trailing 조사 so ``에이아이로솔루션에`` matches ``에이아이로솔루션``."""
        import re

        t = (token or "").strip()
        if not t or not re.search(r"[가-힣]", t):
            return t
        changed = True
        while changed and len(t) >= 3:
            changed = False
            for suf in UnifiedDataAgent._HANGUL_JOSA_SUFFIXES:
                if t.endswith(suf) and len(t) - len(suf) >= 2:
                    t = t[: -len(suf)]
                    changed = True
                    break
        return t

    @staticmethod
    def _keyword_term_variants(token: str) -> List[str]:
        """Original token plus josa-stripped Hangul and lowercase Latin variants."""
        t = (token or "").strip()
        if len(t) < 2:
            return []
        out: List[str] = []
        seen = set()
        for cand in (t, UnifiedDataAgent._strip_korean_josa(t), t.lower()):
            if cand and len(cand) >= 2 and cand not in seen:
                seen.add(cand)
                out.append(cand)
        return out

    @staticmethod
    def _iter_lexical_terms(text: str) -> set:
        """Extract EN / Hangul / CJK lexical tokens from text."""
        import re

        raw = text or ""
        terms: set = set()
        for m in re.finditer(r"REC-\d{5,}", raw, re.IGNORECASE):
            terms.add(m.group(0).lower())
        for t in re.findall(r"[A-Za-z0-9\-]{4,}", raw):
            terms.add(t.lower())
        # Hangul eojeol / morpheme-ish spans
        for t in re.findall(r"[\uAC00-\uD7A3]{2,}", raw):
            terms.add(t)
            stem = UnifiedDataAgent._strip_korean_josa(t)
            if stem:
                terms.add(stem)
        # CJK ideographs
        for t in re.findall(r"[\u4E00-\u9FFF]{2,}", raw):
            terms.add(t)
        stop = UnifiedDataAgent._lexical_term_stopwords()
        return {t for t in terms if t not in stop}

    @staticmethod
    def _extract_query_terms(query: str) -> set:
        """High-signal lexical terms used by poster guard and Sources ranking."""
        return UnifiedDataAgent._iter_lexical_terms(query)

    @staticmethod
    def _query_has_cjk(query: str) -> bool:
        import re

        return bool(re.search(r"[\uAC00-\uD7A3\u4E00-\u9FFF]", query or ""))

    @staticmethod
    def _publication_source_rank_stopwords() -> set:
        """Generic words ignored when ranking Sources appendix candidates."""
        base = UnifiedDataAgent._lexical_term_stopwords()
        return base | {
            "compare",
            "comparison",
            "competitor",
            "competitors",
            "versus",
            "predicine",
            # Common in policies/handbooks; too weak alone for Sources ranking
            "solution",
            "solutions",
            "policy",
            "policies",
            "employee",
            "handbook",
            "company",
            "corporate",
            "document",
            "documents",
            "page",
            "pages",
            "report",
            "reports",
            "platform",
            "system",
            "systems",
            "service",
            "services",
            "product",
            "products",
            "관례",
            "일반",
            "일반적인",
            "지역",
            "해당",
            "결과",
            "유쾌",
            "힌트",
        }

    @classmethod
    def _source_rank_query_terms(cls, query: str) -> set:
        """Distinctive query terms used for Sources relevance (excludes generic filler)."""
        stop = cls._publication_source_rank_stopwords()
        return {t for t in cls._extract_query_terms(query) if t not in stop}

    @staticmethod
    def _publication_query_expansions(query: str) -> List[str]:
        """
        Domain expansions for publication retrieval to improve subtype recall.
        Hard-fix example: bladder-cancer intent should also retrieve UTUC papers.
        """
        q = (query or "").strip()
        if not q:
            return []
        ql = q.lower()
        expansions: List[str] = []
        if "bladder cancer" in ql:
            expansions.extend(
                [
                    "urothelial carcinoma",
                    "upper tract urothelial carcinoma",
                    "UTUC circulating tumor DNA",
                    "ctDNA upper tract urothelial carcinoma",
                    "urinary tract urothelial carcinoma",
                ]
            )
        try:
            from scripture_refs import scripture_query_expansions

            expansions.extend(scripture_query_expansions(q))
        except Exception:
            pass
        return expansions

    @staticmethod
    def _is_poster_like_query(query: str) -> bool:
        """
        Generic poster-intent detector (no corpus-specific hard-coded terms).
        """
        import re
        q = (query or "").strip()
        if not q:
            return False
        # Clinical-trial style IDs (e.g., NCT04243720)
        if re.search(r"\bNCT[- ]?\d{6,}\b", q, re.IGNORECASE):
            return True
        # Figure/poster oriented language
        if re.search(r"\b(fig(?:ure)?|poster|panel|chart|graph|slide)\b", q, re.IGNORECASE):
            return True
        # Acronym-heavy hyphenated markers common in poster text (e.g., EMS-DP)
        if re.search(r"\b[A-Z]{2,}(?:-[A-Z0-9]{2,})+\b", q):
            return True
        # Biomedical slash pairs (e.g., EZH2/LSD1, PD-1/PD-L1)
        if re.search(r"\b[A-Z0-9\-]{2,}/[A-Z0-9\-]{2,}\b", q):
            return True
        # Declarative scientific statements often seen in poster queries:
        # detect dense uppercase technical tokens (e.g., HCC, EZH2, LSD1).
        tech_tokens = re.findall(r"\b[A-Z][A-Z0-9\-]{2,}\b", q)
        if len(set(tech_tokens)) >= 2 and len(q) >= 60:
            return True
        return False

    def _retrieve_candidates(
        self,
        query: str,
        *,
        mode: str = "doc",
        chroma_filter: Optional[dict] = None,
        llm: Optional[ChatAnthropic] = None,
        usage_tracker: Optional[TokenUsageTracker] = None,
        original_query: Optional[str] = None,
    ) -> list:
        """Shared retrieval stage for unstructured corpora."""
        if mode == "publication":
            if not self.vector_store:
                return []
            k = self.retriever_k
            comparative_mode = self._is_comparative_query(query)
            pub_filter = self._publication_filter_for_request(chroma_filter)
            if pub_filter is None:
                return []
            orig = (original_query or "").strip()
            queries = [query]
            if orig and orig != query:
                queries = [orig, query]
            queries = queries + self._publication_query_expansions(orig or query)
            keyword_q = orig or query
            deduped: List[Any] = []
            seen = set()
            pub_retriever = self.vector_store.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "k": k,
                    "score_threshold": self.retriever_score_threshold,
                    "filter": pub_filter,
                },
            )

            def _add_docs(bucket: List[Any], *, enforce_publication_only: bool = True) -> None:
                for d in bucket or []:
                    md = getattr(d, "metadata", {}) or {}
                    if enforce_publication_only and not UnifiedDataAgent._is_publication_metadata(md):
                        continue
                    key = (md.get("source", ""), (d.page_content or "")[:100])
                    if key in seen:
                        continue
                    seen.add(key)
                    deduped.append(d)

            try:
                # Exact lexical hits first (Hangul brand names, verse markers).
                # MiniLM is English-centric and otherwise ranks the User Manual
                # above Korean IR decks for queries like ``에이아이로솔루션에``.
                _add_docs(self._keyword_search(keyword_q, k=self.keyword_k))
                if orig and orig != query:
                    _add_docs(self._keyword_search(query, k=self.keyword_k))
                for q in queries:
                    _add_docs(pub_retriever.invoke(q))
                if not deduped:
                    for q in queries:
                        _add_docs(
                            self.vector_store.similarity_search(
                                q,
                                k=k,
                                filter=pub_filter,
                            )
                        )
                if comparative_mode and self.high_recall_mode:
                    _add_docs(
                        self._high_recall_source_sweep(
                            keyword_q,
                            fetch_per_term=self.high_recall_scan_k,
                        )
                    )
                return deduped
            except Exception as e:
                # Chroma can throw "Error finding id" after index churn when this
                # process still holds a SharedSystemClient for the persist path.
                msg = str(e).lower()
                if "error finding id" not in msg and "error executing plan" not in msg:
                    raise
                print(
                    f"⚠️  Chroma index churn ({e}); clearing process Chroma cache and retrying…",
                    flush=True,
                )
                pid = normalize_embedding_profile(
                    getattr(self, "_bound_embedding_profile", None) or "huggingface"
                )
                vs = self.reopen_vector_store(pid)
                if vs is None:
                    raise e
                try:
                    # Prefer plain similarity (most reliable after reopen); filter in-memory.
                    for q in queries:
                        try:
                            broad = vs.similarity_search(q, k=k, filter=pub_filter)
                        except Exception:
                            broad = vs.similarity_search(q, k=k)
                        filtered = []
                        for d in broad:
                            md = getattr(d, "metadata", {}) or {}
                            if UnifiedDataAgent._is_publication_metadata(md):
                                filtered.append(d)
                        _add_docs(filtered, enforce_publication_only=False)
                    try:
                        _add_docs(self._keyword_search(query, k=self.keyword_k))
                    except Exception:
                        pass
                except Exception as retry_exc:
                    print(f"⚠️  Chroma retry failed: {retry_exc}", flush=True)
                    raise e
                return deduped

        all_queries = [query] + self._generate_sub_queries(
            query, llm=llm, usage_tracker=usage_tracker
        )
        vector_docs = []
        seen_content = set()
        if self.retriever:
            for q in all_queries:
                for doc in self.retriever.invoke(q):
                    key = (doc.metadata.get("source", ""), doc.page_content[:100])
                    if key not in seen_content:
                        vector_docs.append(doc)
                        seen_content.add(key)

        keyword_docs = self._keyword_search(query, k=self.keyword_k) if self.vector_store else []
        q_lower = query.lower()
        exhaustive_list_mode = (
            "list all documents associated with" in q_lower
            or "list all documents where" in q_lower
        )

        high_recall_docs = []
        if self.high_recall_mode and exhaustive_list_mode and self.vector_store:
            high_recall_docs = self._high_recall_source_sweep(
                query, fetch_per_term=self.high_recall_scan_k
            )

        all_docs = list(keyword_docs)
        seen_content = {(d.metadata.get("source", ""), d.page_content[:100]) for d in all_docs}
        for bucket in (vector_docs, high_recall_docs):
            for doc in bucket:
                key = (doc.metadata.get("source", ""), doc.page_content[:100])
                if key not in seen_content:
                    all_docs.append(doc)
                    seen_content.add(key)
        return all_docs

    def _apply_doc_modes(self, query: str, docs: list) -> tuple:
        """Doc-only behaviors: source expansion, author-only, exhaustive dedupe."""
        import re
        q_lower = query.lower()
        exhaustive_list_mode = (
            "list all documents associated with" in q_lower
            or "list all documents where" in q_lower
        )
        author_only_mode = (
            "author" in q_lower
            and (
                "not just a reviewer" in q_lower
                or "not reviewer" in q_lower
                or "exclude reviewer" in q_lower
                or "only" in q_lower
            )
        )
        target_person = self._extract_person_from_author_query(query) if author_only_mode else None
        list_target_person = self._extract_person_from_association_query(query) if exhaustive_list_mode else None

        docs = self._expand_sources(query, docs)
        if author_only_mode:
            filtered = [d for d in docs if UnifiedDataAgent._has_author_role_signal(d.page_content, target_person)]
            if filtered:
                docs = filtered

        if exhaustive_list_mode:
            by_source = {}
            person_variants = []
            person_parts = []
            if list_target_person:
                person_variants.append(list_target_person.lower())
                if "-" in list_target_person:
                    person_variants.append(list_target_person.lower().replace("-", " "))
                if " " in list_target_person:
                    person_variants.append(list_target_person.lower().replace(" ", "-"))
                person_parts = [p.lower() for p in re.split(r"[-\s]+", list_target_person) if len(p) >= 2]
            for d in docs:
                src = d.metadata.get("source", "")
                if not src:
                    continue
                text_lower = d.page_content.lower()
                score = 2
                if person_variants and any(v in text_lower for v in person_variants):
                    score = 0
                elif person_parts and sum(1 for p in person_parts if re.search(r"\b" + re.escape(p) + r"\b", text_lower)) >= 2:
                    score = 1
                if src not in by_source or score < by_source[src][0]:
                    by_source[src] = (score, d)
            docs = [doc for _, doc in by_source.values()]

        state = {
            "author_only_mode": author_only_mode,
            "exhaustive_list_mode": exhaustive_list_mode,
            "list_target_person": list_target_person,
            "associated_with_mode": exhaustive_list_mode and ("associated with" in q_lower),
        }
        return docs, state

    def _apply_poster_guard(self, query: str, docs: list) -> list:
        """Poster guard to reduce cross-poster semantic bleed."""
        if self._is_comparative_query(query):
            # Comparative answers may span multiple corpus sources; do not drop
            # chunks just because they lack words like "compare".
            return docs
        terms = self._extract_query_terms(query)
        for ex in self._publication_query_expansions(query):
            terms.update(self._extract_query_terms(ex))
        if not terms:
            return docs
        guarded = []
        for d in docs:
            text = (d.page_content or "").lower()
            overlap = sum(1 for t in terms if t in text)
            if overlap >= 1:
                guarded.append(d)
        return guarded if guarded else docs

    def _build_context(self, query: str, docs: list, *, mode: str = "doc", state: Optional[dict] = None) -> tuple:
        """Shared context builder with mode-specific excerpt strategy."""
        state = state or {}
        exhaustive_list_mode = bool(state.get("exhaustive_list_mode"))
        list_target_person = state.get("list_target_person")

        context_parts = []
        included_docs = []
        total_chars = 0
        
        for doc in docs:
            excerpt = doc.page_content

            if mode == "doc" and exhaustive_list_mode:
                if list_target_person:
                    low = excerpt.lower()
                    variants = [list_target_person.lower()]
                    if "-" in list_target_person:
                        variants.append(list_target_person.lower().replace("-", " "))
                    if " " in list_target_person:
                        variants.append(list_target_person.lower().replace(" ", "-"))

                    pos = -1
                    for v in variants:
                        pos = low.find(v)
                        if pos >= 0:
                            break
                    
                    if pos >= 0:
                        excerpt = excerpt[max(0, pos - 280):min(len(excerpt), pos + 320)]
                    else:
                        excerpt = excerpt[:600]
                else:
                    excerpt = excerpt[:600]


            part = (
                f"[Source: {os.path.basename(doc.metadata.get('source', 'Unknown'))}"
                f"{', Page ' + str(doc.metadata.get('page', 0) + 1) if 'page' in doc.metadata else ''}]\n"
                f"{excerpt}"
            )
            if total_chars + len(part) > self.max_context_chars:
                    break
            context_parts.append(part)
            included_docs.append(doc)
            total_chars += len(part)
        return "\n\n---\n\n".join(context_parts), included_docs

    def _search_unstructured(
        self,
        query: str,
        *,
        mode: str = "publication",
        chroma_filter: Optional[dict] = None,
        stack: Optional[ModelStack] = None,
        model_name: Optional[str] = None,
        usage_tracker: Optional[TokenUsageTracker] = None,
        locale: Optional[str] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """Unified unstructured search pipeline with mode-specific hooks."""
        empty_usage = TokenUsageTracker().to_dict()
        if not self.vector_store:
            return "No publication documents have been loaded.", empty_usage
        active_stack = stack or resolve_stack(model=model_name or self.default_model_name)
        llm = self.get_chat_llm(active_stack)
        tracker = usage_tracker or TokenUsageTracker()
        try:
            docs = self._retrieve_candidates(
                query,
                mode=mode,
                chroma_filter=chroma_filter,
                llm=llm,
                usage_tracker=tracker,
            )
            docs = self._apply_poster_guard(query, docs)
            if not docs:
                tracker.record_query_answer(query, "No relevant publication content found.")
                return "No relevant publication content found.", tracker.to_dict()
            state = {}
            context, included_docs = self._build_context(query, docs, mode=mode, state=state)
            if not context.strip():
                tracker.record_query_answer(query, "No relevant publication content found.")
                return "No relevant publication content found.", tracker.to_dict()
            answer = self._answer_with_llm(
                query,
                context,
                included_docs,
                mode=mode,
                state=state,
                llm=llm,
                usage_tracker=tracker,
                locale=locale,
            )
            cited_docs = self._select_cited_docs_from_answer(answer, included_docs, mode=mode, query=query)
            final_answer = self._finalize_answer(answer, cited_docs, mode=mode)
            tracker.record_query_answer(query, final_answer)
            return final_answer, tracker.to_dict()
        except Exception as e:
            msg = f"Error searching publication documents: {e}"
            tracker.record_query_answer(query, msg)
            return msg, tracker.to_dict()

    def _search_unstructured_raw_evidence(
        self,
        query: str,
        *,
        mode: str = "publication",
        chroma_filter: Optional[dict] = None,
        original_query: Optional[str] = None,
    ) -> str:
        """
        Retrieve raw publication evidence and candidate sources without inner LLM synthesis.
        Intended for tool-calling flows where the outer LLM does the final synthesis once.
        """
        import re

        def _sanitize_raw_text(text: str) -> str:
            # Minimal cleanup only: strip HTML tags and collapse noisy whitespace.
            cleaned = re.sub(r"<[^>]+>", " ", text or "")
            cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
            return cleaned.strip()

        def _truncate_with_head_tail(text: str, max_chars: int) -> str:
            if max_chars <= 0 or len(text) <= max_chars:
                return text
            keep_head = int(max_chars * 0.7)
            keep_tail = max_chars - keep_head
            return (
                text[:keep_head].rstrip()
                + "\n\n[... raw evidence truncated for context safety ...]\n\n"
                + text[-keep_tail:].lstrip()
            )

        if not self.vector_store:
            return "No publication documents have been loaded."
        try:
            docs = self._retrieve_candidates(
                query,
                mode=mode,
                chroma_filter=chroma_filter,
                original_query=original_query,
            )
            guard_q = (original_query or query or "").strip() or query
            docs = self._apply_poster_guard(guard_q, docs)
            if not docs:
                return "No relevant publication content found."

            context, included_docs = self._build_context(query, docs, mode=mode, state={})
            if not context.strip():
                return "No relevant publication content found."

            raw_cap = int(os.getenv("RAW_EVIDENCE_MAX_CHARS", "25000"))
            context = _sanitize_raw_text(context)
            context = _truncate_with_head_tail(context, raw_cap)

            # Provide candidates from retrieved chunks only; no answer-time citation filtering here.
            # Cap low for tool candidates — final appendix applies stricter relevance filtering.
            candidate_docs = self._rank_publication_docs_for_sources(
                query,
                "",
                included_docs,
                max_sources=5,
            )
            candidate_sources = UnifiedDataAgent._format_sources_compact(candidate_docs)
            parts = [
                "RAW_RETRIEVED_EVIDENCE_START",
                context,
                "RAW_RETRIEVED_EVIDENCE_END",
            ]
            if candidate_sources:
                parts.extend(
                    [
                        "",
                        "CANDIDATE_SOURCES_START",
                        candidate_sources,
                        "CANDIDATE_SOURCES_END",
                    ]
                )
            return "\n".join(parts).strip()
        except Exception as e:
            return f"Error searching publication documents: {e}"

