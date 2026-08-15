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
from chat.agent_common import _env_bool

class AgentSqlMixin:
    def _build_sql_agent(self, llm):
        if not self.db or not self._sql_prefix:
            return None
        return create_sql_agent(
            llm=llm,
            db=self.db,
            verbose=False,
            agent_type="tool-calling",
            prefix=self._sql_prefix,
            agent_executor_kwargs={"return_intermediate_steps": True},
        )

    def get_sql_agent(self, stack_id: Optional[str] = None, model_name: Optional[str] = None):
        """Return a cached SQL agent bound to the stack's chat LLM."""
        if not self.db:
            return None
        stack = resolve_stack(stack_id, model=model_name or self.default_model_name)
        cache_key = stack.id
        cached = self._sql_agent_cache.get(cache_key)
        if cached is not None:
            return cached
        llm = self.get_chat_llm(stack)
        with self._model_cache_lock:
            cached = self._sql_agent_cache.get(cache_key)
            if cached is not None:
                return cached
            sql_agent = self._build_sql_agent(llm)
            if sql_agent is not None:
                self._sql_agent_cache[cache_key] = sql_agent
            return sql_agent

    @staticmethod
    def _ensure_str(output) -> str:
        """
        Anthropic returns content as a list of content blocks, e.g.
        [{'text': '...', 'type': 'text', 'index': 0}].
        This helper normalises any such output to a plain string.
        """
        if isinstance(output, str):
            return output
        if isinstance(output, list):
            parts = []
            for block in output:
                if isinstance(block, dict):
                    parts.append(block.get("text", ""))
                elif hasattr(block, "text"):
                    parts.append(block.text)
                else:
                    parts.append(str(block))
            return "".join(parts)
        return str(output)

    @staticmethod
    def _parsed_sql_result_tuple_list(data: Any) -> Optional[List[Tuple[Any, ...]]]:
        if not isinstance(data, list) or not data:
            return None
        if not all(isinstance(r, tuple) for r in data):
            return None
        return data

    @staticmethod
    def _infer_count_from_sql_literal_eval_rows(data: List[Tuple[Any, ...]]) -> Optional[Tuple[int, str]]:
        """
        Returns (value, kind) where kind is 'aggregate' for COUNT-style single scalar
        or 'rows' for row count of a listing SELECT.
        """
        if len(data) == 1 and len(data[0]) == 1:
            v = data[0][0]
            if isinstance(v, bool):
                return None
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            if isinstance(v, int):
                return v, "aggregate"
            return None
        return len(data), "rows"

    @staticmethod
    def _infer_verified_row_count_from_sql_observations(observations: List[str]) -> Optional[int]:
        """
        Parse sql_db_query tool return strings (often repr of list of tuples) to infer
        how many rows the last meaningful query returned. Prefers multi-row SELECT length
        over a preceding COUNT(*) when both exist (listing is ground truth for lists).
        """
        agg: Optional[int] = None
        max_rows = 0
        for raw in observations:
            s = (raw or "").strip()
            if not s or len(s) > 2_000_000:
                continue
            try:
                data = ast.literal_eval(s)
            except (ValueError, SyntaxError, MemoryError, TypeError):
                continue
            parsed = UnifiedDataAgent._parsed_sql_result_tuple_list(data)
            if not parsed:
                continue
            inferred = UnifiedDataAgent._infer_count_from_sql_literal_eval_rows(parsed)
            if not inferred:
                continue
            n, kind = inferred
            if kind == "aggregate":
                agg = n
            else:
                max_rows = max(max_rows, n)
        if max_rows > 0:
            return max_rows
        return agg

    @staticmethod
    def _sql_query_observations_from_intermediate_steps(
        intermediate_steps: Optional[List[Any]],
    ) -> List[str]:
        if not intermediate_steps:
            return []
        out: List[str] = []
        for step in intermediate_steps:
            if not isinstance(step, (tuple, list)) or len(step) < 2:
                continue
            action, observation = step[0], step[1]
            tool_name = (
                getattr(action, "tool", None)
                or getattr(action, "tool_name", None)
                or ""
            )
            t = str(tool_name).lower()
            if "sql_db_query" in t or t.endswith("query_sql"):
                out.append(str(observation))
        return out

    @staticmethod
    def _append_sql_verified_row_count_footer(text: str, n: int) -> str:
        block = (
            "\n\n---\n"
            f"ROW_COUNT_VERIFIED: {n}\n"
            "Use this exact integer whenever you state how many rows/results/documents "
            "matched this SQL answer (must match a full numbered list of those rows)."
        )
        base = (text or "").rstrip()
        if f"ROW_COUNT_VERIFIED: {n}" in base:
            return base
        return base + block

    @staticmethod
    def _extract_sql_agent_invoke_payload(result: Any) -> Tuple[str, Optional[List[Any]]]:
        """Normalize sql_agent.invoke return value to (output_str, intermediate_steps)."""
        if not isinstance(result, dict):
            return UnifiedDataAgent._ensure_str(result), None
        out = result.get("output", "")
        steps = result.get("intermediate_steps")
        if steps is None and result.get("messages"):
            steps = UnifiedDataAgent._messages_to_intermediate_steps(result["messages"])
        return UnifiedDataAgent._ensure_str(out or ""), steps

    @staticmethod
    def _is_catalog_keyword_in_text_query(question: str) -> bool:
        """
        User wants documents whose body text matches a keyword (any term), not a SQL
        metadata-only catalog list. Routes to chroma_corpus_search / Chroma, not sql_query.
        """
        raw = (question or "").strip()
        if not raw:
            return False
        q = raw.lower()
        patterns = (
            r"\binclude(?:s|d)?\s+(?:the\s+)?term\b",
            r"\bthat (?:include|mention|contain|discuss|reference)\b",
            r"\b(?:mention|mentions|mentioned|containing|contains|contain|discuss|discusses|discussed|reference|references)\s+(?:the\s+)?(?:term\s+|word\s+|phrase\s+)?",
            r"\bsearch(?:ing)?\s+(?:the\s+)?(?:corpus|publications|documents|posters|for)\b",
            r"\b(?:in|within)\s+(?:the\s+)?(?:text|body|content|full\s+text)\b",
            r"\bwhere\b.{0,80}\b(?:mention|mentioned|appear|appears|discuss|discussed|contain|contains|reference|references)\b",
            r"\b(?:use|uses|using)\s+the\s+(?:word|term|phrase)\b",
            r"\b(?:posters?|publications?|papers?|documents?)\b.{0,48}\b(?:containing|mentioning|discussing|about)\b",
            r"\b(?:posters?|publications?|papers?|documents?)\b.{0,32}\bwith\b(?:\s+(?:the\s+)?(?:term|word|keyword|phrase)\b|\s+(?!titles?\b|them\b)[a-z0-9])",
            r"\b(?:with|containing|mentioning|discussing)\b.{0,48}\b(?:posters?|publications?|papers?|documents?)\b",
            r"\bfind\b.{0,60}\b(?:mentioning|containing|discussing|about)\b",
            r"\blist\b.{0,60}\b(?:mentioning|containing|discussing|about|with the term|with the word)\b",
        )
        return any(re.search(p, q) for p in patterns)

    @staticmethod
    def _category_in_question(question: str) -> Optional[str]:
        """Admin folder name from the question (e.g. Internal-only, AACR-2025, 학술대회)."""
        q = (question or "").strip()
        if not q:
            return None
        patterns = (
            # English
            r"\b([A-Za-z0-9][A-Za-z0-9._-]*)\s+category\b",
            r"\bcategory(?:\s+is|\s*=|:)\s*[\"']?([A-Za-z0-9][A-Za-z0-9._-]+)[\"']?",
            r"\bin (?:the )?([A-Za-z0-9][A-Za-z0-9._-]+)\s+category\b",
            # Korean
            r"([^\s,/|]{1,80}?)\s*카테고리",
            r"카테고리\s*[:：]?\s*([^\s,/|]{1,80})",
            # Chinese
            r"([^\s,/|]{1,80}?)\s*分类",
            r"分类\s*[:：]?\s*([^\s,/|]{1,80})",
        )
        for pat in patterns:
            m = re.search(pat, q, flags=re.IGNORECASE)
            if m:
                cat = (m.group(1) or "").strip()
                if cat and cat.lower() not in {
                    "the",
                    "this",
                    "that",
                    "each",
                    "every",
                    "문서",
                    "자료",
                    "모든",
                    "전부",
                    "文档",
                    "所有",
                    "全部",
                }:
                    return cat
        try:
            from catalog.catalog_sqlite import catalog_distinct_categories

            for cat in sorted(catalog_distinct_categories(), key=len, reverse=True):
                if re.search(
                    rf"(?<![A-Za-z0-9._-]){re.escape(cat)}(?![A-Za-z0-9._-])",
                    q,
                    flags=re.IGNORECASE,
                ):
                    return cat
        except Exception:
            pass
        return None

    @staticmethod
    def _is_catalog_metadata_inventory_query(question: str) -> bool:
        """
        Count or list documents by catalog metadata (resource_type, category, titles).
        Not body-text / chroma_corpus_search evidence.
        """
        q = (question or "").strip().lower()
        if not q:
            return False
        has_type = bool(UnifiedDataAgent._resource_type_in_question(question))
        has_cat = bool(UnifiedDataAgent._category_in_question(question))
        about_docs = UnifiedDataAgent._is_about_catalog_documents(q)
        if not (has_type or has_cat or about_docs):
            return False
        if re.search(r"\bhow many\b", q) and (about_docs or has_type or has_cat):
            if not UnifiedDataAgent._is_catalog_keyword_in_text_query(question):
                return True
        if UnifiedDataAgent._has_catalog_list_verb(question) and (has_type or has_cat):
            if not UnifiedDataAgent._is_catalog_keyword_in_text_query(question):
                return True
        if re.search(r"\blist\b.{0,48}\btitles?\b", q) and (has_type or has_cat or about_docs):
            return True
        return False

    @staticmethod
    def _is_document_listing_query(query: str) -> bool:
        raw = (query or "").strip()
        q = raw.lower()
        if not q or UnifiedDataAgent._is_comparative_query(q):
            return False
        if UnifiedDataAgent._is_catalog_evidence_question(query):
            return False
        if not UnifiedDataAgent._wants_catalog_list(query):
            return False
        # Strong EN/KO/ZH list phrases (e.g. "list all X", "학술대회 목록", "列出所有文档")
        if any(
            re.search(p, q, flags=re.IGNORECASE) or re.search(p, raw)
            for p in UnifiedDataAgent._CATALOG_LIST_STRONG_PATTERNS
        ):
            return True
        if UnifiedDataAgent._is_about_catalog_documents(query):
            return True
        if UnifiedDataAgent._resource_type_in_question(query):
            return True
        if UnifiedDataAgent._category_in_question(query):
            return True
        return bool(UnifiedDataAgent._bare_conference_tokens_in_question(query))

    @staticmethod
    def _catalog_list_fast_path_enabled() -> bool:
        return _env_bool("CATALOG_LIST_FAST_PATH", True)

    _CATALOG_LIST_VERB_PATTERNS = (
        # English
        r"\blist\b",
        r"\bshow\b",
        r"\bget(?:\s+me)?\s+all\b",
        r"\bget\b",
        r"\bgive me\b",
        r"\bwhat are\b",
        r"\benumerate\b",
        r"\bdisplay\b",
        # Korean
        r"목록",
        r"나열",
        r"리스트",
        r"보여\s*줘",
        r"보여\s*주세요",
        r"알려\s*줘",
        r"조회",
        r"전부\s*보여",
        r"모두\s*보여",
        # Chinese
        r"列出",
        r"显示",
        r"展示",
        r"有哪些",
        r"查一下",
        r"查询",
    )

    @staticmethod
    def _has_catalog_list_verb(question: str) -> bool:
        """Whole-word / phrase list verbs (EN/KO/ZH; avoid matching ``get`` inside ``targeted``)."""
        raw = (question or "").strip()
        if not raw:
            return False
        low = raw.lower()
        for p in UnifiedDataAgent._CATALOG_LIST_VERB_PATTERNS:
            if re.search(p, low, flags=re.IGNORECASE) or re.search(p, raw):
                return True
        return False

    @staticmethod
    def _is_catalog_association_list_intent(question: str) -> bool:
        """Catalog listing by meeting association, not scientific ``associated with`` prose."""
        q = (question or "").strip().lower()
        if not re.search(r"\b(?:associated|assoicated|assocaited)\b", q):
            return False
        if re.search(
            r"\bassociated with (?:asco|aacr|esmo|ash|documents|publications|papers|posters)\b",
            q,
        ):
            return True
        return bool(
            UnifiedDataAgent._has_catalog_list_verb(question)
            and UnifiedDataAgent._is_about_catalog_documents(question)
        )

    _CATALOG_LIST_VERBS = _CATALOG_LIST_VERB_PATTERNS

    _CATALOG_LIST_STRONG_PATTERNS = (
        # English
        r"\blist(?:\s+all|\s+the|\s+me|\s+every|\s+each|\s+\w+\s+all)?\b",
        r"\bshow(?:\s+me)?\s+all\b",
        r"\bget(?:\s+me)?\s+all\b",
        r"\bgive me(?:\s+all|\s+the)\b",
        r"\benumerate\b",
        r"\bdisplay(?:\s+all|\s+the)\b",
        r"\breturn all\b",
        r"\bwhat are(?:\s+all|\s+the)?\s+(?:the\s+)?(?:publications|documents|papers|posters|flyers|journals|items)\b",
        r"\bwhich (?:all\s+)?(?:publications|documents|papers|posters|flyers|journals|items)\b",
        r"\bfind all (?:publications|documents|papers|posters|flyers|journals)\b",
        # Korean (type/document context required around list verbs)
        r"(?:모든|전부).{0,40}(?:문서|자료|포스터|출판물|목록|리스트)",
        r"(?:문서|자료|포스터|출판물).{0,24}(?:목록|나열|리스트|보여\s*줘|보여\s*주세요|알려\s*줘)",
        r"(?:[\uAC00-\uD7A3A-Za-z0-9._-]{2,40})\s*(?:목록|나열|리스트)(?:\s*(?:해\s*줘|해주세요|해줘|보여\s*줘))?",
        # Chinese
        r"(?:所有|全部).{0,40}(?:文档|文献|海报|资料|刊物|列表)",
        r"(?:文档|文献|海报|资料|刊物).{0,24}(?:列表|有哪些|列出|显示|展示)",
        r"(?:列出|显示|展示).{0,40}(?:所有|全部)?.{0,24}(?:文档|文献|海报|资料|刊物|[\u4E00-\u9FFFA-Za-z0-9._-]{2,40})",
        r"有哪些.{0,40}(?:文档|文献|海报|资料|刊物)",
        r"(?:[\u4E00-\u9FFFA-Za-z0-9._-]{2,40})\s*(?:列表|有哪些)",
    )

    @staticmethod
    def _find_catalog_list_intent(question: str) -> bool:
        """
        ``find all ASCO``, ``find all posters in 2011``, ``find ASH``, ``find posters in 2011``.
        Also KO/ZH find-style: ``학술대회 찾아줘``, ``查找所有海报``.
        """
        raw = (question or "").strip()
        q = raw.lower()
        has_find = bool(
            re.search(r"\bfind\b", q)
            or re.search(r"찾아\s*줘|찾아\s*주세요|검색", raw)
            or re.search(r"查找|搜寻|搜索", raw)
        )
        if not has_find:
            return False
        has_scope = bool(
            UnifiedDataAgent._is_about_catalog_documents(question)
            or UnifiedDataAgent._resource_type_in_question(question)
            or UnifiedDataAgent._bare_conference_tokens_in_question(question)
            or UnifiedDataAgent._years_in_question(question)
            or UnifiedDataAgent._category_in_question(question)
        )
        if not has_scope:
            return False
        if re.search(r"\bfind all\b", q) or re.search(r"모두\s*찾아|전부\s*찾아|查找所有|搜索所有", raw):
            return True
        return bool(
            UnifiedDataAgent._resource_type_in_question(question)
            or UnifiedDataAgent._bare_conference_tokens_in_question(question)
            or UnifiedDataAgent._category_in_question(question)
        )

    _COMMON_CONFERENCE_ABBREVS = (
        "asco-gu",
        "asco gi",
        "asco-gi",
        "asco",
        "aacr",
        "esmo",
        "ash",
        "sabcs",
        "wclc",
        "acc",
        "aan",
        "sgo",
        "suo",
        "astro",
        "sitc",
        "aua",
    )

    _ASCO_EXTRA_SUBVARIANT_MARKERS = (
        "ASCO_GU",
        "ASCO_GI",
        "ASCOGU",
    )

    @staticmethod
    def _wants_catalog_list(question: str) -> bool:
        raw = (question or "").strip()
        q = raw.lower()
        if not q or UnifiedDataAgent._is_catalog_evidence_question(question):
            return False
        if any(
            re.search(p, q, flags=re.IGNORECASE) or re.search(p, raw)
            for p in UnifiedDataAgent._CATALOG_LIST_STRONG_PATTERNS
        ):
            return True
        if UnifiedDataAgent._find_catalog_list_intent(question):
            return True
        if UnifiedDataAgent._is_catalog_association_list_intent(question):
            return True
        if UnifiedDataAgent._has_catalog_list_verb(question) and (
            UnifiedDataAgent._is_about_catalog_documents(question)
            or UnifiedDataAgent._resource_type_in_question(question)
            or UnifiedDataAgent._category_in_question(question)
        ):
            return True
        if UnifiedDataAgent._has_catalog_list_verb(question) and bool(
            UnifiedDataAgent._bare_conference_tokens_in_question(question)
        ):
            return True
        return False

    _RESOURCE_TYPE_SINGULAR_MAP: Dict[str, str] = {
        "publication": "Publication",
        "publications": "Publication",
        "journal": "Publication",
        "journals": "Publication",
        "article": "Publication",
        "articles": "Publication",
        "paper": "Publication",
        "papers": "Publication",
        "poster": "Poster",
        "posters": "Poster",
        "flyer": "Flyer",
        "flyers": "Flyer",
    }

    _GENERIC_CATALOG_NOUN_SLUGS = frozenset(
        {
            "document",
            "documents",
            "item",
            "items",
            "publication",
            "publications",
            "paper",
            "papers",
            "poster",
            "posters",
            "flyer",
            "flyers",
            "journal",
            "journals",
            "article",
            "articles",
        }
    )

    @staticmethod
    def _resource_type_in_question(question: str) -> Optional[str]:
        """Return canonical resource_type if the question asks to list by type, else None."""
        raw = (question or "").strip()
        q = raw.lower()
        for token, rt in UnifiedDataAgent._RESOURCE_TYPE_SINGULAR_MAP.items():
            if re.search(rf"(?<![a-z]){re.escape(token)}(?![a-z])", q):
                return rt
        # Localized built-in synonyms
        ko_zh_builtin = (
            (r"출판물|논문|刊物|文献|出版物", "Publication"),
            (r"포스터|海报", "Poster"),
            (r"플라이어|传单", "Flyer"),
        )
        for pat, rt in ko_zh_builtin:
            if re.search(pat, raw):
                return rt
        try:
            from catalog.catalog_sqlite import catalog_resources_breakdown

            custom = [
                rt
                for rt in catalog_resources_breakdown()
                if rt not in UnifiedDataAgent._RESOURCE_TYPE_SINGULAR_MAP.values()
            ]
            # Prefer explicit custom type names (Guideline, 학술대회) over generic nouns.
            for rt in custom:
                slug = re.sub(r"[^a-z0-9]+", "", rt.lower())
                if slug in UnifiedDataAgent._GENERIC_CATALOG_NOUN_SLUGS:
                    continue
                # Exact type name (ASCII or Hangul/CJK)
                if re.search(rf"(?<![\w]){re.escape(rt)}(?![\w])", raw, flags=re.IGNORECASE):
                    return rt
                if re.search(rf"(?<![\w]){re.escape(rt.lower())}s?(?![\w])", q):
                    return rt
            for rt in custom:
                slug = re.sub(r"[^a-z0-9]+", "", rt.lower())
                if not slug or slug in UnifiedDataAgent._GENERIC_CATALOG_NOUN_SLUGS:
                    continue
                if re.search(rf"(?<![a-z0-9]){re.escape(slug)}s?(?![a-z0-9])", q):
                    return rt
        except Exception:
            pass
        return None

    @staticmethod
    def _is_about_catalog_documents(question: str) -> bool:
        raw = (question or "").strip()
        q = raw.lower()
        if re.search(r"\bthe paper (?:states|notes|reports|describes|highlights|compiled)\b", q):
            return False
        if re.search(r"\bthis paper\b", q):
            return False
        catalog_patterns = (
            r"\b(?:publications|documents|papers|posters|journals|items|articles|article)\b",
            r"\bcorpus\b",
            r"\bpublication\b",
            r"\bdocument\b",
            r"\bposter\b",
            r"\bjournal\b",
            r"\bitem\b",
            r"\barticle\b",
            # Korean
            r"문서",
            r"자료",
            r"포스터",
            r"출판물",
            r"논문",
            # Chinese
            r"文档",
            r"文献",
            r"海报",
            r"资料",
            r"刊物",
        )
        return any(re.search(p, q) or re.search(p, raw) for p in catalog_patterns)

    @staticmethod
    def _catalog_list_display_noun(question: str, n: int, rt: Optional[str] = None) -> str:
        """User-facing singular/plural noun for catalog list intros."""
        q = (question or "").strip().lower()
        if re.search(r"(?<![a-z])journals?(?![a-z])", q):
            return "journal" if n == 1 else "journals"
        if re.search(r"(?<![a-z])articles?(?![a-z])", q):
            return "article" if n == 1 else "articles"
        if re.search(r"(?<![a-z])papers?(?![a-z])", q) and "newspaper" not in q:
            return "paper" if n == 1 else "papers"
        if rt:
            singular = rt.lower()
            plural = singular + "s"
            return singular if n == 1 else plural
        return "publication" if n == 1 else "publications"

    @staticmethod
    def _bare_conference_tokens_in_question(question: str) -> List[str]:
        q = (question or "").strip()
        if not q:
            return []
        found: List[str] = []
        for tok in UnifiedDataAgent._COMMON_CONFERENCE_ABBREVS:
            pat = re.escape(tok).replace(r"\-", r"[-_\s]?")
            if re.search(rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])", q, flags=re.IGNORECASE):
                found.append(tok)
        # Prefer longer/more specific tokens (asco-gu before asco).
        found.sort(key=lambda s: (-len(s), s.lower()))
        pruned: List[str] = []
        for tok in found:
            key = UnifiedDataAgent._normalized_match_key(tok)
            if any(key and key in UnifiedDataAgent._normalized_match_key(p) and key != UnifiedDataAgent._normalized_match_key(p) for p in pruned):
                continue
            pruned.append(tok)
        return pruned

    def _conference_filter_tokens(self, question: str) -> List[str]:
        """Catalog labels mentioned in the question, else common bare abbreviations (ASCO, AACR, …)."""
        labels = self._conference_tokens_in_question(question)
        if labels:
            return labels
        return self._bare_conference_tokens_in_question(question)

    @staticmethod
    def _sql_not_like_markers(expr: str, markers: Tuple[str, ...]) -> str:
        return " AND ".join(f"{expr} NOT LIKE '%{m}%'" for m in markers)

    @staticmethod
    def _is_base_conference_token(tok: str) -> bool:
        """True for bare acronyms (ASCO, AACR); false for ASCO-GU, AACR-NCI-EORTC, etc."""
        t = (tok or "").strip()
        return bool(t) and "-" not in t and " " not in t

    @staticmethod
    def _conference_token_means_associated(question: str, tok: str) -> bool:
        """
        Broad match (LIKE '%TOKEN%') when the user ties a meeting to 'associated', e.g.
        'asco-associated', 'AACR associated papers', 'associated with ESMO'.
        """
        q = (question or "").strip().lower()
        if not q or "associated" not in q:
            return False
        variants = {
            (tok or "").strip().lower(),
            (tok or "").strip().lower().replace("-", " "),
            (tok or "").strip().lower().replace(" ", "-"),
        }
        for v in variants:
            if not v:
                continue
            ve = re.escape(v)
            if re.search(rf"(?<![a-z0-9]){ve}[-\s]*associated", q):
                return True
            if re.search(rf"associated[-\s]+with[-\s]+{ve}(?![a-z0-9])", q):
                return True
        return False

    def _known_subvariant_markers(self, base_tok: str) -> Tuple[str, ...]:
        """Catalog labels (and extras) that extend a base acronym: ASCO-GU, AACR-NCI-EORTC, …."""
        base_key = self._normalized_match_key(base_tok)
        if not base_key or len(base_key) < 3:
            return ()
        markers: List[str] = []
        seen: set[str] = set()
        for label in self._catalog_conference_labels():
            lk = self._normalized_match_key(label)
            if lk == base_key or not lk.startswith(base_key) or len(lk) <= len(base_key):
                continue
            up = label.upper().replace("'", "''")
            if up not in seen:
                seen.add(up)
                markers.append(up)
        if base_key == "ASCO":
            for m in self._ASCO_EXTRA_SUBVARIANT_MARKERS:
                if m not in seen:
                    seen.add(m)
                    markers.append(m)
        return tuple(markers)

    def _narrow_conference_exclusions(self, src: str, conf: str, safe_tok: str) -> str:
        """Exclude hyphen/underscore sub-meetings so bare ASCO ≠ ASCO-GU (same for AACR, ESMO, …)."""
        sub = self._known_subvariant_markers(safe_tok)
        parts: List[str] = [
            f"{src} NOT LIKE '%{safe_tok}-%'",
            f"{conf} NOT LIKE '%{safe_tok}-%'",
            f"{src} NOT LIKE '%{safe_tok}_%'",
            f"{conf} NOT LIKE '%{safe_tok}_%'",
        ]
        if sub:
            parts.append(self._sql_not_like_markers(src, sub))
            parts.append(self._sql_not_like_markers(conf, sub))
        return " AND ".join(parts)

    def _conference_source_sql_clause(self, tok: str, question: str) -> str:
        """
        Meeting filter on source/conference.

        - '<meeting>-associated' / 'associated with <meeting>' → broad LIKE '%MEETING%'
        - bare '<meeting>' (ASCO, AACR, …) → same LIKE but exclude <meeting>-* sub-meetings
        - explicit sub-meeting token (ASCO-GU) → that sub-meeting only (with GU/GI disambiguation)
        """
        safe_tok = tok.upper().replace("'", "''")
        src = "UPPER(COALESCE(source, ''))"
        conf = "UPPER(COALESCE(conference, ''))"
        clause = f"({src} LIKE '%{safe_tok}%' OR {conf} LIKE '%{safe_tok}%')"
        if self._conference_token_means_associated(question, tok):
            return clause
        if safe_tok == "ASCO-GU":
            gi_excl = self._sql_not_like_markers(src, ("ASCO-GI",)) + " AND " + self._sql_not_like_markers(
                conf, ("ASCO-GI",)
            )
            return f"({clause} AND {gi_excl})"
        if safe_tok == "ASCO-GI":
            gu_excl = self._sql_not_like_markers(src, ("ASCO-GU",)) + " AND " + self._sql_not_like_markers(
                conf, ("ASCO-GU",)
            )
            return f"({clause} AND {gu_excl})"
        if self._is_base_conference_token(tok):
            excl = self._narrow_conference_exclusions(src, conf, safe_tok)
            return f"({clause} AND {excl})"
        return clause

    def _catalog_meeting_scope_sql_clause(self, tok: str, question: str) -> str:
        """
        Meeting list filter anchored on poster folders / poster rows.

        Bare ``source LIKE '%ASCO%'`` also matches competitor flyers whose abstracts cite
        ASCO (e.g. Foundation Medicine research summaries under Flyer/competitor/).
        Prefer category folders (ASCO-2024), conference=ASCO posters, and document_id patterns.

        Sub-variant exclusion rules (bare ASCO must not return ASCO-GU/ASCO-GI):
        - folder_match: prefix-anchor exclusion e.g. ``NOT LIKE 'ASCO-GU%'``
        - doc_match / src_poster: exclusion on the OR-combined base (SQL AND > OR, so OR must
          be wrapped first before AND-ing exclusions onto it)
        """
        safe_tok = tok.upper().replace("'", "''").replace(" ", "-")
        cat = "UPPER(COALESCE(category, ''))"
        conf = "UPPER(COALESCE(conference, ''))"
        doc = "UPPER(COALESCE(document_id, ''))"
        src = "UPPER(COALESCE(source, ''))"
        rt = "UPPER(COALESCE(resource_type, ''))"
        ct = "UPPER(COALESCE(content_type, ''))"

        # Explicit hyphenated sub-variants for safe_tok, plus the hardcoded extras.
        # These are used both as prefix-anchors (folder) and substring-excludes (doc/src).
        raw_sub = list(self._known_subvariant_markers(safe_tok))
        # Always add the canonical hyphenated forms so exclusions are explicit.
        if self._is_base_conference_token(tok):
            for variant in (f"{safe_tok}-GU", f"{safe_tok}-GI", f"{safe_tok}-SITC"):
                if variant not in raw_sub:
                    raw_sub.append(variant)
        sub: Tuple[str, ...] = tuple(raw_sub)

        # ── Category folder: ASCO-2024, AAN-2023, etc. ───────────────────────
        # Use prefix-anchor NOT LIKE 'ASCO-GU%' rather than '%ASCO-%' which would
        # also exclude 'ASCO-2024'.
        folder_parts = [f"{cat} LIKE '{safe_tok}-%'"]
        for sv in sub:
            folder_parts.append(f"{cat} NOT LIKE '{sv}%'")
        folder_match = "(" + " AND ".join(folder_parts) + ")"

        # ── conference = 'ASCO' (exact) AND resource_type = 'Poster' ─────────
        poster_conf = f"({conf} = '{safe_tok}' AND {rt} = 'POSTER')"

        # ── document_id patterns: 2023_ASH_..., ASCO2026_... ────────────────
        # Use ESCAPE '\' so that the underscores flanking the token are literal
        # word-separators, not SQLite single-char wildcards.
        # Without ESCAPE, '%_ASH_%' matches "Illumina_datasheet-..." because
        # "TASHE" satisfies T=wildcard, ASH=ASH, E=wildcard.
        doc_base = (
            f"({doc} LIKE '%\\_{safe_tok}\\_%' ESCAPE '\\'"
            f" OR {doc} LIKE '{safe_tok}%')"
        )
        doc_parts = [doc_base]
        for sv in sub:
            # Also use ESCAPE for sub-variant exclusions to avoid false matches.
            doc_parts.append(f"{doc} NOT LIKE '%{sv}%'")
        doc_match = "(" + " AND ".join(doc_parts) + ")"

        # ── source contains token, poster rows only ───────────────────────────
        src_parts = [
            f"{src} LIKE '%{safe_tok}%'",
            f"{rt} = 'POSTER'",
            f"{ct} LIKE 'POSTER%'",
        ]
        if safe_tok == "ASCO-GU":
            src_parts += [f"{src} NOT LIKE '%ASCO-GI%'", f"{conf} NOT LIKE '%ASCO-GI%'"]
        elif safe_tok == "ASCO-GI":
            src_parts += [f"{src} NOT LIKE '%ASCO-GU%'", f"{conf} NOT LIKE '%ASCO-GU%'"]
        elif sub:
            for sv in sub:
                src_parts += [f"{src} NOT LIKE '%{sv}%'", f"{conf} NOT LIKE '%{sv}%'"]
        src_poster = "(" + " AND ".join(src_parts) + ")"

        return f"(({folder_match}) OR ({poster_conf}) OR ({doc_match}) OR ({src_poster}))"

    def _conference_filter_sql_clause(self, tok: str, question: str) -> str:
        """Broad source/conference match for *-associated queries; folder-anchored match otherwise."""
        if self._conference_token_means_associated(question, tok):
            return self._conference_source_sql_clause(tok, question)
        return self._catalog_meeting_scope_sql_clause(tok, question)

    def _is_meeting_catalog_list_query(self, question: str) -> bool:
        """Detect meeting-focused catalog list prompts (e.g. 'get all ASCO papers')."""
        q = (question or "").strip().lower()
        if not q or UnifiedDataAgent._is_catalog_evidence_question(question):
            return False
        wants_list = self._wants_catalog_list(question) or UnifiedDataAgent._is_catalog_association_list_intent(
            question
        )
        if not wants_list:
            return False
        if self._conference_filter_tokens(question):
            return True
        # Fall back to bare-abbrev / keyword heuristics when DB is unavailable.
        asks_meeting = (
            any(tok in q for tok in ("meeting", "conference", "symposium"))
            or bool(self._bare_conference_tokens_in_question(question))
        )
        if not asks_meeting:
            return False
        # "list all ASCO-GU in 2026" has no "poster"/"paper" but is still a catalog list.
        if self._is_about_catalog_documents(question):
            return True
        return bool(
            self._bare_conference_tokens_in_question(question)
            or self._years_in_question(question)
        )

    @staticmethod
    def _normalized_match_key(text: str) -> str:
        return re.sub(r"[^A-Z0-9]+", "", str(text or "").upper())

    def _catalog_conference_labels(self) -> List[str]:
        """
        Pull possible conference/source labels from catalog SQL so fast-path filters
        are dynamic (not hardcoded to a fixed conference list).
        """
        if not getattr(self, "db", None):
            return []
        sql = """
SELECT DISTINCT source AS label
FROM catalog_documents
WHERE source IS NOT NULL AND TRIM(source) <> ''
UNION
SELECT DISTINCT conference AS label
FROM catalog_documents
WHERE conference IS NOT NULL AND TRIM(conference) <> ''
""".strip()
        rows = self._fetch_catalog_sql_rows(sql)
        out: List[str] = []
        seen: set[str] = set()
        for row in rows:
            if not row:
                continue
            raw = str(row[0] or "").strip()
            if not raw:
                continue
            key = self._normalized_match_key(raw)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(raw)
        return out

    def _conference_tokens_in_question(self, question: str) -> List[str]:
        q = str(question or "").strip()
        if not q:
            return []
        out: List[str] = []
        for label in self._catalog_conference_labels():
            # Match both full label and label with leading year removed.
            candidates = [label, re.sub(r"^\s*20\d{2}\s+", "", label).strip()]
            for cand in candidates:
                c = str(cand or "").strip()
                c_key = self._normalized_match_key(c)
                if len(c_key) < 3 or not c:
                    continue
                # Require token boundaries to avoid broad partial matches (e.g. ASCO inside ASCO-GU).
                pat = re.escape(c).replace(r"\-", r"[-_\s]?")
                if re.search(rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])", q, flags=re.IGNORECASE):
                    out.append(label)
                    break
        # Keep stable SQL generation order.
        out.sort(key=lambda s: (-len(self._normalized_match_key(s)), s.upper()))
        # Drop generic labels that are substrings of a more specific chosen label.
        filtered: List[str] = []
        kept_keys: List[str] = []
        for label in out:
            key = self._normalized_match_key(label)
            if any(key and key in kk and key != kk for kk in kept_keys):
                continue
            filtered.append(label)
            kept_keys.append(key)
        return filtered

    @staticmethod
    def _years_in_question(question: str) -> List[int]:
        years = sorted({int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", str(question or ""))})
        return [y for y in years if 1900 <= y <= 2099]

    @staticmethod
    def _year_range_in_question(question: str) -> Optional[Tuple[int, int]]:
        q = str(question or "")
        patterns = (
            r"\bfrom\s+(19\d{2}|20\d{2})\s+(?:to|through|thru|-)\s+(19\d{2}|20\d{2})\b",
            r"\bbetween\s+(19\d{2}|20\d{2})\s+and\s+(19\d{2}|20\d{2})\b",
            r"\b(19\d{2}|20\d{2})\s*(?:-|–|—|to|through|thru)\s*(19\d{2}|20\d{2})\b",
        )
        for pat in patterns:
            m = re.search(pat, q, flags=re.IGNORECASE)
            if not m:
                continue
            y1 = int(m.group(1))
            y2 = int(m.group(2))
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            if 1900 <= lo <= 2099 and 1900 <= hi <= 2099:
                return (lo, hi)
        return None

    def _catalog_list_year_values(self, question: str) -> List[int]:
        year_range = self._year_range_in_question(question)
        if year_range is not None:
            lo, hi = year_range
            return list(range(lo, hi + 1))
        return self._years_in_question(question)

    def _catalog_category_sql_clauses(
        self, tokens: List[str], years: List[int]
    ) -> List[str]:
        """
        Match resources folder names (e.g. Poster/AACR-2021/, Poster/ASCO-GU-2026/) via category.

        When the user names a meeting and year, prefer the admin category folder
        ({CONF}-{YEAR}) over source/conference LIKE + sub-meeting exclusions. That includes
        all posters in AACR-2021 (e.g. source AACR-NCI-EORTC) while bare ASCO-2026 still
        does not match ASCO-GU-2026 (%ASCO-2026% is not a substring of ASCO-GU-2026).
        """
        if not years:
            return []
        clauses: List[str] = []
        for tok in tokens:
            safe_tok = tok.upper().replace("'", "''").replace(" ", "-")
            for year in years:
                pat = f"{safe_tok}-{int(year)}".replace("'", "''")
                clauses.append(
                    f"UPPER(COALESCE(category, '')) LIKE '%{pat}%'"
                )
        return clauses

    def _catalog_list_filter_where_parts(self, question: str) -> List[str]:
        tokens = self._conference_filter_tokens(question)
        years = self._catalog_list_year_values(question)
        where_parts: List[str] = []
        conference_clauses: List[str] = []
        for tok in tokens:
            conference_clauses.append(self._conference_filter_sql_clause(tok, question))
        category_clauses = self._catalog_category_sql_clauses(tokens, years)
        if category_clauses:
            where_parts.append("(" + " OR ".join(category_clauses) + ")")
        elif conference_clauses:
            where_parts.append("(" + " OR ".join(conference_clauses) + ")")
        if years:
            years_sql = ", ".join(str(y) for y in years)
            where_parts.append(f"year IN ({years_sql})")
        elif (year_range := self._year_range_in_question(question)) is not None:
            lo, hi = year_range
            where_parts.append(f"year BETWEEN {lo} AND {hi}")
        return where_parts

    def _build_meeting_catalog_list_sql(self, question: str) -> str:
        """Meeting-filtered catalog list (year / conference / category)."""
        where_parts = self._catalog_list_filter_where_parts(question)
        base = (
            "SELECT document_id, title, year, source, venue_type, content_type, source_path "
            "FROM catalog_documents"
        )
        if not where_parts:
            return base + " ORDER BY (year IS NULL), year DESC, title"
        return (
            base
            + " WHERE "
            + " AND ".join(where_parts)
            + " ORDER BY (year IS NULL), year DESC, title"
        )

    def _is_resource_type_catalog_list_query(self, question: str) -> bool:
        """Detect 'list all publications/posters/flyers' style queries."""
        if not self._wants_catalog_list(question):
            return False
        rt = self._resource_type_in_question(question)
        if not rt:
            return False
        # Don't double-handle meeting queries — they take precedence.
        if self._is_meeting_catalog_list_query(question):
            return False
        return True

    def _is_category_catalog_list_query(self, question: str) -> bool:
        """Detect list-by-admin-category prompts (e.g. Internal-only, Delfi)."""
        if UnifiedDataAgent._is_catalog_evidence_question(question):
            return False
        if not self._wants_catalog_list(question):
            return False
        if not UnifiedDataAgent._category_in_question(question):
            return False
        if self._is_resource_type_catalog_list_query(question):
            return False
        if self._is_meeting_catalog_list_query(question):
            return False
        return True

    def _build_category_catalog_list_sql(self, question: str) -> str:
        """List catalog rows for an admin category folder across all resource types."""
        cat = UnifiedDataAgent._category_in_question(question) or ""
        cat_safe = cat.replace("'", "''")
        years = self._catalog_list_year_values(question)
        where_parts = [f"category = '{cat_safe}'"]
        if years:
            years_sql = ", ".join(str(y) for y in years)
            where_parts.append(f"year IN ({years_sql})")
        elif (year_range := self._year_range_in_question(question)) is not None:
            lo, hi = year_range
            where_parts.append(f"year BETWEEN {lo} AND {hi}")
        return (
            "SELECT document_id, title, year, source, venue_type, content_type, source_path "
            "FROM catalog_documents "
            "WHERE " + " AND ".join(where_parts) + " "
            "ORDER BY (year IS NULL), year DESC, title"
        )

    def _build_resource_type_catalog_list_sql(self, question: str) -> str:
        """List all documents filtered by resource_type (Publication/Poster/Flyer/custom) and optional category."""
        rt = self._resource_type_in_question(question) or "Publication"
        rt_safe = rt.replace("'", "''")
        years = self._catalog_list_year_values(question)
        where_parts = [f"resource_type = '{rt_safe}'"]
        cat = UnifiedDataAgent._category_in_question(question)
        if cat:
            cat_safe = cat.replace("'", "''")
            where_parts.append(f"category = '{cat_safe}'")
        if years:
            years_sql = ", ".join(str(y) for y in years)
            where_parts.append(f"year IN ({years_sql})")
        elif (year_range := self._year_range_in_question(question)) is not None:
            lo, hi = year_range
            where_parts.append(f"year BETWEEN {lo} AND {hi}")
        return (
            "SELECT document_id, title, year, source, venue_type, content_type, source_path "
            "FROM catalog_documents "
            "WHERE " + " AND ".join(where_parts) + " "
            "ORDER BY (year IS NULL), year DESC, title"
        )

    def _fetch_catalog_sql_rows(self, sql: str) -> List[Tuple[Any, ...]]:
        if not self.db:
            return []
        from corpus.corpus_acl import append_sql_acl

        sql = append_sql_acl(sql, self._request_acl())
        clause_denied = self._request_acl().deny_all and not self._request_acl().unrestricted
        if clause_denied:
            return []
        engine = getattr(self.db, "_engine", None)
        if engine is None:
            return []
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            return [tuple(row) for row in result.fetchall()]

    @staticmethod
    def _format_catalog_document_line(
        index: int,
        title: Any,
        year: Any,
        source: Any,
        venue_type: Any,
        source_path: Any,
        document_id: Any = None,
    ) -> str:
        from corpus.resources_layout import catalog_display_title

        path = str(source_path or "").strip()
        basename = os.path.basename(path) if path else ""
        doc_id = str(document_id or "").strip()
        label = catalog_display_title(
            title=title,
            document_id=doc_id,
            source_path=path,
        )
        meta = [str(x).strip() for x in (year, source, venue_type) if x is not None and str(x).strip()]
        if meta:
            label = f"{label} ({', '.join(meta)})"
        if doc_id and re.fullmatch(r"[A-Za-z0-9_.-]+", doc_id):
            return f"{index}. [{label}](/source-file?document_id={quote(doc_id, safe='')})"
        if basename:
            return f"{index}. [{label}](/source-file?name={quote(basename, safe='')})"
        return f"{index}. {label}"

    def _format_catalog_list_intro(self, question: str, n: int) -> str:
        q_lower = (question or "").strip().lower()
        if self._is_category_catalog_list_query(question):
            cat = UnifiedDataAgent._category_in_question(question) or ""
            noun = "document" if n == 1 else "documents"
            if re.search(r"\bhow many\b", q_lower):
                return f"There are {n} {noun} in the {cat} category."
            return f"I found {n} {noun} in the {cat} category."
        if self._is_resource_type_catalog_list_query(question):
            rt = self._resource_type_in_question(question) or "Publication"
            noun = self._catalog_list_display_noun(question, n, rt)
            cat = UnifiedDataAgent._category_in_question(question)
            if re.search(r"\bhow many\b", q_lower):
                if cat:
                    return f"There are {n} {noun} in the {cat} category."
                return f"There are {n} {noun}."
            years = self._years_in_question(question)
            year_range = self._year_range_in_question(question)
            if len(years) == 1:
                return f"I found {n} {noun} from {years[0]}."
            elif year_range is not None:
                lo, hi = year_range
                return f"I found {n} {noun} from {lo}–{hi}."
            if cat:
                return f"I found {n} {noun} in the {cat} category."
            return f"I found {n} {noun}."
        noun = "publication" if n == 1 else "publications"
        if self._is_meeting_catalog_list_query(question):
            tokens = self._conference_filter_tokens(question)
            label = ", ".join(t.upper() for t in tokens[:3]) if tokens else "meeting"
            years = self._years_in_question(question)
            year_range = self._year_range_in_question(question)
            if len(years) == 1:
                label = f"{label} {years[0]}"
            elif year_range is not None:
                lo, hi = year_range
                label = f"{label} {lo}–{hi}"
            return f"I found {n} {label} {noun}."
        return f"I found {n} {noun}."

    def _format_catalog_list_answer(
        self,
        question: str,
        rows: List[Tuple[Any, ...]],
    ) -> str:
        n = len(rows)
        lines = []
        for i, row in enumerate(rows, start=1):
            padded = list(row) + [None] * max(0, 7 - len(row))
            lines.append(
                self._format_catalog_document_line(
                    i,
                    padded[1],
                    padded[2],
                    padded[3],
                    padded[4],
                    padded[6],
                    document_id=padded[0],
                )
            )
        intro = self._format_catalog_list_intro(question, n)
        body = "\n".join(lines)
        if self._is_docs_association_query(question):
            answer = f"{intro}\n\nDocuments Found:\n{body}"
        else:
            answer = f"{intro}\n\n{body}"
        return self._append_sql_verified_row_count_footer(answer, n)

    def _try_catalog_list_fast_path(self, question: str) -> Optional[str]:
        """
        Run fixed catalog SQL and format markdown links in-process (no LLM pass).
        Avoids ~60–120s spent re-typing long sql_query result sets token-by-token.
        """
        from charts.chart_spec import is_chart_intent

        if is_chart_intent(question):
            return None
        if UnifiedDataAgent._is_catalog_evidence_question(question):
            return None
        if not self._catalog_list_fast_path_enabled():
            return None
        if not getattr(self, "_catalog_sql_mode", False) or not self.db:
            return None
        if self._is_resource_type_catalog_list_query(question):
            sql = self._build_resource_type_catalog_list_sql(question)
        elif self._is_category_catalog_list_query(question):
            sql = self._build_category_catalog_list_sql(question)
        elif self._is_meeting_catalog_list_query(question):
            sql = self._build_meeting_catalog_list_sql(question)
        else:
            return None
        rows = self._fetch_catalog_sql_rows(sql)
        return self._format_catalog_list_answer(question, rows)

    def _setup_sql_database(self, db_uri: str):
        """Set up SQL database connection and agent."""
        try:
            kwargs: Dict[str, Any] = {"sample_rows_in_table_info": 6}
            if self._sql_custom_table_info:
                kwargs["custom_table_info"] = self._sql_custom_table_info
            self.db = SQLDatabase.from_uri(db_uri, **kwargs)
            is_catalog = bool(
                self._sql_custom_table_info and "catalog_documents" in self._sql_custom_table_info
            )
            self._catalog_sql_mode = is_catalog
            sql_prefix = """You are an agent designed to interact with a SQL database (dialect: {dialect}).
Given an input question, create a syntactically correct SQLite query to run, then look at the results and return the answer.
IMPORTANT: Do NOT use LIMIT unless the user explicitly asks for a limited number of results.
Always query ALL matching rows to give complete and accurate answers.
When asked about performance, totals, or summaries, make sure to aggregate ALL records.

CRITICAL — counts must match SQL (never guess):
- Any integer you state as "how many rows/results/documents" MUST come from SQL: either SELECT COUNT(*) ... with the SAME filters as a listing query, or by counting the rows returned by your listing SELECT.
- If the user wants both a total and a full list, run COUNT(*) with the appropriate WHERE clause first, then run the listing SELECT with the same WHERE; the count and the list length must agree.
- Never invent totals from memory or from unrelated queries (e.g. full-table COUNT(*) vs a filtered subset).
(Toolkit default sample size {top_k} applies to schema exploration only; ignore it when the user needs every matching row.)"""
            if is_catalog:
                sql_prefix += """

CORPUS CATALOG (catalog_documents):
- COUNT(*) with no WHERE clause counts every ingested PDF/PNG row (full corpus).
- When the user asks to list or return ALL matching publications/documents, return every row from the query result in your answer — no sampling, no "representative" subset, no LIMIT.
- Prefer SELECT COUNT(*) with the same WHERE as the listing SELECT before the full SELECT, and use that count in your opening sentence.
- Listing documents: SELECT title, year, source, venue_type, content_type, source_path. In the answer, each numbered line: `[title (year, source, venue_type)](/source-file?name=ENCODED_BASENAME)` — basename from source_path only, URL-encoded in `name=`; visible link text is the title, not the filename.
- If grouping by year, each year's stated count must match the number of lines under that year; year subtotals must sum to the same total as COUNT(*) / ROW_COUNT_VERIFIED."""
            self._sql_prefix = sql_prefix
            self.sql_agent = self.get_sql_agent(stack_id=self.default_stack.id)
            # Also create toolkit for direct tool access if needed
            self.sql_toolkit = SQLDatabaseToolkit(db=self.db, llm=self.llm)
            print(f"✓ SQL database connected: {db_uri}")
        except Exception as e:
            print(f"Warning: Could not connect to SQL database: {e}")
            self.db = None
            self.sql_agent = None
            self.sql_toolkit = None
            self._catalog_sql_mode = False

    def _run_sql_query(
        self,
        query: str,
        sql_agent=None,
        usage_tracker: Optional[TokenUsageTracker] = None,
    ) -> str:
        """Run a SQL query via sql_agent with centralized error handling."""
        agent_exec = sql_agent or self.sql_agent
        if not agent_exec:
            return "SQL database is not available."
        try:
            invoke_cfg = (
                {"callbacks": usage_tracker.callbacks()} if usage_tracker is not None else None
            )
            result = agent_exec.invoke({"input": query}, config=invoke_cfg)
            output, intermediate_steps = UnifiedDataAgent._extract_sql_agent_invoke_payload(result)
            obs = UnifiedDataAgent._sql_query_observations_from_intermediate_steps(intermediate_steps)
            verified = UnifiedDataAgent._infer_verified_row_count_from_sql_observations(obs)
            if verified is not None:
                output = UnifiedDataAgent._append_sql_verified_row_count_footer(output, verified)
            if output:
                return self._ensure_str(output)
            return str(result)
        except Exception as e:
            error_msg = str(e)
            # Check for specific tool-related errors.
            if "tool_calls" in error_msg or "function.name" in error_msg or "invalid" in error_msg.lower():
                return f"""SQL Query Error: The database query encountered an issue. 

Your question: "{query}"

This might be due to:
1. The question being too complex or ambiguous
2. Missing information in the database
3. A technical issue with the query generation

Original error: {error_msg[:300]}"""
            return f"Error querying SQL database: {error_msg[:300]}"

