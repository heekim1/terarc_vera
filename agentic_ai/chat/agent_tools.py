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

from model_registry import ModelStack, chroma_index_ready, normalize_embedding_profile, resolve_stack
from usage.token_usage import TokenUsageTracker
from agent_middleware_guardrails import (
    API_KEY_BLOCKED_REPLY,
    build_unified_agent_middleware,
    evaluate_input_guard,
    is_api_key_pii_detection_error,
)
from chat.agent_common import (
    VectorIndexNotBuiltError,
    _APP_DIR,
    _UNIFIED_TOOL_AGENT_SYSTEM,
    _llm_tool_call_input_text,
    _llm_tool_debug_stdout,
)

class AgentToolsMixin:
    @staticmethod
    def _is_answer_evaluation_question(question: str) -> bool:
        """
        Benchmark / rubric prompts comparing model outputs — not catalog SQL listing.
        """
        q = (question or "").strip().lower()
        if not q:
            return False
        patterns = (
            r"\bwhich answer is (?:better|worse|more accurate|correct|closer)\b",
            r"\bcompare (?:the )?(?:two )?answers\b",
            r"\bexpected source\b",
            r"\bexpected results?\b",
            r"\bexpect(?:ed)? results should be\b",
            r"\bpass if (?:the )?answer\b",
            r"\bin the given query\b",
            r"\b(?:haiku|sonnet|opus|qwen|gpt)[\s\d.]*(?:returned|resulted|answered)\b",
            r"\bwhile qwen resulted\b",
        )
        return any(re.search(p, q) for p in patterns)

    @staticmethod
    def _is_validation_or_verification_question(question: str) -> bool:
        """
        User is checking an answer/summary against corpus evidence — never a catalog SQL list.
        """
        raw = (question or "").strip()
        if not raw:
            return False
        q = raw.lower()
        first_line = raw.splitlines()[0].strip().lower()
        if first_line in ("validate", "verify", "fact-check", "fact check"):
            return True
        if re.match(r"validate\b", q):
            return True
        validation_patterns = (
            r"\b(?:please\s+)?validate\s+(?:this|that|the following|my(?:\s+answer)?|these(?:\s+findings)?)\b",
            r"\b(?:please\s+)?verify\s+(?:this|that|the following|my(?:\s+answer)?|whether)\b",
            r"\bfact[- ]?check(?:\s+this|\s+the following|\s+my answer)?\b",
            r"\bcheck\s+(?:if|whether)\s+(?:this|that|the following|my(?:\s+answer)?)\b",
            r"\bis\s+this\s+(?:answer|summary|response)\s+(?:correct|accurate)\b",
            r"\bconfirm\s+(?:this|whether|that)\s+(?:answer|summary|is)\b",
        )
        return any(re.search(p, q) for p in validation_patterns)

    @staticmethod
    def _normalize_docs_association_format(answer: str) -> str:
        """
        Keep legacy plain style for docs-association answers.
        """
        import re
        text = str(answer or "")
        if not text:
            return text
        text = re.sub(r"(?im)^\s*#{1,6}\s*documents?\s+found\s*:?\s*$", "Documents Found:", text)
        text = re.sub(r"(?im)^\s*#{1,6}\s*documents?\s+associated.*$", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text

    def _try_message_chart_fast_path(self, question: str) -> Optional[str]:
        """Chart numbers pasted in the user message without an LLM pass."""
        from charts.chart_spec import format_answer_from_charts, is_chart_intent, wants_multiple_charts
        from charts.compute_chart import (
            _build_multi_charts_from_text,
            compute_message_chart,
            looks_like_inline_chart_data,
        )

        if not is_chart_intent(question):
            return None
        if not looks_like_inline_chart_data(question):
            return None
        if wants_multiple_charts(question):
            multi = _build_multi_charts_from_text(
                question, question, source="user_message", mode="user_message"
            )
            ok = [r for r in multi if r.get("ok")]
            if ok:
                return format_answer_from_charts(ok)
        result = compute_message_chart(question, message_text=question)
        if not result.get("ok"):
            return None
        return format_answer_from_charts([result])

    def _try_catalog_chart_fast_path(self, question: str) -> Optional[str]:
        """Deterministic catalog chart without an LLM pass when intent is clear."""
        from charts.chart_spec import format_answer_from_chart, is_chart_intent
        from charts.compute_chart import (
            compute_catalog_chart,
            looks_like_catalog_chart_request,
            looks_like_inline_chart_data,
        )

        if not is_chart_intent(question):
            return None
        # Pasted report figures belong to the message chart path, not catalog SQL.
        if looks_like_inline_chart_data(question) and not looks_like_catalog_chart_request(question):
            return None
        if not self.db:
            return None
        if not looks_like_catalog_chart_request(question) and looks_like_inline_chart_data(question):
            return None
        result = compute_catalog_chart(
            question,
            fetch_rows=self._fetch_catalog_sql_rows,
        )
        if not result.get("ok"):
            return None
        return format_answer_from_chart(result)

    def _answer_with_llm(
        self,
        query: str,
        context: str,
        included_docs: list,
        *,
        mode: str = "doc",
        state: Optional[dict] = None,
        llm: Optional[ChatAnthropic] = None,
        usage_tracker: Optional[TokenUsageTracker] = None,
        locale: Optional[str] = None,
    ) -> str:
        """Generate a publication answer from retrieved excerpts."""
        _ = (included_docs, mode, state)  # Keep signature stable for existing callers.
        messages = [
            SystemMessage(content=(
                "You answer STRICTLY from the provided corpus excerpts (evidence-based only).\n"
                "Use ONLY those excerpts — any topic or file type the customer uploaded.\n"
                "Quote or paraphrase the evidence; cite concrete values, names, dates, or lines when present.\n"
                "If the user asked for a verse/passage range, structure the answer as: "
                "(1) the quoted passage from the excerpts, then "
                "(2) a short explanation of that passage in plain language, based only on the quoted text. "
                "Do not invent extra doctrine beyond the excerpts.\n"
                "If the excerpts support the answer, give that answer. "
                "If they do not, say the excerpts lack matching evidence — do not invent content "
                "and do not refuse the topic as out of scope.\n"
                "Do NOT output raw excerpt dumps, long copied figure captions, or image filenames.\n"
                "Do NOT add a Sources section; it will be appended automatically."
                + UnifiedDataAgent._locale_system_appendix(locale)
            )),
            HumanMessage(content=f"Corpus excerpts (evidence):\n{context}\n\nQuestion: {query}"),
        ]
        invoke_cfg = (
            {"callbacks": usage_tracker.callbacks()} if usage_tracker is not None else None
        )
        response = (llm or self.llm).invoke(messages, config=invoke_cfg)
        return self._ensure_str(response.content).strip()

    def _finalize_answer(self, answer: str, cited_docs: list, *, mode: str = "doc") -> str:
        """Attach canonical source section."""
        answer = self._dedupe_source_lines(answer)
        answer = UnifiedDataAgent._strip_all_sources_blocks(answer, keep_canonical=False)
        if mode == "publication":
            cited_docs = UnifiedDataAgent._filter_docs_referenced_in_answer(cited_docs, answer)
            sources = UnifiedDataAgent._format_sources_compact(cited_docs, answer=answer)
        else:
            sources = UnifiedDataAgent._format_sources(cited_docs)
        if sources:
            answer += f"\n\n📚 **Sources:**\n{sources}"
        return UnifiedDataAgent._strip_publication_figures_block(answer)

    def _enforce_associated_completeness(self, answer: str, docs: list, query: str, state: Optional[dict]) -> str:
        """
        For exhaustive 'associated with' queries, append missing documents
        (only when role can be inferred as explicit, not 'mentioned').
        """
        import re
        state = state or {}
        if not state.get("associated_with_mode"):
            return answer
        person = state.get("list_target_person")
        if not person or not docs:
            return answer

        def _norm_name(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", (s or "").lower())

        answer_norm = _norm_name(answer)
        answer_rec_ids = {m.group(0).upper() for m in re.finditer(r"REC-\d{5,}", answer, re.IGNORECASE)}
        seen_src = set()
        missing = []
        for d in docs:
            src_name = os.path.basename(d.metadata.get("source", ""))
            if not src_name or src_name in seen_src:
                continue
            seen_src.add(src_name)
            rec_m = re.search(r"REC-\d{5,}", src_name, re.IGNORECASE)
            rec_id = rec_m.group(0).upper() if rec_m else None
            matched = (
                src_name in answer
                or _norm_name(src_name) in answer_norm
                or (rec_id is not None and rec_id in answer_rec_ids)
            )
            if not matched:
                missing.append((src_name, d))

        if not missing:
            return answer

        base_idx = len(re.findall(r"^\s*\d+\.", answer, flags=re.MULTILINE))
        extra_lines = []
        for i, (src_name, d) in enumerate(missing, start=1):
            role = UnifiedDataAgent._infer_role_for_person(d.page_content, person)
            if role.lower() == "mentioned":
                continue
            extra_lines.append(f"{base_idx + i}. [Source: {src_name}] - {role.capitalize()}")
        if not extra_lines:
            return answer

        summary_match = re.search(r"\n\s*Summary\s*:", answer, flags=re.IGNORECASE)
        insert_block = "\n\n" + "\n\n".join(extra_lines)
        if summary_match:
            insert_at = summary_match.start()
            return answer[:insert_at] + insert_block + answer[insert_at:]
        return answer + insert_block

    def search_posters(
        self,
        query: str,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stack_id: Optional[str] = None,
        model_name: Optional[str] = None,
        locale: Optional[str] = None,
        corpus_acl: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Public poster search via shared unstructured pipeline."""
        from corpus.corpus_acl import CorpusAcl

        prev_acl = getattr(self, "_request_corpus_acl", None)
        self._request_corpus_acl = corpus_acl or CorpusAcl(unrestricted=True)
        try:
            prof = self._normalized_user_profile(user_profile)
            hist = self._normalized_conversation_history(conversation_history)
            conv_prefix = self._format_conversation_history_prefix(hist)
            q = (
                self._user_profile_question_prefix(prof) + conv_prefix + (query or "")
            ).strip() or (query or "")
            try:
                with self.use_stack(stack_id, model=model_name) as stack:
                    answer, token_usage = self._search_unstructured(
                        q,
                        mode="publication",
                        chroma_filter=self._publication_filter_for_request(),
                        stack=stack,
                        locale=locale,
                    )
                    return {"answer": answer, "token_usage": token_usage}
            except VectorIndexNotBuiltError as exc:
                msg = str(exc)
                tracker = TokenUsageTracker()
                tracker.record_query_answer(query, msg)
                return {"answer": msg, "token_usage": tracker.to_dict()}
        finally:
            self._request_corpus_acl = prev_acl

    async def asearch_posters(
        self,
        query: str,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stack_id: Optional[str] = None,
        model_name: Optional[str] = None,
        locale: Optional[str] = None,
        corpus_acl: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Async version of search_posters (runs blocking I/O in thread)."""
        import asyncio
        return await asyncio.to_thread(
            self.search_posters,
            query,
            user_profile,
            conversation_history,
            stack_id,
            model_name,
            locale,
            corpus_acl,
        )

    async def aquery(self, question: str, max_retries: int = 3) -> str:
        """Async version of query (runs blocking agent graph in a thread)."""
        import asyncio
        return await asyncio.to_thread(self.query, question, max_retries)

    def answer_from_attachments_only(
        self,
        *,
        user_question: str,
        attachment_block: str,
        stack_id: Optional[str] = None,
        model_name: Optional[str] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        locale: Optional[str] = None,
        prefer_chart: bool = False,
    ) -> Dict[str, Any]:
        """Single LLM call over uploaded attachment text — no tools or corpus retrieval."""
        from .chat_attachments import truncate_attachment_block_for_direct_llm
        from charts.chart_spec import (
            format_answer_from_chart,
            format_answer_from_charts,
            is_chart_intent,
        )
        from charts.compute_chart import compute_attachment_charts

        prof = self._normalized_user_profile(user_profile)
        hist = self._normalized_conversation_history(
            conversation_history,
            max_messages=6,
            max_per_message=1500,
            max_total_chars=6000,
        )
        usage_tracker = TokenUsageTracker()
        stack = resolve_stack(stack_id, model=model_name)
        llm = self.get_chat_llm(stack)

        body = truncate_attachment_block_for_direct_llm(attachment_block)
        request = (user_question or "").strip() or "Summarize the attached document(s)."

        want_chart = prefer_chart or is_chart_intent(request)
        if want_chart:
            chart_results = compute_attachment_charts(request, attachment_block)
            ok_results = [r for r in chart_results if r.get("ok")]
            if ok_results:
                answer = format_answer_from_charts(ok_results)
                usage_tracker.record_query_answer(request, answer)
                return {
                    "output": answer,
                    "messages": [
                        {"role": "user", "content": request},
                        {"role": "assistant", "content": answer},
                    ],
                    "token_usage": usage_tracker.to_dict(),
                }

        chart_sys = ""
        if want_chart:
            chart_sys = (
                "\nThe user asked for chart(s). You CAN and SHOULD output visualizable charts "
                "using ```chart JSON fences (type: bar|pie|line; data: [{label, value}, ...]). "
                "Never say you cannot create charts or suggest Excel/Tableau instead. "
                "Extract numbers only from the attachment; include a markdown table after each fence. "
                "If extraction fails, say which figures were missing — still do not claim charts are unsupported.\n"
            )

        sys_prompt = (
            "You are a document analyst. Answer the user's request using ONLY the attached "
            "document text provided below.\n"
            "Be accurate and concise. Do not invent facts not supported by the attachment.\n"
            "Do not add a Sources section or search an external publication corpus."
            + chart_sys
            + UnifiedDataAgent._stack_identity_system_appendix(stack)
            + UnifiedDataAgent._user_profile_system_appendix(prof)
            + UnifiedDataAgent._locale_system_appendix(locale)
        )

        human_parts: List[str] = []
        if hist:
            lines = []
            for m in hist[-4:]:
                label = "User" if m["role"] == "user" else "Assistant"
                lines.append(f"{label}: {m['content']}")
            human_parts.append("[Prior conversation]\n" + "\n".join(lines))
        human_parts.append(f"Attached documents:\n{body}\n\nUser request: {request}")
        human_content = "\n\n".join(human_parts)

        messages = [
            SystemMessage(content=sys_prompt),
            HumanMessage(content=human_content),
        ]
        response = llm.invoke(messages, config={"callbacks": usage_tracker.callbacks()})
        answer = self._ensure_str(response.content).strip()
        usage_tracker.record_query_answer(request, answer)
        return {
            "output": answer,
            "messages": [
                {"role": "user", "content": request},
                {"role": "assistant", "content": answer},
            ],
            "token_usage": usage_tracker.to_dict(),
        }

    async def aanswer_from_attachments_only(
        self,
        *,
        user_question: str,
        attachment_block: str,
        stack_id: Optional[str] = None,
        model_name: Optional[str] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        locale: Optional[str] = None,
        prefer_chart: bool = False,
    ) -> Dict[str, Any]:
        """Async wrapper for answer_from_attachments_only."""
        import asyncio

        return await asyncio.to_thread(
            self.answer_from_attachments_only,
            user_question=user_question,
            attachment_block=attachment_block,
            stack_id=stack_id,
            model_name=model_name,
            user_profile=user_profile,
            conversation_history=conversation_history,
            locale=locale,
            prefer_chart=prefer_chart,
        )

    async def aquery_with_state(
        self,
        question: str,
        max_retries: int = 3,
        progress_callback: Optional[Callable[[Dict[str, str]], None]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stack_id: Optional[str] = None,
        model_name: Optional[str] = None,
        attachment_block: Optional[str] = None,
        locale: Optional[str] = None,
        corpus_acl: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Async version of query_with_state (LangGraph-style payload)."""
        import asyncio
        return await asyncio.to_thread(
            self.query_with_state,
            question,
            max_retries,
            progress_callback,
            user_profile,
            conversation_history,
            stack_id,
            model_name,
            attachment_block,
            locale,
            corpus_acl,
        )

    def _create_tools(
        self,
        user_profile: Optional[Dict[str, Any]] = None,
        current_question: Optional[str] = None,
        stack: Optional[ModelStack] = None,
        model_name: Optional[str] = None,
        usage_tracker: Optional[TokenUsageTracker] = None,
        attachment_block: Optional[str] = None,
    ) -> List[Tool]:
        """Create tools for the agent."""
        tools = []
        active_stack = stack or resolve_stack(model=model_name or self.default_model_name)
        prof = self._normalized_user_profile(user_profile)
        allow_sql_listing = self._is_document_listing_query(current_question or "")
        
        # SQL query tool - use SQL agent with proper isolation
        sql_agent = self.get_sql_agent(stack_id=active_stack.id)
        if sql_agent and self.db and allow_sql_listing:
            def sql_query_func(query: str) -> str:
                """Query SQL database using the SQL agent and return result."""
                from corpus.corpus_acl import sql_acl_clause

                acl = self._request_acl()
                clause = sql_acl_clause(acl)
                if clause == "0":
                    return "No catalog documents are visible under your group corpus permissions."
                q_for_direct = (current_question or query or "").strip()
                if not self._is_document_listing_query(q_for_direct):
                    return (
                        "sql_query is restricted to explicit document-listing requests only. "
                        "For comparison/evidence questions, use chroma_corpus_search instead."
                    )
                if getattr(self, "_catalog_sql_mode", False) and self.db:
                    if self._is_resource_type_catalog_list_query(q_for_direct):
                        rows = self._fetch_catalog_sql_rows(
                            self._build_resource_type_catalog_list_sql(q_for_direct)
                        )
                        return self._format_catalog_list_answer(q_for_direct, rows)
                    if self._is_category_catalog_list_query(q_for_direct):
                        rows = self._fetch_catalog_sql_rows(
                            self._build_category_catalog_list_sql(q_for_direct)
                        )
                        return self._format_catalog_list_answer(q_for_direct, rows)
                    if self._is_meeting_catalog_list_query(q_for_direct):
                        rows = self._fetch_catalog_sql_rows(
                            self._build_meeting_catalog_list_sql(q_for_direct)
                        )
                        return self._format_catalog_list_answer(q_for_direct, rows)
                q_norm = str(query or "").strip()
                if clause:
                    q_norm = (
                        f"{q_norm}\n\nCRITICAL ACCESS CONTROL: every SQL query MUST include "
                        f"AND ({clause}) when selecting from catalog_documents."
                    )
                return self._run_sql_query(
                    q_norm,
                    sql_agent=sql_agent,
                    usage_tracker=usage_tracker,
                )
            
            sql_tool = Tool(
                name="sql_query",
                description="""Use this tool only to LIST catalog documents/publications in SQLite.
                Input must be a natural language question; the tool turns it into SQL against the corpus catalog.

                Prefer sql_query for:
                - Listing or filtering catalog rows (publications, posters at a given meeting/year, admin categories).

                When the user asks for ALL matching rows, the tool must return the full list (no arbitrary cap).
                If the tool output includes `ROW_COUNT_VERIFIED: N`, use N as the exact count in your final answer.
                For lists, SELECT title, year, source, venue_type, content_type, source_path. In the user-facing answer, output MUST follow format A in the system prompt: each line `N. [title (year, source, venue_type)](/source-file?name=ENCODED_BASENAME)`.

                Examples:
                - List all publications (every row, not a sample).
                - Show all ASCO-GU posters in 2024.
                - List Guideline documents in the Internal-only category.

                Do not use sql_query for comparison questions, full text inside PDFs, figures, or evidence passages — use chroma_corpus_search instead.
                Do not use sql_query for charts — use compute_chart instead.""",
                func=sql_query_func
            )
            tools.append(sql_tool)

        # compute_chart: message text, attachments, and/or catalog aggregates
        attach_snapshot = attachment_block
        question_snapshot = current_question or ""

        def compute_chart_func(query: str) -> str:
            """Build a deterministic chart spec from message text, attachments, or catalog."""
            from charts.chart_spec import format_tool_observation, infer_chart_type_hint
            from charts.compute_chart import compute_chart as _compute_chart

            q = (query or question_snapshot or "").strip()
            # Tool input is often a short instruction; keep full user message for extraction.
            msg = question_snapshot if len(question_snapshot) >= len(q) else q
            if question_snapshot and q and q not in question_snapshot and len(question_snapshot) > 80:
                msg = f"{q}\n\n{question_snapshot}"
            hint = infer_chart_type_hint(q) or infer_chart_type_hint(msg)
            from charts.compute_chart import looks_like_inline_chart_data, looks_like_catalog_chart_request

            mode = "auto"
            q_lower = (q + " " + msg).lower()
            if attach_snapshot and re.search(r"\b(attachment|uploaded)\b", q_lower):
                mode = "user_attachment"
            elif looks_like_inline_chart_data(msg) or looks_like_inline_chart_data(q):
                # Pasted CSV / report figures — never hit catalog SQL.
                mode = "user_message"
            elif re.search(r"\b(catalog|corpus|resource_type)\b", q_lower) and looks_like_catalog_chart_request(
                q
            ):
                mode = "catalog"
            result = _compute_chart(
                q,
                mode=mode,
                chart_hint=hint,
                fetch_rows=self._fetch_catalog_sql_rows if self.db else None,
                attachment_block=attach_snapshot,
                message_text=msg,
            )
            return format_tool_observation(result)

        chart_tool = Tool(
            name="compute_chart",
            description="""Build a deterministic chart (bar, pie, or line) from:
            (1) numeric figures pasted in the user message / report text,
            (2) uploaded CSV/TSV/JSON attachments, or
            (3) catalog document counts (year, resource_type, category, etc.).

            Input: natural language describing what to chart. When the user pasted a report,
            pass that context — the tool extracts label/value pairs from the message text.
            Returns CHART_SPEC_JSON and TABLE_MARKDOWN — copy into a ```chart fence unchanged.
            data must stay flat: [{"label":"...","value":123}].

            Prefer message/attachment extraction for custom reports. Use catalog mode only for
            corpus inventory charts. Do not invent values.""",
            func=compute_chart_func,
        )
        tools.append(chart_tool)
        
        # Chroma corpus search tool (semantic retrieval over all resource types)
        if self.vector_store:
            def chroma_corpus_search_func(query: str) -> str:
                """
                Return raw publication evidence plus candidate sources.
                Outer agent is responsible for final synthesis.
                """
                q = (self._user_profile_question_prefix(prof) + (query or "")).strip() or (query or "")
                return self._search_unstructured_raw_evidence(
                    q,
                    mode="publication",
                    chroma_filter=self._publication_filter_for_request(),
                    original_query=(current_question or "").strip() or None,
                )

            chroma_tool = Tool(
                name="chroma_corpus_search",
                description="""Primary evidence tool: search all ingested workspace documents (every resource type).
                Returns raw retrieved excerpts + candidate sources. Use this BEFORE answering any question
                about document content. After the tool returns, answer ONLY from that evidence
                (quote/paraphrase; cite exact filenames). For verse/passage-range questions, quote the
                requested lines then add a short explanation grounded in those lines — not text-only dumps
                and not general-knowledge theology. If evidence is empty or irrelevant, say so —
                do not invent facts or answer from general knowledge.
                When citing files in prose, use **filename.pdf** with optional (Page N) so the UI can link downloads.
                Do not add a 📚 Sources section — it is appended automatically.""",
                func=chroma_corpus_search_func
            )
            tools.append(chroma_tool)
        
        return tools

    @staticmethod
    def _to_langgraph_messages(
        question: str,
        answer: str,
        intermediate_steps: Optional[list] = None,
    ) -> List[Dict[str, str]]:
        """
        Convert agent execution artifacts to a LangGraph-style `messages` list.
        """
        messages: List[Dict[str, str]] = [
            {"role": "user", "content": question},
        ]
        for step in intermediate_steps or []:
            if not isinstance(step, (tuple, list)) or len(step) < 2:
                continue
            action, observation = step[0], step[1]
            tool_name = getattr(action, "tool", "tool")
            tool_input = getattr(action, "tool_input", "")
            messages.append(
                {
                    "role": "tool",
                    "content": f"{tool_name} input={tool_input}\nobservation={observation}",
                }
            )
        messages.append({"role": "assistant", "content": answer})
        return messages

    @staticmethod
    def _emit_progress(
        progress_callback: Optional[Callable[[Dict[str, str]], None]],
        step: str,
        status: str = "in_progress",
    ) -> None:
        if not progress_callback:
            return
        try:
            progress_callback({"step": step, "status": status})
        except Exception:
            pass

    @staticmethod
    def _extract_last_ai_text(messages: List[Any]) -> str:
        """Final natural-language reply from a LangGraph agent message list."""
        for m in reversed(messages or []):
            if not isinstance(m, AIMessage) or m.tool_calls:
                continue
            c = m.content
            if isinstance(c, str) and c.strip():
                return c
            if isinstance(c, (list, tuple)):
                parts: List[str] = []
                for block in c:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
                    elif isinstance(block, str):
                        parts.append(block)
                joined = "".join(parts).strip()
                if joined:
                    return joined
        return ""

    @staticmethod
    def _messages_to_intermediate_steps(messages: List[Any]) -> List[Any]:
        """Rebuild AgentExecutor-style (action, observation) tuples for downstream code."""
        steps: List[Any] = []
        n = len(messages or [])
        if n == 0:
            return steps
        for idx, m in enumerate(messages):
            if not isinstance(m, AIMessage) or not m.tool_calls:
                continue
            used_j: set[int] = set()
            for tc in m.tool_calls:
                tid = tc.get("id")
                name = tc.get("name") or "tool"
                args = tc.get("args")
                if args is None:
                    tinput = ""
                elif isinstance(args, (dict, list)):
                    tinput = json.dumps(args)
                else:
                    tinput = str(args)
                observation = ""
                for j in range(idx + 1, n):
                    if j in used_j:
                        continue
                    tm = messages[j]
                    if not isinstance(tm, ToolMessage):
                        break
                    if tid is None or getattr(tm, "tool_call_id", None) == tid:
                        observation = str(tm.content)
                        used_j.add(j)
                        break
                action = SimpleNamespace(tool=name, tool_input=tinput)
                steps.append((action, observation))
        return steps

    def query_with_state(
        self,
        question: str,
        max_retries: int = 3,
        progress_callback: Optional[Callable[[Dict[str, str]], None]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stack_id: Optional[str] = None,
        model_name: Optional[str] = None,
        attachment_block: Optional[str] = None,
        locale: Optional[str] = None,
        corpus_acl: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Query the agent and return LangGraph-style state payload.
        
        Args:
            question: Natural language question
            max_retries: Maximum number of retries for rate limit errors
            user_profile: Optional display_name/email for model context (sanitized server-side)
            conversation_history: Optional prior user/assistant turns (e.g. from a chat room)
            
        Returns:
            Dict with at least: {"input": ..., "output": ..., "messages": [...]}
        """
        import time
        from anthropic import RateLimitError, APIError
        from corpus.corpus_acl import CorpusAcl

        prev_acl = getattr(self, "_request_corpus_acl", None)
        self._request_corpus_acl = corpus_acl or CorpusAcl(unrestricted=True)
        try:
            return self._query_with_state_impl(
                question,
                max_retries=max_retries,
                progress_callback=progress_callback,
                user_profile=user_profile,
                conversation_history=conversation_history,
                stack_id=stack_id,
                model_name=model_name,
                attachment_block=attachment_block,
                locale=locale,
            )
        finally:
            self._request_corpus_acl = prev_acl

    def _query_with_state_impl(
        self,
        question: str,
        max_retries: int = 3,
        progress_callback: Optional[Callable[[Dict[str, str]], None]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stack_id: Optional[str] = None,
        model_name: Optional[str] = None,
        attachment_block: Optional[str] = None,
        locale: Optional[str] = None,
    ) -> Dict[str, Any]:
        import time
        from anthropic import RateLimitError, APIError

        prof = self._normalized_user_profile(user_profile)
        hist = self._normalized_conversation_history(conversation_history)
        usage_tracker = TokenUsageTracker()
        retrieval_query = (question or "").strip()
        llm_user_content = retrieval_query
        if attachment_block:
            from .chat_attachments import merge_question_with_attachments

            llm_user_content = merge_question_with_attachments(
                retrieval_query or "Please analyze the attached document(s) and respond helpfully.",
                attachment_block,
                errors=[],
            )

        def _finish(
            output: str,
            messages: List[Dict[str, str]],
            **extra: Any,
        ) -> Dict[str, Any]:
            usage_tracker.record_query_answer(retrieval_query or llm_user_content, output)
            payload: Dict[str, Any] = {
                "input": retrieval_query or llm_user_content,
                "output": output,
                "messages": messages,
                "token_usage": usage_tracker.to_dict(),
            }
            payload.update(extra)
            return payload

        q_lower = retrieval_query.lower()

        # Exhaustive/list-by-title prompts should stay on publication corpus.
        UnifiedDataAgent._emit_progress(progress_callback, "Understand user request", "completed")

        # Run input guard before any path that invokes models or tools.
        blocked_reply = evaluate_input_guard(llm_user_content)
        if blocked_reply is not None:
            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
            return _finish(blocked_reply, self._to_langgraph_messages(retrieval_query or llm_user_content, blocked_reply))

        fast_message_chart = self._try_message_chart_fast_path(retrieval_query)
        if fast_message_chart is not None and not attachment_block:
            print("⚡ message chart fast path (inline figures, no agent LLM)")
            UnifiedDataAgent._emit_progress(
                progress_callback, "Build message chart", "in_progress"
            )
            UnifiedDataAgent._emit_progress(
                progress_callback, "Build message chart", "completed"
            )
            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
            return _finish(
                fast_message_chart,
                self._to_langgraph_messages(retrieval_query or llm_user_content, fast_message_chart),
            )

        fast_chart = self._try_catalog_chart_fast_path(retrieval_query)
        if fast_chart is not None and not attachment_block:
            print("⚡ catalog chart fast path (direct SQL, no agent LLM)")
            UnifiedDataAgent._emit_progress(
                progress_callback, "Build catalog chart", "in_progress"
            )
            UnifiedDataAgent._emit_progress(
                progress_callback, "Build catalog chart", "completed"
            )
            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
            return _finish(fast_chart, self._to_langgraph_messages(retrieval_query or llm_user_content, fast_chart))

        fast_catalog = self._try_catalog_list_fast_path(retrieval_query)
        if fast_catalog is not None:
            print("⚡ catalog list fast path (direct SQL, no agent LLM)")
            UnifiedDataAgent._emit_progress(
                progress_callback, "Query catalog (direct SQL)", "in_progress"
            )
            UnifiedDataAgent._emit_progress(
                progress_callback, "Query catalog (direct SQL)", "completed"
            )
            answer = self._normalize_docs_association_format(fast_catalog)
            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
            return _finish(answer, self._to_langgraph_messages(retrieval_query or llm_user_content, answer))

        try:
            pre_stack = resolve_stack(stack_id, model=model_name)
            need_index = chroma_index_ready(pre_stack.embedding_profile, _APP_DIR)
            with self.use_stack(
                stack_id,
                model=model_name,
                require_vector_index=need_index,
            ) as stack:
                tools = self._create_tools(
                    user_profile=prof,
                    current_question=retrieval_query,
                    stack=stack,
                    usage_tracker=usage_tracker,
                    attachment_block=attachment_block,
                )
                
                if not tools:
                    answer = "Error: No tools available. Please set up publication embeddings (and SQL if needed)."
                    UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                    return _finish(answer, self._to_langgraph_messages(question, answer))

                # Progress + optional STDOUT debug only for *outer* tools.
                outer_tool_names = frozenset(getattr(t, "name", "") for t in tools if getattr(t, "name", None))
                print(f"outer_tool_names: {outer_tool_names}")

                class _ToolProgressCallback(BaseCallbackHandler):
                    # Internal tool names → labels shown in the chat plan UI.
                    _TOOL_PLAN_LABELS = {
                        "chroma_corpus_search": "Chroma corpus search",
                        "sql_query": "Catalog SQL query",
                        "compute_chart": "Build chart",
                    }

                    def __init__(self) -> None:
                        self._path_marker_emitted = False
                        self._plan_stack: List[str] = []

                    def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs: Any) -> None:
                        name = str(serialized.get("name") or serialized.get("id") or "tool")
                        if _llm_tool_debug_stdout():
                            arg = _llm_tool_call_input_text(input_str, kwargs)
                            print(f"[llm_tool] {name}\n{arg}\n---", flush=True)
                        if name not in outer_tool_names:
                            return
                        label = self._TOOL_PLAN_LABELS.get(name, name)
                        step = f"Use tool: {label}"
                        self._plan_stack.append(step)
                        if name == "chroma_corpus_search" and not self._path_marker_emitted:
                            UnifiedDataAgent._emit_progress(
                                progress_callback,
                                "Path: Chroma corpus search",
                                "completed",
                            )
                            self._path_marker_emitted = True
                        UnifiedDataAgent._emit_progress(progress_callback, step, "in_progress")

                    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
                        ser = kwargs.get("serialized")
                        if not isinstance(ser, dict):
                            ser = {}
                        name = str(ser.get("name") or ser.get("id") or "tool")
                        if name not in outer_tool_names:
                            return
                        if not self._plan_stack:
                            return
                        step = self._plan_stack.pop()
                        UnifiedDataAgent._emit_progress(progress_callback, step, "completed")
                        UnifiedDataAgent._emit_progress(
                            progress_callback,
                            "Composing final answer from tool results…",
                            "in_progress",
                        )

                sys_extra = ""
                if hist:
                    sys_extra = (
                        "\n\n## Multi-turn context\n"
                        "Earlier user and assistant messages may appear before the latest user message. "
                        "Use them to resolve pronouns and follow-up questions.\n"
                    )
                catalog_append = ""
                if getattr(self, "_catalog_sql_mode", False):
                    catalog_append = (
                        "\n\n## Corpus catalog (sql_query tool)\n"
                        "The SQL database is the ingested-document catalog (e.g. catalog_documents, organization facets). "
                        "Use sql_query only for explicit document-listing requests; use chroma_corpus_search for passages, figures, "
                        "and evidence inside PDFs/posters.\n"
                        "- When the user asks to list ALL matching publications, call sql_query "
                        "and include every document from the tool output in your answer — do not summarize down to a few examples.\n"
                        "- Follow EXPECTED OUTPUT FORMATS (A) in the system prompt: numbered lines `N. [title (…)](/source-file?name=ENCODED_BASENAME)` from sql_query rows; never filename-only when title exists.\n"
                    )
                sys_prompt = (
                    _UNIFIED_TOOL_AGENT_SYSTEM
                    + catalog_append
                    + sys_extra
                    + UnifiedDataAgent._stack_identity_system_appendix(stack)
                    + UnifiedDataAgent._user_profile_system_appendix(prof)
                    + UnifiedDataAgent._locale_system_appendix(locale)
                )
                llm = self.get_chat_llm(stack)
                agent_graph = create_agent(
                    llm,
                    tools,
                    system_prompt=sys_prompt,
                    middleware=build_unified_agent_middleware(),
                    debug=False,
                )

                last_error = None
                for attempt in range(max_retries):
                    try:
                        UnifiedDataAgent._emit_progress(progress_callback, "Run agent reasoning", "in_progress")
                        lc_prior = self._history_to_lc_messages(hist)
                        tool_progress = _ToolProgressCallback()
                        run = agent_graph.invoke(
                            {"messages": [*lc_prior, HumanMessage(content=llm_user_content)]},
                            config={"callbacks": usage_tracker.callbacks(tool_progress)},
                        )
                        UnifiedDataAgent._emit_progress(progress_callback, "Run agent reasoning", "completed")
                        UnifiedDataAgent._emit_progress(
                            progress_callback,
                            "Composing final answer from tool results…",
                            "in_progress",
                        )
                        lc_messages = run.get("messages", [])
                        answer = self._ensure_str(self._extract_last_ai_text(lc_messages))
                        intermediate_steps = self._messages_to_intermediate_steps(lc_messages)
                        answer = self._dedupe_source_lines(answer)
                        answer = self._strip_orphan_image_artifacts(answer)
                        answer = UnifiedDataAgent._polish_agent_answer(answer)
                        if self._is_docs_association_query(retrieval_query):
                            answer = self._normalize_docs_association_format(answer)
                        corpus_fallback = False
                        used_chroma_corpus_search = False
                        corpus_observations: List[str] = []
                        for step in intermediate_steps or []:
                            if not isinstance(step, (tuple, list)) or len(step) < 2:
                                continue
                            action, observation = step[0], step[1]
                            if getattr(action, "tool", "") == "chroma_corpus_search":
                                used_chroma_corpus_search = True
                                corpus_observations.append(str(observation))
                        if (
                            self.vector_store
                            and UnifiedDataAgent._should_force_corpus_search(
                                retrieval_query,
                                answer,
                                used_chroma_corpus_search=used_chroma_corpus_search,
                            )
                        ):
                            UnifiedDataAgent._emit_progress(
                                progress_callback,
                                "Corpus search fallback (agent skipped Chroma corpus search)",
                                "in_progress",
                            )
                            forced_q = (
                                self._user_profile_question_prefix(prof) + retrieval_query
                            ).strip()
                            fallback_answer, _ = self._search_unstructured(
                                forced_q,
                                mode="publication",
                                chroma_filter=self._publication_filter_for_request(),
                                stack=stack,
                                usage_tracker=usage_tracker,
                            )
                            if fallback_answer and "No relevant publication content found" not in fallback_answer:
                                answer = fallback_answer
                                corpus_fallback = True
                            UnifiedDataAgent._emit_progress(
                                progress_callback,
                                "Corpus search fallback (agent skipped chroma_corpus_search)",
                                "completed",
                            )
                        if (
                            (used_chroma_corpus_search or self._is_comparative_query(retrieval_query))
                            and not corpus_fallback
                        ):
                            UnifiedDataAgent._emit_progress(
                                progress_callback,
                                "Building sources appendix…",
                                "in_progress",
                            )
                            appendix = self._build_publication_appendix(
                                retrieval_query,
                                answer,
                                chroma_filter=self._publication_filter_for_request(),
                                corpus_observations=corpus_observations,
                            )
                            answer = UnifiedDataAgent._strip_llm_authored_sources_block(answer)
                            answer = UnifiedDataAgent._strip_trailing_sources_fragments(answer)
                            if appendix:
                                answer = answer.rstrip() + "\n\n" + appendix
                            elif used_chroma_corpus_search:
                                answer = UnifiedDataAgent._strip_unrelated_sources_block(answer)
                            UnifiedDataAgent._emit_progress(
                                progress_callback,
                                "Building sources appendix…",
                                "completed",
                            )
                        elif (
                            corpus_fallback
                            and not UnifiedDataAgent._has_canonical_sources_appendix(answer)
                            and self.vector_store
                        ):
                            # Fallback synthesis sometimes omits Sources; rebuild from retrieval.
                            UnifiedDataAgent._emit_progress(
                                progress_callback,
                                "Building sources appendix…",
                                "in_progress",
                            )
                            appendix = self._build_publication_appendix(
                                retrieval_query,
                                answer,
                                chroma_filter=self._publication_filter_for_request(),
                            )
                            if appendix:
                                answer = UnifiedDataAgent._strip_llm_authored_sources_block(answer)
                                answer = UnifiedDataAgent._strip_trailing_sources_fragments(answer)
                                answer = answer.rstrip() + "\n\n" + appendix
                            UnifiedDataAgent._emit_progress(
                                progress_callback,
                                "Building sources appendix…",
                                "completed",
                            )
                        answer = UnifiedDataAgent._linkify_llm_sources_block(answer)
                        answer = UnifiedDataAgent._split_glued_pdf_citation_tails(answer)
                        answer = UnifiedDataAgent._fix_broken_sources_headers(answer)
                        answer = UnifiedDataAgent._ensure_single_sources_appendix(answer)
                        answer = UnifiedDataAgent._strip_publication_figures_block(answer)
                        UnifiedDataAgent._emit_progress(
                            progress_callback,
                            "Composing final answer from tool results…",
                            "completed",
                        )
                        UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                        return _finish(
                            answer,
                            self._to_langgraph_messages(question, answer, intermediate_steps),
                            intermediate_steps=intermediate_steps,
                        )
                    except Exception as e:
                        last_error = e
                        print(f"DEBUG ERROR: {type(e).__name__} - {str(e)}")
                        err = str(e).lower()
                        if is_api_key_pii_detection_error(e):
                            answer = API_KEY_BLOCKED_REPLY
                            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                            return _finish(answer, self._to_langgraph_messages(question, answer))
                        if "concatenate" in err and "tuple" in err:
                            br = evaluate_input_guard(question)
                            answer = br or (
                                "That request could not be processed. "
                                "Please ask a direct question about publications or structured data."
                            )
                            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                            return _finish(answer, self._to_langgraph_messages(question, answer))
                        if "insufficient_quota" in err:
                            answer = "Check Project Limits at: https://platform.openai.com/settings/organization/limits"
                            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                            return _finish(answer, self._to_langgraph_messages(question, answer))
                        if (
                            "model_not_found" in err
                            or "not_found_error" in err
                            or "invalid_request_error" in err
                            or "invalidrequesterror" in err
                            or "temperature is deprecated" in err
                        ):
                            answer = f"Error: {e}"
                            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                            return _finish(answer, self._to_langgraph_messages(question, answer))
                        if attempt < max_retries - 1:
                            import time
                            wait_s = min(2 ** attempt, 8)
                            print(f"⚠️ Transient error; retrying in {wait_s}s ({attempt + 1}/{max_retries})")
                            time.sleep(wait_s)
                            continue
                        answer = f"Error: {e}"
                        UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                        return _finish(answer, self._to_langgraph_messages(question, answer))
                answer = f"❌ Failed to get response after multiple attempts. Last error: {last_error}"
                UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
                return _finish(answer, self._to_langgraph_messages(question, answer))
        except VectorIndexNotBuiltError as exc:
            UnifiedDataAgent._emit_progress(progress_callback, "Synthesize final response", "completed")
            msg = str(exc)
            return _finish(msg, self._to_langgraph_messages(question, msg))

    def query(self, question: str, max_retries: int = 3) -> str:
        """Backward-compatible string answer API."""
        result = self.query_with_state(question, max_retries=max_retries)
        return self._ensure_str(result.get("output", ""))

