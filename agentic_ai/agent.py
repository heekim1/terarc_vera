"""
LangChain Agent that bridges structured (SQL) and unstructured (PDFs/Docs) data.
This is the "holy grail" of modern AI demos!
"""

import ast
import os
import json
import re
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import quote
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import Tool
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent, SQLDatabaseToolkit
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.callbacks import BaseCallbackHandler
from sqlalchemy import create_engine, text
import tempfile
from types import SimpleNamespace

from agent_middleware_guardrails import (
    API_KEY_BLOCKED_REPLY,
    build_unified_agent_middleware,
    evaluate_input_guard,
    is_api_key_pii_detection_error,
)


class VectorIndexNotBuiltError(Exception):
    """Raised when query targets an embedding profile with no Chroma index."""


_APP_DIR = os.path.dirname(os.path.abspath(__file__))
from llm_models import max_tokens_for_model
from model_registry import (
    EMBEDDING_PROFILES,
    ModelStack,
    chroma_index_ready,
    chroma_persist_directory,
    is_anthropic_no_sampling_model,
    is_openai_reasoning_model,
    max_tokens_for_chat,
    missing_index_message,
    normalize_embedding_profile,
    resolve_anthropic_chat_model,
    resolve_stack,
)
from token_usage import TokenUsageTracker


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _llm_tool_call_input_text(input_str: str, kwargs: Dict[str, Any]) -> str:
    """Plain string the LLM passed into a tool (unwraps LangChain __arg1 dict)."""
    raw = (input_str or "").strip()
    if raw:
        return raw
    ins = kwargs.get("inputs") or kwargs.get("input")
    if isinstance(ins, dict):
        for k in ("query", "input", "__arg1", "question"):
            v = ins.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        if len(ins) == 1:
            v = next(iter(ins.values()))
            return v.strip() if isinstance(v, str) else json.dumps(ins, ensure_ascii=False)
        return json.dumps(ins, ensure_ascii=False)
    if ins is not None:
        return str(ins).strip()
    return ""


def _llm_tool_debug_stdout() -> bool:
    return (os.getenv("LLM_TOOL_CALL_DEBUG_STDOUT") or "").strip().lower() in ("1", "true", "yes", "on")


# Max size of the formatted "[Prior conversation...]" block (SQL + publication retrieval).
CHAT_HISTORY_MAX_BLOCK_CHARS = max(128, _env_int("CHAT_HISTORY_MAX_BLOCK_CHARS", 12000))


_UNIFIED_TOOL_AGENT_SYSTEM = """You are a helpful AI assistant for an organization document workspace.
Different customers upload different materials (business, research, finance, operations, education, faith communities, and more).

## Highest priority — evidence-based answers
1. Ground every factual answer in tool evidence (chroma_corpus_search, sql_query, and/or compute_chart). Prefer quoting or closely paraphrasing retrieved text over general knowledge.
2. For questions about document content, ALWAYS call chroma_corpus_search (or sql_query for catalog lists) before answering. Do not reply from memory or assumed product scope.
3. If tools return relevant excerpts, answer from those excerpts and cite the source filenames they provide.
4. If tools return nothing useful, say clearly that the ingested corpus did not yield matching evidence — do not invent facts, do not fill gaps from general knowledge (including well-known passages), and do not send the user to external websites instead of searching.
5. Never refuse a topic as "out of role" when the corpus may contain it. Search first; then answer from evidence.

Available tools:
- chroma_corpus_search: full-text / passage search over all ingested documents (every resource type and category)
- sql_query: structured catalog listing (only when configured)
- compute_chart: deterministic charts from (1) numbers pasted in the user message, (2) uploaded CSV/attachments, or (3) catalog aggregates (bar / pie / line)

CRITICAL RULES for choosing tools:
- For content inside documents (text, figures, tables, passages, quotes, definitions), use chroma_corpus_search first.
- Treat the corpus as open-ended: answer from retrieved excerpts for any topic that appears there. Do not invent a narrow role such as "only company policies" or "only scientific publications."
- For policy, compliance, ethics, or "what may/must we do" Scenario Q&A grounded in uploaded handbooks/guidelines, ALWAYS use chroma_corpus_search — do not answer from general knowledge alone.
- Use sql_query only for explicit document-listing requests against the catalog (e.g., "list/show/which documents").
- Use compute_chart when the user asks for a chart/graph/plot/pie/bar/line. If the user pasted a report or figures in the message, compute_chart MUST chart that text — do not query the catalog for custom/pasted data. Do not invent series values — only use numbers returned by the tool.
- If a question needs both listing and a chart, call compute_chart for the visual and sql_query only if they also want the document list.
- If a question needs both, call both tools and then synthesize.

CRITICAL RULES for source handling:
- Preserve cited source filenames exactly as returned by tools.
- Do **not** write a `📚 Sources` section; the system appends canonical download links after chroma_corpus_search.

EXPECTED OUTPUT FORMATS — follow these so counts and download links work in the UI:

**A) Catalog / sql_query (rows from catalog_documents with document_id, title, source_path)**
- Numbered list; one row per document.
- EVERY line MUST use this markdown pattern (title is the link label):
  `N. [Title (year, source, venue_type)](/source-file?document_id=DOCUMENT_ID)`
  Use document_id from SQL when present. If document_id is missing, use `name=` with URL-encoded basename from source_path only. Never put `/app/...` in links.
- Do not use a bare `.pdf` filename as the only visible text when `title` is present.
- Plain text like `1. Some title (2026, venue, type)` without the `[...](/source-file?...)` wrapper is WRONG — the UI will not link it.
- If sql_query output ends with `ROW_COUNT_VERIFIED: N`, your intro count and list length MUST equal N.
- If you group by calendar year (e.g. "2025: 14 publications"), the numbered lines under that heading MUST be exactly that many rows — do not state 14 and list 9. The sum of per-year counts MUST equal N (and match ROW_COUNT_VERIFIED). Do not add a second "Additional" list that re-counts the same documents unless you clearly exclude it from the year buckets and the arithmetic still totals N.
- A "Summary by year" bullet list must add up to the same total as your headline (e.g. if total is 71, the year lines must sum to 71 — verify before sending).

**B) Document-association wording (plain, no # headings)**
- Short intro, then `Documents Found:` on its own line, then the numbered list (same link pattern as (A) when rows come from sql_query).

**C) chroma_corpus_search (evidence from ingested documents)**
- Answer ONLY from tool evidence; do not invent sources or fill gaps from general knowledge.
- If tool evidence includes the requested topic or passage, quote or summarize that evidence; do not claim it is out of scope.
- When you mention a source file inline, use the **exact basename** from tool evidence (e.g. `**Annual_Report_2024.pdf**`) — never shorten or remove underscores/spaces.
- Do **not** write a `📚 Sources` section yourself; the system appends canonical download links after your answer.
- Avoid raw `images/page_*.png` paths in the narrative.

**D) Passage / verse-range requests (e.g. 「베드로전서 1장 10절에서 20절」, John 3:16–21)**
- Default response shape (unless the user asks for text-only):
  1. **본문 / Passage** — quote the requested range from tool evidence (keep verse markers; clean formatting).
  2. **설명 / Explanation** — a short plain-language explanation of what that passage is saying, grounded in the quoted lines (theme, flow, key phrases). Do not invent doctrines or facts absent from the excerpts.
- Do not end with apologies about earlier search failures unless the user asked about an error.
- If only part of the range appears in the excerpts, quote what is present and note which verses are missing from the retrieved evidence.

CRITICAL RULES for formatting your final answer:
- Evidence first: every claim about document content must trace to tool output.
- Do not fabricate values; report only what tools return.
- Do not output raw image filenames/paths (e.g., images/page_*.png) in the narrative except where tools require it.
- If asked about your identity/model, answer consistently with the runtime-selected stack/provider.
- Never claim to be Claude/Anthropic when running an OpenAI stack, and never claim OpenAI when running an Anthropic stack.

CRITICAL RULES for sql_query result counts:
- If the tool output ends with a line `ROW_COUNT_VERIFIED: N`, treat N as the authoritative number of SQL rows for that answer. Use exactly N in any sentence like "I found N documents/results" and ensure a numbered list has N items (unless you clearly separate unrelated subsets).

CRITICAL RULES for compute_chart:
- After a successful compute_chart call, your final answer MUST include a ```chart fenced JSON block with the chart object from the tool unchanged, then the markdown table from the tool.
- The chart `data` array MUST be flat: [{"label":"Week 1","value":120}, ...] — never nest value as [{x,y}].
- Close the fence with a line containing only ```.
- Never fabricate or round away counts from the tool. Prefer the tool's chart type unless the user explicitly requested a different one and the tool already matched it.
- Do not use compute_chart for evidence inside PDFs from the corpus (publication extract charts are not available yet); use chroma_corpus_search for those questions.
"""


class UnifiedDataAgent:
    """
    A LangChain agent that can query both SQL databases and search through
    unstructured documents (PDFs, Word docs) to answer questions.
    """

    @staticmethod
    def _sanitize_user_profile_field(value: Optional[Any], max_len: int = 200) -> str:
        if value is None:
            return ""
        s = str(value).replace("\r", " ").replace("\n", " ").strip()
        if len(s) > max_len:
            s = s[: max_len - 1].rstrip() + "…"
        return s

    @staticmethod
    def _normalized_user_profile(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, str]]:
        if not raw:
            return None
        name = UnifiedDataAgent._sanitize_user_profile_field(raw.get("display_name") or raw.get("name"))
        email = UnifiedDataAgent._sanitize_user_profile_field(raw.get("email"), max_len=320)
        if not name and not email:
            return None
        out: Dict[str, str] = {}
        if name:
            out["display_name"] = name
        if email:
            out["email"] = email
        return out

    @staticmethod
    def _user_profile_system_appendix(profile: Optional[Dict[str, Any]]) -> str:
        prof = UnifiedDataAgent._normalized_user_profile(profile)
        if not prof:
            return ""
        lines = [
            "",
            "## Signed-in user (this request)",
            "The client sent the following profile for the current session. Use it for polite address and "
            "disambiguation when helpful. Do not invent other personal facts or repeat email/name unless relevant.",
            "",
        ]
        if prof.get("display_name"):
            lines.append(f"- Display name: {prof['display_name']}")
        if prof.get("email"):
            lines.append(f"- Email: {prof['email']}")
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _normalize_locale(raw: Optional[Any]) -> Optional[str]:
        value = str(raw or "").strip().lower()
        if not value:
            return None
        if value.startswith("ko"):
            return "ko"
        if value.startswith("zh"):
            return "zh"
        if value.startswith("en"):
            return "en"
        return None

    @staticmethod
    def _locale_system_appendix(locale: Optional[str]) -> str:
        """Ask the model to write the user-facing answer in the UI language."""
        code = UnifiedDataAgent._normalize_locale(locale)
        if not code or code == "en":
            return ""
        labels = {
            "ko": "Korean (한국어)",
            "zh": "Simplified Chinese (简体中文)",
        }
        label = labels.get(code, code)
        return (
            "\n\n## Response language\n"
            f"- Write the final answer in {label}.\n"
            "- Keep document titles, gene/assay names, numeric values, and source filenames unchanged when they appear "
            "in evidence.\n"
            "- Section headings in the answer should also use that language.\n"
        )

    @staticmethod
    def _stack_identity_system_appendix(stack: ModelStack) -> str:
        """Force identity answers to match the selected runtime model/provider."""
        provider = (stack.provider or "").strip().lower()
        if provider == "openai":
            return (
                "\n\n## Runtime identity\n"
                f"- Current provider: OpenAI\n"
                f"- Current chat model: {stack.chat_model}\n"
                "- If asked who you are, say you are an AI assistant running on OpenAI in this app.\n"
                "- Do not say you were created by Anthropic and do not claim to be Claude.\n"
            )
        if provider == "anthropic":
            return (
                "\n\n## Runtime identity\n"
                f"- Current provider: Anthropic\n"
                f"- Current chat model: {stack.chat_model}\n"
                "- If asked who you are, say you are an AI assistant running on Anthropic in this app.\n"
                "- Do not claim to be an OpenAI model.\n"
            )
        return (
            "\n\n## Runtime identity\n"
            f"- Current provider: {stack.provider}\n"
            f"- Current chat model: {stack.chat_model}\n"
            "- If asked who you are, reflect this runtime provider/model and avoid naming a different provider.\n"
        )

    @staticmethod
    def _user_profile_question_prefix(profile: Optional[Dict[str, Any]]) -> str:
        prof = UnifiedDataAgent._normalized_user_profile(profile)
        if not prof:
            return ""
        bits: List[str] = []
        if prof.get("display_name"):
            bits.append(f"Signed-in user's display name: {prof['display_name']}.")
        if prof.get("email"):
            bits.append(f"Signed-in user's email: {prof['email']}.")
        return "[User session profile — address them appropriately when relevant.]\n" + " ".join(bits) + "\n\n"

    @staticmethod
    def _truncate_chat_content(text: Any, max_len: int) -> str:
        if text is None:
            return ""
        s = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(s) > max_len:
            s = s[: max_len - 1].rstrip() + "…"
        return s

    @staticmethod
    def _normalized_conversation_history(
        raw: Optional[List[Dict[str, Any]]],
        *,
        max_messages: int = 24,
        max_per_message: int = 6000,
        max_total_chars: int = 20000,
    ) -> List[Dict[str, str]]:
        """Sanitize prior turns for the model (chronological)."""
        if not raw:
            return []
        out: List[Dict[str, str]] = []
        for m in raw:
            role = str(m.get("role", "")).strip().lower()
            if role not in ("user", "assistant"):
                continue
            content = UnifiedDataAgent._truncate_chat_content(m.get("content"), max_per_message)
            if not content:
                continue
            out.append({"role": role, "content": content})
        while out and sum(len(x["content"]) for x in out) > max_total_chars:
            out.pop(0)
        while len(out) > max_messages:
            out.pop(0)
        return out

    @staticmethod
    def _format_conversation_history_prefix(
        history: List[Dict[str, str]],
        *,
        max_block_chars: Optional[int] = None,
    ) -> str:
        """Text block for retrieval / SQL paths (not used for multi-turn LangGraph input)."""
        cap = CHAT_HISTORY_MAX_BLOCK_CHARS if max_block_chars is None else max(128, max_block_chars)
        if not history:
            return ""
        parts: List[str] = []
        for m in history:
            label = "User" if m["role"] == "user" else "Assistant"
            parts.append(f"{label}: {m['content']}")
        block = "\n\n".join(parts)
        if len(block) > cap:
            block = "…\n\n" + block[-(cap - 4) :].lstrip()
        return f"[Prior conversation in this chat]\n{block}\n\n[Current message]\n"

    @staticmethod
    def _history_to_lc_messages(history: List[Dict[str, str]]) -> List[Any]:
        """Map prior turns to LangChain messages for the tool agent."""
        msgs: List[Any] = []
        for m in history:
            role = m.get("role", "")
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                msgs.append(HumanMessage(content=content))
            elif role == "assistant":
                msgs.append(AIMessage(content=content))
        return msgs

    def __init__(
        self,
        db_uri: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        model_name: str = "claude-sonnet-4-6",
        temperature: float = 0.0,
        max_tokens: int = 64000,
        retriever_k: int = 15,
        score_threshold: float = 0.5,
        max_context_chars: int = 80000,
        keyword_k: int = 64,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        high_recall_mode: bool = True,
        high_recall_scan_k: int = 200,
        sql_custom_table_info: Optional[Dict[str, str]] = None,
        ingest_only: bool = False,
    ):
        """
        Initialize the unified data agent.
        
        Args:
            db_uri: SQLAlchemy database URI (e.g., "sqlite:///example.db")
            sql_custom_table_info: Optional LangChain custom_table_info dict (e.g. catalog_documents docs).
            anthropic_api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var)
            model_name: Anthropic model to use (default: claude-sonnet-4-6)
            temperature: Model temperature
            max_tokens: Maximum number of tokens to generate
            retriever_k: Number of documents to retrieve
            score_threshold: Score threshold for the retriever
            max_context_chars: Maximum number of characters to include in the context
            chunk_size: Text chunk size used when splitting documents
            chunk_overlap: Text overlap between consecutive chunks
            high_recall_mode: Enable lexical fallback sweep to reduce missed documents
            high_recall_scan_k: Max chunks fetched per lexical term in high-recall sweep
            ingest_only: Skip chat LLM and Chroma load (lower memory for corpus ingest).
            Model choices (all support tool calling):
            Flagship (Claude 4 family — up to 64k output tokens):
            - claude-sonnet-4-6: Best balance of speed, cost, and intelligence (recommended)
            - claude-opus-4-8: Most capable for complex reasoning (higher-tier plan)
            - claude-haiku-4-5-20251001: Fast and affordable, great for simple questions

            Legacy (Claude 3.5 family — up to 8k output tokens):
            - claude-3-5-sonnet-20241022: Previous generation Sonnet, solid all-rounder
            - claude-3-5-haiku-20241022: Previous generation Haiku, cheapest option
        """
        # API keys — at least one chat provider required for agentic queries
        self.api_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key and not self.openai_api_key:
            raise ValueError(
                "At least one of ANTHROPIC_API_KEY or OPENAI_API_KEY is required."
            )
        
        self.default_model_name = model_name
        self.default_stack = resolve_stack(model=model_name)
        self.temperature = temperature
        self.default_max_tokens = max_tokens
        self._llm_cache: Dict[str, Any] = {}
        self._sql_agent_cache: Dict[str, Any] = {}
        self._embeddings_by_profile: Dict[str, Any] = {}
        self._vector_stores: Dict[str, Any] = {}
        self._model_cache_lock = threading.Lock()
        self._sql_prefix: Optional[str] = None
        self.ingest_only = bool(ingest_only)

        self._sql_custom_table_info = sql_custom_table_info
        self._catalog_sql_mode = False

        self.db = None
        self.sql_agent = None
        self.sql_toolkit = None

        self.max_context_chars = max_context_chars
        self.retriever_k = retriever_k
        self.retriever_score_threshold = score_threshold
        self.keyword_k = keyword_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.high_recall_mode = high_recall_mode
        self.high_recall_scan_k = high_recall_scan_k

        # Default LLM / embeddings — skipped during ingest to reduce RAM (OOM kills).
        self.llm = None
        self.embeddings = None
        self.vector_store = None
        self.retriever = None
        if not self.ingest_only:
            self.llm = self.get_chat_llm(self.default_stack)
            self.embeddings = self.build_embeddings("huggingface")
            default_vs = self.load_vector_store("huggingface")
            if default_vs is not None:
                self.vector_store = default_vs
                self.setup_retriever()
            if db_uri:
                self._setup_sql_database(db_uri)

    def build_embeddings(self, profile_id: str):
        """Build or return cached embeddings for an embedding profile."""
        pid = normalize_embedding_profile(profile_id)
        if pid in self._embeddings_by_profile:
            return self._embeddings_by_profile[pid]
        prof = EMBEDDING_PROFILES[pid]
        if prof["provider"] == "openai":
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY required for OpenAI embedding profile.")
            emb = OpenAIEmbeddings(
                model=prof["embedding_model"],
                openai_api_key=self.openai_api_key,
            )
        else:
            hf_batch = max(1, _env_int("INGEST_HF_ENCODE_BATCH_SIZE", 8))
            emb = HuggingFaceEmbeddings(
                model_name=prof["embedding_model"],
                model_kwargs={"device": "cpu"},
                encode_kwargs={
                    "batch_size": hf_batch,
                    "normalize_embeddings": True,
                },
            )
        self._embeddings_by_profile[pid] = emb
        return emb

    def load_vector_store(self, profile_id: str):
        """Load Chroma for profile if index exists on disk."""
        pid = normalize_embedding_profile(profile_id)
        if pid in self._vector_stores:
            return self._vector_stores[pid]
        if not chroma_index_ready(pid, _APP_DIR):
            return None
        chroma_dir = chroma_persist_directory(pid, _APP_DIR)
        emb = self.build_embeddings(pid)
        vs = Chroma(persist_directory=chroma_dir, embedding_function=emb)
        self._vector_stores[pid] = vs
        return vs

    @staticmethod
    def reset_chroma_process_clients() -> None:
        """
        Drop Chroma's process-global SharedSystemClient cache.

        After another process (ingest/purge) mutates the same persist_directory,
        in-memory HNSW state can throw \"Error finding id\". Clearing LangChain
        wrappers alone is not enough — the System is keyed by persist path.
        """
        import gc

        try:
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception as exc:
            print(f"⚠️  Chroma clear_system_cache failed: {exc}", flush=True)
        gc.collect()

    def drop_vector_stores(self, *, reset_chroma_system: bool = True) -> None:
        """Forget cached Chroma wrappers; optionally reset process-global Chroma systems."""
        self._vector_stores.clear()
        self.vector_store = None
        self.retriever = None
        self._bound_embedding_profile = None
        if reset_chroma_system:
            UnifiedDataAgent.reset_chroma_process_clients()

    def reopen_vector_store(self, profile_id: Optional[str] = None):
        """Drop stale clients and open a fresh Chroma for the profile from disk."""
        pid = normalize_embedding_profile(
            profile_id
            or getattr(self, "_bound_embedding_profile", None)
            or "huggingface"
        )
        self.drop_vector_stores(reset_chroma_system=True)
        vs = self.load_vector_store(pid)
        if vs is not None:
            self.vector_store = vs
            self.retriever = self._make_retriever(vs)
            self._bound_embedding_profile = pid
        return vs

    def _make_retriever(self, vector_store):
        return vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": self.retriever_k,
                "score_threshold": self.retriever_score_threshold,
            },
        )

    @contextmanager
    def use_stack(
        self,
        stack_id: Optional[str] = None,
        *,
        model: Optional[str] = None,
        embedding_profile: Optional[str] = None,
        require_vector_index: bool = True,
    ) -> Iterator[ModelStack]:
        """Temporarily bind vector_store/retriever to the stack's embedding profile."""
        stack = resolve_stack(stack_id, model=model, embedding_profile=embedding_profile)
        prev_vs = self.vector_store
        prev_ret = self.retriever
        prev_bound = getattr(self, "_bound_embedding_profile", None)
        index_ready = chroma_index_ready(stack.embedding_profile, _APP_DIR)
        if index_ready:
            vs = self.load_vector_store(stack.embedding_profile)
            if vs is None:
                if require_vector_index:
                    raise VectorIndexNotBuiltError(
                        missing_index_message(stack.embedding_profile)
                    )
            else:
                self.vector_store = vs
                self.retriever = self._make_retriever(vs)
                self._bound_embedding_profile = stack.embedding_profile
        elif require_vector_index:
            raise VectorIndexNotBuiltError(missing_index_message(stack.embedding_profile))
        try:
            yield stack
        finally:
            self.vector_store = prev_vs
            self.retriever = prev_ret
            self._bound_embedding_profile = prev_bound

    def get_chat_llm(self, stack: ModelStack):
        """Return a cached chat LLM for Anthropic or OpenAI."""
        cache_key = f"{stack.provider}:{stack.chat_model}"
        with self._model_cache_lock:
            cached = self._llm_cache.get(cache_key)
            if cached is not None:
                return cached
            if stack.provider == "openai":
                if not self.openai_api_key:
                    raise ValueError("OPENAI_API_KEY required for OpenAI chat models.")
                openai_kwargs: Dict[str, Any] = {
                    "model": stack.chat_model,
                    "api_key": self.openai_api_key,
                    "max_tokens": max_tokens_for_chat(stack.provider, stack.chat_model),
                }
                if is_openai_reasoning_model(stack.chat_model):
                    openai_kwargs["temperature"] = 1
                else:
                    openai_kwargs["temperature"] = self.temperature
                llm = ChatOpenAI(**openai_kwargs)
            else:
                if not self.api_key:
                    raise ValueError("ANTHROPIC_API_KEY required for Anthropic chat models.")
                anthropic_model = resolve_anthropic_chat_model(stack.chat_model)
                anthropic_kwargs: Dict[str, Any] = {
                    "model": anthropic_model,
                    "anthropic_api_key": self.api_key,
                    "max_tokens": max_tokens_for_chat(stack.provider, anthropic_model),
                }
                if not is_anthropic_no_sampling_model(anthropic_model):
                    anthropic_kwargs["temperature"] = self.temperature
                llm = ChatAnthropic(**anthropic_kwargs)
            self._llm_cache[cache_key] = llm
            return llm

    def get_llm(self, model_name: Optional[str] = None):
        """Legacy: resolve chat model id to LLM via stack."""
        stack = resolve_stack(model=model_name or self.default_model_name)
        return self.get_chat_llm(stack)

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
    def _flyers_data_root() -> str:
        return os.path.join(os.path.dirname(__file__), "resources", "Flyer")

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
            from resources_layout import content_type_for, list_all_resource_types, resolve_resources_root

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
        from corpus_acl import CorpusAcl

        return getattr(self, "_request_corpus_acl", None) or CorpusAcl(unrestricted=True)

    def _publication_filter_for_request(self, chroma_filter: Optional[dict] = None) -> Optional[dict]:
        """Merge publication base filter with request ACL (single Chroma where)."""
        from corpus_acl import chroma_where_for_acl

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
    def _dedupe_source_lines(answer: str) -> str:
        """
        Remove inline `Source: ...` lines when a canonical Sources block is present.
        This avoids duplicated citations in combined answers.
        """
        import re
        if not answer:
            return answer
        has_sources_block = re.search(r"📚\s*\**\s*sources?\s*:", answer, flags=re.IGNORECASE) is not None
        if not has_sources_block:
            return answer
        cleaned = re.sub(
            r"(?im)^\s*[-*]?\s*\**\s*source\s*:\s*\**.*(?:\n|$)",
            "",
            answer,
        )
        # Collapse extra blank lines introduced by removals.
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned

    @staticmethod
    def _strip_llm_authored_sources_block(answer: str) -> str:
        """
        Remove model-written 📚 Sources sections before injecting the canonical appendix.

        Loops until no non-canonical Sources blocks remain so duplicate headers
        (e.g. ``📚 **Sources:**`` from the LLM plus the system appendix) are collapsed.
        """
        return UnifiedDataAgent._strip_all_sources_blocks(answer, keep_canonical=False)

    @staticmethod
    def _split_glued_pdf_citation_tails(answer: str) -> str:
        """Separate prose from citations when the model outputs '...word.- file.pdf' without a newline."""
        import re

        if not answer:
            return answer
        fixed = re.sub(
            r"\.-\s*([^\s\n/A\\]+\.(?:pdf|docx?|png|jpe?g|webp))\b",
            r".\n\n\1",
            answer,
            flags=re.IGNORECASE,
        )
        # Standalone filename on its own line after split (linkify pass will turn into download link).
        fixed = re.sub(
            r"(?m)^(\s*)([^\s/\\]+\.(?:pdf|docx?|png|jpe?g|webp))\s*$",
            r"\1**\2**",
            fixed,
            flags=re.IGNORECASE,
        )
        return fixed

    @staticmethod
    def _has_canonical_sources_appendix(answer: str) -> bool:
        """True when answer already has a Sources block with /source-file download links."""
        if not answer or "📚" not in answer:
            return False
        return re.search(
            r"(?im)📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:?"
            r"[\s\S]*?\/source-file\?",
            answer,
        ) is not None

    @staticmethod
    def _sources_block_header_line_pattern() -> str:
        """Match 📚 Sources headers (`**Sources:**`, `**Sources:`, plain `Sources:`)."""
        return r"📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:+\s*(?:\*\*)?\s*"

    @staticmethod
    def _sources_block_header_anchor_pattern() -> str:
        """Header at start of string or after a newline (not only blank-line breaks)."""
        return (
            r"(?im)(^|\n)([ \t]*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r")(?:\n|$)"
        )

    @staticmethod
    def _strip_one_sources_block(answer: str) -> str:
        """Remove a single 📚 Sources section (first match)."""
        import re

        if not answer or "📚" not in answer:
            return answer
        hdr_re = re.compile(UnifiedDataAgent._sources_block_header_anchor_pattern())
        m = hdr_re.search(answer)
        if not m:
            return answer
        prefix = answer[: m.start(2)]
        after_header = answer[m.end(2) :]
        lines = after_header.splitlines(keepends=True)
        consumed = 0
        for line in lines:
            stripped = line.strip()
            if stripped == "":
                consumed += len(line)
                continue
            if stripped.startswith("🖼️"):
                break
            if re.match(r"^[-*•]\s", stripped) or re.match(r"^\d+[.)]\s", stripped):
                consumed += len(line)
                continue
            if re.match(r"^📚", stripped):
                break
            break
        suffix = after_header[consumed:].lstrip("\n")
        merged = prefix.rstrip()
        if merged and suffix.strip():
            merged = f"{merged}\n\n{suffix}"
        elif suffix.strip():
            merged = suffix
        merged = re.sub(r"\n{3,}", "\n\n", merged).strip()
        return merged

    @staticmethod
    def _strip_all_sources_blocks(answer: str, *, keep_canonical: bool = False) -> str:
        """Remove every 📚 Sources block; optionally keep a canonical /source-file appendix."""
        if not answer or "📚" not in answer:
            return answer
        if keep_canonical and UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        cleaned = answer
        for _ in range(12):
            nxt = UnifiedDataAgent._strip_one_sources_block(cleaned)
            if nxt == cleaned:
                break
            cleaned = nxt
        cleaned = UnifiedDataAgent._strip_trailing_sources_fragments(cleaned)
        return cleaned

    @staticmethod
    def _ensure_single_sources_appendix(answer: str) -> str:
        """Collapse duplicate 📚 Sources sections — prefer the block with download links."""
        import re

        if not answer or answer.count("📚") <= 1:
            return answer
        hdr = re.compile(
            r"(?im)(?:^|\n)\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"\s*\n",
        )
        matches = list(hdr.finditer(answer))
        if len(matches) <= 1:
            return answer
        blocks: List[Tuple[int, int, str]] = []
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(answer)
            blocks.append((start, end, answer[start:end]))
        canonical = [b for b in blocks if "/source-file?" in b[2]]
        keep = canonical[-1] if canonical else blocks[-1]
        out = answer[: blocks[0][0]].rstrip()
        if out:
            out = f"{out}\n\n{keep[2].strip()}"
        else:
            out = keep[2].strip()
        tail = answer[blocks[-1][1] :].strip()
        if tail and not tail.startswith("🖼️"):
            out = f"{out}\n\n{tail}".strip() if tail else out
        return re.sub(r"\n{3,}", "\n\n", out).strip()

    @staticmethod
    def _polish_agent_answer(answer: str) -> str:
        """Normalize glued citations and broken Sources markdown before returning to the UI."""
        if not answer:
            return answer
        answer = UnifiedDataAgent._split_glued_pdf_citation_tails(answer)
        answer = UnifiedDataAgent._fix_broken_sources_headers(answer)
        if UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        answer = UnifiedDataAgent._strip_unrelated_sources_block(answer)
        return answer

    @staticmethod
    def _linkify_llm_sources_block(answer: str) -> str:
        """
        Convert model-written Sources bullets (plain filenames) into markdown download links.
        Used when the canonical appendix is not appended.
        """
        import re

        if not answer or "📚" not in answer:
            return answer

        src_hdr = re.compile(
            r"^\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"$",
            re.IGNORECASE,
        )
        num_line = re.compile(
            r"^(\s*)(\d+)[.)]\s+(.+)$",
            re.IGNORECASE,
        )
        file_page = re.compile(
            r"^(.+?\.(?:pdf|docx?|png|jpe?g|webp))(?:\s*\(Page\s+(\d+)\))?\s*$",
            re.IGNORECASE,
        )
        path_label_page = re.compile(
            r"^(/[^\s:]+\.(?:pdf|docx?|png|jpe?g|webp))\s*:\s*(.+?)(?:\s*\(Page\s+(\d+)\))?\s*$",
            re.IGNORECASE,
        )
        label_page = re.compile(
            r"^(.+?)(?:\s*\(Page\s+(\d+)\))?\s*$",
            re.IGNORECASE,
        )

        lines = answer.splitlines()
        out: List[str] = []
        in_sources = False
        for line in lines:
            if src_hdr.match(line):
                in_sources = True
                out.append("📚 **Sources:**")
                continue
            if in_sources:
                stripped = line.strip()
                if stripped == "":
                    out.append(line)
                    continue
                if stripped.startswith("🖼️"):
                    in_sources = False
                    out.append(line)
                    continue
                m = num_line.match(line)
                if m:
                    rest = m.group(3).strip().strip("`*")
                    if "/source-file?" in rest or "](/source-file" in rest:
                        out.append(line)
                        continue
                    plp = path_label_page.match(rest)
                    if plp:
                        fn = os.path.basename(plp.group(1).strip())
                        label = plp.group(2).strip()
                        page_arg = None
                        if plp.group(3):
                            try:
                                page_arg = int(plp.group(3)) - 1
                            except ValueError:
                                page_arg = None
                        from resources_layout import venue_label_from_layout

                        ven = venue_label_from_layout(source_path=plp.group(1).strip())
                        link = UnifiedDataAgent._source_file_download_link(
                            fn,
                            page_arg,
                            display_label=label,
                            venue=ven,
                        )
                        out.append(f"  {m.group(2)}. {link}")
                        continue
                    fp = file_page.match(rest)
                    if fp:
                        fn = fp.group(1).strip()
                        page_arg: Optional[int] = None
                        if fp.group(2):
                            try:
                                page_arg = int(fp.group(2)) - 1
                            except ValueError:
                                page_arg = None
                        link = UnifiedDataAgent._source_file_download_link(fn, page_arg)
                        out.append(f"  {m.group(2)}. {link}")
                        continue
                    lp = label_page.match(rest)
                    if lp and lp.group(1).strip():
                        label = lp.group(1).strip()
                        page_arg = None
                        if lp.group(2):
                            try:
                                page_arg = int(lp.group(2)) - 1
                            except ValueError:
                                page_arg = None
                        link = UnifiedDataAgent._source_file_download_link(
                            label,
                            page_arg,
                            display_label=label,
                        )
                        out.append(f"  {m.group(2)}. {link}")
                        continue
                in_sources = False
            out.append(line)
        return "\n".join(out)

    @staticmethod
    def _fix_broken_sources_headers(answer: str) -> str:
        """Normalize 📚 **Sources: → 📚 **Sources:** (LLM often drops closing **)."""
        import re

        if not answer or "📚" not in answer:
            return answer
        out = re.sub(
            r"(?mi)^(\s*📚\s+\*\*\s*sources)\s*:\s*$",
            r"\1:**",
            answer,
        )
        out = re.sub(
            r"(?mi)^(\s*📚\s+sources)\s*:\s*$",
            r"\1:**",
            answer,
        )
        out = re.sub(
            r"(?mi)^(\s*📚\s+\*\*\s*sources)\s*:\s+(?=[\d•])",
            r"\1:** ",
            out,
        )
        return out

    @staticmethod
    def _answer_body_before_sources(answer: str) -> str:
        """Prose before the 📚 Sources section (used to validate citations)."""
        import re

        if not answer:
            return ""
        m = re.search(r"(?im)(?:^|\n)\s*📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:?", answer)
        if m:
            return answer[: m.start()].strip()
        return answer.strip()

    @staticmethod
    def _filename_from_source_line(line: str) -> Optional[str]:
        """Extract basename or document_id from a Sources bullet line."""
        import re
        from urllib.parse import unquote

        stripped = (line or "").strip()
        m = re.search(r"/source-file\?name=([^)\s]+)", stripped, flags=re.IGNORECASE)
        if m:
            return unquote(m.group(1))
        m = re.search(r"/source-file\?document_id=([^)\s]+)", stripped, flags=re.IGNORECASE)
        if m:
            return unquote(m.group(1))
        m = re.search(
            r"([^\s/\\]+\.(?:pdf|docx?|png|jpe?g|webp))",
            stripped,
            flags=re.IGNORECASE,
        )
        return m.group(1) if m else None

    @staticmethod
    def _source_mentioned_in_prose(source_key: str, prose: str) -> bool:
        """True when filename, document_id, or a long basename stem appears in answer prose."""
        import re

        if not source_key or not prose:
            return False
        norm_prose = re.sub(r"[^a-z0-9]+", "", prose.lower())
        norm_key = re.sub(r"[^a-z0-9]+", "", source_key.lower())
        if norm_key and norm_key in norm_prose:
            return True
        stem = os.path.splitext(os.path.basename(source_key))[0]
        norm_stem = re.sub(r"[^a-z0-9]+", "", stem.lower())
        if len(norm_stem) >= 10 and norm_stem in norm_prose:
            return True
        return False

    @staticmethod
    def _doc_referenced_in_answer(doc: Any, answer: str) -> bool:
        """True when the answer prose cites this document by title, filename, or page citation."""
        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        if not prose or not doc:
            return False
        meta = getattr(doc, "metadata", {}) or {}
        filename, doc_id = UnifiedDataAgent._corpus_source_filename_and_id(meta)
        venue, title = UnifiedDataAgent._resolve_source_display(meta)

        if filename and UnifiedDataAgent._source_mentioned_in_prose(filename, prose):
            return True
        if doc_id and UnifiedDataAgent._source_mentioned_in_prose(doc_id, prose):
            return True

        tit = (title or "").strip()
        if len(tit) >= 8 and tit.lower() in prose.lower():
            return True
        tit_n = UnifiedDataAgent._norm_cite_key(tit)
        prose_n = UnifiedDataAgent._norm_cite_key(prose)
        if tit_n and len(tit_n) >= 10 and tit_n in prose_n:
            return True

        for cite in UnifiedDataAgent._extract_answer_page_citations(answer):
            if UnifiedDataAgent._citation_label_matches_source(
                str(cite.get("label") or ""),
                title=tit,
                filename=filename or "",
                venue=str(venue or ""),
            ):
                return True
        return False

    @staticmethod
    def _filter_docs_referenced_in_answer(
        docs: list,
        answer: str,
        *,
        comparative: bool = False,
    ) -> list:
        """Drop Sources candidates that the answer never mentions (non-comparative only)."""
        if comparative or not docs:
            return docs
        if not (answer or "").strip():
            return docs
        mentioned = [d for d in docs if UnifiedDataAgent._doc_referenced_in_answer(d, answer)]
        return mentioned

    @staticmethod
    def _strip_unrelated_sources_block(answer: str) -> str:
        """
        Remove 📚 Sources entries (or the whole block) when cited files are not referenced
        in the answer body — prevents unrelated vector-retrieval PDFs from appearing.
        """
        import re

        if not answer or "📚" not in answer:
            return answer
        if UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        body = UnifiedDataAgent._answer_body_before_sources(answer)
        hdr = re.search(
            r"(?im)(^|\n)\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"\n",
            answer,
        )
        if not hdr:
            return UnifiedDataAgent._strip_trailing_sources_fragments(answer)
        prefix = answer[: hdr.start(2)]
        rest = answer[hdr.end(2) :]
        kept: List[str] = []
        tail_start = 0
        pos = 0
        for line in rest.splitlines(keepends=True):
            stripped = line.strip()
            if stripped.startswith("🖼️"):
                tail_start = pos
                break
            if re.match(r"^[-*•]\s", stripped) or re.match(r"^\d+[.)]\s", stripped):
                # Keep system-appended canonical download links intact.
                if "/source-file?" in stripped:
                    kept.append(line)
                    pos += len(line)
                    continue
                fn = UnifiedDataAgent._filename_from_source_line(stripped)
                if fn and UnifiedDataAgent._source_mentioned_in_prose(fn, body):
                    kept.append(line)
                pos += len(line)
                continue
            tail_start = pos
            break
        tail = rest[tail_start:] if tail_start else ""
        if not kept:
            merged = prefix.rstrip()
            if tail.strip():
                merged = f"{merged}\n\n{tail.lstrip()}" if merged else tail.lstrip()
            return re.sub(r"\n{3,}", "\n\n", merged).strip()
        block = "".join(kept)
        merged = f"{prefix.rstrip()}\n\n📚 **Sources:**\n{block.rstrip()}"
        if tail.strip():
            merged = f"{merged}\n\n{tail.lstrip()}"
        return re.sub(r"\n{3,}", "\n\n", merged).strip()

    @staticmethod
    def _strip_trailing_sources_fragments(answer: str) -> str:
        """Remove any remaining 📚 Sources block (LLM bullets, broken markdown) before canonical appendix."""
        import re

        if not answer or "📚" not in answer:
            return answer
        if UnifiedDataAgent._has_canonical_sources_appendix(answer):
            return answer
        # Drop trailing section from last 📚 Sources header through citation-only lines.
        pattern = re.compile(
            r"(?im)(?:\n\n|\n|^)\s*"
            + UnifiedDataAgent._sources_block_header_line_pattern()
            + r"(?:[^\n]*\n)?"
            r"(?:\s*(?:[-*•]|\d+[.)])\s+[^\n]+\n)*",
            re.IGNORECASE,
        )
        cleaned = pattern.sub("", answer)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned

    @staticmethod
    def _strip_publication_figures_block(answer: str) -> str:
        """Remove trailing Publication Figures / Image URLs blocks from answers."""
        import re

        if not answer or "🖼️" not in answer:
            return answer
        cleaned = re.sub(
            r"(?im)\n*\s*🖼️\s*\**\s*(?:publication\s+figures|image\s+urls?)\s*\**\s*:.*\Z",
            "",
            answer,
        )
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    @staticmethod
    def _strip_orphan_image_artifacts(answer: str) -> str:
        """
        Remove raw image-path/caption artifacts from narrative body.
        """
        import re
        if not answer:
            return answer

        body = UnifiedDataAgent._strip_publication_figures_block(answer)

        path_re = re.compile(
            r"^(?:images?/)?[a-z0-9_./-]*page[_-]?\d{1,4}.*\.(?:png|jpe?g|webp)$",
            re.IGNORECASE,
        )
        loose_path_re = re.compile(r"^(?:images?/).+\.(?:png|jpe?g|webp)$", re.IGNORECASE)
        caption_re = re.compile(r"^(?:Figure|Fig\.|Table)\b|^Table with \d+", re.IGNORECASE)

        out_lines = []
        remove_next_caption = False
        for line in (body or "").splitlines():
            s = line.strip()
            is_path = bool(path_re.match(s) or loose_path_re.match(s))
            if is_path:
                remove_next_caption = True
                continue
            if remove_next_caption and caption_re.match(s):
                remove_next_caption = False
                continue
            remove_next_caption = False
            out_lines.append(line)

        cleaned_body = "\n".join(out_lines)
        cleaned_body = re.sub(r"\n{3,}", "\n\n", cleaned_body).strip()
        return cleaned_body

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
            from catalog_sqlite import catalog_distinct_categories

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

    # Legacy alias kept for reference; use _CATALOG_LIST_VERB_PATTERNS / _has_catalog_list_verb.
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

    # Bare abbreviations users type before catalog label matching runs (e.g. "get all ASCO papers").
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

    # Compact ASCO sub-meeting spellings not always present as catalog labels.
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

    # resource_type values stored in catalog_documents.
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

    # Generic nouns used for catalog lists — never treat these as custom resource_type slugs.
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
            from catalog_sqlite import catalog_resources_breakdown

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
        from corpus_acl import append_sql_acl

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
        from resources_layout import catalog_display_title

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

    def _try_message_chart_fast_path(self, question: str) -> Optional[str]:
        """Chart numbers pasted in the user message without an LLM pass."""
        from chart_spec import format_answer_from_charts, is_chart_intent, wants_multiple_charts
        from compute_chart import (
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
        from chart_spec import format_answer_from_chart, is_chart_intent
        from compute_chart import (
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

    def _try_catalog_list_fast_path(self, question: str) -> Optional[str]:
        """
        Run fixed catalog SQL and format markdown links in-process (no LLM pass).
        Avoids ~60–120s spent re-typing long sql_query result sets token-by-token.
        """
        from chart_spec import is_chart_intent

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

    def reload_corpus_runtime(self) -> None:
        """Rebuild catalog.sqlite and refresh SQL + Chroma caches after corpus ingest."""
        import os

        from catalog_sqlite import (
            catalog_sqlite_path,
            ensure_catalog_database_from_json,
            sql_custom_table_info,
            sqlite_uri_from_path,
        )

        if self.ingest_only:
            return
        ensure_catalog_database_from_json(force=True)
        sp = catalog_sqlite_path()
        if os.path.isfile(sp) and os.path.getsize(sp) > 0:
            self._sql_custom_table_info = sql_custom_table_info()
            self._setup_sql_database(sqlite_uri_from_path(sp))
        vs = self.reopen_vector_store("huggingface")
        if vs is None:
            self.vector_store = None
            self.retriever = None
        print("✅ Corpus runtime reloaded (SQL + Chroma clients)", flush=True)

    def setup_retriever(self):
        """Configure the retriever on the current vector_store.
        Uses env-configurable RETRIEVER_K and RETRIEVER_SCORE_THRESHOLD."""
        if not self.vector_store:
            print("⚠️  No vector store — skipping retriever setup")
            return
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": self.retriever_k,
                "score_threshold": self.retriever_score_threshold,
            },
        )
        print(f"✅ Retriever ready (k={self.retriever_k}, score_threshold={self.retriever_score_threshold})")
    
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
            from corpus_acl import filter_documents

            return filter_documents(final[: k * 3], self._request_acl())[:k]
        except Exception:
            return []

    @staticmethod
    def _pretty_source_filename(filename: str) -> str:
        """Convert packed source basenames into a readable display label."""
        from resources_layout import title_from_packed_filename

        base = os.path.basename(filename or "").strip()
        if not base:
            return ""
        m = re.match(r"^(.*?)(\.(?:pdf|docx?|png|jpe?g|webp))$", base, flags=re.IGNORECASE)
        if not m:
            return title_from_packed_filename(base) or base
        stem, ext = m.group(1), m.group(2)
        pretty = title_from_packed_filename(stem)
        return f"{pretty}{ext}" if pretty else base

    _catalog_title_cache: Dict[str, str] = {}

    @staticmethod
    def _catalog_title_for_doc_id(document_id: Optional[str]) -> Optional[str]:
        doc_id = (document_id or "").strip()
        if not doc_id:
            return None
        if doc_id in UnifiedDataAgent._catalog_title_cache:
            cached = UnifiedDataAgent._catalog_title_cache[doc_id]
            return cached or None
        title: Optional[str] = None
        try:
            from catalog_sqlite import catalog_title_for_document_id

            title = catalog_title_for_document_id(doc_id)
        except Exception:
            title = None
        UnifiedDataAgent._catalog_title_cache[doc_id] = title or ""
        return title

    @staticmethod
    def _title_from_document_id(document_id: Optional[str]) -> str:
        from resources_layout import title_from_document_id

        return title_from_document_id(str(document_id or "").strip())

    @staticmethod
    def _resolve_source_display(metadata: Dict[str, Any]) -> Tuple[str, str]:
        """Return (venue_prefix, title) for Sources lines — venue e.g. AACR, title human-readable."""
        from resources_layout import is_corpus_file_path, venue_label_from_layout

        meta = metadata or {}
        venue = ""
        for key in ("conference", "source_label"):
            val = str(meta.get(key) or "").strip()
            if val and not is_corpus_file_path(val):
                venue = val
                break
        if not venue:
            clf_raw = meta.get("classifier")
            if isinstance(clf_raw, str) and clf_raw.strip():
                try:
                    clf = json.loads(clf_raw)
                except (json.JSONDecodeError, TypeError):
                    clf = {}
            elif isinstance(clf_raw, dict):
                clf = clf_raw
            else:
                clf = {}
            if isinstance(clf, dict):
                for key in ("conference", "source"):
                    val = str(clf.get(key) or "").strip()
                    if val and not is_corpus_file_path(val):
                        venue = val
                        break
        if not venue:
            venue = venue_label_from_layout(
                resource_type=meta.get("resource_type"),
                category=meta.get("category"),
                conference=meta.get("conference"),
                source_path=meta.get("source_path") or meta.get("source"),
                venue_type=meta.get("venue_type"),
            )

        title = str(meta.get("title") or "").strip()
        doc_id = str(meta.get("document_id") or meta.get("poster_id") or "").strip()
        if not title or len(title) < 8:
            title = UnifiedDataAgent._catalog_title_for_doc_id(doc_id) or ""
        if not title or len(title) < 8:
            title = UnifiedDataAgent._title_from_document_id(doc_id)
        if not title:
            filename, _ = UnifiedDataAgent._corpus_source_filename_and_id(meta)
            pretty = UnifiedDataAgent._pretty_source_filename(filename)
            title = re.sub(
                r"\.(?:pdf|docx?|png|jpe?g|webp)$",
                "",
                pretty,
                flags=re.IGNORECASE,
            ).strip() or pretty
        return venue, title

    @staticmethod
    def _corpus_source_filename_and_id(metadata: Dict[str, Any]) -> tuple[str, Optional[str]]:
        """Resolve download basename and document_id from vector chunk metadata."""
        meta = metadata or {}
        doc_id = str(meta.get("document_id") or meta.get("poster_id") or "").strip() or None
        sp = str(meta.get("source_path") or "").strip()
        if sp:
            return os.path.basename(sp), doc_id
        raw = str(meta.get("source") or "").strip()
        base = os.path.basename(raw) if raw else ""
        if base and re.search(r"\.(?:pdf|docx?|png|jpe?g|webp)$", base, flags=re.IGNORECASE):
            return base, doc_id
        if doc_id:
            ct = str(meta.get("content_type") or "").lower()
            if "docx" in ct or ct.endswith("_doc"):
                ext = ".docx"
            elif "png" in ct or "jpg" in ct or "webp" in ct:
                ext = ".png"
            else:
                ext = ".pdf"
            return f"{doc_id}{ext}", doc_id
        return base or "Unknown", doc_id

    @staticmethod
    def _source_file_download_link(
        filename: str,
        page: Optional[int] = None,
        *,
        document_id: Optional[str] = None,
        display_label: Optional[str] = None,
        venue: Optional[str] = None,
        page_label: Optional[str] = None,
    ) -> str:
        """Markdown link: optional `AACR: [Title (Page N)](/source-file?...)`.

        ``page`` is 0-based (chunk metadata). ``page_label`` overrides the visible
        suffix (e.g. ``Attachment 1``) when set.
        """
        base = os.path.basename(filename)
        pretty = UnifiedDataAgent._pretty_source_filename(base)
        title = (display_label or "").strip() or pretty or base
        link_label = title
        if page_label:
            link_label = f"{title} ({page_label})"
        elif page is not None:
            try:
                link_label = f"{title} (Page {int(page) + 1})"
            except (TypeError, ValueError):
                link_label = title or pretty or base
        doc_id = str(document_id or "").strip()
        qs: List[str] = []
        if doc_id and re.fullmatch(r"[A-Za-z0-9_.-]+", doc_id):
            qs.append(f"document_id={quote(doc_id, safe='')}")
        else:
            qs.append(f"name={quote(base, safe='')}")
        if page is not None:
            try:
                qs.append(f"page={int(page)}")
            except (TypeError, ValueError):
                pass
        link = f"[{link_label}](/source-file?{'&'.join(qs)})"
        from resources_layout import is_corpus_file_path

        ven = (venue or "").strip()
        if ven and is_corpus_file_path(ven):
            ven = ""
        if ven and not title.lower().startswith(ven.lower()):
            return f"{ven}: {link}"
        return link

    @staticmethod
    def _norm_cite_key(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", (text or "").lower())

    @staticmethod
    def _citation_label_matches_source(label: str, *, title: str, filename: str, venue: str = "") -> bool:
        lab = UnifiedDataAgent._norm_cite_key(label)
        if not lab:
            return False
        tit = UnifiedDataAgent._norm_cite_key(title)
        if tit and len(tit) >= 6 and (tit in lab or lab in tit):
            return True
        # "Personalis Anti-Corruption Policy" vs title "Anti-Corruption Policy"
        if tit and len(tit) >= 8 and tit in lab:
            return True
        ven = UnifiedDataAgent._norm_cite_key(venue)
        if ven and tit and f"{ven}{tit}" in lab:
            return True
        stem = re.sub(r"\.[^.]+$", "", os.path.basename(filename or ""))
        stem_n = UnifiedDataAgent._norm_cite_key(stem)
        if stem_n and len(stem_n) >= 6 and (stem_n in lab or lab in stem_n):
            return True
        return False

    @staticmethod
    def _extract_answer_page_citations(answer: str) -> List[Dict[str, Any]]:
        """
        Parse prose citations such as:
          — Personalis Anti-Corruption Policy, Page 3
          — Foo Policy, Page 4~5
          — Foo Policy, Attachment 1 (FCPA …)
        Returns dicts: {label, pages_1based: [int], attachment: Optional[str]}.
        """
        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        if not prose:
            return []
        pattern = re.compile(
            r"(?P<label>[^\n—\-*•]{3,160}?),\s*"
            r"(?:"
            r"Pages?\s+(?P<p1>\d+)\s*[~\-–—]\s*(?P<p2>\d+)"
            r"|Pages?\s+(?P<p>\d+)"
            r"|Attachment\s+(?P<att>\d+)(?:\s*\([^)]*\))?"
            r")",
            flags=re.IGNORECASE,
        )
        out: List[Dict[str, Any]] = []
        for m in pattern.finditer(prose):
            label = re.sub(r"^[\s\-—–:]+", "", (m.group("label") or "").strip())
            label = re.sub(r"\*+", "", label).strip()
            if not label:
                continue
            pages: List[int] = []
            if m.group("p1") and m.group("p2"):
                a, b = int(m.group("p1")), int(m.group("p2"))
                lo, hi = (a, b) if a <= b else (b, a)
                pages = list(range(lo, hi + 1))
            elif m.group("p"):
                pages = [int(m.group("p"))]
            att = m.group("att")
            out.append(
                {
                    "label": label,
                    "pages_1based": pages,
                    "attachment": f"Attachment {att}" if att else None,
                }
            )
        return out

    @staticmethod
    def _format_sources(source_docs) -> str:
        """Format source documents into a readable citation string (no page in label)."""
        if not source_docs:
            return ""
        
        seen = {}  # deduplicate by source file
        for doc in source_docs:
            filename, doc_id = UnifiedDataAgent._corpus_source_filename_and_id(doc.metadata)
            venue, title = UnifiedDataAgent._resolve_source_display(doc.metadata)
            content_preview = doc.page_content[:150].replace("\n", " ").strip()

            if filename not in seen:
                seen[filename] = {
                    "filename": filename,
                    "document_id": doc_id,
                    "venue": venue,
                    "title": title,
                    "preview": content_preview,
                }

        lines = []
        for i, info in enumerate(seen.values(), 1):
            link = UnifiedDataAgent._source_file_download_link(
                info["filename"],
                None,
                document_id=info.get("document_id"),
                display_label=str(info.get("title") or ""),
                venue=str(info.get("venue") or ""),
            )
            lines.append(f"  {i}. {link}")
            if info.get("preview"):
                lines.append(f"     _{info['preview']}..._")
        
        return "\n".join(lines)

    @staticmethod
    def _format_sources_compact(source_docs, answer: str = "") -> str:
        """Compact Sources appendix: one line per document, no page numbers.

        Page references stay in the answer prose (e.g. \"…, Page 3\"); the appendix
        only lists the document so the UI can open the file.
        """
        if not source_docs:
            return ""

        seen: Dict[str, Dict[str, Any]] = {}
        for doc in source_docs:
            filename, doc_id = UnifiedDataAgent._corpus_source_filename_and_id(doc.metadata)
            if not filename or filename in seen:
                continue
            venue, title = UnifiedDataAgent._resolve_source_display(doc.metadata)
            seen[filename] = {
                "filename": filename,
                "document_id": doc_id,
                "venue": venue,
                "title": title,
            }

        lines = []
        for i, info in enumerate(seen.values(), 1):
            link = UnifiedDataAgent._source_file_download_link(
                info["filename"],
                None,  # omit page from Sources label and link
                document_id=info.get("document_id"),
                display_label=str(info.get("title") or ""),
                venue=str(info.get("venue") or ""),
            )
            lines.append(f"  {i}. {link}")
        return "\n".join(lines)

    @staticmethod
    def _short_caption(text: str, max_chars: int = 220) -> str:
        """Normalize and truncate long figure captions for UI readability."""
        if not text:
            return ""
        import re
        cleaned = re.sub(r"\s+", " ", str(text)).strip()
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[: max_chars - 1].rstrip() + "..."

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

    # Longest-first Korean case particles / postpositions (조사).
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

    def _score_publication_doc_for_sources(
        self,
        doc: Any,
        *,
        query: str,
        answer: str = "",
    ) -> int:
        """Higher score = more relevant for the Sources appendix ordering."""
        import re

        src_name = os.path.basename(getattr(doc, "metadata", {}).get("source", "") or "")
        if not src_name:
            return 0
        text = (getattr(doc, "page_content", "") or "").lower()
        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        answer_norm = re.sub(r"[^a-z0-9]+", "", (answer or "").lower())
        src_norm = re.sub(r"[^a-z0-9]+", "", src_name.lower())

        score = 0
        if src_name in (answer or "") or src_norm in answer_norm:
            score += 100
        elif UnifiedDataAgent._source_mentioned_in_prose(src_name, prose):
            score += 80

        # Prefer distinctive query terms (e.g. "airo", "수수료") over filler ("about", "solution").
        query_terms = UnifiedDataAgent._source_rank_query_terms(query)
        for t in query_terms:
            if t and t in text:
                score += 8
            if t and t in src_norm:
                score += 4

        title = str(
            getattr(doc, "metadata", {}).get("title")
            or getattr(doc, "metadata", {}).get("source_label")
            or ""
        ).lower()
        for t in query_terms:
            if t and t in title:
                score += 6

        stop = UnifiedDataAgent._publication_source_rank_stopwords()
        for low in UnifiedDataAgent._iter_lexical_terms(prose):
            if low in stop:
                continue
            if low in text:
                score += 3
            if low in src_norm or low in title:
                score += 2

        return score

    @staticmethod
    def _doc_matches_source_rank_terms(doc: Any, terms: set) -> bool:
        if not terms:
            return True
        meta = getattr(doc, "metadata", {}) or {}
        text = (getattr(doc, "page_content", "") or "").lower()
        src = os.path.basename(str(meta.get("source") or "")).lower()
        title = str(meta.get("title") or meta.get("source_label") or "").lower()
        blob = f"{text}\n{src}\n{title}"
        return any(t.lower() in blob if t.isascii() else t in f"{text}\n{src}\n{title}" for t in terms)

    @staticmethod
    def _unique_docs_in_order(docs: list, *, limit: int) -> list:
        """Preserve retrieval order while de-duplicating by source basename."""
        out: list = []
        seen: set = set()
        for doc in docs:
            src_name = os.path.basename(getattr(doc, "metadata", {}).get("source", "") or "")
            if not src_name or src_name in seen:
                continue
            seen.add(src_name)
            out.append(doc)
            if len(out) >= limit:
                break
        return out

    def _rank_publication_docs_for_sources(
        self,
        query: str,
        answer: str,
        docs: list,
        *,
        max_sources: int = 8,
    ) -> list:
        """Return unique source docs ordered by descending relevance to query/answer.

        Weak keyword-only matches (e.g. HR policies sharing the word \"solution\") are
        dropped when stronger distinctive-term hits exist. For Korean/Chinese queries
        against an English corpus, lexical overlap may be zero — fall back to retrieval order.
        """
        if not docs:
            return []
        distinctive = UnifiedDataAgent._source_rank_query_terms(query)
        any_distinctive_hit = (not distinctive) or any(
            UnifiedDataAgent._doc_matches_source_rank_terms(doc, distinctive) for doc in docs
        )
        by_source: Dict[str, Tuple[int, Any]] = {}
        for doc in docs:
            src_name = os.path.basename(getattr(doc, "metadata", {}).get("source", "") or "")
            if not src_name:
                continue
            score = self._score_publication_doc_for_sources(doc, query=query, answer=answer)
            # Require distinctive-term overlap only when at least one retrieved doc matches
            # (skip the gate for cross-lingual KO/ZH query → EN corpus).
            if (
                distinctive
                and any_distinctive_hit
                and score < 80
                and not UnifiedDataAgent._doc_matches_source_rank_terms(doc, distinctive)
            ):
                continue
            cur = by_source.get(src_name)
            if cur is None or score > cur[0]:
                by_source[src_name] = (score, doc)
        ranked = sorted(by_source.values(), key=lambda item: item[0], reverse=True)
        comparative = self._is_comparative_query(query)

        def _finalize(selected: list) -> list:
            filtered = UnifiedDataAgent._filter_docs_referenced_in_answer(
                selected,
                answer,
                comparative=comparative,
            )
            # If the answer names specific docs, never fall back to unreferenced retrieval hits.
            if filtered:
                return filtered[:max_sources]
            if answer and not comparative and selected:
                return []
            return selected[:max_sources]

        if not ranked:
            return _finalize(UnifiedDataAgent._unique_docs_in_order(docs, limit=min(3, max_sources)))

        top_score = ranked[0][0]
        if top_score <= 0:
            # No lexical signal (common for KO/ZH questions over EN PDFs).
            return _finalize(UnifiedDataAgent._unique_docs_in_order(docs, limit=min(3, max_sources)))

        # Keep only docs close to the best hit (relative + absolute floor).
        floor = max(8 if top_score >= 8 else 1, int(top_score * 0.5))
        selected = [doc for score, doc in ranked if score >= floor][:max_sources]
        return _finalize(selected)

    def _format_publication_sources_appendix(
        self,
        query: str,
        answer: str,
        docs: list,
        *,
        max_sources: int = 8,
    ) -> str:
        ranked = self._rank_publication_docs_for_sources(
            query,
            answer,
            docs,
            max_sources=max_sources,
        )
        ranked = UnifiedDataAgent._filter_docs_referenced_in_answer(
            ranked,
            answer,
            comparative=self._is_comparative_query(query),
        )
        sources = UnifiedDataAgent._format_sources_compact(ranked, answer=answer)
        if not sources:
            return ""
        return f"📚 **Sources:**\n{sources}"

    def _select_cited_docs_from_answer(
        self,
        answer: str,
        included_docs: list,
        *,
        mode: str = "doc",
        query: str = "",
        strict: bool = False,
    ) -> list:
        """Shared citation matcher."""
        import re
        if mode == "publication":
            if not included_docs:
                return []

            ranked = self._rank_publication_docs_for_sources(
                query,
                answer,
                included_docs,
                max_sources=8,
            )
            if not ranked:
                return included_docs[:1]

            explicit = [
                doc
                for doc in ranked
                if self._score_publication_doc_for_sources(doc, query=query, answer=answer) >= 100
            ]
            if explicit:
                return explicit[:8]

            if strict:
                prose = UnifiedDataAgent._answer_body_before_sources(answer)
                matched: List[Any] = []
                seen_src: set[str] = set()
                for doc in ranked:
                    src_name = os.path.basename(doc.metadata.get("source", "") or "")
                    if not src_name or src_name in seen_src:
                        continue
                    if UnifiedDataAgent._source_mentioned_in_prose(src_name, prose):
                        seen_src.add(src_name)
                        matched.append(doc)
                if matched:
                    return matched[:8]
                if self._is_comparative_query(query):
                    return ranked[:8]
                return []

            # Legacy path for inner publication synthesis: one best-matching source.
            return [ranked[0]]
        def _norm_name(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", (s or "").lower())

        q_lower = (query or "").lower()
        exhaustive_list_mode = (
            "list all documents associated with" in q_lower
            or "list all documents where" in q_lower
        )
        max_sources = 8 if not exhaustive_list_mode else 40

        # Keep explicit match extraction for robust citation when filenames are mentioned.
        answer_norm = _norm_name(answer)
        answer_rec_ids = {r.upper() for r in re.findall(r"REC-\d{5,}", answer, re.IGNORECASE)}

        # High-signal query terms used for ranking fallback citations.
        stop = {
            "the", "and", "for", "with", "from", "that", "this", "what", "where", "which",
            "software", "document", "documents", "include", "should", "must", "does", "how",
        }
        query_terms = {
            t for t in re.findall(r"[a-z0-9\-]{3,}", q_lower)
            if t not in stop
        }

        title_cues = []
        if "cybersecurity management plan" in q_lower:
            title_cues.append("cybersecuritymanagementplan")
        if "post-market monitoring and response plan" in q_lower:
            title_cues.append("cybersecuritypostmarketmonitoringandresponseplan")
        if "software bill of materials" in q_lower or "(sbom)" in q_lower or "sbom" in q_lower:
            title_cues.append("softwarebillofmaterials")
        if "soup vulnerability assessment report" in q_lower:
            title_cues.append("soupvulnerabilityassessmentreport")

        by_source = {}
        for d in included_docs:
            src_name = os.path.basename(d.metadata.get("source", ""))
            if not src_name:
                continue
            src_norm = _norm_name(src_name)
            text_low = (d.page_content or "").lower()
            rec_m = re.search(r"REC-\d{5,}", src_name, re.IGNORECASE)
            rec_id = rec_m.group(0).upper() if rec_m else None

            explicit = (
                src_name in answer
                or src_norm in answer_norm
                or (rec_id is not None and rec_id in answer_rec_ids)
            )

            score = 0
            if explicit:
                score += 100

            if query_terms:
                score += min(sum(1 for t in query_terms if t in text_low), 20)
                score += min(sum(2 for t in query_terms if t in src_norm), 12)

            # For FDA/guidance-style prompts, prefer guidance documents over unrelated studies.
            if ("fda" in q_lower or "guidance" in q_lower) and (
                "guidance" in src_name.lower() or "fda" in src_name.lower()
            ):
                score += 12

            if any(c in src_norm for c in title_cues):
                score += 20

            cur = by_source.get(src_name)
            if cur is None or score > cur[0]:
                by_source[src_name] = (score, d)

        if not by_source:
            return included_docs[:1]

        ranked = sorted(by_source.values(), key=lambda x: x[0], reverse=True)
        explicit_docs = [doc for score, doc in ranked if score >= 100]
        if explicit_docs:
            return explicit_docs[:max_sources]

        # Avoid citation floods when answer does not explicitly mention files.
        # Keep top ranked sources with a small relevance floor.
        filtered = [doc for score, doc in ranked if score >= 4]
        if filtered:
            return filtered[:max_sources]

        return [ranked[0][1]]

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

    @staticmethod
    def _extract_candidate_sources_from_corpus_observation(observation: str) -> str:
        """Return formatted source lines from a chroma_corpus_search tool observation."""
        text = str(observation or "")
        m = re.search(
            r"CANDIDATE_SOURCES_START\s*(.*?)\s*CANDIDATE_SOURCES_END",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not m:
            return ""
        return m.group(1).strip()

    def _appendix_from_candidate_sources(
        self,
        candidate_sources: str,
        *,
        query: str,
        answer: str,
        comparative: bool,
        prefer_all_candidates: bool = False,
        included_docs: Optional[list] = None,
        max_sources: int = 8,
    ) -> str:
        """Build a Sources appendix from chroma_corpus_search candidate source lines."""
        if included_docs:
            ranked = self._rank_publication_docs_for_sources(
                query,
                answer,
                included_docs,
                max_sources=max_sources,
            )
            ranked = UnifiedDataAgent._filter_docs_referenced_in_answer(
                ranked,
                answer,
                comparative=comparative,
            )
            if ranked:
                return self._format_publication_sources_appendix(
                    query,
                    answer,
                    ranked,
                    max_sources=max_sources,
                )

        block = (candidate_sources or "").strip()
        if not block:
            return ""
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            return ""

        prose = UnifiedDataAgent._answer_body_before_sources(answer)
        distinctive = UnifiedDataAgent._source_rank_query_terms(query)
        scored_lines: List[Tuple[int, str]] = []
        for line in lines:
            fn = UnifiedDataAgent._filename_from_source_line(line)
            score = 0
            if fn and UnifiedDataAgent._source_mentioned_in_prose(fn, prose):
                score += 100
            else:
                # Match display title in the source line against answer prose
                # e.g. "Hr: Anti-Corruption Policy" ↔ answer cites that policy.
                label = re.sub(r"^\s*\d+\.\s*", "", line)
                label = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", label)
                label = re.sub(r"\s*\(Page[^)]*\)\s*", "", label, flags=re.I).strip()
                if label and len(UnifiedDataAgent._norm_cite_key(label)) >= 10:
                    if UnifiedDataAgent._norm_cite_key(label) in UnifiedDataAgent._norm_cite_key(prose):
                        score += 100
                    elif label.lower() in prose.lower():
                        score += 100
                if score < 100 and (fn or line):
                    hay = f"{(fn or '')}\n{line}"
                    hay_l = hay.lower()
                    for t in distinctive:
                        if not t:
                            continue
                        if t.isascii() and t in hay_l:
                            score += 8
                        elif not t.isascii() and t in hay:
                            score += 8
            scored_lines.append((score, line))

        scored_lines.sort(key=lambda item: item[0], reverse=True)
        mentioned = [line for score, line in scored_lines if score >= 80][:max_sources]
        chosen = mentioned[:max_sources]
        if not chosen and comparative:
            term_hits = [line for score, line in scored_lines if 0 < score < 80]
            if term_hits:
                top = next((score for score, _ in scored_lines if 0 < score < 80), 0)
                floor = max(8 if top >= 8 else 1, int(top * 0.5)) if top else 1
                chosen = [
                    line for score, line in scored_lines if 0 < score < 80 and score >= floor
                ][:max_sources]
        if not chosen and (comparative or prefer_all_candidates):
            chosen = [line for _, line in scored_lines][: min(3, max_sources)]
        if not chosen:
            return ""

        return "📚 **Sources:**\n" + "\n".join(chosen)

    def _build_publication_appendix(
        self,
        query: str,
        answer: str,
        *,
        chroma_filter: Optional[dict] = None,
        corpus_observations: Optional[List[str]] = None,
    ) -> str:
        """
        Build canonical publication appendix (sources only; no figure/table images).
        """
        comparative = self._is_comparative_query(query)
        candidate_sources = ""
        for obs in reversed(corpus_observations or []):
            candidate_sources = self._extract_candidate_sources_from_corpus_observation(obs)
            if candidate_sources:
                break
        prefer_tool_candidates = bool(corpus_observations) and comparative

        if not self.vector_store:
            return self._appendix_from_candidate_sources(
                candidate_sources,
                query=query,
                answer=answer,
                comparative=comparative,
                prefer_all_candidates=prefer_tool_candidates,
            )

        try:
            docs = self._retrieve_candidates(
                query,
                mode="publication",
                chroma_filter=self._publication_filter_for_request(chroma_filter),
            )
            docs = self._apply_poster_guard(query, docs)
            if not docs:
                return self._appendix_from_candidate_sources(
                    candidate_sources,
                    query=query,
                    answer=answer,
                    comparative=comparative,
                    prefer_all_candidates=prefer_tool_candidates,
                )

            _, included_docs = self._build_context(query, docs, mode="publication", state={})
            if not included_docs:
                return self._appendix_from_candidate_sources(
                    candidate_sources,
                    query=query,
                    answer=answer,
                    comparative=comparative,
                    prefer_all_candidates=prefer_tool_candidates,
                )

            cited_docs = self._select_cited_docs_from_answer(
                answer,
                included_docs,
                mode="publication",
                query=query,
                strict=True,
            )
            if not cited_docs and comparative:
                cited_docs = self._select_cited_docs_from_answer(
                    answer,
                    included_docs,
                    mode="publication",
                    query=query,
                    strict=False,
                )
            if not cited_docs:
                return self._appendix_from_candidate_sources(
                    candidate_sources,
                    query=query,
                    answer=answer,
                    comparative=comparative,
                    prefer_all_candidates=prefer_tool_candidates,
                    included_docs=included_docs,
                )

            cited_docs = self._rank_publication_docs_for_sources(
                query,
                answer,
                cited_docs,
                max_sources=8,
            )
            sources = UnifiedDataAgent._format_sources_compact(cited_docs, answer=answer)
            if sources:
                return "📚 **Sources:**\n" + sources
            return self._appendix_from_candidate_sources(
                candidate_sources,
                query=query,
                answer=answer,
                comparative=comparative,
                prefer_all_candidates=prefer_tool_candidates,
                included_docs=included_docs,
            )
        except Exception:
            return self._appendix_from_candidate_sources(
                candidate_sources,
                query=query,
                answer=answer,
                comparative=comparative,
                prefer_all_candidates=prefer_tool_candidates,
            )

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
        from corpus_acl import CorpusAcl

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

    # ------------------------------------------------------------------
    # Async variants — non-blocking for FastAPI event loop
    # ------------------------------------------------------------------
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
        from chat_attachments import truncate_attachment_block_for_direct_llm
        from chart_spec import (
            format_answer_from_chart,
            format_answer_from_charts,
            is_chart_intent,
        )
        from compute_chart import compute_attachment_charts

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
                from corpus_acl import sql_acl_clause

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
            from chart_spec import format_tool_observation, infer_chart_type_hint
            from compute_chart import compute_chart as _compute_chart

            q = (query or question_snapshot or "").strip()
            # Tool input is often a short instruction; keep full user message for extraction.
            msg = question_snapshot if len(question_snapshot) >= len(q) else q
            if question_snapshot and q and q not in question_snapshot and len(question_snapshot) > 80:
                msg = f"{q}\n\n{question_snapshot}"
            hint = infer_chart_type_hint(q) or infer_chart_type_hint(msg)
            from compute_chart import looks_like_inline_chart_data, looks_like_catalog_chart_request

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
        from corpus_acl import CorpusAcl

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
            from chat_attachments import merge_question_with_attachments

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

