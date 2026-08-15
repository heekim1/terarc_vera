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
from usage.token_usage import TokenUsageTracker
from chat.agent_common import (
    CHAT_HISTORY_MAX_BLOCK_CHARS,
    VectorIndexNotBuiltError,
    _APP_DIR,
    _UNIFIED_TOOL_AGENT_SYSTEM,
    _env_bool,
    _env_int,
    _llm_tool_call_input_text,
    _llm_tool_debug_stdout,
)
from chat.agent_sql import AgentSqlMixin
from chat.agent_retrieval import AgentRetrievalMixin
from chat.agent_sources import AgentSourcesMixin
from chat.agent_tools import AgentToolsMixin


class UnifiedDataAgent(AgentSqlMixin, AgentRetrievalMixin, AgentSourcesMixin, AgentToolsMixin):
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

    def reload_corpus_runtime(self) -> None:
        """Rebuild catalog.sqlite and refresh SQL + Chroma caches after corpus ingest."""
        import os

        from catalog.catalog_sqlite import (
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



# Mixin methods still refer to UnifiedDataAgent; bind after the composed class exists.
from chat import agent_retrieval as _agent_retrieval
from chat import agent_sources as _agent_sources
from chat import agent_sql as _agent_sql
from chat import agent_tools as _agent_tools

_agent_sql.UnifiedDataAgent = UnifiedDataAgent
_agent_retrieval.UnifiedDataAgent = UnifiedDataAgent
_agent_sources.UnifiedDataAgent = UnifiedDataAgent
_agent_tools.UnifiedDataAgent = UnifiedDataAgent
