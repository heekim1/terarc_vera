"""
FastAPI server for the Agentic AI backend.
Exposes endpoints for publication-focused queries.
"""

import asyncio
import copy
import hashlib
import html
import json
import logging
import os
import re
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# Load environment
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env", override=True)
load_dotenv(BASE_DIR / ".env", override=True)       # ./agentic_ai/.env

# -----------------------------------------------------------------------------
# Third-party imports
# -----------------------------------------------------------------------------
from fastapi import Depends, FastAPI, HTTPException, UploadFile, File, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_chroma import Chroma
from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache

from admin.admin_routes import router as admin_router
from admin.admin_ingest_routes import router as admin_ingest_router
from corpus.corpus_reload import ensure_corpus_fresh, register_corpus_reload_hook, sync_corpus_stamp_seen
from auth.auth_routes import router as auth_router
from auth.auth_service import log_request_usage, persist_token_billing, resolve_user_id_optional, startup_auth
from agent import UnifiedDataAgent, VectorIndexNotBuiltError
from llm_models import default_model_id, max_tokens_for_model, models_for_api
from model_registry import (
    CHAT_MODEL_TO_STACK,
    STACK_BY_ID,
    chroma_index_ready,
    chroma_persist_directory,
    default_stack_id,
    normalize_embedding_profile,
    resolve_stack,
    stacks_for_api,
)
from catalog.catalog_sqlite import (
    catalog_resources_breakdown,
    catalog_sqlite_path,
    sql_custom_table_info,
    sqlite_uri_from_path,
)
from agent_middleware_guardrails import evaluate_input_guard
from chat.chat_attachments import (
    build_attachment_context,
    is_attachment_direct_query,
    merge_question_with_attachments,
    user_message_for_storage,
)
from usage.token_usage import TokenUsageTracker

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("vera.server")

# Anthropic HTTPS calls (e.g. POST https://api.anthropic.com/v1/messages):
# - ANTHROPIC_LOG=debug in agentic_ai/.env — official SDK logging of request/response details
#   (set before process start; restart container after changing). Levels: debug, info, warn, off.
# - LOG_HTTPX_DEBUG=1 — extra httpx/httpcore DEBUG lines (method/URL; body detail varies).
# Dev only: debug logs may include prompts and auth headers.
_alog = (os.getenv("ANTHROPIC_LOG") or "").strip().lower()
if _alog == "debug":
    logging.getLogger("anthropic").setLevel(logging.DEBUG)
elif _alog == "info":
    logging.getLogger("anthropic").setLevel(logging.INFO)
if (os.getenv("LOG_HTTPX_DEBUG") or "").strip().lower() in ("1", "true", "yes", "on"):
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    logging.getLogger("httpcore").setLevel(logging.DEBUG)

# ---------------------------------------------------------------------------
# Semantic Cache — identical prompts return instantly (0 ms, $0)
# ---------------------------------------------------------------------------
_cache_path = os.path.join(os.path.dirname(__file__), ".langchain_cache.db")
set_llm_cache(SQLiteCache(database_path=_cache_path))
logger.info("LLM cache enabled at %s", _cache_path)

# -----------------------------------------------------------------------------
# Runtime config
# -----------------------------------------------------------------------------
MAX_CONCURRENT_QUERIES = int(os.getenv("MAX_CONCURRENT_QUERIES", "6"))
MAX_CONCURRENT_INGEST = int(os.getenv("MAX_CONCURRENT_INGEST", "1"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
CHAT_HISTORY_MAX_USER_TURNS = int(os.getenv("CHAT_HISTORY_MAX_USER_TURNS", "8"))
CHAT_HISTORY_MAX_CHARS = int(os.getenv("CHAT_HISTORY_MAX_CHARS", "20000"))
CHAT_HISTORY_PER_MESSAGE = int(os.getenv("CHAT_HISTORY_PER_MESSAGE", "6000"))
# SSE comment pings while the agent runs (prevents proxy/browser idle timeouts on long sql_query paths).
SSE_KEEPALIVE_SECONDS = max(5, int(os.getenv("SSE_KEEPALIVE_SECONDS", "15")))
STARTUP_INGEST = os.getenv("STARTUP_INGEST", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# When STARTUP_INGEST is on, run ingest.py-equivalent for these profiles (default: all).
STARTUP_INGEST_PROFILES = (os.getenv("STARTUP_INGEST_PROFILES") or "all").strip() or "all"

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Terarc Vera API",
    description="Terarc Vera enterprise intelligence API",
    version="1.0.0",
)

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(admin_ingest_router)


def _authenticated_user_id(
    request: Request,
    user_id: Optional[str] = Query(None, min_length=1),
) -> str:
    uid = resolve_user_id_optional(request, user_id)
    log_request_usage(request, uid)
    return uid


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths that read Chroma / catalog — refresh stale in-memory clients without process restart.
_CORPUS_FRESH_PREFIXES = (
    "/query",
    "/publication/",
    "/chat-rooms/",
    "/catalog/",
    "/source-file",
    "/admin/api/ingest/",
)


@app.middleware("http")
async def _corpus_fresh_middleware(request: Request, call_next):
    path = request.url.path or ""
    if any(path == p or path.startswith(p) for p in _CORPUS_FRESH_PREFIXES):
        try:
            if ensure_corpus_fresh():
                logger.info("Corpus runtime reloaded for %s %s", request.method, path)
        except Exception as exc:
            logger.warning("ensure_corpus_fresh failed for %s: %s", path, exc)
    return await call_next(request)


_APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_resources_root() -> str:
    from corpus.resources_layout import resolve_resources_root

    resolved = resolve_resources_root()
    if resolved:
        return resolved
    return os.path.join(_APP_DIR, "resources")


_RESOURCES_ROOT = _resolve_resources_root()
_CHAT_ROOMS_ROOT = os.path.join(_APP_DIR, "chat_rooms")


def _resource_type_roots() -> List[Tuple[str, str]]:
    """(resource_type, abs_root) for CORPUS_BUILTIN_RESOURCE_TYPES + custom dirs on disk.

    Built lazily so env / newly created admin types are visible without restart.
    """
    from corpus.resources_layout import list_all_resource_types

    return [
        (rt, os.path.join(_RESOURCES_ROOT, rt))
        for rt in list_all_resource_types(_RESOURCES_ROOT)
    ]


def _resource_media_input_dirs() -> List[str]:
    """{type}/{category}/pdf, …/png, and …/doc input folders for source-file lookup."""
    dirs: List[str] = []
    for _rtype, type_root in _resource_type_roots():
        if not os.path.isdir(type_root):
            continue
        for cat in sorted(os.listdir(type_root)):
            if cat.startswith("."):
                continue
            cat_path = os.path.join(type_root, cat)
            if not os.path.isdir(cat_path):
                continue
            for sub in ("pdf", "png", "doc"):
                media_dir = os.path.join(cat_path, sub)
                if os.path.isdir(media_dir):
                    dirs.append(media_dir)
    return dirs


def _resolve_app_source_path(app_path: str) -> Optional[str]:
    """
    Map catalog/Chroma source_path (often /app/...) to a readable file on this host.

    Supports:
    - current ``resources/{Type}/{category}/{pdf|png|doc}/…``
    - legacy flat ``/app/{Type|Types}/{pdf|png|doc}/basename`` for any resource type
    """
    raw = (app_path or "").strip()
    if not raw:
        return None

    def _try(path: str) -> Optional[str]:
        if path and os.path.isfile(path):
            return path
        return None

    hit = _try(raw)
    if hit:
        return hit

    if raw.startswith("/app/"):
        rel = raw[len("/app/") :].lstrip("/")
        hit = _try(os.path.join(_APP_DIR, rel))
        if hit:
            return hit
        if rel.startswith("resources/"):
            hit = _try(os.path.join(_RESOURCES_ROOT, rel[len("resources/") :]))
            if hit:
                return hit

    basename = os.path.basename(raw)
    if not basename:
        return None

    # Legacy flat paths: /app/{Type|Types}/{pdf|png|doc}/basename (any resource type name).
    # Current layout is resources/{Type}/{category}/{pdf|png|doc}/ and is handled above.
    if raw.startswith("/app/"):
        rel = raw[len("/app/") :].lstrip("/")
        legacy_flat = re.fullmatch(
            r"([A-Za-z][A-Za-z0-9_-]*)/(pdf|png|doc)/([^/]+)",
            rel,
            flags=re.IGNORECASE,
        )
        if legacy_flat and legacy_flat.group(3) == basename:
            sub = legacy_flat.group(2).lower()
            for media_dir in _resource_media_input_dirs():
                if media_dir.rstrip("/").endswith(f"/{sub}"):
                    hit = _try(os.path.join(media_dir, basename))
                    if hit:
                        return hit

    for root in _resource_media_input_dirs():
        hit = _try(os.path.join(root, basename))
        if hit:
            return hit
    for _fname, fpath in _iter_media_dir_files(_RESOURCES_ROOT):
        if _fname == basename:
            return fpath
    return None


def _catalog_source_path_by_document_id(document_id: str) -> Optional[str]:
    doc_id = (document_id or "").strip()
    if not doc_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", doc_id):
        return None
    try:
        import sqlite3

        from catalog.catalog_sqlite import catalog_sqlite_path

        db_path = catalog_sqlite_path()
        if not db_path or not os.path.isfile(db_path):
            return None
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT source_path FROM catalog_documents WHERE document_id = ? LIMIT 1",
                (doc_id,),
            ).fetchone()
        if not row or not row[0]:
            return None
        return _resolve_app_source_path(str(row[0]))
    except Exception:
        logger.debug("catalog document_id lookup failed for %s", doc_id, exc_info=True)
        return None


def _strip_catalog_list_display_suffix(label: str) -> str:
    """Remove trailing ``(2024, ASCO, poster)`` metadata from catalog list link text."""
    s = (label or "").strip()
    while True:
        m = re.search(r"\s*\([^()]*\)\s*$", s)
        if not m:
            break
        s = s[: m.start()].strip()
    return s


def _catalog_source_path_by_label(label: str) -> Optional[str]:
    """
    Resolve a human catalog label (source/title column) or document_id to a file path.
    Used when chat cites display names instead of PDF basenames.
    """
    norm = _strip_catalog_list_display_suffix((label or "").strip())
    if not norm:
        return None
    try:
        import sqlite3

        from catalog.catalog_sqlite import catalog_sqlite_path

        db_path = catalog_sqlite_path()
        if not db_path or not os.path.isfile(db_path):
            return None
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                """
                SELECT source_path FROM catalog_documents
                WHERE lower(trim(source)) = lower(trim(?))
                   OR lower(trim(title)) = lower(trim(?))
                   OR document_id = ?
                LIMIT 1
                """,
                (norm, norm, norm),
            ).fetchone()
            if row and row[0]:
                resolved = _resolve_app_source_path(str(row[0]))
                if resolved:
                    return resolved

            rows = conn.execute(
                "SELECT source_path, source, title, document_id FROM catalog_documents"
            ).fetchall()

        def _label_tokens(s: str) -> set:
            s2 = unicodedata.normalize("NFKD", (s or "")).lower()
            s2 = re.sub(r"[^a-z0-9\s]+", " ", s2)
            return set(re.findall(r"[a-z0-9]{3,}", s2))

        req_tokens = _label_tokens(norm)
        if not req_tokens:
            return None
        best_score = 0
        best_path: Optional[str] = None
        for raw_path, src, title, doc_id in rows:
            for field in (src, title, doc_id):
                if not field:
                    continue
                field_s = str(field).strip()
                if field_s.lower() == norm.lower():
                    score = 100
                else:
                    overlap = len(req_tokens & _label_tokens(field_s))
                    if overlap < 2:
                        continue
                    score = 50 + overlap
                if score > best_score and raw_path:
                    resolved = _resolve_app_source_path(str(raw_path))
                    if resolved:
                        best_score = score
                        best_path = resolved
                    break
        return best_path
    except Exception:
        logger.debug("catalog label lookup failed for %s", label, exc_info=True)
        return None


def _catalog_paths_for_basename(basename: str) -> List[str]:
    """Resolve ingest paths from catalog_documents when flat media-dir lookup fails."""
    paths: List[str] = []
    try:
        import sqlite3

        from catalog.catalog_sqlite import catalog_sqlite_path

        db_path = catalog_sqlite_path()
        if not db_path or not os.path.isfile(db_path):
            return paths
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT source_path FROM catalog_documents WHERE source_path LIKE ?",
                (f"%/{basename}",),
            ).fetchall()
        for (raw,) in rows:
            if not raw or os.path.basename(str(raw)) != basename:
                continue
            resolved = _resolve_app_source_path(str(raw))
            if resolved and resolved not in paths:
                paths.append(resolved)
    except Exception:
        logger.debug("catalog source_path lookup failed for %s", basename, exc_info=True)
    return paths


def _iter_media_dir_files(root: str):
    """Yield (score_hint, filename, absolute_path) under a media input directory."""
    if not os.path.isdir(root):
        return
    try:
        names = os.listdir(root)
    except OSError:
        return
    for fname in names:
        fpath = os.path.join(root, fname)
        if os.path.isfile(fpath):
            yield fname, fpath
            continue
        if fname in ("out", ".git"):
            continue
        sub = os.path.join(root, fname)
        if not os.path.isdir(sub):
            continue
        try:
            for nested in os.listdir(sub):
                npath = os.path.join(sub, nested)
                if os.path.isfile(npath):
                    yield nested, npath
        except OSError:
            continue


os.makedirs(_RESOURCES_ROOT, exist_ok=True)
os.makedirs(_CHAT_ROOMS_ROOT, exist_ok=True)
if os.path.isdir(_RESOURCES_ROOT):
    app.mount(
        "/resource-assets",
        StaticFiles(directory=_RESOURCES_ROOT, follow_symlink=True),
        name="resource-assets",
    )

# ---------------------------------------------------------------------------
# Singleton agent (initialized on startup)
# ---------------------------------------------------------------------------
agent: Optional[UnifiedDataAgent] = None


def _q_preview(q: str, max_len: int = 140) -> str:
    text = (q or "").replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _postprocess_chat_answer(answer: str) -> str:
    """Ensure Sources blocks use download links (safe if agent already post-processed)."""
    if not answer:
        return answer
    from agent import UnifiedDataAgent

    out = UnifiedDataAgent._linkify_llm_sources_block(answer)
    out = UnifiedDataAgent._split_glued_pdf_citation_tails(out)
    out = UnifiedDataAgent._fix_broken_sources_headers(out)
    if not UnifiedDataAgent._has_canonical_sources_appendix(out):
        out = UnifiedDataAgent._strip_unrelated_sources_block(out)
    out = UnifiedDataAgent._ensure_single_sources_appendix(out)
    return UnifiedDataAgent._strip_publication_figures_block(out)


def _a_preview(a: str, max_len: int = 1200) -> str:
    text = (a or "").strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "\n... [truncated]"


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
# Single query path: catalog SQL + corpus retrieval (formerly "combined").
# Request bodies may still send legacy mode=publication|auto; they are ignored.
QUERY_MODE = "combined"


def _resolve_stack_for_request(
    *,
    request_id: str,
    stack_id: Optional[str],
    model: Optional[str],
    embedding_profile: Optional[str],
) -> Any:
    """
    Resolve stack for a user query and fail loudly on unknown selections.
    Avoids silent fallback to default Claude stack when UI sends an unknown id.
    """
    sid = (stack_id or "").strip()
    mid = (model or "").strip()
    if sid and sid not in STACK_BY_ID:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown stack_id '{sid}'. Available stack ids: "
                f"{', '.join(sorted(STACK_BY_ID.keys()))}"
            ),
        )
    if mid and mid not in CHAT_MODEL_TO_STACK:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model '{mid}'. Use a valid stack_id from /models or one of: "
                f"{', '.join(sorted(CHAT_MODEL_TO_STACK.keys()))}"
            ),
        )
    stack = resolve_stack(sid or None, model=mid or None, embedding_profile=embedding_profile)
    logger.info(
        "[%s] model selection requested stack_id=%s model=%s embedding_profile=%s -> "
        "resolved stack=%s provider=%s chat_model=%s embed=%s",
        request_id,
        sid or "-",
        mid or "-",
        embedding_profile or "-",
        stack.id,
        stack.provider,
        stack.chat_model,
        stack.embedding_profile,
    )
    return stack


class QueryRequest(BaseModel):
    question: str
    model: Optional[str] = None  # legacy chat model id
    stack_id: Optional[str] = None
    embedding_profile: Optional[str] = None
    locale: Optional[str] = None  # en | ko | zh — answer language preference
    # Legacy clients may still send mode; ignored (always combined).
    mode: Optional[str] = None


class TokenUsageInfo(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    query_tokens: int = 0
    answer_tokens: int = 0
    llm_calls: int = 0


class QueryResponse(BaseModel):
    answer: str
    mode: str
    question: str
    model: Optional[str] = None
    stack_id: Optional[str] = None
    embedding_profile: Optional[str] = None
    messages: Optional[List[Dict[str, str]]] = None
    token_usage: Optional[TokenUsageInfo] = None
    user_message_id: Optional[str] = None
    assistant_message_id: Optional[str] = None


def _token_usage_info(raw: Optional[Dict[str, Any]]) -> Optional[TokenUsageInfo]:
    if not raw:
        return None
    return TokenUsageInfo(
        input_tokens=int(raw.get("input_tokens") or 0),
        output_tokens=int(raw.get("output_tokens") or 0),
        total_tokens=int(raw.get("total_tokens") or 0),
        query_tokens=int(raw.get("query_tokens") or 0),
        answer_tokens=int(raw.get("answer_tokens") or 0),
        llm_calls=int(raw.get("llm_calls") or 0),
    )


def _usage_for_text(question: str, answer: str) -> TokenUsageInfo:
    tracker = TokenUsageTracker()
    tracker.record_query_answer(question, answer)
    return _token_usage_info(tracker.to_dict()) or TokenUsageInfo()


def _persist_query_usage(
    user_id: str,
    token_usage: Optional[TokenUsageInfo],
    *,
    endpoint: str,
    mode: Optional[str] = None,
    model: Optional[str] = None,
    stack_id: Optional[str] = None,
    source_key: Optional[str] = None,
    created_at: Optional[str] = None,
) -> None:
    if not token_usage:
        return
    persist_token_billing(
        user_id,
        token_usage.model_dump(),
        model=model,
        stack_id=stack_id,
        endpoint=endpoint,
        mode=mode,
        source_key=source_key,
        created_at=created_at,
    )


class ModelStackInfo(BaseModel):
    id: str
    label: str
    group: str
    provider: str
    chat_model: str
    embedding_profile: str
    embedding_model: str
    chroma_subdir: str
    description: str
    max_tokens: int
    default: bool = False


class ModelStackGroup(BaseModel):
    id: str
    label: str
    stacks: List[ModelStackInfo]


class EmbeddingProfileInfo(BaseModel):
    id: str
    label: str
    embedding_model: str
    chroma_subdir: str
    index_ready: bool


class LlmModelsResponse(BaseModel):
    stacks: List[ModelStackInfo]
    groups: List[ModelStackGroup]
    default_stack_id: str
    embedding_profiles: List[EmbeddingProfileInfo]
    # Legacy fields
    models: List[Dict[str, Any]] = []
    default_model: str = ""


class UploadResponse(BaseModel):
    message: str
    files_embedded: int
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    sql_connected: bool
    documents_loaded: bool


class CatalogCategoryCount(BaseModel):
    category: str
    count: int


class CatalogResourceTypeSummary(BaseModel):
    total: int = 0
    categories: List[CatalogCategoryCount] = []


class CatalogResourcesResponse(BaseModel):
    """All resource types (built-in + custom admin types) with category counts."""
    resource_types: Dict[str, CatalogResourceTypeSummary] = {}


class ChatRoomCreateRequest(BaseModel):
    topic: str


class ChatRoomAskRequest(BaseModel):
    question: str
    model: Optional[str] = None
    stack_id: Optional[str] = None
    embedding_profile: Optional[str] = None
    locale: Optional[str] = None
    # Legacy clients may still send mode; ignored (always combined).
    mode: Optional[str] = None


class ChatMessageRecord(BaseModel):
    id: str
    role: str
    content: str
    mode: Optional[str] = None
    timestamp: str
    model: Optional[str] = None
    stack_id: Optional[str] = None
    token_usage: Optional[TokenUsageInfo] = None


class ChatRoomSummary(BaseModel):
    id: str
    topic: str
    created_at: str
    updated_at: str
    message_count: int


class ChatRoomDetail(ChatRoomSummary):
    messages: List[ChatMessageRecord]


class ChatRoomDeleteMessagesRequest(BaseModel):
    message_ids: List[str]


class ChatRoomDeleteMessagesResponse(BaseModel):
    status: str
    room_id: str
    removed: int
    message_count: int


def _remove_room_messages(payload: Dict[str, Any], message_ids: List[str]) -> int:
    """Drop messages whose ids are listed; return number removed."""
    drop = {str(mid).strip() for mid in (message_ids or []) if str(mid).strip()}
    if not drop:
        return 0
    messages = payload.get("messages") or []
    if not isinstance(messages, list):
        return 0
    kept = [m for m in messages if isinstance(m, dict) and str(m.get("id") or "") not in drop]
    removed = len(messages) - len(kept)
    payload["messages"] = kept
    return removed


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_room_id(raw_room_id: str) -> str:
    room_id = (raw_room_id or "").strip()
    if not re.match(r"^[a-zA-Z0-9_-]{6,64}$", room_id):
        raise HTTPException(status_code=400, detail="Invalid room ID.")
    return room_id


def _safe_user_id(raw_user_id: str) -> str:
    user_id = (raw_user_id or "").strip().lower()
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")
    if len(user_id) > 256:
        user_id = user_id[:256]
    return user_id


def _user_rooms_root(user_id: str) -> str:
    safe_user = _safe_user_id(user_id)
    digest = hashlib.sha256(safe_user.encode("utf-8")).hexdigest()[:20]
    root = os.path.join(_CHAT_ROOMS_ROOT, f"user-{digest}")
    os.makedirs(root, exist_ok=True)
    return root


def _room_file_path(user_id: str, room_id: str) -> str:
    return os.path.join(_user_rooms_root(user_id), f"{room_id}.json")


def _sanitize_topic(topic: str) -> str:
    text = (topic or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Topic is required.")
    if len(text) > 200:
        text = text[:200].strip()
    return text


def _new_chat_room_payload(topic: str) -> Dict[str, Any]:
    now = _utc_now_iso()
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:24] or "topic"
    room_id = f"{slug}-{uuid.uuid4().hex[:8]}"
    return {
        "id": room_id,
        "topic": topic,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def _read_chat_room(user_id: str, room_id: str) -> Dict[str, Any]:
    safe_id = _safe_room_id(room_id)
    path = _room_file_path(user_id, safe_id)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Chat room not found.")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read chat room: {exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=500, detail="Invalid chat room payload.")
    payload.setdefault("messages", [])
    payload.setdefault("created_at", _utc_now_iso())
    payload.setdefault("updated_at", payload["created_at"])
    payload.setdefault("topic", safe_id)
    payload["id"] = safe_id
    return payload


def _write_chat_room(user_id: str, payload: Dict[str, Any]) -> None:
    room_id = _safe_room_id(str(payload.get("id", "")))
    path = _room_file_path(user_id, room_id)
    payload["updated_at"] = _utc_now_iso()
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to write chat room: {exc}") from exc


def _chat_message_source_key(room_id: str, msg_id: str) -> str:
    return f"chat:{_safe_room_id(room_id)}:{msg_id}"


def _hydrate_assistant_message_metadata(
    msg: Dict[str, Any],
    *,
    room_id: str,
) -> bool:
    """Fill missing model/stack_id/token_usage on assistant messages from billing records."""
    if msg.get("role") != "assistant":
        return False
    msg_id = str(msg.get("id") or "").strip()
    if not msg_id:
        return False
    if msg.get("model") and msg.get("stack_id") and msg.get("token_usage"):
        return False

    from auth.auth_store import get_token_usage_by_source_key

    row = get_token_usage_by_source_key(_chat_message_source_key(room_id, msg_id))
    if not row:
        return False

    changed = False
    if not msg.get("model") and row.get("model"):
        msg["model"] = str(row["model"])
        changed = True
    if not msg.get("stack_id") and row.get("stack_id"):
        msg["stack_id"] = str(row["stack_id"])
        changed = True
    if not msg.get("token_usage"):
        usage = _token_usage_info(row)
        if usage:
            msg["token_usage"] = usage.model_dump()
            changed = True
    return changed


def _hydrate_chat_room_message_metadata(payload: Dict[str, Any]) -> bool:
    room_id = str(payload.get("id") or "")
    if not room_id:
        return False
    changed = False
    for msg in payload.get("messages") or []:
        if isinstance(msg, dict) and _hydrate_assistant_message_metadata(msg, room_id=room_id):
            changed = True
    return changed


def _chat_message_record_from_stored(msg: Dict[str, Any]) -> ChatMessageRecord:
    return ChatMessageRecord(
        id=str(msg.get("id", uuid.uuid4().hex)),
        role=str(msg.get("role", "assistant")),
        content=str(msg.get("content", "")),
        mode=str(msg.get("mode")) if msg.get("mode") is not None else None,
        timestamp=str(msg.get("timestamp", _utc_now_iso())),
        model=str(msg.get("model")) if msg.get("model") else None,
        stack_id=str(msg.get("stack_id")) if msg.get("stack_id") else None,
        token_usage=_token_usage_info(msg.get("token_usage")),
    )


def _chat_room_summary(payload: Dict[str, Any]) -> ChatRoomSummary:
    messages = payload.get("messages", []) or []
    return ChatRoomSummary(
        id=str(payload.get("id", "")),
        topic=str(payload.get("topic", "")),
        created_at=str(payload.get("created_at", "")),
        updated_at=str(payload.get("updated_at", "")),
        message_count=len(messages),
    )


def _list_chat_rooms(user_id: str) -> List[ChatRoomSummary]:
    summaries: List[ChatRoomSummary] = []
    root = _user_rooms_root(user_id)
    try:
        files = sorted(os.listdir(root))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to list chat rooms: {exc}") from exc
    for fname in files:
        if not fname.endswith(".json"):
            continue
        room_id = fname[:-5]
        try:
            payload = _read_chat_room(user_id, room_id)
            summaries.append(_chat_room_summary(payload))
        except HTTPException:
            continue
    summaries.sort(key=lambda r: r.updated_at, reverse=True)
    return summaries


def _room_transcript_text(payload: Dict[str, Any]) -> str:
    from chat.chat_export_render import message_content_to_plain

    topic = str(payload.get("topic", "Untitled Topic"))
    room_id = str(payload.get("id", ""))
    created_at = str(payload.get("created_at", ""))
    updated_at = str(payload.get("updated_at", ""))
    lines = [
        f"Topic: {topic}",
        f"Room ID: {room_id}",
        f"Created: {created_at}",
        f"Updated: {updated_at}",
        "",
        "Transcript",
        "==========",
        "",
    ]
    for msg in payload.get("messages", []) or []:
        role = str(msg.get("role", "assistant")).upper()
        timestamp = str(msg.get("timestamp", ""))
        content = message_content_to_plain(str(msg.get("content", "")))
        lines.append(f"[{timestamp}] {role}")
        lines.append(content)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _room_transcript_html(payload: Dict[str, Any]) -> str:
    from chat.chat_export_render import EXPORT_HTML_STYLES, message_content_to_html

    topic = html.escape(str(payload.get("topic", "Untitled Topic")))
    room_id = html.escape(str(payload.get("id", "")))
    created_at = html.escape(str(payload.get("created_at", "")))
    updated_at = html.escape(str(payload.get("updated_at", "")))
    parts = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Chat Export</title>",
        f"<style>{EXPORT_HTML_STYLES}</style>",
        "</head><body>",
        f"<h1>{topic}</h1>",
        f"<div class='meta'>Room ID: {room_id}</div>",
        f"<div class='meta'>Created: {created_at}</div>",
        f"<div class='meta'>Updated: {updated_at}</div>",
        "<h2>Transcript</h2>",
    ]
    for msg in payload.get("messages", []) or []:
        role = html.escape(str(msg.get("role", "assistant")).upper())
        timestamp = html.escape(str(msg.get("timestamp", "")))
        content = message_content_to_html(str(msg.get("content", "")))
        parts.extend(
            [
                "<div class='msg'>",
                f"<div class='role'>{role}</div>",
                f"<div class='time'>{timestamp}</div>",
                content,
                "</div>",
            ]
        )
    parts.append("</body></html>")
    return "\n".join(parts)


def _export_chat_room_pdf(payload: Dict[str, Any], out_path: str) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    from chat.chat_export_render import (
        _TableBlock,
        _TextBlock,
        build_pdf_table_flowable,
        build_pdf_text_flowables,
        configure_export_pdf_styles,
        split_export_blocks,
    )

    styles = getSampleStyleSheet()
    corpus_text_parts: List[str] = [str(payload.get("topic", ""))]
    for msg in payload.get("messages", []) or []:
        corpus_text_parts.append(str(msg.get("content", "")))
    configure_export_pdf_styles(styles, "\n".join(corpus_text_parts))

    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        leftMargin=48,
        rightMargin=48,
        topMargin=48,
        bottomMargin=48,
    )
    available_width = doc.width
    story: List[Any] = []
    topic = html.escape(str(payload.get("topic", "Untitled Topic")))
    room_id = html.escape(str(payload.get("id", "")))
    created_at = html.escape(str(payload.get("created_at", "")))
    updated_at = html.escape(str(payload.get("updated_at", "")))

    story.append(Paragraph(topic, styles["Title"]))
    story.append(Paragraph(f"Room ID: {room_id}", styles["Normal"]))
    story.append(Paragraph(f"Created: {created_at}", styles["Normal"]))
    story.append(Paragraph(f"Updated: {updated_at}", styles["Normal"]))
    story.append(Spacer(1, 16))
    story.append(Paragraph("Transcript", styles["Heading2"]))

    for msg in payload.get("messages", []) or []:
        role = html.escape(str(msg.get("role", "assistant")).upper())
        timestamp = html.escape(str(msg.get("timestamp", "")))
        content = str(msg.get("content", ""))
        story.append(Spacer(1, 10))
        story.append(Paragraph(f"<b>{role}</b> — {timestamp}", styles["Heading4"]))

        for block in split_export_blocks(content):
            if isinstance(block, _TableBlock):
                story.append(
                    build_pdf_table_flowable(
                        block.header,
                        block.rows,
                        available_width,
                        styles,
                    )
                )
                story.append(Spacer(1, 8))
            elif isinstance(block, _TextBlock):
                story.extend(build_pdf_text_flowables(block.lines, styles))

    doc.build(story)


def _export_chat_room(user_id: str, room_payload: Dict[str, Any], export_format: str) -> str:
    room_id = str(room_payload.get("id", "room"))
    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    export_dir = os.path.join(_user_rooms_root(user_id), "exports")
    os.makedirs(export_dir, exist_ok=True)

    if export_format == "json":
        out_path = os.path.join(export_dir, f"{room_id}-{ts}.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(room_payload, fh, ensure_ascii=False, indent=2)
        return out_path

    transcript = _room_transcript_text(room_payload)
    if export_format == "txt":
        out_path = os.path.join(export_dir, f"{room_id}-{ts}.txt")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(transcript)
        return out_path

    if export_format == "pdf":
        out_path = os.path.join(export_dir, f"{room_id}-{ts}.pdf")
        _export_chat_room_pdf(room_payload, out_path)
        return out_path

    if export_format == "html":
        out_path = os.path.join(export_dir, f"{room_id}-{ts}.html")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(_room_transcript_html(room_payload))
        return out_path

    raise HTTPException(status_code=400, detail="Unsupported export format.")

def _resolve_embedding_tracker_path(
    preferred: str,
    *,
    chroma_dir: str,
    sidecar_name: str,
) -> str:
    """
    Docker file bind-mounts can become directories if the host path was missing.
    In that case we cannot open(preferred, 'w'); use a JSON file under chroma_dir instead.
    """
    if os.path.isdir(preferred):
        os.makedirs(chroma_dir, exist_ok=True)
        fallback = os.path.join(chroma_dir, sidecar_name)
        logger.warning(
            "Embedding tracker path %r is a directory (usually a missing host file for a Docker "
            "bind mount). Using fallback tracker %r. On the host, create the tracker JSON files "
            'before compose up (same as publications), with body: {"version":1,"files":{}}.',
            preferred,
            fallback,
        )
        return fallback
    return preferred


def _ingest_release_chroma_after_flush() -> bool:
    """
    When true, drop the in-memory Chroma client after each embed flush.

    Default false (keep client loaded) — faster for large corpora. Set to true only
    if you need to cap RSS during ingest on memory-constrained hosts.
    """
    raw = os.getenv("INGEST_RELEASE_CHROMA_AFTER_FLUSH", "false").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return raw in ("1", "true", "yes", "on")


def release_ingest_profile_memory(
    agent_instance: UnifiedDataAgent,
    embedding_profile: str,
) -> None:
    """Free embedding model + Chroma client after each ingest profile (multi-stack runs)."""
    import gc

    from model_registry import normalize_embedding_profile

    pid = normalize_embedding_profile(embedding_profile)
    _release_ingest_vector_store(agent_instance, embedding_profile)
    agent_instance._embeddings_by_profile.pop(pid, None)
    agent_instance.embeddings = None
    gc.collect()


def _release_ingest_vector_store(agent_instance: UnifiedDataAgent, embedding_profile: str) -> None:
    """
    Drop the in-memory Chroma client after a flush so ingest RSS does not grow
    unbounded across hundreds of PDFs (OOM exit 137 on Docker Desktop).
    """
    import gc

    from model_registry import normalize_embedding_profile

    if not _ingest_release_chroma_after_flush():
        return
    pid = normalize_embedding_profile(embedding_profile)
    vs = agent_instance._vector_stores.pop(pid, None)
    if agent_instance.vector_store is vs:
        agent_instance.vector_store = None
    if vs is not None:
        del vs
    gc.collect()


def _delete_chroma_chunks_for_document(
    agent_instance: UnifiedDataAgent,
    embedding_profile: str,
    *,
    poster_id: Optional[str] = None,
    document_id: Optional[str] = None,
    source_path: Optional[str] = None,
) -> int:
    """
    Delete existing Chroma rows for one document before re-embed (avoids duplicate hits).

    Matches metadata poster_id, document_id, source, and source_path.
    """
    from model_registry import normalize_embedding_profile

    pid = normalize_embedding_profile(embedding_profile)
    doc_id = (document_id or poster_id or "").strip()
    if not doc_id and not source_path:
        return 0
    if not chroma_index_ready(pid):
        return 0
    vs = agent_instance.load_vector_store(pid)
    if vs is None:
        return 0
    coll = getattr(vs, "_collection", None)
    if coll is None:
        return 0

    clauses: List[Dict[str, str]] = []
    if doc_id:
        clauses.append({"poster_id": doc_id})
        clauses.append({"document_id": doc_id})
    sp = (source_path or "").strip()
    if sp:
        clauses.append({"source": sp})
        clauses.append({"source_path": sp})

    removed = 0
    seen_ids: set[str] = set()
    for where in clauses:
        try:
            pre = coll.get(where=where, include=[])
            ids = pre.get("ids") or []
            new_ids = [i for i in ids if i not in seen_ids]
            if new_ids:
                coll.delete(ids=new_ids)
                seen_ids.update(new_ids)
                removed += len(new_ids)
        except Exception as exc:
            logger.warning(
                "[%s] Chroma delete failed where=%s: %s",
                pid,
                where,
                exc,
            )
    if removed:
        logger.info(
            "[%s] Chroma removed %s prior chunk(s) poster_id=%r source=%r",
            pid,
            removed,
            doc_id or poster_id,
            source_path,
        )
        print(
            f"[{pid}] Removed {removed} prior chunk(s) from index "
            f"(poster_id={doc_id or poster_id!r})",
            flush=True,
        )
    return removed


def _embed_poster_documents(
    agent_instance: UnifiedDataAgent,
    docs: list,
    chroma_dir: str,
    embedding_profile: str,
):
    """Embed poster chunk documents into Chroma in batches."""
    import gc

    from model_registry import EMBEDDING_PROFILES, normalize_embedding_profile

    pid = normalize_embedding_profile(embedding_profile)
    prof = EMBEDDING_PROFILES[pid]
    provider = prof.get("provider", "?")
    embed_model = prof.get("embedding_model", "?")
    if not docs:
        if chroma_index_ready(pid):
            logger.info(
                "[%s] EMBED skipped — 0 new chunks; index already ready at %s",
                pid,
                chroma_dir,
            )
        else:
            logger.warning(
                "[%s] EMBED skipped — 0 new chunks but index NOT ready at %s "
                "(check trackers vs chroma volume; re-run ingest --embedding-profile %s)",
                pid,
                chroma_dir,
                pid,
            )
        return
    logger.info(
        "[%s] EMBED START — provider=%s model=%s chunks=%s chroma=%s",
        pid,
        provider,
        embed_model,
        len(docs),
        chroma_dir,
    )
    print(
        f"[{pid}] EMBED START: {provider} {embed_model} — {len(docs)} chunks → {chroma_dir}",
        flush=True,
    )
    agent_instance.embeddings = agent_instance.build_embeddings(embedding_profile)
    vs = agent_instance._vector_stores.get(pid)
    if vs is None:
        vs = agent_instance.load_vector_store(embedding_profile)
    agent_instance.vector_store = vs
    start_ts = time.time()
    total_docs = len(docs)
    processed = 0
    batch_size = max(1, int(os.getenv("INGEST_EMBED_BATCH_SIZE", "32")))
    pending = list(docs)
    if not agent_instance.vector_store:
        first = pending[:batch_size]
        agent_instance.vector_store = Chroma.from_documents(
            documents=first,
            embedding=agent_instance.embeddings,
            persist_directory=chroma_dir,
        )
        pending = pending[batch_size:]
        processed += len(first)
        logger.info("   ✓ Created vector store with initial %s poster chunks", len(first))
        logger.info("   ↳ Progress: %s/%s chunks embedded", processed, total_docs)
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        agent_instance.vector_store.add_documents(batch)
        processed += len(batch)
        logger.info(
            "   ↳ Progress: %s/%s chunks embedded",
            processed,
            total_docs,
        )
    if pending:
        logger.info("   ✓ Added %s poster chunks", len(pending))
    elapsed = time.time() - start_ts
    logger.info(
        "[%s] EMBED DONE — %s chunks in %.1fs (chroma=%s)",
        pid,
        total_docs,
        elapsed,
        chroma_dir,
    )
    print(
        f"[{pid}] EMBED DONE: {total_docs} chunks in {elapsed:.1f}s",
        flush=True,
    )
    if agent_instance.vector_store is not None:
        agent_instance._vector_stores[embedding_profile] = agent_instance.vector_store
    docs.clear()
    _release_ingest_vector_store(agent_instance, embedding_profile)
    gc.collect()


def _ingest_embed_flush_each_file() -> bool:
    return os.getenv("INGEST_EMBED_FLUSH_EACH_FILE", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _load_resources_incrementally(
    agent_instance: UnifiedDataAgent,
    embedding_profile: str = "huggingface",
) -> Dict[str, Any]:
    """
    Ingest resources/{ResourceType}/{category}/{pdf|png|doc}/.
    Extract output is written under each category: …/{category}/out/{pdf|png|doc}/<doc_id>/.
    Returns ingest stats (processed, purged_older_versions, …).
    """
    empty_stats: Dict[str, Any] = {
        "total_files": 0,
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "chunks": 0,
        "purged_older_versions": 0,
    }
    if not os.path.isdir(_RESOURCES_ROOT):
        logger.info("ℹ️  No resources directory at %s — skipping corpus ingest", _RESOURCES_ROOT)
        return empty_stats
    from poster_pipeline import (
        commit_deferred_tracker_updates,
        process_resources_incrementally,
        resolve_ingest_pdf_ocr_zoom,
    )

    pid = normalize_embedding_profile(embedding_profile)
    chroma_dir = chroma_persist_directory(pid, for_write=True)
    index_missing = not chroma_index_ready(pid)
    if index_missing:
        logger.warning(
            "[%s] Chroma index missing at %s — will re-embed from extracted_text.md "
            "even if trackers mark files done",
            pid,
            chroma_dir,
        )
        print(
            f"[{pid}] INDEX MISSING — rebuilding at {chroma_dir}",
            flush=True,
        )
    logger.info("[%s] EXTRACT start — resources scan at %s", pid, _RESOURCES_ROOT)

    flush_each_file = _ingest_embed_flush_each_file()
    flush_every = max(0, int(os.getenv("INGEST_EMBED_FLUSH_CHUNKS", "64") or "0"))
    use_embed_flush = flush_each_file or flush_every > 0

    def _flush_embed_batch(batch: list) -> None:
        if not batch:
            return
        _embed_poster_documents(agent_instance, batch, chroma_dir, pid)

    docs, stats = process_resources_incrementally(
        resources_root=_RESOURCES_ROOT,
        tracker_dir=_RESOURCES_ROOT,
        chunk_size=agent_instance.chunk_size,
        chunk_overlap=agent_instance.chunk_overlap,
        zoom=resolve_ingest_pdf_ocr_zoom(),
        embedding_profile=pid,
        reembed_if_index_missing=index_missing,
        defer_tracker_commit=True,
        embed_flush_callback=_flush_embed_batch if use_embed_flush else None,
        embed_flush_chunk_threshold=flush_every,
        embed_flush_each_file=flush_each_file,
        agent_instance=agent_instance,
    )
    if stats.get("total_files", 0) == 0:
        logger.info("ℹ️  No PDF/PNG/DOCX files under resources/*/{category}/{pdf|png|doc}/")
        return stats or empty_stats
    logger.info(
        "[%s] EXTRACT done — files total=%s processed=%s skipped=%s failed=%s removed_older=%s chunks=%s",
        pid,
        stats.get("total_files"),
        stats.get("processed"),
        stats.get("skipped"),
        stats.get("failed"),
        stats.get("purged_older_versions", 0),
        stats.get("chunks", len(docs)),
    )
    _embed_poster_documents(agent_instance, docs, chroma_dir, pid)
    commit_deferred_tracker_updates(stats.get("tracker_commit_plan"))
    if not chroma_index_ready(pid) and stats.get("total_files", 0) > 0:
        logger.warning(
            "[%s] Index still empty after embed (%s chunks) — forcing full re-embed pass",
            pid,
            len(docs),
        )
        docs_retry, stats_retry = process_resources_incrementally(
            resources_root=_RESOURCES_ROOT,
            tracker_dir=_RESOURCES_ROOT,
            chunk_size=agent_instance.chunk_size,
            chunk_overlap=agent_instance.chunk_overlap,
            zoom=resolve_ingest_pdf_ocr_zoom(),
            embedding_profile=pid,
            reembed_if_index_missing=True,
            defer_tracker_commit=True,
            embed_flush_callback=_flush_embed_batch if use_embed_flush else None,
            embed_flush_chunk_threshold=flush_every,
            embed_flush_each_file=flush_each_file,
            agent_instance=agent_instance,
        )
        if docs_retry:
            _embed_poster_documents(agent_instance, docs_retry, chroma_dir, pid)
            commit_deferred_tracker_updates(stats_retry.get("tracker_commit_plan"))
        stats = stats_retry
    if chroma_index_ready(pid):
        logger.info("[%s] Chroma index ready at %s", pid, chroma_dir)
    else:
        logger.warning(
            "[%s] Chroma index still missing after ingest — run: python ingest.py --embedding-profile %s",
            pid,
            pid,
        )
    release_ingest_profile_memory(agent_instance, pid)
    return stats or empty_stats


# ---------------------------------------------------------------------------
# Startup — initialize the agent
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    global agent

    startup_auth()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if not api_key and not openai_key:
        logger.warning(
            "⚠️  No ANTHROPIC_API_KEY or OPENAI_API_KEY — agent will not be available"
        )
        return

    model_name = default_model_id()
    default_stack = default_stack_id()
    temperature = float(os.getenv("MODEL_TEMPERATURE", "0.0"))
    max_tokens = max_tokens_for_model(model_name)
    
    # get search limits from env vars
    retriever_k = int(os.getenv("RETRIEVER_K", 15))
    score_threshold = float(os.getenv("SCORE_THRESHOLD", 0.5))
    max_context_chars = int(os.getenv("MAX_CONTEXT_CHARS", 80000))
    keyword_k = int(os.getenv("KEYWORD_K", 64))
    chunk_size = int(os.getenv("CHUNK_SIZE", 1000))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 200))
    high_recall_mode = os.getenv("HIGH_RECALL_MODE", "true").strip().lower() in ("1", "true", "yes", "on")
    high_recall_scan_k = int(os.getenv("HIGH_RECALL_SCAN_K", 200))

    print(
        f"🤖 Default stack: {default_stack}  |  Chat model: {model_name}  |  Temperature: {temperature}"
        f"  |  Max completion tokens: {max_tokens or 'unlimited'}"
        f"  |  Retriever k: {retriever_k}"
        f"  |  Score threshold: {score_threshold}"
        f"  |  Max context chars: {max_context_chars}"
        f"  |  Keyword k: {keyword_k}"
        f"  |  Chunk size: {chunk_size}"
        f"  |  Chunk overlap: {chunk_overlap}"
        f"  |  High recall mode: {high_recall_mode}"
        f"  |  High recall scan k: {high_recall_scan_k}"
    )

    ingest_at_entrypoint = os.getenv("INGEST_RAN_AT_ENTRYPOINT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if ingest_at_entrypoint:
        logger.info(
            "Skipping uvicorn startup ingest — already completed in entrypoint.sh "
            "(profiles=%s)",
            STARTUP_INGEST_PROFILES,
        )
    elif STARTUP_INGEST and os.path.isdir(_RESOURCES_ROOT):
        try:
            from ingest import run_ingest

            logger.info(
                "Startup ingest — profiles=%s (set STARTUP_INGEST=false to disable)",
                STARTUP_INGEST_PROFILES,
            )
            print(
                f"📥 Startup ingest: --embedding-profile {STARTUP_INGEST_PROFILES}",
                flush=True,
            )
            run_ingest(STARTUP_INGEST_PROFILES)
        except Exception as exc:
            logger.warning("Startup ingest failed (server will still start): %s", exc)

    catalog_db_uri: Optional[str] = None
    catalog_table_docs: Optional[Dict[str, str]] = None
    _cat_sqlite = catalog_sqlite_path()
    if os.path.isfile(_cat_sqlite) and os.path.getsize(_cat_sqlite) > 0:
        catalog_db_uri = sqlite_uri_from_path(_cat_sqlite)
        catalog_table_docs = sql_custom_table_info()
        logger.info("Catalog SQLite attached for sql_query: %s", _cat_sqlite)
    else:
        logger.info(
            "No catalog.sqlite at %s (or empty) — combined mode will omit SQL until ingest builds it.",
            _cat_sqlite,
        )

    agent = UnifiedDataAgent(
        db_uri=catalog_db_uri,
        sql_custom_table_info=catalog_table_docs,
        anthropic_api_key=api_key,
        openai_api_key=openai_key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        retriever_k=retriever_k,
        score_threshold=score_threshold,
        max_context_chars=max_context_chars,
        keyword_k=keyword_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        high_recall_mode=high_recall_mode,
        high_recall_scan_k=high_recall_scan_k,
    )
    print(f"🤖 Default stack: {default_stack}")
    print("✅ Agentic AI server ready")

    def _reload_agent_corpus() -> None:
        if agent is not None:
            agent.reload_corpus_runtime()

    register_corpus_reload_hook(_reload_agent_corpus)
    sync_corpus_stamp_seen()
    try:
        from ingest_jobs.ingest_job_store import mark_stale_running_jobs_lost

        n = mark_stale_running_jobs_lost()
        if n:
            logger.info("Marked %s orphaned ingest job(s) as lost after worker restart", n)
    except Exception as exc:
        logger.warning("Ingest job recovery skipped: %s", exc)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def _decode_profile_header_value(raw: str) -> str:
    """Decode client profile headers (RFC 5987 UTF-8'' percent-encoding for non-Latin-1)."""
    s = (raw or "").strip()
    if not s:
        return ""
    if s.upper().startswith("UTF-8''"):
        from urllib.parse import unquote

        return unquote(s[7:], encoding="utf-8", errors="replace")
    return s


def _user_profile_from_request(request: Request) -> Optional[Dict[str, str]]:
    """Optional signed-in user context from client headers (sanitized)."""
    raw = {
        "display_name": _decode_profile_header_value(
            request.headers.get("x-user-display-name") or ""
        ),
        "email": _decode_profile_header_value(request.headers.get("x-user-email") or ""),
    }
    return UnifiedDataAgent._normalized_user_profile(raw)


def _corpus_acl_for_user(user_id: str):
    """Resolve group → corpus allowlist (cheap auth.sqlite read; filter applied once in Chroma/SQL)."""
    from auth.auth_store import get_user_by_id
    from corpus.corpus_acl import resolve_corpus_acl

    user = get_user_by_id(user_id) if user_id else None
    return resolve_corpus_acl(
        user_id=user_id,
        is_superuser=bool(user and user.is_superuser),
    )


def _infer_type_category_from_path(file_path: str) -> Tuple[Optional[str], Optional[str]]:
    """Map a resolved media path under resources/{Type}/{category}/… to type + category."""
    abs_path = os.path.realpath(file_path)
    for rtype, type_root in _resource_type_roots():
        root = os.path.realpath(type_root)
        prefix = root if root.endswith(os.sep) else root + os.sep
        if abs_path == root or abs_path.startswith(prefix):
            rel = os.path.relpath(abs_path, root)
            parts = rel.split(os.sep)
            if len(parts) >= 2 and parts[0] and parts[0] != ".":
                return rtype, parts[0]
    return None, None


def _lookup_catalog_acl_fields(
    *,
    document_id: Optional[str] = None,
    basename: Optional[str] = None,
    path: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return (resource_type, category) for download ACL checks."""
    try:
        import sqlite3

        from catalog.catalog_sqlite import catalog_sqlite_path

        db_path = catalog_sqlite_path()
        if db_path and os.path.isfile(db_path):
            with sqlite3.connect(db_path) as conn:
                row = None
                doc_id = (document_id or "").strip()
                if doc_id:
                    row = conn.execute(
                        """
                        SELECT resource_type, category FROM catalog_documents
                        WHERE document_id = ? LIMIT 1
                        """,
                        (doc_id,),
                    ).fetchone()
                if not row and basename:
                    base = os.path.basename(basename)
                    row = conn.execute(
                        """
                        SELECT resource_type, category FROM catalog_documents
                        WHERE lower(source_path) LIKE '%' || lower(?)
                        LIMIT 1
                        """,
                        (base,),
                    ).fetchone()
                if row:
                    rt = str(row[0] or "").strip() or None
                    cat = str(row[1] or "").strip() or None
                    return rt, cat
    except Exception:
        logger.debug("catalog ACL field lookup failed", exc_info=True)

    if path:
        return _infer_type_category_from_path(path)
    return None, None


def _assert_source_file_acl(
    acl,
    *,
    path: str,
    document_id: Optional[str] = None,
    basename: Optional[str] = None,
) -> None:
    from corpus.corpus_acl import catalog_row_allowed

    if getattr(acl, "unrestricted", True):
        return
    rt, cat = _lookup_catalog_acl_fields(
        document_id=document_id,
        basename=basename or os.path.basename(path),
        path=path,
    )
    if not catalog_row_allowed(resource_type=rt, category=cat, acl=acl):
        raise HTTPException(status_code=403, detail="You do not have access to this source file.")


def _file_response_for_source(
    acl,
    path: str,
    filename: str,
    *,
    document_id: Optional[str] = None,
) -> FileResponse:
    _assert_source_file_acl(acl, path=path, document_id=document_id, basename=filename)
    return FileResponse(path=path, filename=filename)


def _prior_turns_for_agent(
    prior_messages: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """
    Build prior chat turns for the LLM from persisted room messages (before the new user turn).

    Drops oldest turns to respect size limits.
    """
    filtered: List[Dict[str, Any]] = []
    for m in prior_messages or []:
        role = str(m.get("role", "")).strip().lower()
        if role not in ("user", "assistant"):
            continue
        filtered.append(m)

    user_count = 0
    start = 0
    for i in range(len(filtered) - 1, -1, -1):
        if str(filtered[i].get("role", "")).strip().lower() == "user":
            user_count += 1
            if user_count > CHAT_HISTORY_MAX_USER_TURNS:
                start = i + 1
                break

    out: List[Dict[str, str]] = []
    for m in filtered[start:]:
        role = str(m.get("role", "")).strip().lower()
        content = str(m.get("content", "")).replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(content) > CHAT_HISTORY_PER_MESSAGE:
            content = content[: CHAT_HISTORY_PER_MESSAGE - 1].rstrip() + "…"
        if content:
            out.append({"role": role, "content": content})

    while out and sum(len(x["content"]) for x in out) > CHAT_HISTORY_MAX_CHARS:
        out.pop(0)
    return out


def _normalize_locale(raw: Optional[str]) -> Optional[str]:
    value = (raw or "").strip().lower()
    if not value:
        return None
    if value.startswith("ko"):
        return "ko"
    if value.startswith("zh"):
        return "zh"
    if value.startswith("en"):
        return "en"
    return None


async def _run_query_payload(
    question: str,
    *,
    request_id: str,
    user_profile: Optional[Dict[str, str]] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    stack_id: Optional[str] = None,
    model_name: Optional[str] = None,
    embedding_profile: Optional[str] = None,
    locale: Optional[str] = None,
    corpus_acl: Optional[Any] = None,
) -> Dict[str, Any]:
    if agent is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized. Check ANTHROPIC_API_KEY or OPENAI_API_KEY.",
        )
    # After admin delete/re-ingest, workers must drop stale Chroma clients before search.
    if ensure_corpus_fresh():
        print(f"   [{request_id}] corpus reload applied (Chroma + catalog refreshed)", flush=True)
    stack = _resolve_stack_for_request(
        request_id=request_id,
        stack_id=stack_id,
        model=model_name,
        embedding_profile=embedding_profile,
    )
    q_stripped = (question or "").strip()
    guard_blocked = evaluate_input_guard(q_stripped)
    if guard_blocked is not None:
        return {
            "answer": guard_blocked,
            "model": stack.chat_model,
            "stack_id": stack.id,
            "embedding_profile": stack.embedding_profile,
            "messages": [
                {"role": "user", "content": q_stripped},
                {"role": "assistant", "content": guard_blocked},
            ],
            "token_usage": _usage_for_text(q_stripped, guard_blocked).model_dump(),
        }

    print(
        f"   [{request_id}] route -> agent.aquery (combined) "
        f"stack={stack.id} embed={stack.embedding_profile}"
    )
    result = await agent.aquery_with_state(
        question,
        user_profile=user_profile,
        conversation_history=conversation_history,
        stack_id=stack.id,
        locale=locale,
        corpus_acl=corpus_acl,
    )
    answer = _postprocess_chat_answer(str(result.get("output", "")))
    messages = result.get("messages")
    return {
        "answer": answer,
        "model": stack.chat_model,
        "stack_id": stack.id,
        "embedding_profile": stack.embedding_profile,
        "messages": messages,
        "token_usage": result.get("token_usage"),
    }


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sse_keepalive() -> str:
    """Comment line; ignored by EventSource parsers but keeps the TCP stream active."""
    return ": keepalive\n\n"


def _update_plan(plan_steps: List[Dict[str, str]], step: str, status: str) -> str:
    for item in plan_steps:
        if item.get("step") == step:
            item["status"] = status
            break
    else:
        plan_steps.append({"step": step, "status": status})
    if status == "in_progress":
        return step
    # Prefer the *latest* still-in-progress step so post-tool phases (e.g. composing
    # the final answer) surface in the UI instead of an older "Run agent reasoning" row.
    for item in reversed(plan_steps):
        if item.get("status") == "in_progress":
            return str(item.get("step", step))

    return "completed"


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check server and agent health."""
    if agent is None:
        return HealthResponse(
            status="degraded — no API key",
            sql_connected=False,
            documents_loaded=False,
        )
    return HealthResponse(
        status="ok",
        sql_connected=agent.db is not None,
        documents_loaded=agent.vector_store is not None,
    )


@app.get("/models", response_model=LlmModelsResponse)
async def list_llm_models(_user_id: Annotated[str, Depends(_authenticated_user_id)]):
    """List model stacks (chat + embedding profile) for the composer picker."""
    payload = stacks_for_api()
    legacy = models_for_api()
    return LlmModelsResponse(
        stacks=[ModelStackInfo(**row) for row in payload["stacks"]],
        groups=[
            ModelStackGroup(
                id=g["id"],
                label=g["label"],
                stacks=[ModelStackInfo(**s) for s in g["stacks"]],
            )
            for g in payload["groups"]
        ],
        default_stack_id=payload["default_stack_id"],
        embedding_profiles=[EmbeddingProfileInfo(**p) for p in payload["embedding_profiles"]],
        models=legacy,
        default_model=default_model_id(),
    )


def _catalog_resources_response(acl: Optional[Any] = None) -> CatalogResourcesResponse:
    from corpus.resources_layout import list_all_resource_types, list_category_dirs, resolve_resources_root

    breakdown = catalog_resources_breakdown()
    root = resolve_resources_root()
    if root:
        for rt in list_all_resource_types(root):
            if rt not in breakdown:
                breakdown[rt] = {"total": 0, "categories": []}
            known = {str(c.get("category")) for c in (breakdown[rt].get("categories") or [])}
            for cat in list_category_dirs(root, rt):
                if cat not in known:
                    breakdown[rt]["categories"].append({"category": cat, "count": 0})
            cats = breakdown[rt]["categories"]
            cats.sort(key=lambda row: (-int(row["count"]), str(row["category"]).lower()))

    resource_types: Dict[str, CatalogResourceTypeSummary] = {}
    for rt, block in breakdown.items():
        cats = block.get("categories") or []
        resource_types[rt] = CatalogResourceTypeSummary(
            total=int(block.get("total") or 0),
            categories=[
                CatalogCategoryCount(category=str(c["category"]), count=int(c["count"]))
                for c in cats
            ],
        )
    response = CatalogResourcesResponse(resource_types=resource_types)
    return _filter_catalog_resources_by_acl(response, acl)


def _filter_catalog_resources_by_acl(
    response: CatalogResourcesResponse,
    acl: Optional[Any],
) -> CatalogResourcesResponse:
    if acl is None or getattr(acl, "unrestricted", True):
        return response
    if getattr(acl, "deny_all", False):
        return CatalogResourcesResponse(resource_types={})

    from corpus.corpus_acl import catalog_row_allowed

    filtered: Dict[str, CatalogResourceTypeSummary] = {}
    for rt, summary in (response.resource_types or {}).items():
        if rt in acl.whole_types():
            filtered[rt] = summary
            continue
        cats = [
            c
            for c in (summary.categories or [])
            if catalog_row_allowed(resource_type=rt, category=c.category, acl=acl)
        ]
        if cats:
            filtered[rt] = CatalogResourceTypeSummary(
                total=sum(int(c.count) for c in cats),
                categories=cats,
            )
    return CatalogResourcesResponse(resource_types=filtered)


@app.get("/catalog/resources", response_model=CatalogResourcesResponse)
async def catalog_resources(user_id: Annotated[str, Depends(_authenticated_user_id)]):
    """Catalog counts by resource_type and category (for sidebar Resources)."""
    ensure_corpus_fresh()
    return _catalog_resources_response(_corpus_acl_for_user(user_id))


@app.get("/source-file")
async def download_source_file(
    user_id: Annotated[str, Depends(_authenticated_user_id)],
    name: Optional[str] = Query(None, min_length=1),
    document_id: Optional[str] = Query(None, min_length=1),
):
    """
    Download the original corpus file (PDF/PNG).

    - ``document_id``: preferred for catalog lists (looks up ``source_path`` in catalog.sqlite).
    - ``name``: basename only (publication search sources, legacy links).
    """
    acl = _corpus_acl_for_user(user_id)
    if document_id:
        resolved = _catalog_source_path_by_document_id(document_id)
        if resolved:
            return _file_response_for_source(
                acl,
                resolved,
                os.path.basename(resolved),
                document_id=document_id.strip(),
            )
        raise HTTPException(
            status_code=404,
            detail=f"Source file not found for document_id: {document_id.strip()}",
        )

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Provide either document_id or name.",
        )

    # Normalize common source-line decorations from model output.
    normalized = _strip_catalog_list_display_suffix((name or "").strip().strip("`* ").strip())
    if normalized.lower().startswith("source:"):
        normalized = normalized.split(":", 1)[1].strip()
    normalized = re.sub(r"^\s*[:\-]\s*", "", normalized)
    normalized = re.sub(r"\s*\(page\s+\d+\)\s*$", "", normalized, flags=re.IGNORECASE).strip()

    # Reject path traversal and nested paths; sources are filename-only.
    if not normalized or os.path.basename(normalized) != normalized:
        raise HTTPException(status_code=400, detail="Invalid source filename.")

    for root in _resource_media_input_dirs():
        file_path = os.path.join(root, normalized)
        if os.path.isfile(file_path):
            return _file_response_for_source(acl, file_path, normalized)

    for catalog_path in _catalog_paths_for_basename(normalized):
        return _file_response_for_source(
            acl,
            catalog_path,
            os.path.basename(catalog_path),
        )

    catalog_by_label = _catalog_source_path_by_label(normalized)
    if catalog_by_label:
        return _file_response_for_source(
            acl,
            catalog_by_label,
            os.path.basename(catalog_by_label),
        )

    # Fallback: tolerant filename matching for punctuation/dash variants or
    # truncated source labels from UI extraction.
    def _file_key(s: str) -> str:
        s2 = unicodedata.normalize("NFKD", (s or "")).lower()
        # Normalize common dash variants.
        s2 = s2.replace("–", "-").replace("—", "-").replace("−", "-")
        # Keep only alnum for robust matching across punctuation variants.
        s2 = re.sub(r"[^a-z0-9]+", "", s2)
        return s2

    def _file_tokens(s: str) -> set:
        s2 = unicodedata.normalize("NFKD", (s or "")).lower()
        s2 = s2.replace("–", "-").replace("—", "-").replace("−", "-")
        s2 = re.sub(r"[^a-z0-9\s]+", " ", s2)
        return set(re.findall(r"[a-z0-9]{3,}", s2))

    req_key = _file_key(normalized)
    req_tokens = _file_tokens(normalized)
    req_ext = os.path.splitext(normalized)[1].lower()
    candidates = []
    for root in candidate_dirs:
        for fname, fpath in _iter_media_dir_files(root):
            if req_ext and os.path.splitext(fname)[1].lower() != req_ext:
                continue
            ckey = _file_key(fname)
            score = 0
            if ckey == req_key:
                score = 100
            elif req_key and req_key in ckey:
                score = 95
            elif ckey and ckey in req_key:
                score = 70
            else:
                # Token overlap fallback for partial / human-readable names.
                c_tokens = _file_tokens(fname)
                overlap = len(req_tokens & c_tokens)
                if overlap >= 2:
                    score = 40 + overlap
                elif req_tokens:
                    c_tokens_compact = set(re.findall(r"[a-z0-9]{4,}", ckey))
                    overlap_compact = len(
                        set(re.findall(r"[a-z0-9]{4,}", req_key)) & c_tokens_compact
                    )
                    if overlap_compact >= 2:
                        score = 35 + overlap_compact
            if score > 0:
                candidates.append((score, fname, fpath))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        best = candidates[0]
        return _file_response_for_source(acl, best[2], best[1])

    raise HTTPException(status_code=404, detail=f"Source file not found: {normalized}")


@app.get("/chat-rooms", response_model=List[ChatRoomSummary])
async def list_chat_rooms(user_id: Annotated[str, Depends(_authenticated_user_id)]):
    """List all locally saved chat rooms (topics)."""
    return _list_chat_rooms(user_id)


@app.post("/chat-rooms", response_model=ChatRoomSummary)
async def create_chat_room(req: ChatRoomCreateRequest, user_id: Annotated[str, Depends(_authenticated_user_id)]):
    """Create a new topic-based chat room."""
    topic = _sanitize_topic(req.topic)
    payload = _new_chat_room_payload(topic)
    _write_chat_room(user_id, payload)
    return _chat_room_summary(payload)


@app.get("/chat-rooms/{room_id}", response_model=ChatRoomDetail)
async def get_chat_room(room_id: str, user_id: Annotated[str, Depends(_authenticated_user_id)]):
    """Fetch one chat room and its full message history."""
    payload = _read_chat_room(user_id, room_id)
    if _hydrate_chat_room_message_metadata(payload):
        _write_chat_room(user_id, payload)
    summary = _chat_room_summary(payload)
    messages = [
        _chat_message_record_from_stored(msg)
        for msg in payload.get("messages", [])
        if isinstance(msg, dict)
    ]
    return ChatRoomDetail(
        id=summary.id,
        topic=summary.topic,
        created_at=summary.created_at,
        updated_at=summary.updated_at,
        message_count=summary.message_count,
        messages=messages,
    )


@app.post("/chat-rooms/{room_id}/messages", response_model=QueryResponse)
async def chat_room_query(
    room_id: str,
    req: ChatRoomAskRequest,
    request: Request,
    user_id: Annotated[str, Depends(_authenticated_user_id)],
):
    """Ask a question in a room and persist both user and assistant messages."""
    payload = _read_chat_room(user_id, room_id)
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")

    req_id = f"/chat-rooms/{_safe_room_id(room_id)}/messages:{uuid.uuid4().hex[:8]}"
    start = time.time()
    stack = _resolve_stack_for_request(
        request_id=req_id,
        stack_id=req.stack_id,
        model=req.model,
        embedding_profile=req.embedding_profile,
    )
    print(
        f"➡️  [{req_id}] mode={QUERY_MODE} stack={stack.id} "
        f"question='{_q_preview(question)}'"
    )

    try:
        prof = _user_profile_from_request(request)
        history = _prior_turns_for_agent(
            payload.get("messages", []) or [],
        )
        run = await _run_query_payload(
            question,
            request_id=req_id,
            user_profile=prof,
            conversation_history=history or None,
            stack_id=stack.id,
            locale=_normalize_locale(req.locale),
            corpus_acl=_corpus_acl_for_user(user_id),
        )
        answer = str(run.get("answer", ""))
        messages = run.get("messages")
        token_usage = _token_usage_info(run.get("token_usage"))
    except Exception as e:
        elapsed = time.time() - start
        print(f"❌ [{req_id}] failed in {elapsed:.2f}s: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    now = _utc_now_iso()
    payload.setdefault("messages", [])
    user_message_id = uuid.uuid4().hex
    payload["messages"].append(
        {
            "id": user_message_id,
            "role": "user",
            "content": question,
            "mode": QUERY_MODE,
            "timestamp": now,
        }
    )
    assistant_id = uuid.uuid4().hex
    assistant_ts = _utc_now_iso()
    payload["messages"].append(
        {
            "id": assistant_id,
            "role": "assistant",
            "content": answer,
            "mode": QUERY_MODE,
            "timestamp": assistant_ts,
            "model": str(run.get("model") or stack.chat_model),
            "stack_id": str(run.get("stack_id") or stack.id),
            **({"token_usage": token_usage.model_dump()} if token_usage else {}),
        }
    )
    _write_chat_room(user_id, payload)

    _persist_query_usage(
        user_id,
        token_usage,
        endpoint=f"/chat-rooms/{room_id}/messages",
        mode=QUERY_MODE,
        model=str(run.get("model") or stack.chat_model),
        stack_id=str(run.get("stack_id") or stack.id),
        source_key=f"chat:{_safe_room_id(room_id)}:{assistant_id}",
        created_at=assistant_ts,
    )

    elapsed = time.time() - start
    if token_usage:
        print(
            f"📊 [{req_id}] tokens in={token_usage.input_tokens} out={token_usage.output_tokens} "
            f"total={token_usage.total_tokens} (q={token_usage.query_tokens} a={token_usage.answer_tokens})"
        )
    print(f"✅ [{req_id}] completed in {elapsed:.2f}s")
    print(f"📝 [{req_id}] answer:\n{_a_preview(answer)}")
    return QueryResponse(
        answer=answer,
        mode=QUERY_MODE,
        question=question,
        model=str(run.get("model") or stack.chat_model),
        stack_id=str(run.get("stack_id") or stack.id),
        embedding_profile=str(run.get("embedding_profile") or stack.embedding_profile),
        messages=messages,
        token_usage=token_usage,
        user_message_id=user_message_id,
        assistant_message_id=assistant_id,
    )


@app.post("/chat-rooms/{room_id}/messages/stream")
async def chat_room_query_stream(
    room_id: str,
    request: Request,
    user_id: Annotated[str, Depends(_authenticated_user_id)],
):
    """Stream live plan updates and final answer using SSE.

    Accepts ``application/json`` (``question``, ``stack_id`` / legacy ``model``) or
    ``multipart/form-data`` with the same fields plus repeated ``files`` entries.
    Legacy ``mode`` form/JSON fields are ignored (always combined).
    """
    payload = _read_chat_room(user_id, room_id)
    upload_files: List[UploadFile] = []
    content_type = (request.headers.get("content-type") or "").lower()
    selected_stack_id: Optional[str] = None
    selected_model: Optional[str] = None
    selected_embed_profile: Optional[str] = None
    selected_locale: Optional[str] = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        question = str(form.get("question") or "").strip()
        selected_stack_id = str(form.get("stack_id") or "").strip() or None
        selected_model = str(form.get("model") or "").strip() or None
        selected_embed_profile = str(form.get("embedding_profile") or "").strip() or None
        selected_locale = _normalize_locale(str(form.get("locale") or "").strip() or None)
        for key, value in form.multi_items():
            if key == "files" and hasattr(value, "read"):
                upload_files.append(value)  # type: ignore[arg-type]
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Expected JSON or multipart form body.") from exc
        try:
            req = ChatRoomAskRequest.model_validate(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request body: {exc}") from exc
        question = (req.question or "").strip()
        selected_stack_id = req.stack_id
        selected_model = req.model
        selected_embed_profile = req.embedding_profile
        selected_locale = _normalize_locale(req.locale)

    req_id = f"/chat-rooms/{_safe_room_id(room_id)}/messages/stream:{uuid.uuid4().hex[:8]}"
    stack = _resolve_stack_for_request(
        request_id=req_id,
        stack_id=selected_stack_id,
        model=selected_model,
        embedding_profile=selected_embed_profile,
    )

    max_upload_bytes = MAX_UPLOAD_MB * 1024 * 1024
    attach_block, attach_names, attach_errors = await build_attachment_context(
        upload_files,
        max_upload_bytes=max_upload_bytes,
    )

    if not question and not attach_names:
        detail = (
            "; ".join(attach_errors)
            if attach_errors
            else "Question or at least one valid file is required."
        )
        raise HTTPException(status_code=400, detail=detail)

    augmented = merge_question_with_attachments(question, attach_block, errors=attach_errors)
    stored_user_content = user_message_for_storage(question, attach_names)

    user_profile = _user_profile_from_request(request)
    corpus_acl = _corpus_acl_for_user(user_id)
    stream_history = _prior_turns_for_agent(
        payload.get("messages", []) or [],
    )
    attach_note = f" +{len(attach_names)} file(s)" if attach_names else ""
    print(
        f"➡️  [{req_id}] mode={QUERY_MODE} stack={stack.id} "
        f"chat_model={stack.chat_model} provider={stack.provider} "
        f"embed={stack.embedding_profile} question='{_q_preview(question)}'{attach_note}",
        flush=True,
    )

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    plan_steps: List[Dict[str, str]] = []
    current_plan = "Understand user request"
    current_plan = _update_plan(plan_steps, current_plan, "in_progress")
    await queue.put(
        {"event": "plan", "data": {"plan": copy.deepcopy(plan_steps), "current_plan": current_plan}}
    )

    def emit_threadsafe(event: str, data: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"event": event, "data": data})

    def progress_callback(update: Dict[str, str]) -> None:
        nonlocal current_plan
        step = str(update.get("step", "")).strip() or "Working"
        status = str(update.get("status", "in_progress")).strip() or "in_progress"
        current_plan = _update_plan(plan_steps, step, status)
        emit_threadsafe(
            "plan",
            {"plan": copy.deepcopy(plan_steps), "current_plan": current_plan},
        )

    async def _runner() -> None:
        nonlocal current_plan
        start = time.time()
        token_usage: Optional[TokenUsageInfo] = None
        try:
            if agent is None:
                raise HTTPException(status_code=503, detail="Agent not initialized. Check ANTHROPIC_API_KEY.")

            if ensure_corpus_fresh():
                print(f"   [{req_id}] corpus reload applied (Chroma + catalog refreshed)", flush=True)

            # Block policy/injection before any agent path (SQL shortcut, LangGraph, or attachments).
            guard_reply = evaluate_input_guard(augmented)
            if guard_reply is not None:
                answer = guard_reply
                messages = [
                    {"role": "user", "content": stored_user_content},
                    {"role": "assistant", "content": answer},
                ]
                token_usage = _usage_for_text(stored_user_content, answer)
                progress_callback({"step": "Synthesize final response", "status": "completed"})
            elif attach_names and is_attachment_direct_query(question, has_attachments=True):
                print(f"⚡ [{req_id}] attachment direct path ({len(attach_names)} file(s))")
                from charts.chart_spec import is_chart_intent

                prefer_chart = is_chart_intent(question)
                progress_callback(
                    {
                        "step": "Build attachment chart" if prefer_chart else "Summarize attachment",
                        "status": "in_progress",
                    }
                )
                result = await agent.aanswer_from_attachments_only(
                    user_question=question,
                    attachment_block=attach_block,
                    stack_id=stack.id,
                    user_profile=user_profile,
                    conversation_history=stream_history or None,
                    locale=selected_locale,
                    prefer_chart=prefer_chart,
                )
                answer = str(result.get("output", ""))
                messages = result.get("messages") or []
                token_usage = _token_usage_info(result.get("token_usage"))
                progress_callback(
                    {
                        "step": "Build attachment chart" if prefer_chart else "Summarize attachment",
                        "status": "completed",
                    }
                )
                progress_callback({"step": "Synthesize final response", "status": "completed"})
            else:
                agent_question = (question or "").strip()
                if not agent_question and attach_names:
                    agent_question = "Use the attached document(s) together with any retrieved sources."
                elif not agent_question:
                    agent_question = augmented
                result = await agent.aquery_with_state(
                    agent_question,
                    progress_callback=progress_callback,
                    user_profile=user_profile,
                    conversation_history=stream_history or None,
                    stack_id=stack.id,
                    attachment_block=attach_block if attach_names else None,
                    locale=selected_locale,
                    corpus_acl=corpus_acl,
                )
                answer = _postprocess_chat_answer(str(result.get("output", "")))
                messages = result.get("messages") or []
                token_usage = _token_usage_info(result.get("token_usage"))
                progress_callback({"step": "Synthesize final response", "status": "completed"})

            progress_callback({"step": "Saving response", "status": "in_progress"})

            now = _utc_now_iso()
            payload.setdefault("messages", [])
            user_message_id = uuid.uuid4().hex
            payload["messages"].append(
                {
                    "id": user_message_id,
                    "role": "user",
                    "content": stored_user_content,
                    "mode": QUERY_MODE,
                    "timestamp": now,
                }
            )
            assistant_msg: Dict[str, Any] = {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": answer,
                "mode": QUERY_MODE,
                "timestamp": _utc_now_iso(),
                "model": stack.chat_model,
                "stack_id": stack.id,
            }
            if token_usage:
                assistant_msg["token_usage"] = token_usage.model_dump()
            payload["messages"].append(assistant_msg)
            _write_chat_room(user_id, payload)

            _persist_query_usage(
                user_id,
                token_usage,
                endpoint=f"/chat-rooms/{room_id}/messages/stream",
                mode=QUERY_MODE,
                model=stack.chat_model,
                stack_id=stack.id,
                source_key=f"chat:{_safe_room_id(room_id)}:{assistant_msg['id']}",
                created_at=str(assistant_msg["timestamp"]),
            )

            elapsed = time.time() - start
            if token_usage:
                print(
                    f"📊 [{req_id}] tokens in={token_usage.input_tokens} out={token_usage.output_tokens} "
                    f"total={token_usage.total_tokens}"
                )
            print(f"✅ [{req_id}] completed in {elapsed:.2f}s")
            print(f"📝 [{req_id}] answer:\n{_a_preview(answer)}")

            final_payload: Dict[str, Any] = {
                "answer": answer,
                "mode": QUERY_MODE,
                "model": stack.chat_model,
                "stack_id": stack.id,
                "embedding_profile": stack.embedding_profile,
                "question": question,
                "messages": copy.deepcopy(messages),
                "plan": copy.deepcopy(plan_steps),
                "current_plan": current_plan,
                "user_message_id": user_message_id,
                "assistant_message_id": assistant_msg["id"],
            }
            if token_usage:
                final_payload["token_usage"] = token_usage.model_dump()
            progress_callback({"step": "Saving response", "status": "completed"})
            emit_threadsafe("final", final_payload)
        except Exception as e:
            emit_threadsafe("error", {"detail": str(e)})
        finally:
            emit_threadsafe("done", {})

    asyncio.create_task(_runner())

    async def _event_generator():
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_SECONDS)
            except asyncio.TimeoutError:
                yield _sse_keepalive()
                continue
            event = item.get("event", "message")
            data = item.get("data", {})
            yield _sse_event(event, data)
            if event == "done":
                break

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/chat-rooms/{room_id}/messages", response_model=ChatRoomDeleteMessagesResponse)
async def delete_chat_room_messages(
    room_id: str,
    req: ChatRoomDeleteMessagesRequest,
    user_id: Annotated[str, Depends(_authenticated_user_id)],
):
    """Remove one or more messages from a chat room (typically a user + assistant pair)."""
    payload = _read_chat_room(user_id, room_id)
    removed = _remove_room_messages(payload, req.message_ids)
    if removed <= 0:
        raise HTTPException(status_code=404, detail="No matching messages found.")
    _write_chat_room(user_id, payload)
    message_count = len(payload.get("messages") or [])
    return ChatRoomDeleteMessagesResponse(
        status="deleted",
        room_id=_safe_room_id(room_id),
        removed=removed,
        message_count=message_count,
    )


@app.delete("/chat-rooms/{room_id}")
async def remove_chat_room(room_id: str, user_id: Annotated[str, Depends(_authenticated_user_id)]):
    """Delete one chat room for the current user."""
    safe_room_id = _safe_room_id(room_id)
    path = _room_file_path(user_id, safe_room_id)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Chat room not found.")
    try:
        os.remove(path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to remove chat room: {exc}") from exc
    return {"status": "deleted", "room_id": safe_room_id}


@app.get("/chat-rooms/{room_id}/export")
async def export_chat_room(
    room_id: str,
    user_id: Annotated[str, Depends(_authenticated_user_id)],
    format: str = Query("pdf"),
):
    """
    Export one topic chat to a local file.
    Supported formats: json, txt, pdf, html.
    """
    export_format = (format or "").strip().lower()
    if export_format not in {"json", "txt", "pdf", "html"}:
        raise HTTPException(status_code=400, detail="format must be one of: json, txt, pdf, html")

    payload = _read_chat_room(user_id, room_id)
    out_path = _export_chat_room(user_id, payload, export_format)
    return FileResponse(path=out_path, filename=os.path.basename(out_path))


@app.post("/query", response_model=QueryResponse)
async def query_agent(
    req: QueryRequest,
    request: Request,
    user_id: Annotated[str, Depends(_authenticated_user_id)],
):
    """Query the Agentic AI (catalog SQL + corpus retrieval)."""
    request_id = uuid.uuid4().hex[:8]
    start = time.time()
    stack = _resolve_stack_for_request(
        request_id=f"/query:{request_id}",
        stack_id=req.stack_id,
        model=req.model,
        embedding_profile=req.embedding_profile,
    )
    print(
        f"➡️  [/query:{request_id}] mode={QUERY_MODE} stack={stack.id} "
        f"question='{_q_preview(req.question)}'"
    )

    try:
        prof = _user_profile_from_request(request)
        run = await _run_query_payload(
            req.question,
            request_id=f"/query:{request_id}",
            user_profile=prof,
            stack_id=stack.id,
            locale=_normalize_locale(req.locale),
            corpus_acl=_corpus_acl_for_user(user_id),
        )
        answer = str(run.get("answer", ""))
        messages = run.get("messages")
        token_usage = _token_usage_info(run.get("token_usage"))
    except Exception as e:
        elapsed = time.time() - start
        print(f"❌ [/query:{request_id}] failed in {elapsed:.2f}s: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    _persist_query_usage(
        user_id,
        token_usage,
        endpoint="/query",
        mode=QUERY_MODE,
        model=str(run.get("model") or stack.chat_model),
        stack_id=str(run.get("stack_id") or stack.id),
        source_key=f"query:{request_id}",
    )

    elapsed = time.time() - start
    if token_usage:
        print(
            f"📊 [/query:{request_id}] tokens in={token_usage.input_tokens} "
            f"out={token_usage.output_tokens} total={token_usage.total_tokens}"
        )
    print(f"✅ [/query:{request_id}] completed in {elapsed:.2f}s")
    print(f"📝 [/query:{request_id}] answer:\n{_a_preview(answer)}")
    return QueryResponse(
        answer=answer,
        mode=QUERY_MODE,
        question=req.question,
        model=str(run.get("model") or stack.chat_model),
        stack_id=str(run.get("stack_id") or stack.id),
        embedding_profile=str(run.get("embedding_profile") or stack.embedding_profile),
        messages=messages,
        token_usage=token_usage,
    )


@app.post("/publication/search", response_model=QueryResponse)
async def query_poster(
    req: QueryRequest,
    request: Request,
    user_id: Annotated[str, Depends(_authenticated_user_id)],
):
    """Legacy alias for ``/query`` (always combined). Prefer ``POST /query``."""
    request_id = uuid.uuid4().hex[:8]
    start = time.time()
    stack = _resolve_stack_for_request(
        request_id=f"/publication/search:{request_id}",
        stack_id=req.stack_id,
        model=req.model,
        embedding_profile=req.embedding_profile,
    )
    print(
        f"➡️  [/publication/search:{request_id}] mode={QUERY_MODE} stack={stack.id} "
        f"question='{_q_preview(req.question)}'"
    )
    try:
        prof = _user_profile_from_request(request)
        run = await _run_query_payload(
            req.question,
            request_id=f"/publication/search:{request_id}",
            user_profile=prof,
            stack_id=stack.id,
            locale=_normalize_locale(req.locale),
            corpus_acl=_corpus_acl_for_user(user_id),
        )
        answer = str(run.get("answer", ""))
        messages = run.get("messages")
        token_usage = _token_usage_info(run.get("token_usage"))
    except Exception as e:
        elapsed = time.time() - start
        print(f"❌ [/publication/search:{request_id}] failed in {elapsed:.2f}s: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    _persist_query_usage(
        user_id,
        token_usage,
        endpoint="/publication/search",
        mode=QUERY_MODE,
        model=str(run.get("model") or stack.chat_model),
        stack_id=str(run.get("stack_id") or stack.id),
        source_key=f"publication:{request_id}",
    )

    elapsed = time.time() - start
    if token_usage:
        print(
            f"📊 [/publication/search:{request_id}] tokens in={token_usage.input_tokens} "
            f"out={token_usage.output_tokens} total={token_usage.total_tokens}"
        )
    print(f"✅ [/publication/search:{request_id}] completed in {elapsed:.2f}s")
    print(f"📝 [/publication/search:{request_id}] answer:\n{_a_preview(answer)}")
    return QueryResponse(
        answer=answer,
        mode=QUERY_MODE,
        question=req.question,
        model=str(run.get("model") or stack.chat_model),
        stack_id=str(run.get("stack_id") or stack.id),
        embedding_profile=str(run.get("embedding_profile") or stack.embedding_profile),
        messages=messages,
        token_usage=token_usage,
    )


# ---------------------------------------------------------------------------
# Run with:  python server.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8001))
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=port,
        reload=True,
    )