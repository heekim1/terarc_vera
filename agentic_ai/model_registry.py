"""Model stacks: chat provider + embedding profile + Chroma layout."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Embedding profiles (vector index + ingest trackers)
# ---------------------------------------------------------------------------

EMBEDDING_PROFILES: Dict[str, Dict[str, Any]] = {
    "huggingface": {
        "id": "huggingface",
        "label": "HuggingFace (local)",
        "provider": "huggingface",
        "embedding_model": "all-MiniLM-L6-v2",
        "chroma_subdir": "anthropic",
        "tracker_suffix": "",  # .posters_pdf_embedded_files.json
        "ingest_cli": "huggingface",
    },
    "openai-small": {
        "id": "openai-small",
        "label": "OpenAI text-embedding-3-small",
        "provider": "openai",
        "embedding_model": "text-embedding-3-small",
        "chroma_subdir": "openai/text-embedding-3-small",
        "tracker_suffix": ".openai",
        "ingest_cli": "openai-small",
    },
}

PROFILE_ALIASES = {
    "hf": "huggingface",
    "anthropic": "huggingface",
    "openai": "openai-small",
}

# Text extraction skip state lives in huggingface tracker files (shared with Anthropic stacks).
EXTRACT_TRACKER_PROFILE = "huggingface"

ANTHROPIC_MAX_TOKENS: Dict[str, int] = {
    "claude-sonnet-5": 128000,
    "claude-sonnet-4-6": 64000,
    "claude-opus-4-8": 32000,
    "claude-haiku-4-5-20251001": 64000,
    # Retired June 15, 2026 (kept for max_tokens when resolving legacy ids).
    "claude-sonnet-4-20250514": 64000,
    "claude-opus-4-20250514": 32000,
}

# Retired June 15, 2026 — map stored/legacy model ids to current API ids.
ANTHROPIC_MODEL_ALIASES: Dict[str, str] = {
    "claude-sonnet-4-20250514": "claude-sonnet-4-6",
    "claude-opus-4-20250514": "claude-opus-4-8",
}


def resolve_anthropic_chat_model(chat_model: str) -> str:
    """Return the live Anthropic API model id (resolves retired aliases)."""
    m = (chat_model or "").strip()
    return ANTHROPIC_MODEL_ALIASES.get(m, m)

OPENAI_MAX_TOKENS: Dict[str, int] = {
    "gpt-4o": 16384,
    "gpt-4o-mini": 16384,
    "o3-mini": 100000,
    "gpt-5.5": 128000,
    "gpt-5.5-pro": 128000,
    "gpt-5.3-codex": 128000,
    "gpt-5.2-codex": 128000,
    "gpt-5.1-codex-max": 128000,
    "gpt-5-codex": 128000,
}

# Override via env if OpenAI renames snapshots (see developers.openai.com/api/docs/models).
OPENAI_GPT55_MODEL = (os.getenv("OPENAI_GPT55_MODEL") or "gpt-5.5").strip() or "gpt-5.5"
OPENAI_CODEX_MODEL = (os.getenv("OPENAI_CODEX_MODEL") or "gpt-5.3-codex").strip() or "gpt-5.3-codex"


@dataclass(frozen=True)
class ModelStack:
    id: str
    label: str
    group: str
    provider: str
    chat_model: str
    embedding_profile: str
    description: str
    default: bool = False

    def to_api_dict(self) -> Dict[str, Any]:
        prof = EMBEDDING_PROFILES[self.embedding_profile]
        return {
            "id": self.id,
            "label": self.label,
            "group": self.group,
            "provider": self.provider,
            "chat_model": self.chat_model,
            "embedding_profile": self.embedding_profile,
            "embedding_model": prof["embedding_model"],
            "chroma_subdir": prof["chroma_subdir"],
            "description": self.description,
            "default": self.default,
            "max_tokens": max_tokens_for_chat(self.provider, self.chat_model),
        }


_OPENAI_EMBED = "openai-small"


STACKS: List[ModelStack] = [
    ModelStack(
        id="anthropic:sonnet",
        label="Claude Sonnet 4.6",
        group="Anthropic",
        provider="anthropic",
        chat_model="claude-sonnet-4-6",
        embedding_profile="huggingface",
        description="Best balance of speed, cost, and intelligence",
        default=True,
    ),
    ModelStack(
        id="anthropic:sonnet-5",
        label="Claude Sonnet 5",
        group="Anthropic",
        provider="anthropic",
        chat_model="claude-sonnet-5",
        embedding_profile="huggingface",
        description="Latest Sonnet — adaptive thinking, best for coding and agents",
    ),
    ModelStack(
        id="anthropic:opus",
        label="Claude Opus 4.8",
        group="Anthropic",
        provider="anthropic",
        chat_model="claude-opus-4-8",
        embedding_profile="huggingface",
        description="Most capable for complex reasoning",
    ),
    ModelStack(
        id="anthropic:haiku",
        label="Claude Haiku 4.5",
        group="Anthropic",
        provider="anthropic",
        chat_model="claude-haiku-4-5-20251001",
        embedding_profile="huggingface",
        description="Fast and affordable",
    ),
    ModelStack(
        id="openai:gpt-4o",
        label="GPT-4o",
        group="OpenAI",
        provider="openai",
        chat_model="gpt-4o",
        embedding_profile=_OPENAI_EMBED,
        description="OpenAI flagship multimodal model",
    ),
    ModelStack(
        id="openai:gpt-4o-mini",
        label="GPT-4o mini",
        group="OpenAI",
        provider="openai",
        chat_model="gpt-4o-mini",
        embedding_profile=_OPENAI_EMBED,
        description="Faster, lower-cost OpenAI model",
    ),
    ModelStack(
        id="openai:o3-mini",
        label="o3-mini",
        group="OpenAI",
        provider="openai",
        chat_model="o3-mini",
        embedding_profile=_OPENAI_EMBED,
        description="Reasoning-focused OpenAI model",
    ),
    ModelStack(
        id="openai:gpt-5.5",
        label="GPT-5.5",
        group="OpenAI",
        provider="openai",
        chat_model=OPENAI_GPT55_MODEL,
        embedding_profile=_OPENAI_EMBED,
        description="Frontier model for complex work, coding, and reasoning",
    ),
    ModelStack(
        id="openai:codex",
        label="Codex",
        group="OpenAI",
        provider="openai",
        chat_model=OPENAI_CODEX_MODEL,
        embedding_profile=_OPENAI_EMBED,
        description="Agentic coding model optimized for Codex-style tasks",
    ),
]

STACK_BY_ID = {s.id: s for s in STACKS}


def _build_chat_model_to_stack() -> Dict[str, ModelStack]:
    mapping = {s.chat_model: s for s in STACKS}
    for legacy_id in ANTHROPIC_MODEL_ALIASES:
        resolved = resolve_anthropic_chat_model(legacy_id)
        if resolved in mapping:
            mapping[legacy_id] = mapping[resolved]
    return mapping


CHAT_MODEL_TO_STACK = _build_chat_model_to_stack()


def chroma_base_dir(app_dir: Optional[str] = None) -> Path:
    base = app_dir or os.path.dirname(os.path.abspath(__file__))
    return Path(base) / "chroma_db"


def normalize_embedding_profile(profile: Optional[str]) -> str:
    key = (profile or "").strip().lower()
    if not key:
        return default_embedding_profile()
    if key in EMBEDDING_PROFILES:
        return key
    if key in PROFILE_ALIASES:
        return PROFILE_ALIASES[key]
    return default_embedding_profile()


def default_embedding_profile() -> str:
    raw = (os.getenv("EMBEDDING_PROFILE_DEFAULT") or "huggingface").strip().lower()
    return normalize_embedding_profile(raw)


def embedding_tracker_suffix(profile_id: str) -> str:
    """Filename suffix before .json (e.g. '' or '.openai')."""
    prof = EMBEDDING_PROFILES[normalize_embedding_profile(profile_id)]
    return str(prof.get("tracker_suffix") or "")


def _provider_available(provider: str) -> bool:
    p = (provider or "").strip().lower()
    if p == "openai":
        return bool((os.getenv("OPENAI_API_KEY") or "").strip())
    if p == "anthropic":
        return bool((os.getenv("ANTHROPIC_API_KEY") or "").strip())
    return True


def default_stack_id() -> str:
    env_model = (os.getenv("MODEL_NAME") or "").strip()
    if env_model in CHAT_MODEL_TO_STACK:
        stack = CHAT_MODEL_TO_STACK[env_model]
        if _provider_available(stack.provider):
            return stack.id
    env_stack = (os.getenv("DEFAULT_STACK_ID") or "").strip()
    if env_stack in STACK_BY_ID and _provider_available(STACK_BY_ID[env_stack].provider):
        return env_stack

    # Prefer a provider with configured credentials (important for OpenAI-only deployments).
    for s in STACKS:
        if s.default and _provider_available(s.provider):
            return s.id
    for s in STACKS:
        if _provider_available(s.provider):
            return s.id

    # Final fallback keeps previous behavior if env vars are absent.
    for s in STACKS:
        if s.default:
            return s.id
    return STACKS[0].id


def resolve_stack(
    stack_id: Optional[str] = None,
    *,
    model: Optional[str] = None,
    embedding_profile: Optional[str] = None,
) -> ModelStack:
    """Resolve a stack from stack_id, legacy chat model id, or defaults."""
    sid = (stack_id or "").strip()
    if sid in STACK_BY_ID:
        stack = STACK_BY_ID[sid]
    else:
        chat = (model or "").strip()
        if chat in CHAT_MODEL_TO_STACK:
            stack = CHAT_MODEL_TO_STACK[chat]
        else:
            stack = STACK_BY_ID[default_stack_id()]

    # OpenAI stacks always use the single supported OpenAI embedding index.
    if stack.provider == "openai":
        embedding_profile = _OPENAI_EMBED

    if embedding_profile:
        prof = normalize_embedding_profile(embedding_profile)
        if prof != stack.embedding_profile:
            return ModelStack(
                id=stack.id,
                label=stack.label,
                group=stack.group,
                provider=stack.provider,
                chat_model=stack.chat_model,
                embedding_profile=prof,
                description=stack.description,
                default=stack.default,
            )
    return stack


def chroma_persist_directory(
    profile_id: str,
    app_dir: Optional[str] = None,
    *,
    for_write: bool = False,
) -> str:
    """
    Chroma persist_directory for a profile.

    for_write=True: canonical ingest path (always chroma_db/anthropic for Anthropic stacks).
    for_write=False: resolve existing data (legacy root or huggingface/ fallbacks for reads).
    """
    prof = EMBEDDING_PROFILES[normalize_embedding_profile(profile_id)]
    base = chroma_base_dir(app_dir)
    sub = prof["chroma_subdir"]
    nested = base / sub
    pid = prof["id"]

    if pid == "huggingface":
        anthropic = base / "anthropic"
        if for_write:
            anthropic.mkdir(parents=True, exist_ok=True)
            return str(anthropic)
        legacy_hf = base / "huggingface"
        for candidate in (anthropic, legacy_hf):
            if candidate.is_dir() and any(candidate.iterdir()):
                return str(candidate)
        if base.is_dir() and any(base.iterdir()):
            reserved = {"anthropic", "huggingface", "openai"}
            root_entries = [
                p
                for p in base.iterdir()
                if p.name not in reserved and not p.name.startswith(".")
            ]
            if any(p.is_file() and p.name == "chroma.sqlite3" for p in root_entries) or any(
                p.is_dir() for p in root_entries
            ):
                return str(base)
        anthropic.mkdir(parents=True, exist_ok=True)
        return str(anthropic)

    if for_write:
        nested.mkdir(parents=True, exist_ok=True)
        return str(nested)
    nested.parent.mkdir(parents=True, exist_ok=True)
    return str(nested)


def chroma_index_ready(profile_id: str, app_dir: Optional[str] = None) -> bool:
    """True when the canonical write path for this profile has index files."""
    path = Path(chroma_persist_directory(profile_id, app_dir, for_write=True))
    if not path.is_dir():
        return False
    try:
        return any(path.iterdir())
    except OSError:
        return False


def missing_index_message(profile_id: str) -> str:
    prof = EMBEDDING_PROFILES[normalize_embedding_profile(profile_id)]
    cli = prof["ingest_cli"]
    return (
        f"The vector index for embedding profile '{prof['id']}' "
        f"({prof['embedding_model']}) is not built. "
        f"Run: python ingest.py --embedding-profile {cli}"
    )


def is_anthropic_no_sampling_model(chat_model: str) -> bool:
    """Opus 4.7+ and Sonnet 5+ reject temperature/top_p/top_k — omit sampling params entirely."""
    m = resolve_anthropic_chat_model(chat_model).lower()
    if m in {"claude-sonnet-5", "claude-opus-4-8", "claude-opus-4-7"}:
        return True
    if m.startswith("claude-sonnet-5-"):
        return True
    if m.startswith("claude-opus-4-"):
        suffix = m.removeprefix("claude-opus-4-")
        head = suffix.split("-", 1)[0]
        if head.isdigit() and int(head) >= 7:
            return True
    return False


def is_openai_reasoning_model(chat_model: str) -> bool:
    """OpenAI reasoning/codex models reject arbitrary temperature."""
    m = (chat_model or "").strip().lower()
    if not m:
        return False
    if m.startswith("o1") or m.startswith("o3"):
        return True
    if "codex" in m:
        return True
    if m.startswith("gpt-5.5") or m.startswith("gpt-5.4"):
        return True
    return False


def max_tokens_for_chat(provider: str, chat_model: str) -> int:
    if provider == "openai":
        if chat_model in OPENAI_MAX_TOKENS:
            return OPENAI_MAX_TOKENS[chat_model]
        m = (chat_model or "").lower()
        if is_openai_reasoning_model(m):
            return 128000
        return 16384
    resolved = resolve_anthropic_chat_model(chat_model)
    return ANTHROPIC_MAX_TOKENS.get(resolved, ANTHROPIC_MAX_TOKENS.get(chat_model, 64000))


def stacks_for_api() -> Dict[str, Any]:
    default_id = default_stack_id()
    groups: Dict[str, List[Dict[str, Any]]] = {}
    flat: List[Dict[str, Any]] = []
    for s in STACKS:
        row = s.to_api_dict()
        row["default"] = s.id == default_id
        flat.append(row)
        groups.setdefault(s.group, []).append(row)
    return {
        "stacks": flat,
        "groups": [{"id": g.lower(), "label": g, "stacks": stacks} for g, stacks in groups.items()],
        "default_stack_id": default_id,
        "embedding_profiles": [
            {
                "id": p["id"],
                "label": p["label"],
                "embedding_model": p["embedding_model"],
                "chroma_subdir": p["chroma_subdir"],
                "index_ready": chroma_index_ready(p["id"]),
            }
            for p in EMBEDDING_PROFILES.values()
        ],
    }


def ingest_profiles_to_run(cli_arg: str) -> List[str]:
    """Expand --embedding-profile CLI value to profile ids."""
    arg = (cli_arg or "all").strip().lower()
    if arg == "all":
        return list(EMBEDDING_PROFILES.keys())
    normalized = PROFILE_ALIASES.get(arg, arg)
    if normalized not in EMBEDDING_PROFILES:
        supported = ", ".join((*EMBEDDING_PROFILES.keys(), "all"))
        raise ValueError(f"Unsupported embedding profile '{arg}'. Choose: {supported}")
    return [normalized]
