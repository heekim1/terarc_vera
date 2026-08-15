"""Corpus access control: group → resource_type (+ optional category) scopes.

Performance model
-----------------
One Chroma ``where`` / one SQL ``AND`` clause per query. No second vector index
and no full-collection post-scan. Keyword hits are cheaply post-filtered with
the same allowlist.

Policy
------
- Superusers / ``CORPUS_ACL_ENABLED=false``: unrestricted.
- Built-in types from ``CORPUS_BUILTIN_RESOURCE_TYPES`` (default Flyer, Poster,
  Publication, Document) are **always public**.
- Users with **no** group membership: builtins only (not private custom types).
- Users in groups: builtins ∪ union of ``group_corpus_scopes``.
- Scope with ``category`` NULL/empty = entire resource type.
- Scope with category set = only that category under the type.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .resources_layout import (
    builtin_resource_types,
    content_type_for,
    list_all_resource_types,
    resolve_resources_root,
)


@dataclass(frozen=True)
class CorpusScope:
    resource_type: str
    category: Optional[str] = None  # None = whole type


@dataclass
class CorpusAcl:
    """Resolved allowlist for one request. ``unrestricted`` skips filters."""

    unrestricted: bool = False
    scopes: Tuple[CorpusScope, ...] = field(default_factory=tuple)

    @property
    def deny_all(self) -> bool:
        return (not self.unrestricted) and not self.scopes

    def resource_types(self) -> Set[str]:
        return {s.resource_type for s in self.scopes}

    def whole_types(self) -> Set[str]:
        return {s.resource_type for s in self.scopes if not s.category}

    def category_scopes(self) -> List[CorpusScope]:
        return [s for s in self.scopes if s.category]


def corpus_acl_enabled() -> bool:
    raw = (os.getenv("CORPUS_ACL_ENABLED") or "true").strip().lower()
    return raw in ("1", "true", "yes", "on")


def public_builtin_scopes() -> Tuple[CorpusScope, ...]:
    """Always-public corpus types (from env via ``builtin_resource_types()``)."""
    return tuple(CorpusScope(resource_type=rt) for rt in builtin_resource_types())


def merge_corpus_scopes(*scope_lists: Iterable[CorpusScope]) -> Tuple[CorpusScope, ...]:
    """Dedupe scopes; keep distinct (resource_type, category) pairs."""
    seen: Set[Tuple[str, str]] = set()
    out: List[CorpusScope] = []
    for scopes in scope_lists:
        for s in scopes:
            rt = (s.resource_type or "").strip()
            if not rt:
                continue
            cat = None if not s.category else str(s.category).strip() or None
            key = (rt, cat or "")
            if key in seen:
                continue
            seen.add(key)
            out.append(CorpusScope(resource_type=rt, category=cat))
    return tuple(out)


def resolve_corpus_acl(
    *,
    user_id: Optional[str],
    is_superuser: bool = False,
) -> CorpusAcl:
    """Build ACL for a user. Cheap: small SQL on auth.sqlite only."""
    if not corpus_acl_enabled() or is_superuser:
        return CorpusAcl(unrestricted=True)

    builtins = public_builtin_scopes()
    if not user_id:
        return CorpusAcl(unrestricted=False, scopes=builtins)

    from auth.auth_store import list_group_ids_for_user, list_corpus_scopes_for_groups

    group_ids = list_group_ids_for_user(user_id)
    group_scopes = list_corpus_scopes_for_groups(group_ids) if group_ids else []
    return CorpusAcl(
        unrestricted=False,
        scopes=merge_corpus_scopes(builtins, group_scopes),
    )


def content_types_for_resource_types(resource_types: Iterable[str]) -> List[str]:
    """Map resource types to Chroma content_type values (covers older chunks)."""
    out: Set[str] = set()
    media = ("pdf", "png", "jpg", "jpeg", "webp", "docx", "doc")
    for rt in resource_types:
        rt = (rt or "").strip()
        if not rt:
            continue
        for mf in media:
            out.add(content_type_for(rt, mf))
    return sorted(out)


def chroma_where_for_acl(acl: CorpusAcl, *, base: Optional[dict] = None) -> Optional[dict]:
    """
    Merge ACL into an optional base Chroma filter.

    Returns:
      - ``None`` → deny all (caller should skip search / return empty)
      - dict → use as Chroma ``where``
    """
    base = dict(base or {})
    if acl.unrestricted:
        return base or None

    if acl.deny_all:
        return None

    whole = sorted(acl.whole_types())
    cats = acl.category_scopes()
    # Types that only appear with category scopes (not covered by whole-type).
    cat_only_types = sorted({s.resource_type for s in cats if s.resource_type not in acl.whole_types()})

    or_clauses: List[dict] = []
    if whole:
        ctypes = content_types_for_resource_types(whole)
        or_clauses.append({"resource_type": {"$in": whole}})
        if ctypes:
            or_clauses.append({"content_type": {"$in": ctypes}})
    for s in cats:
        if s.resource_type in acl.whole_types():
            continue  # already covered
        or_clauses.append(
            {
                "$and": [
                    {"resource_type": s.resource_type},
                    {"category": s.category},
                ]
            }
        )
        # Also allow content_type match only when category metadata missing? Skip —
        # category-restricted docs must carry category.

    if not or_clauses:
        return None

    acl_clause: dict
    if len(or_clauses) == 1:
        acl_clause = or_clauses[0]
    else:
        acl_clause = {"$or": or_clauses}

    if not base:
        return acl_clause
    return {"$and": [base, acl_clause]}


def sql_acl_clause(acl: CorpusAcl, *, table_alias: str = "") -> Optional[str]:
    """
    Return SQL boolean expression (no leading AND), or:
      - ``None`` if unrestricted
      - ``\"0\"`` if deny-all
    """
    if acl.unrestricted:
        return None
    if acl.deny_all:
        return "0"

    prefix = f"{table_alias}." if table_alias else ""
    parts: List[str] = []
    whole = sorted(acl.whole_types())
    if whole:
        vals = ", ".join(_sql_quote(t) for t in whole)
        parts.append(f"{prefix}resource_type IN ({vals})")
    for s in acl.category_scopes():
        if s.resource_type in acl.whole_types():
            continue
        parts.append(
            f"({prefix}resource_type = {_sql_quote(s.resource_type)} "
            f"AND {prefix}category = {_sql_quote(s.category or '')})"
        )
    if not parts:
        return "0"
    return "(" + " OR ".join(parts) + ")"


def append_sql_acl(sql: str, acl: CorpusAcl, *, table_alias: str = "") -> str:
    clause = sql_acl_clause(acl, table_alias=table_alias)
    if clause is None:
        return sql
    stripped = (sql or "").strip().rstrip(";")
    lower = stripped.lower()
    # Insert before ORDER BY / LIMIT if present.
    for kw in (" order by ", " limit "):
        idx = lower.rfind(kw)
        if idx >= 0:
            head, tail = stripped[:idx], stripped[idx:]
            if " where " in head.lower():
                return f"{head} AND {clause}{tail}"
            return f"{head} WHERE {clause}{tail}"
    if " where " in lower:
        return f"{stripped} AND {clause}"
    return f"{stripped} WHERE {clause}"


def metadata_allowed(meta: Optional[Dict[str, Any]], acl: CorpusAcl) -> bool:
    if acl.unrestricted:
        return True
    if acl.deny_all:
        return False
    md = meta or {}
    rt = str(md.get("resource_type") or "").strip()
    cat = str(md.get("category") or "").strip() or None
    ctype = str(md.get("content_type") or "").strip().lower()

    if rt and rt in acl.whole_types():
        return True
    for s in acl.category_scopes():
        if rt == s.resource_type and cat == s.category:
            return True

    # Fallback for older chunks missing resource_type: map content_type → type.
    if ctype and not rt:
        for whole in acl.whole_types():
            allowed_ctypes = set(content_types_for_resource_types([whole]))
            if ctype in allowed_ctypes:
                return True
    return False


def filter_documents(docs: Sequence[Any], acl: CorpusAcl) -> List[Any]:
    if acl.unrestricted:
        return list(docs)
    return [d for d in docs if metadata_allowed(getattr(d, "metadata", None) or {}, acl)]


def list_scopeable_resource_types() -> List[str]:
    try:
        root = resolve_resources_root()
        return list_all_resource_types(root)
    except Exception:
        return list(builtin_resource_types())


def _sql_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def catalog_row_allowed(
    *,
    resource_type: Optional[str],
    category: Optional[str],
    acl: CorpusAcl,
) -> bool:
    return metadata_allowed(
        {"resource_type": resource_type or "", "category": category or ""},
        acl,
    )
