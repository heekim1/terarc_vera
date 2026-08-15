"""Remove outdated or deleted corpus documents from Chroma, trackers, and out/."""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from model_registry import EMBEDDING_PROFILES

logger = logging.getLogger(__name__)


def remove_corpus_out_dir(out_dir: os.PathLike | str) -> bool:
    """
    Delete out/<media>/<document_id>/ entirely (extracted_text.md, classifier.json, images/, etc.).
    """
    path = Path(out_dir)
    if not path.is_dir():
        return False
    shutil.rmtree(path, ignore_errors=True)
    return not path.exists()


def chroma_has_document_chunks(
    agent_instance: Any,
    embedding_profile: str,
    *,
    document_id: str,
    source_path: Optional[str] = None,
) -> bool:
    """True when Chroma already has at least one chunk for this corpus document."""
    from model_registry import chroma_index_ready, normalize_embedding_profile

    pid = normalize_embedding_profile(embedding_profile)
    if not chroma_index_ready(pid):
        return False
    vs = agent_instance.load_vector_store(pid)
    if vs is None:
        return False
    coll = getattr(vs, "_collection", None)
    if coll is None:
        return False
    doc_id = (document_id or "").strip()
    clauses: List[Dict[str, str]] = []
    if doc_id:
        clauses.append({"document_id": doc_id})
        clauses.append({"poster_id": doc_id})
    sp = (source_path or "").strip()
    if sp:
        clauses.append({"source": sp})
        clauses.append({"source_path": sp})
    for where in clauses:
        try:
            got = coll.get(where=where, include=[])
            if got.get("ids"):
                return True
        except Exception:
            continue
    return False


def _source_path_variants(
    *,
    source_path: Optional[str] = None,
    local_abs_path: Optional[str] = None,
) -> List[str]:
    """All metadata source/source_path values that may identify one corpus file."""
    paths: List[str] = []
    seen: set[str] = set()
    for raw in (source_path, local_abs_path):
        s = (raw or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        paths.append(s)
    return paths


def chroma_profiles_still_indexed(
    agent_instance: Any,
    *,
    document_id: str,
    source_path: Optional[str] = None,
    local_abs_path: Optional[str] = None,
    embedding_profiles: Optional[List[str]] = None,
) -> int:
    """Number of embedding profiles that still have at least one chunk for this document."""
    from model_registry import EMBEDDING_PROFILES, chroma_index_ready, normalize_embedding_profile

    doc_id = (document_id or "").strip()
    if not doc_id:
        return 0
    profiles = embedding_profiles or list(EMBEDDING_PROFILES.keys())
    variants = _source_path_variants(source_path=source_path, local_abs_path=local_abs_path)
    still = 0
    for pid in profiles:
        norm = normalize_embedding_profile(pid)
        if not chroma_index_ready(norm):
            continue
        found = chroma_has_document_chunks(
            agent_instance, norm, document_id=doc_id, source_path=source_path
        )
        if not found:
            for sp in variants:
                if chroma_has_document_chunks(
                    agent_instance, norm, document_id=doc_id, source_path=sp
                ):
                    found = True
                    break
        if found:
            still += 1
    return still


def ensure_document_purged_from_chroma(
    agent_instance: Any,
    *,
    document_id: str,
    source_path: Optional[str] = None,
    local_abs_path: Optional[str] = None,
    embedding_profiles: Optional[List[str]] = None,
) -> int:
    """
    Delete all Chroma rows for a document across profiles; retry until none remain.
    Returns total chunks removed.
    """
    removed_total = 0
    for _ in range(3):
        removed = purge_corpus_document_embeddings(
            agent_instance,
            document_id=document_id,
            source_path=source_path or "",
            local_abs_path=local_abs_path,
            embedding_profiles=embedding_profiles,
        )
        removed_total += removed
        if chroma_profiles_still_indexed(
            agent_instance,
            document_id=document_id,
            source_path=source_path,
            local_abs_path=local_abs_path,
            embedding_profiles=embedding_profiles,
        ) == 0:
            break
    remaining = chroma_profiles_still_indexed(
        agent_instance,
        document_id=document_id,
        source_path=source_path,
        local_abs_path=local_abs_path,
        embedding_profiles=embedding_profiles,
    )
    if remaining:
        logger.error(
            "Chroma still has chunks for purged document %r (profiles=%s)",
            document_id,
            remaining,
        )
        print(
            f"⚠️  Chroma purge incomplete for {document_id!r} — "
            f"still indexed in {remaining} profile(s)",
            flush=True,
        )
    return removed_total


def purge_corpus_document_embeddings(
    agent_instance: Any,
    *,
    document_id: str,
    source_path: str,
    local_abs_path: Optional[str] = None,
    embedding_profiles: Optional[List[str]] = None,
) -> int:
    """Delete Chroma chunks for one document across embedding profiles."""
    from server import _delete_chroma_chunks_for_document

    profiles = embedding_profiles or list(EMBEDDING_PROFILES.keys())
    path_variants = _source_path_variants(
        source_path=source_path,
        local_abs_path=local_abs_path,
    )
    removed = 0
    for pid in profiles:
        for sp in path_variants or [source_path]:
            removed += _delete_chroma_chunks_for_document(
                agent_instance,
                pid,
                poster_id=document_id,
                document_id=document_id,
                source_path=sp,
            )
    return removed


def _corpus_media_subdir(media_bucket: str) -> str:
    return (media_bucket or "pdf").strip().lower()


def corpus_source_file_exists(
    resources_root: str,
    *,
    resource_type: str,
    category: str,
    media_bucket: str,
    basename: str,
) -> bool:
    sub = _corpus_media_subdir(media_bucket)
    path = Path(resources_root) / resource_type / category / sub / basename
    return path.is_file()


def _tracker_basename(tracker_key: str) -> str:
    return tracker_key.rsplit("|", 1)[-1]


def _tracker_entry_matches_group(
    tracker_key: str,
    *,
    resource_type: str,
    category: Optional[str] = None,
) -> bool:
    parts = tracker_key.split("|")
    if len(parts) < 3 or parts[0] != resource_type.strip():
        return False
    if category is not None and parts[1] != category.strip():
        return False
    return True


def remove_tracker_keys(
    tracked: Dict[str, Any],
    keys: Set[str],
) -> int:
    n = 0
    for key in list(keys):
        if key in tracked:
            tracked.pop(key, None)
            n += 1
    return n


def purge_corpus_input_artifacts(
    agent_instance: Any,
    inp: Any,
    *,
    resources_root: str,
    media_bucket: str,
    embedding_profiles: Optional[List[str]] = None,
    tracked: Optional[Dict[str, Any]] = None,
    hf_tracked: Optional[Dict[str, Any]] = None,
    tracker_key: Optional[str] = None,
    delete_out_dir: bool = True,
) -> Dict[str, Any]:
    """
    Drop one corpus document from Chroma (all profiles), optional tracker dicts, and out/.
    """
    from .resources_layout import corpus_tracker_key

    path = str(inp.abs_path.resolve())
    key = tracker_key or corpus_tracker_key(inp.resource_type, inp.category, path)
    removed_chunks = purge_corpus_document_embeddings(
        agent_instance,
        document_id=inp.document_id,
        source_path=inp.app_source_path,
        local_abs_path=str(inp.abs_path.resolve()),
        embedding_profiles=embedding_profiles,
    )
    tracker_removed = 0
    if tracked is not None:
        tracker_removed += remove_tracker_keys(tracked, {key})
    if hf_tracked is not None:
        tracker_removed += remove_tracker_keys(hf_tracked, {key})

    out_dir = str(inp.out_dir)
    out_removed = False
    if delete_out_dir and out_dir:
        out_removed = remove_corpus_out_dir(out_dir)

    basename = os.path.basename(path)
    logger.info(
        "Purged corpus document %s/%s/%s (chunks=%s tracker=%s out=%s)",
        inp.resource_type,
        inp.category,
        basename,
        removed_chunks,
        tracker_removed,
        out_removed,
    )
    return {
        "tracker_key": key,
        "basename": basename,
        "removed_chunks": removed_chunks,
        "tracker_removed": tracker_removed,
        "out_dir_removed": out_removed,
    }


def purge_orphan_tracker_entries(
    agent_instance: Any,
    *,
    resources_root: str,
    resource_type: str,
    media_bucket: str,
    tracked: Dict[str, Any],
    hf_tracked: Optional[Dict[str, Any]] = None,
    active_tracker_keys: Optional[Set[str]] = None,
    active_inputs: Optional[List[Any]] = None,
    embedding_profiles: Optional[List[str]] = None,
    scope_category: Optional[str] = None,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """
    Remove tracker rows whose source file is gone, or that belong to a superseded version series.
    """
    from .resources_layout import filename_has_version_suffix, logical_document_series

    active = active_tracker_keys or set()
    active_series: Dict[tuple[str, str], str] = {}
    for inp in active_inputs or []:
        category = str(getattr(inp, "category", "") or "")
        doc_id = str(getattr(inp, "document_id", "") or "")
        if category and doc_id:
            active_series[(category, logical_document_series(doc_id))] = doc_id

    purged: List[Dict[str, Any]] = []
    keys = set(tracked.keys())
    if hf_tracked:
        keys |= set(hf_tracked.keys())

    for key in sorted(keys):
        if not _tracker_entry_matches_group(
            key, resource_type=resource_type, category=scope_category
        ):
            continue
        if key in active:
            continue
        entry = tracked.get(key) or (hf_tracked or {}).get(key)
        if not isinstance(entry, dict):
            entry = {}
        category = str(entry.get("category") or key.split("|")[1])
        basename = _tracker_basename(key)
        document_id = str(entry.get("document_id") or Path(basename).stem)
        series_key = (category, logical_document_series(document_id))
        active_doc_id = active_series.get(series_key)
        superseded = bool(
            active_doc_id
            and active_doc_id != document_id
            and filename_has_version_suffix(active_doc_id)
        )
        if not force and not superseded and corpus_source_file_exists(
            resources_root,
            resource_type=resource_type,
            category=category,
            media_bucket=media_bucket,
            basename=basename,
        ):
            continue

        source_path = str(entry.get("source_path") or "")
        if not source_path:
            source_path = f"/app/resources/{resource_type}/{category}/{_corpus_media_subdir(media_bucket)}/{basename}"

        removed_chunks = purge_corpus_document_embeddings(
            agent_instance,
            document_id=document_id,
            source_path=source_path,
            embedding_profiles=embedding_profiles,
        )
        remove_tracker_keys(tracked, {key})
        if hf_tracked is not None:
            remove_tracker_keys(hf_tracked, {key})

        out_dir = Path(resources_root) / resource_type / category / "out" / media_bucket / document_id
        out_removed = remove_corpus_out_dir(out_dir)

        purged.append(
            {
                "tracker_key": key,
                "basename": basename,
                "removed_chunks": removed_chunks,
                "out_dir_removed": out_removed,
                "reason": "superseded" if superseded else "orphan",
            }
        )
        logger.info(
            "Purged %s corpus tracker entry %s (chunks=%s out=%s)",
            "superseded" if superseded else "orphan",
            key,
            removed_chunks,
            out_removed,
        )
    return purged


def _load_embedding_tracker(tracker_file: str) -> Dict[str, Any]:
    import json

    if not os.path.isfile(tracker_file):
        return {"version": 0, "files": {}}
    try:
        with open(tracker_file, "r", encoding="utf-8") as f:
            raw = f.read()
        if not raw.strip():
            return {"version": 0, "files": {}}
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {"version": 0, "files": {}}
        files = data.get("files")
        if not isinstance(files, dict):
            data["files"] = {}
        return data
    except (json.JSONDecodeError, OSError, UnicodeDecodeError, TypeError):
        return {"version": 0, "files": {}}


def _save_embedding_tracker(tracker_file: str, version: int, files: Dict[str, Any]) -> None:
    import json

    categories: Dict[str, int] = {}
    for entry in files.values():
        if isinstance(entry, dict):
            cat = (entry.get("category") or "").strip()
            if cat:
                categories[cat] = categories.get(cat, 0) + 1
    payload: Dict[str, Any] = {"version": version, "files": files}
    if categories:
        payload["categories"] = categories
    with open(tracker_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _delete_chroma_where(
    agent_instance: Any,
    embedding_profile: str,
    where: Dict[str, Any],
) -> int:
    """Delete Chroma rows matching a metadata filter."""
    from model_registry import chroma_index_ready, normalize_embedding_profile

    pid = normalize_embedding_profile(embedding_profile)
    if not where or not chroma_index_ready(pid):
        return 0
    vs = agent_instance.load_vector_store(pid)
    if vs is None:
        return 0
    coll = getattr(vs, "_collection", None)
    if coll is None:
        return 0
    try:
        pre = coll.get(where=where, include=[])
        ids = pre.get("ids") or []
        if ids:
            coll.delete(ids=ids)
        return len(ids)
    except Exception as exc:
        logger.warning("[%s] Chroma delete failed where=%s: %s", pid, where, exc)
        return 0


def purge_chroma_scope(
    agent_instance: Any,
    *,
    resource_type: str,
    category: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    embedding_profiles: Optional[List[str]] = None,
) -> int:
    """
    Remove Chroma chunks for a resource type / category using metadata filters and
    known document_ids (catalog + tracker).
    """
    rt = (resource_type or "").strip()
    if not rt:
        return 0
    profiles = embedding_profiles or list(EMBEDDING_PROFILES.keys())
    removed = 0
    where_clauses: List[Dict[str, Any]] = [{"resource_type": rt}]
    if category is not None:
        cat = category.strip()
        where_clauses.append({"$and": [{"resource_type": rt}, {"category": cat}]})
    path_needle = f"/resources/{rt}/"
    if category is not None:
        path_needle = f"/resources/{rt}/{category.strip()}/"
    where_clauses.extend(
        [
            {"source_path": {"$contains": path_needle}},
            {"source": {"$contains": path_needle}},
        ]
    )
    seen_ids: Set[str] = set()
    for pid in profiles:
        for where in where_clauses:
            removed += _delete_chroma_where(agent_instance, pid, where)
        for doc_id in document_ids or []:
            d = (doc_id or "").strip()
            if not d or d in seen_ids:
                continue
            seen_ids.add(d)
            removed += ensure_document_purged_from_chroma(
                agent_instance,
                document_id=d,
                embedding_profiles=profiles,
            )
    return removed


def _purge_tracker_dict_scope(
    agent_instance: Any,
    *,
    resources_root: str,
    resource_type: str,
    media_bucket: str,
    tracked: Dict[str, Any],
    category: Optional[str] = None,
    embedding_profiles: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    active_keys: Set[str] = set()
    return purge_orphan_tracker_entries(
        agent_instance,
        resources_root=resources_root,
        resource_type=resource_type,
        media_bucket=media_bucket,
        tracked=tracked,
        active_tracker_keys=active_keys,
        active_inputs=[],
        embedding_profiles=embedding_profiles,
        scope_category=category,
        force=True,
    )


def purge_corpus_scope(
    agent_instance: Any,
    *,
    resources_root: str,
    tracker_dir: Optional[str] = None,
    resource_type: str,
    category: Optional[str] = None,
    embedding_profiles: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Remove all Chroma chunks, tracker rows, and out/ artifacts for a resource
    type or a single category within it.
    """
    from .resources_layout import iter_tracker_paths_for_bucket

    root = (resources_root or "").strip()
    if not root:
        raise ValueError("resources root is not configured")
    rt = (resource_type or "").strip()
    if not rt:
        raise ValueError("resource type is required")
    tracker_root = (tracker_dir or root).strip()
    profiles = embedding_profiles or list(EMBEDDING_PROFILES.keys())
    purged_items: List[Dict[str, Any]] = []
    tracker_files_updated = 0

    from catalog.catalog_sqlite import (
        catalog_document_ids_in_scope,
        delete_catalog_documents_scope,
        remove_catalog_json_scope,
    )

    catalog_doc_ids = catalog_document_ids_in_scope(rt, category=category)
    tracker_doc_ids: List[str] = []

    for media_bucket in ("pdf", "png", "doc"):
        for tracker_path in iter_tracker_paths_for_bucket(tracker_root, rt, media_bucket):
            tracker = _load_embedding_tracker(str(tracker_path))
            tracked: Dict[str, Any] = dict(tracker.get("files") or {})
            if not tracked:
                continue
            for key, entry in tracked.items():
                if not _tracker_entry_matches_group(
                    key, resource_type=rt, category=category
                ):
                    continue
                if isinstance(entry, dict):
                    doc_id = str(entry.get("document_id") or "").strip()
                    if doc_id:
                        tracker_doc_ids.append(doc_id)
                else:
                    tracker_doc_ids.append(Path(_tracker_basename(key)).stem)
            items = _purge_tracker_dict_scope(
                agent_instance,
                resources_root=root,
                resource_type=rt,
                media_bucket=media_bucket,
                tracked=tracked,
                category=category,
                embedding_profiles=profiles,
            )
            if items:
                version = int(tracker.get("version", 0) or 0)
                _save_embedding_tracker(str(tracker_path), version, tracked)
                tracker_files_updated += 1
                purged_items.extend(items)

    chroma_removed = purge_chroma_scope(
        agent_instance,
        resource_type=rt,
        category=category,
        document_ids=sorted(set(catalog_doc_ids + tracker_doc_ids)),
        embedding_profiles=profiles,
    )
    catalog_sqlite_removed = delete_catalog_documents_scope(rt, category=category)
    catalog_json_removed = remove_catalog_json_scope(rt, category=category)
    llm_cache_removed = clear_llm_cache()

    removed_chunks = sum(int(item.get("removed_chunks") or 0) for item in purged_items)
    return {
        "resource_type": rt,
        "category": category,
        "purged_documents": len(purged_items),
        "removed_chunks": removed_chunks,
        "chroma_removed_chunks": chroma_removed,
        "catalog_sqlite_removed": catalog_sqlite_removed,
        "catalog_json_removed": catalog_json_removed,
        "tracker_files_updated": tracker_files_updated,
        "llm_cache_rows_removed": llm_cache_removed,
        "items": purged_items,
    }


def _purge_tracker_file_orphans(
    agent_instance: Any,
    *,
    resources_root: str,
    tracker_path: Path,
    embedding_profiles: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    from .resources_layout import media_bucket_from_tracker_filename, resource_type_from_tracker_keys

    media_bucket = media_bucket_from_tracker_filename(tracker_path.name)
    if not media_bucket:
        return []
    tracker = _load_embedding_tracker(str(tracker_path))
    tracked: Dict[str, Any] = dict(tracker.get("files") or {})
    if not tracked:
        return []
    resource_type = resource_type_from_tracker_keys(tracked)
    if not resource_type:
        return []
    items = purge_orphan_tracker_entries(
        agent_instance,
        resources_root=resources_root,
        resource_type=resource_type,
        media_bucket=media_bucket,
        tracked=tracked,
        active_tracker_keys=set(),
        active_inputs=[],
        embedding_profiles=embedding_profiles,
        force=False,
    )
    if items:
        version = int(tracker.get("version", 0) or 0)
        _save_embedding_tracker(str(tracker_path), version, tracked)
    return items


def _find_orphan_catalog_document_ids(resources_root: str) -> List[str]:
    from catalog.catalog_sqlite import (
        catalog_distinct_resource_types,
        catalog_document_ids_in_scope,
        catalog_source_path_local,
        iter_catalog_document_rows,
    )
    from .resources_layout import builtin_resource_types, list_resource_type_dirs

    on_disk_types = set(list_resource_type_dirs(resources_root))
    root = Path(resources_root)
    orphans: List[str] = []
    seen: Set[str] = set()

    for rt in catalog_distinct_resource_types():
        type_dir = root / rt
        if rt not in on_disk_types and not type_dir.is_dir() and rt not in builtin_resource_types():
            for doc_id in catalog_document_ids_in_scope(rt):
                if doc_id not in seen:
                    seen.add(doc_id)
                    orphans.append(doc_id)
            continue

    for row in iter_catalog_document_rows():
        doc_id = row["document_id"]
        if not doc_id or doc_id in seen:
            continue
        local = catalog_source_path_local(row["source_path"], resources_root)
        if local is not None and not local.is_file():
            seen.add(doc_id)
            orphans.append(doc_id)
            continue
        rt = row["resource_type"]
        cat = row["category"]
        if rt and not (root / rt).is_dir() and rt not in builtin_resource_types():
            seen.add(doc_id)
            orphans.append(doc_id)
            continue
        if rt and cat and not (root / rt / cat).is_dir():
            seen.add(doc_id)
            orphans.append(doc_id)
    return orphans


def prune_orphan_catalog_scanned_paths(resources_root: str) -> int:
    """Drop .catalog_scanned_file.json rows whose source files no longer exist."""
    from catalog.catalog_sqlite import catalog_json_path, catalog_source_path_local

    tracker_path = Path(catalog_json_path()).with_name(".catalog_scanned_file.json")
    if not tracker_path.is_file():
        return 0
    try:
        data = json.loads(tracker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict):
        return 0
    kept: Dict[str, Any] = {}
    removed = 0
    for source_path, stamp in files.items():
        local = catalog_source_path_local(str(source_path), resources_root)
        if local is not None and not local.is_file():
            removed += 1
            continue
        kept[source_path] = stamp
    if removed:
        payload = dict(data)
        payload["files"] = kept
        tracker_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Pruned %s orphan path(s) from .catalog_scanned_file.json", removed)
    return removed


def _llm_cache_db_path() -> Path:
    return Path(__file__).resolve().parent.parent / ".langchain_cache.db"


def llm_cache_terms_for_document(
    *,
    document_id: str = "",
    filename: str = "",
    source_path: str = "",
) -> List[str]:
    """
    Cache needles for one corpus file, including the logical version series.

    Deleting FAQ_v2.0b must also invalidate rows that only mention FAQ_v1.0b /
    Predicine_Bioinformatics_FAQ, otherwise stale Q&A survives re-ingest.
    """
    from .resources_layout import logical_document_series

    terms: List[str] = []
    for raw in (document_id, filename, source_path):
        s = (raw or "").strip()
        if s:
            terms.append(s)
    stem = (document_id or "").strip()
    if not stem and filename:
        stem = Path(filename).stem
    if stem:
        series = logical_document_series(stem)
        if series:
            terms.append(series)
        terms.append(stem)
    # Basename without extension helps match prose citations.
    if filename:
        terms.append(Path(filename).stem)
    return sorted({t for t in terms if t})


def clear_llm_cache() -> int:
    """Delete all LangChain SQLite cache rows (full corpus Q&A invalidation)."""
    cache_path = _llm_cache_db_path()
    if not cache_path.is_file():
        return 0
    removed = 0
    try:
        conn = sqlite3.connect(str(cache_path))
        try:
            for table in ("full_llm_cache", "full_md5_llm_cache"):
                cur = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                )
                if not cur.fetchone():
                    continue
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                conn.execute(f"DELETE FROM {table}")
                removed += int(count or 0)
            conn.commit()
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Could not clear LLM cache: %s", exc)
        return 0
    if removed:
        logger.info("Cleared %s LLM cache row(s) after corpus change", removed)
    return removed


def purge_llm_cache_matching(terms: List[str]) -> int:
    """Remove cached LLM Q&A rows whose prompt/response mention purged corpus ids."""
    needles = sorted({(t or "").strip() for t in terms if (t or "").strip()})
    if not needles:
        return 0
    cache_path = _llm_cache_db_path()
    if not cache_path.is_file():
        return 0
    removed = 0
    try:
        conn = sqlite3.connect(str(cache_path))
        try:
            for table in ("full_llm_cache", "full_md5_llm_cache"):
                cur = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                )
                if not cur.fetchone():
                    continue
                cols = [
                    r[1]
                    for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
                ]
                if "prompt" not in cols or "response" not in cols:
                    continue
                rows = conn.execute(f"SELECT rowid, prompt, response FROM {table}").fetchall()
                for rowid, prompt, response in rows:
                    blob = f"{prompt or ''}\n{response or ''}".lower()
                    if any(n.lower() in blob for n in needles):
                        conn.execute(f"DELETE FROM {table} WHERE rowid = ?", (rowid,))
                        removed += 1
            conn.commit()
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Could not purge LLM cache entries: %s", exc)
        return 0
    if removed:
        logger.info("Purged %s LLM cache row(s) matching removed corpus terms", removed)
    return removed


def purge_orphaned_corpus_index(agent_instance: Any) -> Dict[str, Any]:
    """
    Remove stale tracker rows, Chroma chunks, and catalog entries whose source
    files or resource folders no longer exist on disk (e.g. after a manual delete).
    """
    from catalog.catalog_sqlite import (
        catalog_distinct_resource_types,
        delete_catalog_document_ids,
    )
    from .resources_layout import (
        builtin_resource_types,
        list_resource_type_dirs,
        resolve_resources_root,
    )

    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")

    profiles = list(EMBEDDING_PROFILES.keys())
    tracker_purged: List[Dict[str, Any]] = []
    tracker_files_updated = 0
    seen_tracker_paths: Set[str] = set()

    tracker_root = Path(root)
    if tracker_root.is_dir():
        for tracker_path in sorted(tracker_root.glob(".*_*_embedded_files*.json")):
            tp = str(tracker_path.resolve())
            if tp in seen_tracker_paths:
                continue
            seen_tracker_paths.add(tp)
            items = _purge_tracker_file_orphans(
                agent_instance,
                resources_root=root,
                tracker_path=tracker_path,
                embedding_profiles=profiles,
            )
            if items:
                tracker_files_updated += 1
                tracker_purged.extend(items)

    on_disk_types = set(list_resource_type_dirs(root))
    removed_types: List[str] = []
    type_scope_stats: List[Dict[str, Any]] = []
    for rt in catalog_distinct_resource_types():
        if rt in on_disk_types or (Path(root) / rt).is_dir() or rt in builtin_resource_types():
            continue
        removed_types.append(rt)
        type_scope_stats.append(
            purge_corpus_scope(
                agent_instance,
                resources_root=root,
                tracker_dir=root,
                resource_type=rt,
                category=None,
                embedding_profiles=profiles,
            )
        )

    orphan_doc_ids = _find_orphan_catalog_document_ids(root)
    catalog_removed = delete_catalog_document_ids(orphan_doc_ids)
    chroma_orphan_removed = 0
    for doc_id in orphan_doc_ids:
        chroma_orphan_removed += ensure_document_purged_from_chroma(
            agent_instance,
            document_id=doc_id,
            embedding_profiles=profiles,
        )

    cache_terms: List[str] = list(orphan_doc_ids)
    for rt in removed_types:
        cache_terms.append(rt)
        cache_terms.append(f"/resources/{rt}/")
    for item in tracker_purged:
        cache_terms.append(str(item.get("basename") or ""))
        key = str(item.get("tracker_key") or "")
        if key:
            cache_terms.append(Path(key.rsplit("|", 1)[-1]).stem)
    catalog_scanned_removed = prune_orphan_catalog_scanned_paths(root)
    llm_cache_removed = purge_llm_cache_matching(cache_terms)
    # Also wipe remaining Q&A cache — orphan repair means the searchable corpus changed.
    if (
        tracker_purged
        or orphan_doc_ids
        or removed_types
        or any(int(s.get("purged_documents") or 0) for s in type_scope_stats)
    ):
        llm_cache_removed += clear_llm_cache()

    removed_chunks = sum(int(item.get("removed_chunks") or 0) for item in tracker_purged)
    removed_chunks += sum(int(s.get("removed_chunks") or 0) for s in type_scope_stats)
    removed_chunks += chroma_orphan_removed

    return {
        "tracker_purged_documents": len(tracker_purged),
        "tracker_files_updated": tracker_files_updated,
        "removed_resource_types": removed_types,
        "orphan_catalog_documents": len(orphan_doc_ids),
        "catalog_documents_removed": catalog_removed
        + sum(int(s.get("catalog_sqlite_removed") or 0) for s in type_scope_stats),
        "catalog_scanned_paths_removed": catalog_scanned_removed,
        "llm_cache_rows_removed": llm_cache_removed,
        "removed_chunks": removed_chunks,
        "type_scopes": type_scope_stats,
        "tracker_items": tracker_purged,
    }
