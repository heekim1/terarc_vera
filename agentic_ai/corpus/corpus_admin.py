"""Admin corpus layout: list/create resource types & categories, upload files."""

from __future__ import annotations

import os
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import UploadFile

from .resources_layout import (
    builtin_resource_types,
    _MEDIA_EXTS_IMAGE,
    _MEDIA_EXTS_PDF,
    category_has_ingested_files,
    create_category_dirs,
    create_resource_type_dir,
    is_category_directly_locked,
    is_category_admin_locked,
    is_resource_type_admin_locked,
    list_all_resource_types,
    list_category_dirs,
    list_resource_type_dirs,
    media_path,
    parse_category_folder,
    pending_ingest_file_count,
    list_pending_ingest_files,
    list_purged_on_disk_files,
    resolve_resources_root,
    resource_type_has_ingested_files,
    set_category_admin_locked,
    set_resource_type_admin_locked,
    validate_category_name,
    validate_resource_type_name,
)

_MEDIA_BUCKETS = ("pdf", "png", "doc")
_PDF_EXTS = frozenset({".pdf"})
_PNG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_DOC_EXTS = frozenset({".docx"})
# Keep Unicode letters/digits (Hangul, CJK, …), underscore, dot, hyphen.
# Strip path separators and other filesystem-hostile characters.
_SAFE_FILENAME_RE = re.compile(r"[^\w.\-]+", flags=re.UNICODE)


def validate_resource_type(resource_type: str) -> str:
    """Existing resource type (built-in or on disk)."""
    rt = validate_resource_type_name(resource_type)
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    if rt in builtin_resource_types():
        return rt
    if rt not in list_resource_type_dirs(root):
        raise ValueError(f"unknown resource type: {rt}")
    return rt


def validate_new_resource_type_name(resource_type: str) -> str:
    rt = validate_resource_type_name(resource_type, for_create=True)
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    if rt in builtin_resource_types() or (Path(root) / rt).is_dir():
        raise ValueError(f"resource type already exists: {rt}")
    return rt


def validate_media_bucket(bucket: str) -> str:
    b = (bucket or "").strip().lower()
    if b not in _MEDIA_BUCKETS:
        raise ValueError("media bucket must be pdf, png, or doc")
    return b


def _safe_filename(name: str) -> str:
    # NFC so macOS NFD Hangul (e.g. ㄱ+ㅐ) matches Linux/NFC listings.
    base = unicodedata.normalize("NFC", os.path.basename((name or "").strip()))
    if not base or base.startswith("."):
        raise ValueError("invalid upload filename")
    stem, ext = os.path.splitext(base)
    stem = _SAFE_FILENAME_RE.sub("_", stem).strip("._") or "upload"
    ext = ext.lower()
    return f"{stem}{ext}"


def _list_media_files(media_dir: Path, exts: frozenset) -> List[Dict[str, Any]]:
    if not media_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(media_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                st = p.stat()
                out.append(
                    {
                        "name": p.name,
                        "size_bytes": int(st.st_size),
                        "modified_at": float(st.st_mtime),
                    }
                )
            except OSError:
                out.append({"name": p.name, "size_bytes": 0})
    return out


def list_resources_layout(*, include_locked: bool = True) -> Dict[str, Any]:
    root = resolve_resources_root()
    if not root:
        return {"root": None, "resource_types": [], "pending_ingest_count": 0, "pending_files": []}

    pending_files = list_pending_ingest_files(root)
    pending_keys = {(p["resource_type"], p["category"], p["filename"]) for p in pending_files}
    purged_keys = list_purged_on_disk_files(root)

    def _mark_files(
        files: List[Dict[str, Any]], rt: str, cat: str, bucket: str
    ) -> List[Dict[str, Any]]:
        out_files: List[Dict[str, Any]] = []
        for f in files:
            row = dict(f)
            name = f["name"]
            row["pending_ingest"] = (rt, cat, name) in pending_keys
            row["purged"] = (rt, cat, bucket, name) in purged_keys
            out_files.append(row)
        return out_files

    types_out: List[Dict[str, Any]] = []
    for rt in list_all_resource_types(root):
        rt_on_disk = (Path(root) / rt).is_dir()
        rt_ingested = resource_type_has_ingested_files(root, rt) if rt_on_disk else False
        rt_admin_locked = is_resource_type_admin_locked(root, rt) if rt_on_disk else False
        if not include_locked and rt_admin_locked:
            continue
        categories: List[Dict[str, Any]] = []
        for cat in list_category_dirs(root, rt):
            cat_ingested = category_has_ingested_files(root, rt, cat)
            cat_admin_locked = is_category_admin_locked(root, rt, cat)
            cat_directly_locked = is_category_directly_locked(root, rt, cat)
            if not include_locked and cat_admin_locked:
                continue
            label, conference, year = parse_category_folder(cat)
            pdf_dir = media_path(root, rt, cat, "pdf")
            png_dir = media_path(root, rt, cat, "png")
            doc_dir = media_path(root, rt, cat, "doc")
            categories.append(
                {
                    "category": cat,
                    "label": label,
                    "conference": conference,
                    "year": year,
                    "ingested": cat_ingested,
                    "admin_locked": cat_admin_locked,
                    "directly_locked": cat_directly_locked,
                    "lock_inherited": cat_admin_locked and not cat_directly_locked,
                    "locked": cat_admin_locked,
                    "pdf_count": len(_list_media_files(pdf_dir, _PDF_EXTS)),
                    "png_count": len(_list_media_files(png_dir, _PNG_EXTS)),
                    "doc_count": len(_list_media_files(doc_dir, _DOC_EXTS)),
                    "pdf_files": _mark_files(_list_media_files(pdf_dir, _PDF_EXTS), rt, cat, "pdf"),
                    "png_files": _mark_files(_list_media_files(png_dir, _PNG_EXTS), rt, cat, "png"),
                    "doc_files": _mark_files(_list_media_files(doc_dir, _DOC_EXTS), rt, cat, "doc"),
                }
            )
        types_out.append(
            {
                "resource_type": rt,
                "builtin": rt in builtin_resource_types(),
                "on_disk": rt_on_disk,
                "ingested": rt_ingested,
                "admin_locked": rt_admin_locked,
                "locked": rt_admin_locked,
                "categories": categories,
            }
        )
    return {
        "root": root,
        "pending_ingest_count": len(pending_files),
        "pending_files": pending_files,
        "resource_types": types_out,
    }


def create_resource_type(resource_type: str) -> Dict[str, str]:
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_new_resource_type_name(resource_type)
    create_resource_type_dir(root, rt)
    return {"resource_type": rt}


def create_category(resource_type: str, category: str) -> Dict[str, str]:
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_resource_type(resource_type)
    cat = validate_category_name(category)
    if (Path(root) / rt / cat).is_dir():
        raise ValueError(f"category already exists: {cat}")
    create_category_dirs(root, rt, cat)
    return {"resource_type": rt, "category": cat}


async def save_uploads(
    resource_type: str,
    category: str,
    bucket: str,
    files: List[UploadFile],
) -> Dict[str, Any]:
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_resource_type(resource_type)
    cat = validate_category_name(category)
    if is_category_admin_locked(root, rt, cat):
        raise ValueError(f"category {cat} is locked — unlock it before uploading")
    b = validate_media_bucket(bucket)
    dest_dir = media_path(root, rt, cat, b)
    dest_dir.mkdir(parents=True, exist_ok=True)
    allowed = _PDF_EXTS if b == "pdf" else _DOC_EXTS if b == "doc" else _PNG_EXTS
    saved: List[str] = []
    for upload in files:
        if not upload.filename:
            continue
        fname = _safe_filename(upload.filename)
        ext = os.path.splitext(fname)[1].lower()
        if ext not in allowed:
            raise ValueError(f"unsupported file type for {b}: {fname}")
        target = dest_dir / fname
        data = await upload.read()
        if not data:
            raise ValueError(f"empty upload: {fname}")
        target.write_bytes(data)
        saved.append(fname)
    if not saved:
        raise ValueError("no files uploaded")
    return {"resource_type": rt, "category": cat, "bucket": b, "saved": saved}


def _purge_scope_and_remove_dir(
    agent_instance: Any,
    *,
    resources_root: str,
    resource_type: str,
    category: Optional[str],
    target_dir: Path,
) -> Dict[str, Any]:
    from .corpus_purge import purge_corpus_scope
    from .corpus_reload import mark_corpus_reload

    purge_stats = purge_corpus_scope(
        agent_instance,
        resources_root=resources_root,
        tracker_dir=resources_root,
        resource_type=resource_type,
        category=category,
    )
    removed_dir = False
    if target_dir.is_dir():
        shutil.rmtree(target_dir, ignore_errors=True)
        removed_dir = not target_dir.exists()
    mark_corpus_reload()
    return {
        "resource_type": resource_type,
        "category": category,
        "removed_dir": removed_dir,
        **purge_stats,
    }


def purge_orphaned_index(*, agent_instance: Any) -> Dict[str, Any]:
    from .corpus_purge import purge_orphaned_corpus_index
    from .corpus_reload import mark_corpus_reload

    stats = purge_orphaned_corpus_index(agent_instance)
    mark_corpus_reload()
    return stats


def delete_category(resource_type: str, category: str, *, agent_instance: Any) -> Dict[str, Any]:
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_resource_type(resource_type)
    cat = validate_category_name(category)
    if is_resource_type_admin_locked(root, rt):
        raise ValueError(f"resource type {rt} is locked — unlock it before deleting categories")
    if is_category_directly_locked(root, rt, cat):
        raise ValueError(f"category {cat} is locked — unlock it before deleting")
    target = Path(root) / rt / cat
    if not target.is_dir():
        raise ValueError(f"category not found: {cat}")
    return _purge_scope_and_remove_dir(
        agent_instance,
        resources_root=root,
        resource_type=rt,
        category=cat,
        target_dir=target,
    )


def delete_resource_type(resource_type: str, *, agent_instance: Any) -> Dict[str, Any]:
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_resource_type_name(resource_type)
    if rt in builtin_resource_types():
        raise ValueError(f"cannot delete built-in resource type: {rt}")
    if is_resource_type_admin_locked(root, rt):
        raise ValueError(f"resource type {rt} is locked — unlock it before deleting")
    if rt not in list_resource_type_dirs(root):
        raise ValueError(f"resource type not found: {rt}")
    target = Path(root) / rt
    return _purge_scope_and_remove_dir(
        agent_instance,
        resources_root=root,
        resource_type=rt,
        category=None,
        target_dir=target,
    )


def delete_uploaded_file(
    resource_type: str,
    category: str,
    bucket: str,
    filename: str,
    *,
    agent_instance: Any,
) -> Dict[str, Any]:
    """Delete one uploaded file and purge its ingest index (Chroma, tracker, catalog, out/)."""
    from catalog.catalog_sqlite import delete_catalog_document_ids
    from .corpus_purge import (
        _load_embedding_tracker,
        _save_embedding_tracker,
        clear_llm_cache,
        ensure_document_purged_from_chroma,
        prune_orphan_catalog_scanned_paths,
        purge_corpus_input_artifacts,
        remove_tracker_keys,
    )
    from .corpus_reload import mark_corpus_reload
    from model_registry import EMBEDDING_PROFILES, EXTRACT_TRACKER_PROFILE
    from .resources_layout import (
        corpus_input_for_media_file,
        corpus_tracker_key,
        iter_tracker_paths_for_bucket,
        resolve_embedding_tracker_path,
    )

    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_resource_type(resource_type)
    cat = validate_category_name(category)
    b = validate_media_bucket(bucket)
    if is_resource_type_admin_locked(root, rt):
        raise ValueError(f"resource type {rt} is locked — unlock it before deleting files")
    if is_category_admin_locked(root, rt, cat):
        raise ValueError(f"category {cat} is locked — unlock it before deleting files")

    inp = corpus_input_for_media_file(root, rt, cat, b, filename)
    fname = inp.abs_path.name
    media_bucket = b
    profiles = list(EMBEDDING_PROFILES.keys())
    tracker_key = corpus_tracker_key(rt, cat, str(inp.abs_path.resolve()))

    purge_stats = purge_corpus_input_artifacts(
        agent_instance,
        inp,
        resources_root=root,
        media_bucket=media_bucket,
        delete_out_dir=True,
    )
    tracker_files_updated = 0
    tracker_removed = int(purge_stats.get("tracker_removed") or 0)

    for tracker_path in iter_tracker_paths_for_bucket(root, rt, media_bucket):
        tracker = _load_embedding_tracker(str(tracker_path))
        tracked: Dict[str, Any] = dict(tracker.get("files") or {})
        removed = remove_tracker_keys(tracked, {tracker_key})
        if removed:
            version = int(tracker.get("version", 0) or 0)
            _save_embedding_tracker(str(tracker_path), version, tracked)
            tracker_files_updated += 1
            tracker_removed += removed

    hf_tracker_path = resolve_embedding_tracker_path(
        root, rt, media_bucket, embedding_profile=EXTRACT_TRACKER_PROFILE
    )
    if os.path.isfile(hf_tracker_path):
        tracker = _load_embedding_tracker(hf_tracker_path)
        tracked = dict(tracker.get("files") or {})
        removed = remove_tracker_keys(tracked, {tracker_key})
        if removed:
            version = int(tracker.get("version", 0) or 0)
            _save_embedding_tracker(hf_tracker_path, version, tracked)
            tracker_files_updated += 1
            tracker_removed += removed

    chroma_removed = int(purge_stats.get("removed_chunks") or 0)
    chroma_removed += ensure_document_purged_from_chroma(
        agent_instance,
        document_id=inp.document_id,
        source_path=inp.app_source_path,
        local_abs_path=str(inp.abs_path.resolve()),
        embedding_profiles=profiles,
    )
    catalog_removed = delete_catalog_document_ids([inp.document_id])
    # Stale "no info" answers often omit the deleted filename — clear the whole
    # LangChain Q&A cache after any corpus file delete.
    llm_cache_removed = clear_llm_cache()

    try:
        inp.abs_path.unlink()
    except OSError as exc:
        raise ValueError(f"could not delete file: {exc}") from exc

    catalog_scanned_removed = prune_orphan_catalog_scanned_paths(root)
    mark_corpus_reload()

    return {
        "resource_type": rt,
        "category": cat,
        "bucket": b,
        "filename": fname,
        "document_id": inp.document_id,
        "file_removed": True,
        "removed_chunks": chroma_removed,
        "tracker_removed": tracker_removed,
        "out_dir_removed": bool(purge_stats.get("out_dir_removed")),
        "catalog_documents_removed": catalog_removed,
        "catalog_scanned_paths_removed": catalog_scanned_removed,
        "llm_cache_rows_removed": llm_cache_removed,
        "tracker_files_updated": tracker_files_updated,
    }


def set_category_lock(resource_type: str, category: str, *, locked: bool) -> Dict[str, Any]:
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_resource_type(resource_type)
    cat = validate_category_name(category)
    set_category_admin_locked(root, rt, cat, locked=locked)
    from .corpus_reload import mark_corpus_reload

    mark_corpus_reload()
    return {
        "resource_type": rt,
        "category": cat,
        "admin_locked": locked,
        "directly_locked": locked,
        "locked": locked,
    }


def set_resource_type_lock(resource_type: str, *, locked: bool) -> Dict[str, Any]:
    root = resolve_resources_root()
    if not root:
        raise ValueError("resources root is not configured")
    rt = validate_resource_type(resource_type)
    if not (Path(root) / rt).is_dir():
        raise ValueError(f"resource type not found: {rt}")
    set_resource_type_admin_locked(root, rt, locked=locked)
    from .corpus_reload import mark_corpus_reload

    mark_corpus_reload()
    return {
        "resource_type": rt,
        "admin_locked": locked,
        "locked": locked,
    }
