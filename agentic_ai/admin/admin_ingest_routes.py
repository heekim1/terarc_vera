"""Admin API: corpus layout, uploads, ingest + hot reload (superuser or curator)."""

from __future__ import annotations

import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .admin_routes import _ingest_curator_dep, _superuser_dep
from auth.auth_store import UserRow
from corpus.corpus_admin import (
    create_category,
    create_resource_type,
    delete_category,
    delete_resource_type,
    delete_uploaded_file,
    list_resources_layout,
    purge_orphaned_index,
    save_uploads,
    set_category_lock,
    set_resource_type_lock,
    validate_category_name,
    validate_media_bucket,
    validate_new_resource_type_name,
    validate_resource_type,
)
from corpus.corpus_reload import ensure_corpus_fresh
from ingest_jobs.ingest_job_store import claim_ingest_job, find_active_job, read_job, write_job

router = APIRouter(prefix="/admin/api/ingest", tags=["admin-ingest"])

JobStatus = Literal["queued", "running", "completed", "failed", "lost"]


class CategoryCreateRequest(BaseModel):
    resource_type: str = Field(..., description="Publication | Poster | Flyer | custom type")
    category: str = Field(..., min_length=1, max_length=120, description="e.g. AACR-2025")


class CategoryDeleteRequest(BaseModel):
    resource_type: str = Field(..., description="Publication | Poster | Flyer | custom type")
    category: str = Field(..., min_length=1, max_length=120, description="e.g. AACR-2025")


class ResourceTypeCreateRequest(BaseModel):
    resource_type: str = Field(
        ...,
        min_length=1,
        max_length=80,
        description="e.g. ClinicalReport, 임상보고서, 临床报告",
    )


class ResourceTypeDeleteRequest(BaseModel):
    resource_type: str = Field(
        ...,
        min_length=1,
        max_length=80,
        description="Custom resource type name (English, Korean, or Chinese)",
    )


class CategoryLockRequest(BaseModel):
    resource_type: str = Field(..., description="Publication | Poster | Flyer | custom type")
    category: str = Field(..., min_length=1, max_length=120)
    locked: bool = Field(..., description="True to lock uploads for curators")


class ResourceTypeLockRequest(BaseModel):
    resource_type: str = Field(..., min_length=1, max_length=80)
    locked: bool = Field(..., description="True to lock all categories under this type for curators")


class IngestRunRequest(BaseModel):
    embedding_profile: Literal["all", "huggingface", "openai-small"] = Field(
        "all",
        description="Embedding indexes to build",
    )


class FileDeleteRequest(BaseModel):
    resource_type: str = Field(..., description="Publication | Poster | Flyer | custom type")
    category: str = Field(..., min_length=1, max_length=120)
    bucket: str = Field(..., description="pdf | png | doc")
    filename: str = Field(..., min_length=1, max_length=255)


def _job_public(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": data.get("id"),
        "status": data.get("status"),
        "message": data.get("message", ""),
        "started_at": data.get("started_at"),
        "finished_at": data.get("finished_at"),
        "profiles": data.get("profiles") or [],
    }


def _spawn_ingest_subprocess(job_id: str, profile_arg: str) -> None:
    """Run ingest in a detached subprocess so uvicorn worker restarts do not kill it."""
    cmd = [
        sys.executable,
        "-m",
        "ingest_jobs.ingest_job_runner",
        "--job-id",
        job_id,
        "--embedding-profile",
        profile_arg,
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=None,
        start_new_session=True,
    )
    write_job(job_id, status="running", message="Ingest started…", pid=proc.pid)


@router.get("/layout")
async def ingest_layout(admin: UserRow = Depends(_ingest_curator_dep)) -> Dict[str, Any]:
    ensure_corpus_fresh()
    return list_resources_layout(include_locked=bool(admin.is_superuser))


@router.get("/pending-count")
async def ingest_pending_count(_admin: UserRow = Depends(_ingest_curator_dep)) -> Dict[str, int]:
    layout = list_resources_layout()
    return {"pending_ingest_count": int(layout.get("pending_ingest_count") or 0)}


@router.post("/resource-types", status_code=201)
async def ingest_create_resource_type(
    body: ResourceTypeCreateRequest,
    _admin: UserRow = Depends(_superuser_dep),
) -> Dict[str, str]:
    try:
        validate_new_resource_type_name(body.resource_type)
        return create_resource_type(body.resource_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/categories", status_code=201)
async def ingest_create_category(
    body: CategoryCreateRequest,
    _admin: UserRow = Depends(_superuser_dep),
) -> Dict[str, str]:
    try:
        validate_resource_type(body.resource_type)
        validate_category_name(body.category)
        return create_category(body.resource_type, body.category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/categories")
async def ingest_delete_category(
    body: CategoryDeleteRequest,
    _admin: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    from ingest import _build_ingest_agent

    try:
        validate_resource_type(body.resource_type)
        validate_category_name(body.category)
        agent = _build_ingest_agent()
        return delete_category(body.resource_type, body.category, agent_instance=agent)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.delete("/resource-types")
async def ingest_delete_resource_type(
    body: ResourceTypeDeleteRequest,
    _admin: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    from ingest import _build_ingest_agent

    try:
        agent = _build_ingest_agent()
        return delete_resource_type(body.resource_type, agent_instance=agent)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/categories/lock")
async def ingest_set_category_lock(
    body: CategoryLockRequest,
    _admin: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    try:
        validate_resource_type(body.resource_type)
        validate_category_name(body.category)
        return set_category_lock(body.resource_type, body.category, locked=body.locked)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/resource-types/lock")
async def ingest_set_resource_type_lock(
    body: ResourceTypeLockRequest,
    _admin: UserRow = Depends(_superuser_dep),
) -> Dict[str, Any]:
    try:
        validate_resource_type(body.resource_type)
        return set_resource_type_lock(body.resource_type, locked=body.locked)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/upload")
async def ingest_upload(
    resource_type: str = Form(...),
    category: str = Form(...),
    bucket: str = Form("pdf"),
    files: List[UploadFile] = File(...),
    _admin: UserRow = Depends(_ingest_curator_dep),
) -> Dict[str, Any]:
    try:
        validate_resource_type(resource_type)
        validate_category_name(category)
        validate_media_bucket(bucket)
        return await save_uploads(
            resource_type,
            category,
            bucket,
            files,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/files")
async def ingest_delete_file(
    body: FileDeleteRequest,
    _admin: UserRow = Depends(_ingest_curator_dep),
) -> Dict[str, Any]:
    from ingest import _build_ingest_agent

    try:
        validate_resource_type(body.resource_type)
        validate_category_name(body.category)
        validate_media_bucket(body.bucket)
        agent = _build_ingest_agent()
        stats = delete_uploaded_file(
            body.resource_type,
            body.category,
            body.bucket,
            body.filename,
            agent_instance=agent,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    ensure_corpus_fresh()
    return stats


@router.post("/purge-orphans")
async def ingest_purge_orphans(_admin: UserRow = Depends(_superuser_dep)) -> Dict[str, Any]:
    from ingest import _build_ingest_agent

    try:
        agent = _build_ingest_agent()
        stats = purge_orphaned_index(agent_instance=agent)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    ensure_corpus_fresh()
    removed_types = stats.get("removed_resource_types") or []
    message_parts = [
        f"Purged {stats.get('tracker_purged_documents', 0)} orphan tracker document(s)",
        f"{stats.get('catalog_documents_removed', 0)} catalog row(s)",
        f"{stats.get('removed_chunks', 0)} Chroma chunk(s)",
    ]
    if stats.get("llm_cache_rows_removed"):
        message_parts.append(f"{stats['llm_cache_rows_removed']} cached Q&A row(s)")
    if stats.get("catalog_scanned_paths_removed"):
        message_parts.append(f"{stats['catalog_scanned_paths_removed']} catalog scanner path(s)")
    if removed_types:
        message_parts.append(f"removed types: {', '.join(removed_types)}")
    return {**stats, "message": "; ".join(message_parts) + "."}


@router.post("/run", status_code=202)
async def ingest_run(
    body: IngestRunRequest,
    _admin: UserRow = Depends(_ingest_curator_dep),
) -> Dict[str, Any]:
    layout = list_resources_layout()
    pending = int(layout.get("pending_ingest_count") or 0)
    if pending <= 0:
        raise HTTPException(status_code=400, detail="Nothing pending — upload files before running ingest.")

    job_id = uuid.uuid4().hex
    active = claim_ingest_job(
        job_id,
        status="queued",
        message="Ingest queued…",
        started_at=time.time(),
        pending_files=list(layout.get("pending_files") or []),
    )
    if active:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Ingest already in progress (job {active.get('id')}). "
                "Wait for it to finish before starting another — ingest is global, "
                "not per resource type or category."
            ),
        )

    try:
        _spawn_ingest_subprocess(job_id, body.embedding_profile)
    except OSError as exc:
        write_job(job_id, status="failed", message=str(exc), finished_at=time.time())
        raise HTTPException(status_code=500, detail=f"Failed to start ingest: {exc}") from exc
    data = read_job(job_id)
    return _job_public(data or {"id": job_id, "status": "queued"})


@router.get("/active-job")
async def ingest_active_job(
    _admin: UserRow = Depends(_ingest_curator_dep),
) -> Dict[str, Any]:
    """Return the current queued/running ingest job, or {\"job\": null}."""
    data = find_active_job()
    return {"job": _job_public(data) if data else None}


@router.get("/jobs/{job_id}")
async def ingest_job_status(
    job_id: str,
    _admin: UserRow = Depends(_ingest_curator_dep),
) -> Dict[str, Any]:
    data = read_job(job_id)
    if not data:
        raise HTTPException(status_code=404, detail="Job not found.")
    # Completed ingest already marks the stamp; refresh this worker immediately
    # so the next chat request on any worker only needs the stamp check.
    if str(data.get("status") or "") == "completed":
        from corpus.corpus_reload import mark_corpus_reload

        mark_corpus_reload()
    ensure_corpus_fresh()
    return _job_public(data)


@router.post("/reload-runtime")
async def ingest_reload_runtime(
    _admin: UserRow = Depends(_ingest_curator_dep),
) -> Dict[str, Any]:
    """
    Hot-reload Chroma + catalog clients in this worker (no process restart).

    Other uvicorn workers pick up the same stamp on their next chat/query request.
    Use after delete/re-ingest if a worker still returns Chroma errors.
    """
    from corpus.corpus_reload import mark_corpus_reload, read_reload_stamp_mtime

    stamp = mark_corpus_reload()
    reloaded = ensure_corpus_fresh()
    return {
        "status": "ok",
        "reloaded": reloaded,
        "stamp_mtime": stamp,
        "stamp_path_mtime": read_reload_stamp_mtime(),
        "message": (
            "Corpus runtime reload signaled. This worker refreshed now; "
            "other workers refresh automatically on the next search request."
        ),
    }
