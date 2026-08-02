"""Persist admin ingest job status on disk (shared across uvicorn workers)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from catalog_sqlite import get_catalog_dir

JobStatus = Literal["queued", "running", "completed", "failed", "lost"]

_STORE_DIR_NAME = ".ingest_jobs"


def _store_dir() -> Path:
    root = Path(get_catalog_dir()) / _STORE_DIR_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def _job_path(job_id: str) -> Path:
    safe = (job_id or "").strip()
    if not safe or "/" in safe or ".." in safe:
        raise ValueError("invalid job id")
    return _store_dir() / f"{safe}.json"


def write_job(
    job_id: str,
    *,
    status: JobStatus,
    message: str = "",
    profiles: Optional[List[str]] = None,
    started_at: Optional[float] = None,
    finished_at: Optional[float] = None,
    pid: Optional[int] = None,
) -> Dict[str, Any]:
    path = _job_path(job_id)
    payload: Dict[str, Any]
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {"id": job_id}
    else:
        payload = {"id": job_id, "started_at": started_at or time.time()}
    payload["status"] = status
    payload["message"] = message
    if profiles is not None:
        payload["profiles"] = profiles
    if started_at is not None:
        payload["started_at"] = started_at
    if finished_at is not None:
        payload["finished_at"] = finished_at
    if pid is not None:
        payload["pid"] = pid
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def read_job(job_id: str) -> Optional[Dict[str, Any]]:
    path = _job_path(job_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def find_active_job() -> Optional[Dict[str, Any]]:
    """Return the newest queued/running job, or None.

    Running jobs whose PID is dead are marked lost and skipped.
    """
    active: List[Dict[str, Any]] = []
    for path in _store_dir().glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        status = str(data.get("status") or "")
        if status == "queued":
            active.append(data)
            continue
        if status != "running":
            continue
        pid = int(data.get("pid") or 0)
        if pid > 0 and not _pid_alive(pid):
            write_job(
                str(data.get("id") or path.stem),
                status="lost",
                message=(
                    "Ingest process is no longer running. "
                    "Check pending count and run ingest again if needed."
                ),
                finished_at=time.time(),
            )
            continue
        active.append(data)
    if not active:
        return None
    active.sort(key=lambda d: float(d.get("started_at") or 0), reverse=True)
    return active[0]


def mark_stale_running_jobs_lost() -> int:
    """On worker startup, mark orphaned running jobs as lost (prior worker died)."""
    n = 0
    for path in _store_dir().glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(data.get("status")) != "running":
            continue
        pid = int(data.get("pid") or 0)
        if _pid_alive(pid):
            continue
        write_job(
            str(data.get("id") or path.stem),
            status="lost",
            message=(
                "Ingest worker restarted before this job finished. "
                "Check pending count and run ingest again if needed."
            ),
            finished_at=time.time(),
        )
        n += 1
    return n
