"""Cross-worker signal to reload in-memory Chroma + catalog SQL after ingest."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

from catalog.catalog_sqlite import get_catalog_dir

RELOAD_STAMP_NAME = ".corpus_reload_stamp"
_lock = threading.Lock()
_stamp_seen: float = 0.0
_reload_hook: Optional[Callable[[], None]] = None


def reload_stamp_path() -> Path:
    return Path(get_catalog_dir()) / RELOAD_STAMP_NAME


def read_reload_stamp_mtime() -> float:
    path = reload_stamp_path()
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def mark_corpus_reload() -> float:
    """Touch stamp file so all workers reload cached corpus clients."""
    path = reload_stamp_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(time.time()), encoding="utf-8")
    return path.stat().st_mtime


def sync_corpus_stamp_seen() -> None:
    global _stamp_seen
    _stamp_seen = read_reload_stamp_mtime()


def register_corpus_reload_hook(fn: Callable[[], None]) -> None:
    global _reload_hook
    _reload_hook = fn


def ensure_corpus_fresh() -> bool:
    """If stamp changed since last check, invoke reload hook once per worker."""
    global _stamp_seen
    current = read_reload_stamp_mtime()
    if current <= _stamp_seen:
        return False
    with _lock:
        current = read_reload_stamp_mtime()
        if current <= _stamp_seen:
            return False
        if _reload_hook is not None:
            _reload_hook()
        _stamp_seen = current
    return True
