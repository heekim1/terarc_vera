"""Admin lock blocks delete and uploads; unlock always allowed."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from corpus.corpus_admin import (
    delete_category,
    delete_resource_type,
    list_resources_layout,
    save_uploads,
    set_category_lock,
    set_resource_type_lock,
)
from corpus.resources_layout import (
    is_category_admin_locked,
    is_category_directly_locked,
    is_resource_type_admin_locked,
    set_category_admin_locked,
)


@pytest.mark.asyncio
async def test_locked_category_blocks_upload(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("corpus.corpus_reload.mark_corpus_reload", lambda: 0.0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Internal-only"
        (root / rt / cat / "pdf").mkdir(parents=True)
        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            set_category_admin_locked(str(root), rt, cat, locked=True)
            upload = AsyncMock()
            upload.filename = "note.pdf"
            upload.read = AsyncMock(return_value=b"%PDF")
            with pytest.raises(ValueError, match="locked"):
                await save_uploads(rt, cat, "pdf", [upload])
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_layout_reports_direct_and_inherited_lock():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Batch-A"
        cat_dir = root / rt / cat
        (cat_dir / "pdf").mkdir(parents=True)
        (cat_dir / ".admin_lock").write_text("locked\n", encoding="utf-8")
        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            layout = list_resources_layout(include_locked=True)
            rt_block = next(t for t in layout["resource_types"] if t["resource_type"] == rt)
            cat_block = next(c for c in rt_block["categories"] if c["category"] == cat)
            assert cat_block["admin_locked"] is True
            assert cat_block["directly_locked"] is True
            assert cat_block["lock_inherited"] is False
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_locked_resource_type_cannot_be_deleted(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("corpus.corpus_reload.mark_corpus_reload", lambda: 0.0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "MyReports"
        (root / rt).mkdir(parents=True)
        (root / rt / ".admin_lock").write_text("locked\n", encoding="utf-8")
        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            with pytest.raises(ValueError, match="locked"):
                delete_resource_type(rt, agent_instance=MagicMock())
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_locked_category_cannot_be_deleted(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "Guideline"
        cat = "Batch-A"
        cat_dir = root / rt / cat
        cat_dir.mkdir(parents=True)
        (cat_dir / ".admin_lock").write_text("locked\n", encoding="utf-8")
        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            with pytest.raises(ValueError, match="locked"):
                delete_category(rt, cat, agent_instance=MagicMock())
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_category_under_locked_type_cannot_be_deleted():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "MyReports"
        cat = "Cat1"
        (root / rt / cat / "pdf").mkdir(parents=True)
        (root / rt / ".admin_lock").write_text("locked\n", encoding="utf-8")
        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            assert is_resource_type_admin_locked(str(root), rt)
            with pytest.raises(ValueError, match="resource type .* locked"):
                delete_category(rt, cat, agent_instance=MagicMock())
        finally:
            os.environ.pop("RESOURCES_ROOT", None)


def test_unlock_removes_lock(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("corpus.corpus_reload.mark_corpus_reload", lambda: 0.0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resources"
        rt = "MyReports"
        (root / rt).mkdir(parents=True)
        os.environ["RESOURCES_ROOT"] = str(root)
        try:
            set_resource_type_lock(rt, locked=True)
            assert is_resource_type_admin_locked(str(root), rt)
            set_resource_type_lock(rt, locked=False)
            assert not is_resource_type_admin_locked(str(root), rt)
        finally:
            os.environ.pop("RESOURCES_ROOT", None)
