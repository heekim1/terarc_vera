"""Tests for disk-backed ingest job store."""

from __future__ import annotations

import tempfile
from unittest import mock

from ingest_job_store import find_active_job, read_job, write_job


def test_write_and_read_job():
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch("ingest_job_store.get_catalog_dir", return_value=tmp):
            write_job("abc123", status="running", message="go", pid=99999)
            data = read_job("abc123")
            assert data is not None
            assert data["status"] == "running"
            assert data["message"] == "go"


def test_find_active_job_prefers_newest_running():
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch("ingest_job_store.get_catalog_dir", return_value=tmp):
            with mock.patch("ingest_job_store._pid_alive", return_value=True):
                write_job("old", status="running", message="old", started_at=100.0, pid=1)
                write_job("new", status="running", message="new", started_at=200.0, pid=2)
                write_job("done", status="completed", message="done", started_at=300.0)
                active = find_active_job()
                assert active is not None
                assert active["id"] == "new"


def test_find_active_job_marks_dead_pid_lost():
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch("ingest_job_store.get_catalog_dir", return_value=tmp):
            with mock.patch("ingest_job_store._pid_alive", return_value=False):
                write_job("dead", status="running", message="gone", pid=12345)
                assert find_active_job() is None
                lost = read_job("dead")
                assert lost is not None
                assert lost["status"] == "lost"
