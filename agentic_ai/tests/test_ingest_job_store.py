"""Tests for disk-backed ingest job store."""

from __future__ import annotations

import tempfile
from unittest import mock

from ingest_job_store import read_job, write_job


def test_write_and_read_job():
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch("ingest_job_store.get_catalog_dir", return_value=tmp):
            write_job("abc123", status="running", message="go", pid=99999)
            data = read_job("abc123")
            assert data is not None
            assert data["status"] == "running"
            assert data["message"] == "go"
