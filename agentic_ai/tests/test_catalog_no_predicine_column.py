"""catalog_documents schema has no Predicine-scoped association column."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from catalog.catalog_sqlite import build_catalog_database


def test_build_catalog_database_has_no_predicine_column(tmp_path: Path) -> None:
    catalog_json = tmp_path / "catalog.json"
    catalog_json.write_text(
        json.dumps(
            [
                {
                    "document_id": "doc1",
                    "source_path": "/app/Poster/x/pdf/a.pdf",
                    "content_type": "poster_pdf",
                    "title": "Sample",
                    "resource_type": "Poster",
                    "category": "AACR-2025",
                }
            ]
        ),
        encoding="utf-8",
    )
    sqlite_path = tmp_path / "catalog.sqlite"
    assert build_catalog_database(
        json_path=str(catalog_json),
        sqlite_path=str(sqlite_path),
        overwrite=True,
    )
    conn = sqlite3.connect(str(sqlite_path))
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(catalog_documents)")}
        assert "predicine_associated" not in cols
        assert "predicine_associate" not in cols
    finally:
        conn.close()
