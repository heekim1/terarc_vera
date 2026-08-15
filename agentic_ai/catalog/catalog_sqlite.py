#!/usr/bin/env python3
"""
Build and locate the catalog SQLite DB from catalog.json (metadata for SQL tool / aggregations).

Resolution order for the catalog directory (get_catalog_dir):

1. CATALOG_DIR environment variable if set.
2. If the repo lives at .../terarc_vera and .../terarc_vera_data/Catalog exists (sibling folder), use that
   (e.g. local layout with /Users/.../terarc_vera_data/Catalog).
3. /app/Catalog when that path exists (Docker: bind-mount host terarc_vera_data/Catalog to /app/Catalog; see docker-compose_dev.yml).
4. Otherwise /app/Catalog as the default path (directories are created on write when needed).

Generated files: catalog.json (input) and catalog.sqlite under the resolved catalog directory. Journal mode is DELETE (single file; no persistent -wal / -shm).

Rebuild from catalog.json: remove catalog.sqlite and any sibling files matching catalog.sqlite-* in that folder
(wal/journal leftovers), then run ingest. The next ingest recreates the database from catalog.json.

CLI (from agentic_ai/):

    python -m catalog.catalog_sqlite
    python -m catalog.catalog_sqlite -j /path/to/catalog.json -o /path/to/catalog.sqlite --overwrite
    python -m catalog.catalog_sqlite --json-path catalog.json --sqlite-path catalog.sqlite -f
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from corpus.resources_layout import builtin_resource_types

logger = logging.getLogger(__name__)

CATALOG_JSON_NAME = "catalog.json"
CATALOG_SQLITE_NAME = "catalog.sqlite"
DEFAULT_CATALOG_DIR = "/app/Catalog"

# Rich context for LangChain SQLDatabase / agent tool selection.
CATALOG_TABLE_DOCUMENTATION = """
Table: catalog_documents
One row per PDF/PNG in Publications or Flyers (ingest corpus). Use for LIST/COUNT/FILTER questions
about metadata — NOT full text (use chroma_corpus_search / Chroma for content).

Columns:
- document_id (TEXT, PK): stable id, same as vector store poster_id chunk metadata.
- title (TEXT): human-readable publication title — this is what users should see in numbered lists (always prefer title over filename).
- source_path (TEXT): full corpus path under /app (legacy `/app/Publications/pdf/...` or current `/app/resources/Publication/{category}/pdf/...`). Do NOT paste `/app/...` in chat. For **clickable** catalog lists, prefer `[visible title + metadata](/source-file?document_id=DOCUMENT_ID)`; fallback `[title](/source-file?name=URL_ENCODED_BASENAME)` from the last segment of source_path. Plain `**file.pdf**` still linkifies for Sources-style lines.
- content_type (TEXT): poster_pdf | poster_png | flyer_pdf | flyer_png
- year (INTEGER): publication/poster year when known
- source (TEXT): journal name OR meeting acronym (e.g. ASCO, AACR) OR label from catalog
- venue_type (TEXT): e.g. journal_article, poster, flyer
- sidecar_path (TEXT): optional YAML path or NULL
- extracted_text_path (TEXT): path to extracted_text.md or NULL
- authors_json (TEXT): JSON array of author name strings
- organizations_json (TEXT): JSON array of affiliation strings
- filename_hints_json (TEXT): JSON object with keys year, source (filename hints)
- resource_type (TEXT): Flyer | Poster | Publication (resources layout)
- category (TEXT): admin folder e.g. AACR-2025
- conference (TEXT): parsed meeting acronym when known

Table: catalog_org_facets
One row per (document_id, organization) for each affiliation string in organizations_json. Indexed on
organization (and document_id) for fast filters and JOINs. Use JOIN catalog_documents ON document_id.

Example queries:
- Count full corpus: SELECT COUNT(*) FROM catalog_documents;
- All publications (complete list, no LIMIT): SELECT document_id, title, year, source, content_type, venue_type, source_path FROM catalog_documents WHERE resource_type = 'Publication' ORDER BY (year IS NULL), year DESC, title; In chat, each line: `[Title (year, source, venue)](/source-file?document_id=DOCUMENT_ID)` (downloads via source_path); do not list raw filenames as the only text.
- Posters at AACR 2020: SELECT * FROM catalog_documents WHERE year = 2020 AND UPPER(category) LIKE '%AACR-2020%' AND resource_type = 'Poster';
- Bare meeting lists (e.g. all ASCO): match category ASCO-20xx / conference=ASCO posters — not source LIKE '%ASCO%' alone (excludes competitor flyers citing ASCO in abstract text).
- Count posters: SELECT COUNT(*) FROM catalog_documents WHERE content_type IN ('poster_pdf','poster_png');
- By affiliation: SELECT d.* FROM catalog_documents d JOIN catalog_org_facets f ON d.document_id = f.document_id WHERE f.organization LIKE '%Northwestern%';
"""


CATALOG_ORG_FACETS_DOCUMENTATION = """
Table: catalog_org_facets
Normalized rows: one affiliation string per row (document_id, organization). Built from organizations_json at load time.
PRIMARY KEY (document_id, organization). Indexes on organization and document_id for equality and JOIN performance.
"""


def _iter_org_facet_rows(items: List[Dict[str, Any]]) -> List[tuple]:
    out: List[tuple] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        did = (it.get("document_id") or "").strip()
        if not did:
            continue
        for org in it.get("organizations") or []:
            o = str(org).strip()
            if o:
                out.append((did, o))
    return out


def _catalog_dir_workspace_sibling() -> Optional[str]:
    """
    Local dev: repo at .../terarc_vera with data at .../terarc_vera_data/Catalog
    (same parent directory as the repo). Matches layouts like
    Desktop/terarc_vera next to Desktop/terarc_vera_data/Catalog.
    """
    try:
        repo_root = Path(__file__).resolve().parent.parent.parent
        candidate = repo_root.parent / "terarc_vera_data" / "Catalog"
        if candidate.is_dir():
            return str(candidate)
    except (OSError, ValueError):
        pass
    return None


def get_catalog_dir() -> str:
    env = (os.getenv("CATALOG_DIR") or "").strip()
    if env:
        return env
    sibling = _catalog_dir_workspace_sibling()
    if sibling:
        return sibling
    if os.path.isdir("/app/Catalog"):
        return "/app/Catalog"
    return DEFAULT_CATALOG_DIR


def catalog_json_path() -> str:
    return str(Path(get_catalog_dir()) / CATALOG_JSON_NAME)


def catalog_title_for_document_id(
    document_id: str,
    sqlite_path: Optional[str] = None,
) -> Optional[str]:
    """Lookup catalog title for a document_id (used when chunk metadata title is empty)."""
    doc_id = (document_id or "").strip()
    if not doc_id:
        return None
    path = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(path):
        return None
    try:
        with sqlite3.connect(path) as conn:
            row = conn.execute(
                "SELECT title FROM catalog_documents WHERE document_id = ? LIMIT 1",
                (doc_id,),
            ).fetchone()
        if row and row[0]:
            t = str(row[0]).strip()
            return t or None
    except (sqlite3.Error, OSError):
        return None
    return None


def catalog_sqlite_path() -> str:
    return str(Path(get_catalog_dir()) / CATALOG_SQLITE_NAME)


def sqlite_uri_from_path(path: str) -> str:
    p = Path(path).resolve()
    return f"sqlite:///{p.as_posix()}"


def _connect_sqlite(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    # DELETE journal: one catalog.sqlite file on disk; no long-lived -wal / -shm (WAL mode).
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def apply_catalog_indexes(conn: sqlite3.Connection) -> None:
    """Create indexes for filter columns (idempotent)."""
    for ddl in (
        "CREATE INDEX IF NOT EXISTS idx_catalog_year ON catalog_documents(year)",
        "CREATE INDEX IF NOT EXISTS idx_catalog_year_title ON catalog_documents(year, title)",
        "CREATE INDEX IF NOT EXISTS idx_catalog_content_type ON catalog_documents(content_type)",
        "CREATE INDEX IF NOT EXISTS idx_catalog_source ON catalog_documents(source)",
        "CREATE INDEX IF NOT EXISTS idx_catalog_resource_type ON catalog_documents(resource_type)",
        "CREATE INDEX IF NOT EXISTS idx_catalog_category ON catalog_documents(category)",
    ):
        conn.execute(ddl)
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_org_facets'"
    )
    if cur.fetchone():
        for ddl in (
            "CREATE INDEX IF NOT EXISTS idx_catalog_org_organization ON catalog_org_facets(organization)",
            "CREATE INDEX IF NOT EXISTS idx_catalog_org_document_id ON catalog_org_facets(document_id)",
        ):
            conn.execute(ddl)


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS catalog_org_facets")
    conn.execute("DROP TABLE IF EXISTS catalog_documents")
    conn.execute(
        """
        CREATE TABLE catalog_documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            content_type TEXT NOT NULL,
            year INTEGER,
            source TEXT,
            title TEXT,
            venue_type TEXT,
            sidecar_path TEXT,
            extracted_text_path TEXT,
            authors_json TEXT,
            organizations_json TEXT,
            filename_hints_json TEXT,
            resource_type TEXT,
            category TEXT,
            conference TEXT,
            loaded_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE catalog_org_facets (
            document_id TEXT NOT NULL,
            organization TEXT NOT NULL,
            PRIMARY KEY (document_id, organization)
        )
        """
    )
    apply_catalog_indexes(conn)


def _row_from_item(item: Dict[str, Any]) -> tuple:
    authors = item.get("authors") or []
    orgs = item.get("organizations") or []
    fh = item.get("filename_hints") or {}

    return (
        item.get("document_id") or "",
        item.get("source_path") or "",
        item.get("content_type") or "",
        item.get("year"),
        item.get("source"),
        item.get("title"),
        item.get("venue_type"),
        item.get("sidecar_path"),
        item.get("extracted_text_path"),
        json.dumps(authors, ensure_ascii=False) if authors else None,
        json.dumps(orgs, ensure_ascii=False) if orgs else None,
        json.dumps(fh, ensure_ascii=False) if fh else None,
        item.get("resource_type"),
        item.get("category"),
        item.get("conference"),
    )


def load_catalog_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("catalog.json must be a JSON array")
    return data


def _unlink_catalog_database_files(sqlite_path: str) -> None:
    """
    Remove the main catalog.sqlite file and any SQLite sidecar paths next to it so the next
    open creates a fresh database. Safe to call when rebuilding; no-op for missing paths.
    """
    for p in (
        sqlite_path,
        sqlite_path + "-wal",
        sqlite_path + "-shm",
        sqlite_path + "-journal",
    ):
        if os.path.isfile(p):
            try:
                os.remove(p)
                logger.info("Removed catalog DB file before rebuild: %s", p)
            except OSError as exc:
                logger.warning("Could not remove %s: %s", p, exc)


def build_catalog_database(
    *,
    json_path: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    overwrite: bool = False,
) -> bool:
    """
    Create catalog.sqlite from catalog.json.

    If overwrite is False and sqlite_path already exists and is non-empty, skip (return False).
    Otherwise unlink any existing catalog DB files at that path and write a new database.
    To force a rebuild: delete catalog.sqlite (and optional catalog.sqlite-* sidecars), then run ingest.

    Returns True if the database was written.
    """
    jp = json_path or catalog_json_path()
    sp = sqlite_path or catalog_sqlite_path()

    if not overwrite and os.path.isfile(sp) and os.path.getsize(sp) > 0:
        logger.info("Catalog SQLite already exists at %s — skip load (delete file to reload)", sp)
        ensure_catalog_indexes(sp)
        return False

    _unlink_catalog_database_files(sp)

    if not os.path.isfile(jp):
        logger.warning("Catalog JSON not found at %s — cannot build SQLite catalog", jp)
        return False

    items = load_catalog_json(jp)
    rows = [_row_from_item(it) for it in items if isinstance(it, dict) and it.get("document_id")]
    Path(sp).parent.mkdir(parents=True, exist_ok=True)

    conn = _connect_sqlite(sp)
    try:
        _create_schema(conn)
        conn.executemany(
            """
            INSERT INTO catalog_documents (
                document_id, source_path, content_type, year, source, title, venue_type,
                sidecar_path, extracted_text_path,
                authors_json, organizations_json, filename_hints_json,
                resource_type, category, conference
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        facet_rows = _iter_org_facet_rows(items)
        if facet_rows:
            conn.executemany(
                "INSERT INTO catalog_org_facets (document_id, organization) VALUES (?, ?)",
                facet_rows,
            )
        conn.commit()
    finally:
        conn.close()

    logger.info("Wrote %s rows to catalog SQLite: %s", len(rows), sp)
    log_catalog_resource_counts()
    return True


def ensure_catalog_indexes(sqlite_path: Optional[str] = None) -> None:
    """Ensure indexes exist on an existing catalog DB (e.g. DB created before indexes were added)."""
    sp = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(sp) or os.path.getsize(sp) == 0:
        return
    conn = _connect_sqlite(sp)
    try:
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_documents'"
        )
        if not cur.fetchone():
            return
        apply_catalog_indexes(conn)
        conn.commit()
        logger.debug("Catalog indexes ensured: %s", sp)
    finally:
        conn.close()


def catalog_distinct_resource_types(sqlite_path: Optional[str] = None) -> List[str]:
    """Distinct non-empty resource_type values in catalog_documents."""
    sp = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(sp) or os.path.getsize(sp) == 0:
        return []
    conn = _connect_sqlite(sp)
    try:
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_documents'"
        )
        if not cur.fetchone():
            return []
        rows = conn.execute(
            """
            SELECT DISTINCT resource_type
            FROM catalog_documents
            WHERE resource_type IS NOT NULL AND TRIM(resource_type) <> ''
            ORDER BY resource_type
            """
        ).fetchall()
        return [str(r[0]).strip() for r in rows if r and r[0]]
    finally:
        conn.close()


def catalog_source_path_local(source_path: str, resources_root: str) -> Optional[Path]:
    """Map catalog /app/resources/... path to a host resources_root path."""
    sp = (source_path or "").strip()
    root = Path(resources_root)
    if sp.startswith("/app/resources/"):
        rel = sp[len("/app/resources/") :].lstrip("/")
        return root / rel if rel else None
    return None


def iter_catalog_document_rows(sqlite_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """All catalog_documents rows as dicts (document_id, resource_type, category, source_path)."""
    sp = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(sp) or os.path.getsize(sp) == 0:
        return []
    conn = _connect_sqlite(sp)
    try:
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_documents'"
        )
        if not cur.fetchone():
            return []
        rows = conn.execute(
            """
            SELECT document_id, resource_type, category, source_path
            FROM catalog_documents
            """
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "document_id": str(row[0] or "").strip(),
                    "resource_type": str(row[1] or "").strip(),
                    "category": str(row[2] or "").strip(),
                    "source_path": str(row[3] or "").strip(),
                }
            )
        return out
    finally:
        conn.close()


def delete_catalog_document_ids(
    document_ids: List[str],
    *,
    sqlite_path: Optional[str] = None,
    json_path: Optional[str] = None,
) -> int:
    """Remove specific catalog rows from SQLite and catalog.json."""
    ids = sorted({(d or "").strip() for d in document_ids if (d or "").strip()})
    if not ids:
        return 0
    removed = 0
    sp = sqlite_path or catalog_sqlite_path()
    if os.path.isfile(sp) and os.path.getsize(sp) > 0:
        conn = _connect_sqlite(sp)
        try:
            cur = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_documents'"
            )
            if cur.fetchone():
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"DELETE FROM catalog_org_facets WHERE document_id IN ({placeholders})",
                    ids,
                )
                cur = conn.execute(
                    f"DELETE FROM catalog_documents WHERE document_id IN ({placeholders})",
                    ids,
                )
                conn.commit()
                removed = int(cur.rowcount or 0)
        except (sqlite3.OperationalError, OSError) as exc:
            logger.warning("Could not delete catalog document ids: %s", exc)
        finally:
            conn.close()
    jp = Path(json_path or catalog_json_path())
    if jp.is_file():
        try:
            items = load_catalog_json(str(jp))
            id_set = set(ids)
            kept = [it for it in items if str(it.get("document_id") or "").strip() not in id_set]
            json_removed = len(items) - len(kept)
            if json_removed:
                jp.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            removed = max(removed, json_removed)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Could not update catalog.json for document ids: %s", exc)
    return removed


def catalog_document_ids_in_scope(
    resource_type: str,
    *,
    category: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> List[str]:
    """document_id values in catalog_documents for a resource type or category."""
    rt = (resource_type or "").strip()
    if not rt:
        return []
    sp = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(sp) or os.path.getsize(sp) == 0:
        return []
    conn = _connect_sqlite(sp)
    try:
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_documents'"
        )
        if not cur.fetchone():
            return []
        if category is not None:
            cat = category.strip()
            rows = conn.execute(
                "SELECT document_id FROM catalog_documents WHERE resource_type = ? AND category = ?",
                (rt, cat),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT document_id FROM catalog_documents WHERE resource_type = ?",
                (rt,),
            ).fetchall()
        return [str(r[0]).strip() for r in rows if r and r[0]]
    finally:
        conn.close()


def delete_catalog_documents_scope(
    resource_type: str,
    *,
    category: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> int:
    """Remove catalog_documents (and org facets) for a resource type or single category."""
    rt = (resource_type or "").strip()
    if not rt:
        return 0
    sp = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(sp) or os.path.getsize(sp) == 0:
        return 0
    conn = _connect_sqlite(sp)
    try:
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_documents'"
        )
        if not cur.fetchone():
            return 0
        if category is not None:
            cat = category.strip()
            ids = [
                str(r[0])
                for r in conn.execute(
                    "SELECT document_id FROM catalog_documents WHERE resource_type = ? AND category = ?",
                    (rt, cat),
                ).fetchall()
                if r and r[0]
            ]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"DELETE FROM catalog_org_facets WHERE document_id IN ({placeholders})",
                    ids,
                )
            cur = conn.execute(
                "DELETE FROM catalog_documents WHERE resource_type = ? AND category = ?",
                (rt, cat),
            )
        else:
            ids = [
                str(r[0])
                for r in conn.execute(
                    "SELECT document_id FROM catalog_documents WHERE resource_type = ?",
                    (rt,),
                ).fetchall()
                if r and r[0]
            ]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"DELETE FROM catalog_org_facets WHERE document_id IN ({placeholders})",
                    ids,
                )
            cur = conn.execute(
                "DELETE FROM catalog_documents WHERE resource_type = ?",
                (rt,),
            )
        conn.commit()
        return int(cur.rowcount or 0)
    except (sqlite3.OperationalError, OSError) as exc:
        logger.warning(
            "Could not delete catalog rows for resource_type=%r category=%r: %s",
            rt,
            category,
            exc,
        )
        return 0
    finally:
        conn.close()


def _catalog_json_item_in_scope(
    item: Dict[str, Any],
    *,
    resource_type: str,
    category: Optional[str],
) -> bool:
    if not isinstance(item, dict):
        return False
    rt = (item.get("resource_type") or "").strip()
    if rt != resource_type.strip():
        return False
    if category is None:
        return True
    return (item.get("category") or "").strip() == category.strip()


def remove_catalog_json_scope(
    resource_type: str,
    *,
    category: Optional[str] = None,
    json_path: Optional[str] = None,
) -> int:
    """Drop matching rows from catalog.json on disk."""
    rt = (resource_type or "").strip()
    if not rt:
        return 0
    jp = Path(json_path or catalog_json_path())
    if not jp.is_file():
        return 0
    try:
        items = load_catalog_json(str(jp))
    except (OSError, ValueError, json.JSONDecodeError):
        return 0
    kept: List[Dict[str, Any]] = []
    removed = 0
    for item in items:
        if _catalog_json_item_in_scope(item, resource_type=rt, category=category):
            removed += 1
        else:
            kept.append(item)
    if removed:
        try:
            jp.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            logger.info(
                "Removed %s catalog.json row(s) for resource_type=%r category=%r",
                removed,
                rt,
                category,
            )
        except OSError as exc:
            logger.warning(
                "Could not update catalog.json for resource_type=%r category=%r: %s",
                rt,
                category,
                exc,
            )
            return 0
    return removed


def catalog_json_newer_than_sqlite(
    json_path: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> bool:
    """True when catalog.json should be reloaded into SQLite (missing DB or JSON updated)."""
    jp = Path(json_path or catalog_json_path())
    sp = Path(sqlite_path or catalog_sqlite_path())
    if not jp.is_file():
        return False
    if not sp.is_file() or sp.stat().st_size == 0:
        return True
    try:
        return jp.stat().st_mtime_ns > sp.stat().st_mtime_ns
    except OSError:
        return True


def ensure_catalog_database_from_json(*, force: bool = False) -> bool:
    """
    Load catalog.sqlite from catalog.json when the DB is missing/empty or JSON is newer.

    Call this only from the ingest entrypoint (e.g. ingest.main). Do not invoke from the API
    server or uvicorn lifespan: with UVICORN_WORKERS > 1 that would run many concurrent rebuilds.
    entrypoint.sh runs ingest.py once before starting uvicorn.

    Returns True if SQLite was rebuilt.
    """
    overwrite = force or catalog_json_newer_than_sqlite()
    return build_catalog_database(overwrite=overwrite)


def sql_custom_table_info() -> Dict[str, str]:
    """For LangChain SQLDatabase(custom_table_info=...)."""
    return {
        "catalog_documents": CATALOG_TABLE_DOCUMENTATION.strip(),
        "catalog_org_facets": CATALOG_ORG_FACETS_DOCUMENTATION.strip(),
    }


def summarize_catalog_json_by_resource_type(items: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count catalog rows per resource_type (built-in + custom)."""
    counts: Dict[str, int] = {rt: 0 for rt in builtin_resource_types()}
    for item in items:
        rt = (item.get("resource_type") or "").strip()
        if not rt:
            continue
        counts[rt] = counts.get(rt, 0) + 1
    return counts


def catalog_resource_type_counts(sqlite_path: Optional[str] = None) -> Dict[str, int]:
    """Aggregate catalog_documents by resource_type; built-in types default to 0."""
    breakdown = catalog_resources_breakdown(sqlite_path)
    counts = {rt: int(breakdown.get(rt, {}).get("total") or 0) for rt in builtin_resource_types()}
    for rt, block in breakdown.items():
        if rt not in counts:
            counts[rt] = int(block.get("total") or 0)
    return counts


def catalog_resources_breakdown(
    sqlite_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Per resource_type: total count and category rows [{category, count}, ...].
    Empty/missing category is labeled '(uncategorized)'.
    Includes custom admin-defined resource types, not only Flyer/Poster/Publication.
    """
    empty: Dict[str, Dict[str, Any]] = {
        rt: {"total": 0, "categories": []} for rt in builtin_resource_types()
    }
    sp = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(sp) or os.path.getsize(sp) == 0:
        return empty
    conn = _connect_sqlite(sp)
    try:
        cur = conn.execute(
            """
            SELECT resource_type,
                   COALESCE(NULLIF(TRIM(category), ''), '(uncategorized)') AS category,
                   COUNT(*) AS n
            FROM catalog_documents
            WHERE resource_type IS NOT NULL AND TRIM(resource_type) <> ''
            GROUP BY resource_type,
                     COALESCE(NULLIF(TRIM(category), ''), '(uncategorized)')
            """
        )
        for rt, category, n in cur.fetchall():
            key = (rt or "").strip()
            if not key:
                continue
            if key not in empty:
                empty[key] = {"total": 0, "categories": []}
            empty[key]["categories"].append(
                {"category": str(category), "count": int(n)}
            )
            empty[key]["total"] += int(n)
    finally:
        conn.close()
    for rt in empty:
        cats = empty[rt]["categories"]
        cats.sort(key=lambda row: (-int(row["count"]), str(row["category"]).lower()))
    return empty


def catalog_distinct_categories(sqlite_path: Optional[str] = None) -> List[str]:
    """Distinct non-empty admin category folder names from catalog_documents."""
    sp = sqlite_path or catalog_sqlite_path()
    if not os.path.isfile(sp) or os.path.getsize(sp) == 0:
        return []
    conn = _connect_sqlite(sp)
    try:
        cur = conn.execute(
            """
            SELECT DISTINCT TRIM(category) AS category
            FROM catalog_documents
            WHERE category IS NOT NULL AND TRIM(category) <> ''
            ORDER BY category COLLATE NOCASE
            """
        )
        return [str(row[0]) for row in cur.fetchall() if row and row[0]]
    finally:
        conn.close()


def ordered_catalog_resource_types(breakdown: Dict[str, Dict[str, Any]]) -> List[str]:
    """Built-in types first (even when empty), then custom types alphabetically."""
    builtins = builtin_resource_types()
    custom = sorted(rt for rt in breakdown if rt not in builtins)
    return list(builtins) + custom


def log_catalog_resource_counts(sqlite_path: Optional[str] = None) -> None:
    counts = catalog_resource_type_counts(sqlite_path)
    total = sum(counts.values())
    if total == 0:
        return
    ordered = ordered_catalog_resource_types(catalog_resources_breakdown(sqlite_path))
    parts = ", ".join(f"{rt}={counts.get(rt, 0)}" for rt in ordered)
    logger.info("Catalog resources by resource_type: %s (total %s)", parts, total)


def main(argv: Optional[List[str]] = None) -> int:
    """Build catalog.sqlite from catalog.json (standalone; same logic as ingest)."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Build catalog.sqlite from catalog.json for Agentic Search sql_query.",
    )
    parser.add_argument(
        "-j",
        "--json-path",
        default=None,
        help=f"Input JSON (default: {{CATALOG_DIR}}/{CATALOG_JSON_NAME})",
    )
    parser.add_argument(
        "-o",
        "--sqlite-path",
        default=None,
        help=f"Output SQLite file (default: {{CATALOG_DIR}}/{CATALOG_SQLITE_NAME})",
    )
    parser.add_argument(
        "-f",
        "--overwrite",
        action="store_true",
        help="Replace existing catalog.sqlite even if non-empty",
    )
    args = parser.parse_args(argv)

    jp = args.json_path or catalog_json_path()
    sp = args.sqlite_path or catalog_sqlite_path()

    if not os.path.isfile(jp):
        logger.error("Catalog JSON not found: %s", jp)
        return 1

    wrote = build_catalog_database(json_path=jp, sqlite_path=sp, overwrite=args.overwrite)
    if wrote:
        log_catalog_resource_counts(sp)
        print(f"Wrote catalog SQLite: {sp}")
        return 0

    if os.path.isfile(sp) and os.path.getsize(sp) > 0:
        print(f"Skipped (already exists): {sp}  (use --overwrite to rebuild)")
        return 0

    logger.error("Build failed; no database at %s", sp)
    return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
