"""SQLite persistence for app users, refresh tokens, and usage events."""

from __future__ import annotations

import os
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

AUTH_DB_NAME = "auth.sqlite"
_GROUP_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def auth_db_path() -> str:
    raw = (os.getenv("AUTH_DB_PATH") or "").strip()
    if raw:
        return raw
    base = Path(__file__).resolve().parent.parent
    return str(base / AUTH_DB_NAME)


def _connect() -> sqlite3.Connection:
    path = auth_db_path()
    parent = os.path.dirname(path) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot create auth database directory {parent!r}: {exc}"
        ) from exc
    if not os.access(parent, os.W_OK):
        raise RuntimeError(
            f"Auth database directory is not writable: {parent!r} "
            f"(process uid={os.getuid()}). On first deploy, ensure the bind mount "
            f"(e.g. .../Auth:/app/Auth) exists and is owned by the container user "
            f"(uid 1001 / pred-dev)."
        )
    try:
        conn = sqlite3.connect(path)
    except sqlite3.OperationalError as exc:
        raise RuntimeError(
            f"Cannot open auth database {path!r}: {exc}. "
            "The file is created automatically when the parent directory is writable."
        ) from exc
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA foreign_keys=ON")
    # Keep schema additions available even when only init_auth_db was skipped.
    _ensure_groups_tables(conn)
    return conn


@dataclass
class UserRow:
    id: str
    email: Optional[str]
    display_name: Optional[str]
    auth_provider: str
    idp_issuer: Optional[str]
    idp_subject: Optional[str]
    is_active: bool
    is_superuser: bool
    is_curator: bool
    created_at: str
    last_seen_at: str


@dataclass
class GroupRow:
    id: str
    name: str
    display_name: str
    description: Optional[str]
    created_at: str
    member_count: int = 0


def init_auth_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE,
                password_hash TEXT,
                display_name TEXT,
                auth_provider TEXT NOT NULL,
                idp_issuer TEXT,
                idp_subject TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_idp
                ON users(idp_issuer, idp_subject)
                WHERE idp_issuer IS NOT NULL AND idp_subject IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

            CREATE TABLE IF NOT EXISTS refresh_tokens (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_refresh_user ON refresh_tokens(user_id);

            CREATE TABLE IF NOT EXISTS access_tokens (
                jti TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                label TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_access_user ON access_tokens(user_id);
            CREATE INDEX IF NOT EXISTS idx_access_expires ON access_tokens(expires_at);

            CREATE TABLE IF NOT EXISTS usage_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                endpoint TEXT NOT NULL,
                method TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_usage_user_time ON usage_events(user_id, created_at);
            """
        )
        _migrate_auth_schema(conn)
        conn.commit()


def _ensure_groups_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS groups (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            display_name TEXT NOT NULL,
            description TEXT,
            created_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_groups_name ON groups(name);

        CREATE TABLE IF NOT EXISTS user_groups (
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            group_id TEXT NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            PRIMARY KEY (user_id, group_id)
        );
        CREATE INDEX IF NOT EXISTS idx_user_groups_group ON user_groups(group_id);

        CREATE TABLE IF NOT EXISTS group_corpus_scopes (
            group_id TEXT NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
            resource_type TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            PRIMARY KEY (group_id, resource_type, category)
        );
        CREATE INDEX IF NOT EXISTS idx_group_scopes_group ON group_corpus_scopes(group_id);
        """
    )

def _ensure_token_usage_records(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS token_usage_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            llm_calls INTEGER NOT NULL DEFAULT 0,
            query_tokens INTEGER NOT NULL DEFAULT 0,
            answer_tokens INTEGER NOT NULL DEFAULT 0,
            model TEXT,
            stack_id TEXT,
            endpoint TEXT,
            mode TEXT,
            source_key TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_token_usage_user_time
            ON token_usage_records(user_id, created_at);
        """
    )


def _migrate_token_usage_records(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(token_usage_records)").fetchall()}
    if "source_key" not in cols:
        conn.execute("ALTER TABLE token_usage_records ADD COLUMN source_key TEXT")
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_token_usage_source_key
        ON token_usage_records(source_key)
        WHERE source_key IS NOT NULL
        """
    )


def _migrate_auth_schema(conn: sqlite3.Connection) -> None:
    """Add columns/indexes introduced after initial deploy (idempotent)."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    if "is_superuser" not in cols:
        conn.execute("ALTER TABLE users ADD COLUMN is_superuser INTEGER NOT NULL DEFAULT 0")
    if "is_curator" not in cols:
        conn.execute("ALTER TABLE users ADD COLUMN is_curator INTEGER NOT NULL DEFAULT 0")
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    if "access_tokens" not in tables:
        conn.executescript(
            """
            CREATE TABLE access_tokens (
                jti TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                label TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX idx_access_user ON access_tokens(user_id);
            CREATE INDEX idx_access_expires ON access_tokens(expires_at);
            """
        )
    _ensure_token_usage_records(conn)
    _migrate_token_usage_records(conn)
    _ensure_groups_tables(conn)


def _row_to_user(row: sqlite3.Row) -> UserRow:
    keys = row.keys()
    return UserRow(
        id=str(row["id"]),
        email=row["email"],
        display_name=row["display_name"],
        auth_provider=str(row["auth_provider"]),
        idp_issuer=row["idp_issuer"],
        idp_subject=row["idp_subject"],
        is_active=bool(row["is_active"]),
        is_superuser=bool(row["is_superuser"]) if "is_superuser" in keys else False,
        is_curator=bool(row["is_curator"]) if "is_curator" in keys else False,
        created_at=str(row["created_at"]),
        last_seen_at=str(row["last_seen_at"]),
    )


def create_local_user(
    email: str,
    password_hash: str,
    display_name: Optional[str],
    *,
    is_superuser: bool = False,
    is_curator: bool = False,
) -> UserRow:
    uid = str(uuid.uuid4())
    now = _utc_now_iso()
    email_norm = email.strip().lower()
    with _connect() as conn:
        try:
            conn.execute(
                """
                INSERT INTO users (
                    id, email, password_hash, display_name, auth_provider,
                    idp_issuer, idp_subject, is_active, is_superuser, is_curator,
                    created_at, last_seen_at
                ) VALUES (?, ?, ?, ?, 'local', NULL, NULL, 1, ?, ?, ?, ?)
                """,
                (
                    uid,
                    email_norm,
                    password_hash,
                    display_name,
                    1 if is_superuser else 0,
                    1 if is_curator else 0,
                    now,
                    now,
                ),
            )
            conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("Email already registered.") from exc
    return get_user_by_id(uid)  # type: ignore[return-value]


def get_user_by_id(user_id: str) -> Optional[UserRow]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row) if row else None


def get_password_hash(user_id: str) -> Optional[str]:
    with _connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row or not row["password_hash"]:
        return None
    return str(row["password_hash"])


def get_user_by_email(email: str) -> Optional[UserRow]:
    email_norm = email.strip().lower()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email_norm,)).fetchone()
    return _row_to_user(row) if row else None


def get_user_by_idp(issuer: str, subject: str) -> Optional[UserRow]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE idp_issuer = ? AND idp_subject = ?",
            (issuer, subject),
        ).fetchone()
    return _row_to_user(row) if row else None


def upsert_idp_user(
    *,
    auth_provider: str,
    issuer: str,
    subject: str,
    email: Optional[str],
    display_name: Optional[str],
) -> UserRow:
    existing = get_user_by_idp(issuer, subject)
    now = _utc_now_iso()
    email_norm = email.strip().lower() if email else None
    if existing:
        with _connect() as conn:
            # Do not overwrite email with a value already used by another user.
            next_email = email_norm
            if next_email:
                clash = conn.execute(
                    "SELECT id FROM users WHERE email = ? AND id <> ?",
                    (next_email, existing.id),
                ).fetchone()
                if clash:
                    next_email = None
            conn.execute(
                """
                UPDATE users SET
                    email = COALESCE(?, email),
                    display_name = COALESCE(?, display_name),
                    last_seen_at = ?
                WHERE id = ?
                """,
                (next_email, display_name, now, existing.id),
            )
            conn.commit()
        return get_user_by_id(existing.id)  # type: ignore[return-value]

    # First Microsoft sign-in for an already-provisioned/local user with same email:
    # attach IdP identity to that existing row instead of creating a duplicate email row.
    if email_norm:
        existing_email = get_user_by_email(email_norm)
        if existing_email:
            with _connect() as conn:
                conn.execute(
                    """
                    UPDATE users SET
                        auth_provider = ?,
                        idp_issuer = COALESCE(idp_issuer, ?),
                        idp_subject = COALESCE(idp_subject, ?),
                        display_name = COALESCE(?, display_name),
                        last_seen_at = ?
                    WHERE id = ?
                    """,
                    (
                        auth_provider,
                        issuer,
                        subject,
                        display_name,
                        now,
                        existing_email.id,
                    ),
                )
                conn.commit()
            return get_user_by_id(existing_email.id)  # type: ignore[return-value]

    uid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO users (
                id, email, password_hash, display_name, auth_provider,
                idp_issuer, idp_subject, is_active, is_superuser, created_at, last_seen_at
            ) VALUES (?, ?, NULL, ?, ?, ?, ?, 1, 0, ?, ?)
            """,
            (uid, email_norm, display_name, auth_provider, issuer, subject, now, now),
        )
        conn.commit()
    return get_user_by_id(uid)  # type: ignore[return-value]


def touch_user(user_id: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET last_seen_at = ? WHERE id = ?",
            (_utc_now_iso(), user_id),
        )
        conn.commit()


def store_access_token(
    jti: str,
    user_id: str,
    expires_at: str,
    *,
    label: Optional[str] = None,
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO access_tokens (jti, user_id, expires_at, revoked_at, label, created_at)
            VALUES (?, ?, ?, NULL, ?, ?)
            """,
            (jti, user_id, expires_at, label, _utc_now_iso()),
        )
        conn.commit()


def get_access_token_row(jti: str) -> Optional[sqlite3.Row]:
    with _connect() as conn:
        return conn.execute("SELECT * FROM access_tokens WHERE jti = ?", (jti,)).fetchone()


def is_access_token_active(jti: str) -> bool:
    row = get_access_token_row(jti)
    if not row or row["revoked_at"]:
        return False
    exp = datetime.strptime(str(row["expires_at"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) < exp


def revoke_access_token(jti: str) -> bool:
    with _connect() as conn:
        cur = conn.execute(
            """
            UPDATE access_tokens SET revoked_at = ?
            WHERE jti = ? AND revoked_at IS NULL
            """,
            (_utc_now_iso(), jti),
        )
        conn.commit()
        return cur.rowcount > 0


def revoke_all_user_access_tokens(user_id: str) -> int:
    with _connect() as conn:
        cur = conn.execute(
            """
            UPDATE access_tokens SET revoked_at = ?
            WHERE user_id = ? AND revoked_at IS NULL
            """,
            (_utc_now_iso(), user_id),
        )
        conn.commit()
        return cur.rowcount


def list_access_tokens(
    *,
    user_id: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    active_only: bool = False,
) -> List[Dict[str, Any]]:
    now = _utc_now_iso()
    clauses: List[str] = []
    params: List[Any] = []
    if user_id:
        clauses.append("at.user_id = ?")
        params.append(user_id)
    if active_only:
        clauses.append("at.revoked_at IS NULL AND at.expires_at > ?")
        params.append(now)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.extend([limit, offset])
    with _connect() as conn:
        rows = conn.execute(
            f"""
            SELECT at.jti, at.user_id, u.email, at.expires_at, at.revoked_at,
                   at.label, at.created_at
            FROM access_tokens at
            LEFT JOIN users u ON u.id = at.user_id
            {where}
            ORDER BY at.created_at DESC
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def count_access_tokens(user_id: Optional[str] = None, active_only: bool = False) -> int:
    now = _utc_now_iso()
    clauses: List[str] = []
    params: List[Any] = []
    if user_id:
        clauses.append("user_id = ?")
        params.append(user_id)
    if active_only:
        clauses.append("revoked_at IS NULL AND expires_at > ?")
        params.append(now)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect() as conn:
        row = conn.execute(f"SELECT COUNT(*) AS c FROM access_tokens {where}", params).fetchone()
    return int(row["c"]) if row else 0


def list_refresh_tokens(
    *,
    user_id: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if user_id:
        clauses.append("rt.user_id = ?")
        params.append(user_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.extend([limit, offset])
    with _connect() as conn:
        rows = conn.execute(
            f"""
            SELECT rt.id, rt.user_id, u.email, rt.expires_at, rt.revoked_at, rt.created_at
            FROM refresh_tokens rt
            LEFT JOIN users u ON u.id = rt.user_id
            {where}
            ORDER BY rt.created_at DESC
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def count_refresh_tokens(user_id: Optional[str] = None, active_only: bool = False) -> int:
    now = _utc_now_iso()
    clauses: List[str] = []
    params: List[Any] = []
    if user_id:
        clauses.append("user_id = ?")
        params.append(user_id)
    if active_only:
        clauses.append("revoked_at IS NULL AND expires_at > ?")
        params.append(now)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect() as conn:
        row = conn.execute(f"SELECT COUNT(*) AS c FROM refresh_tokens {where}", params).fetchone()
    return int(row["c"]) if row else 0


def store_refresh_token(token_id: str, user_id: str, token_hash: str, expires_at: str) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO refresh_tokens (id, user_id, token_hash, expires_at, revoked_at, created_at)
            VALUES (?, ?, ?, ?, NULL, ?)
            """,
            (token_id, user_id, token_hash, expires_at, _utc_now_iso()),
        )
        conn.commit()


def get_refresh_row(token_id: str) -> Optional[sqlite3.Row]:
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM refresh_tokens WHERE id = ?",
            (token_id,),
        ).fetchone()


def revoke_refresh_token(token_id: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE refresh_tokens SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
            (_utc_now_iso(), token_id),
        )
        conn.commit()


def revoke_all_user_refresh_tokens(user_id: str) -> int:
    with _connect() as conn:
        cur = conn.execute(
            """
            UPDATE refresh_tokens SET revoked_at = ?
            WHERE user_id = ? AND revoked_at IS NULL
            """,
            (_utc_now_iso(), user_id),
        )
        conn.commit()
        return cur.rowcount


def record_usage(user_id: str, endpoint: str, method: str) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO usage_events (user_id, endpoint, method, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, endpoint[:512], method[:16], _utc_now_iso()),
        )
        conn.commit()


def usage_summary_for_user(user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT endpoint, method, COUNT(*) AS cnt
            FROM usage_events
            WHERE user_id = ?
            GROUP BY endpoint, method
            ORDER BY cnt DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def create_superuser_local(email: str, password_hash: str, display_name: Optional[str]) -> UserRow:
    """Create or promote a local superuser (for createsuperuser CLI)."""
    email_norm = email.strip().lower()
    existing = get_user_by_email(email_norm)
    if existing:
        with _connect() as conn:
            conn.execute(
                """
                UPDATE users SET
                    password_hash = ?,
                    display_name = COALESCE(?, display_name),
                    is_active = 1,
                    is_superuser = 1,
                    auth_provider = 'local',
                    last_seen_at = ?
                WHERE id = ?
                """,
                (password_hash, display_name, _utc_now_iso(), existing.id),
            )
            conn.commit()
        return get_user_by_id(existing.id)  # type: ignore[return-value]
    return create_local_user(email_norm, password_hash, display_name, is_superuser=True)


def create_curator_local(email: str, password_hash: str, display_name: Optional[str]) -> UserRow:
    """Create or promote a local curator (ingest-only admin)."""
    email_norm = email.strip().lower()
    existing = get_user_by_email(email_norm)
    if existing:
        with _connect() as conn:
            conn.execute(
                """
                UPDATE users SET
                    password_hash = ?,
                    display_name = COALESCE(?, display_name),
                    is_active = 1,
                    is_curator = 1,
                    auth_provider = 'local',
                    last_seen_at = ?
                WHERE id = ?
                """,
                (password_hash, display_name, _utc_now_iso(), existing.id),
            )
            conn.commit()
        return get_user_by_id(existing.id)  # type: ignore[return-value]
    return create_local_user(email_norm, password_hash, display_name, is_curator=True)


def list_users(
    *,
    limit: int = 200,
    offset: int = 0,
    search: Optional[str] = None,
) -> List[UserRow]:
    where = ""
    params: List[Any] = []
    term = (search or "").strip().lower()
    if term:
        like = f"%{term}%"
        where = """
            WHERE lower(COALESCE(email, '')) LIKE ?
               OR lower(COALESCE(display_name, '')) LIKE ?
               OR lower(id) LIKE ?
        """
        params.extend([like, like, like])

    with _connect() as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM users
            {where}
            ORDER BY
                CASE WHEN lower(COALESCE(email, '')) LIKE ? THEN 0 ELSE 1 END,
                COALESCE(display_name, email, id) ASC
            LIMIT ? OFFSET ?
            """,
            (
                *params,
                f"{term}%" if term else "%",
                limit,
                offset,
            ),
        ).fetchall()
    return [_row_to_user(r) for r in rows]


def count_users(*, search: Optional[str] = None) -> int:
    where = ""
    params: List[Any] = []
    term = (search or "").strip().lower()
    if term:
        like = f"%{term}%"
        where = """
            WHERE lower(COALESCE(email, '')) LIKE ?
               OR lower(COALESCE(display_name, '')) LIKE ?
               OR lower(id) LIKE ?
        """
        params.extend([like, like, like])
    with _connect() as conn:
        row = conn.execute(f"SELECT COUNT(*) AS c FROM users {where}", params).fetchone()
    return int(row["c"]) if row else 0


def count_active_users() -> int:
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM users WHERE is_active = 1").fetchone()
    return int(row["c"]) if row else 0


def update_user_admin(
    user_id: str,
    *,
    email: Optional[str] = None,
    display_name: Optional[str] = None,
    is_active: Optional[bool] = None,
    is_superuser: Optional[bool] = None,
    is_curator: Optional[bool] = None,
    password_hash: Optional[str] = None,
) -> Optional[UserRow]:
    user = get_user_by_id(user_id)
    if not user:
        return None
    sets: List[str] = ["last_seen_at = ?"]
    params: List[Any] = [_utc_now_iso()]
    if email is not None:
        sets.append("email = ?")
        params.append(email.strip().lower())
    if display_name is not None:
        sets.append("display_name = ?")
        params.append(display_name)
    if is_active is not None:
        sets.append("is_active = ?")
        params.append(1 if is_active else 0)
    if is_superuser is not None:
        sets.append("is_superuser = ?")
        params.append(1 if is_superuser else 0)
    if is_curator is not None:
        sets.append("is_curator = ?")
        params.append(1 if is_curator else 0)
    if password_hash is not None:
        sets.append("password_hash = ?")
        params.append(password_hash)
    params.append(user_id)
    with _connect() as conn:
        try:
            conn.execute(f"UPDATE users SET {', '.join(sets)} WHERE id = ?", params)
            conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("Email already in use.") from exc
    return get_user_by_id(user_id)


def delete_user(user_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        return cur.rowcount > 0


def list_usage_events(
    *,
    user_id: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    with _connect() as conn:
        if user_id:
            rows = conn.execute(
                """
                SELECT ue.id, ue.user_id, u.email, ue.endpoint, ue.method, ue.created_at
                FROM usage_events ue
                LEFT JOIN users u ON u.id = ue.user_id
                WHERE ue.user_id = ?
                ORDER BY ue.created_at DESC
                LIMIT ? OFFSET ?
                """,
                (user_id, limit, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT ue.id, ue.user_id, u.email, ue.endpoint, ue.method, ue.created_at
                FROM usage_events ue
                LEFT JOIN users u ON u.id = ue.user_id
                ORDER BY ue.created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
    return [dict(r) for r in rows]


def count_usage_events(user_id: Optional[str] = None) -> int:
    with _connect() as conn:
        if user_id:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM usage_events WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS c FROM usage_events").fetchone()
    return int(row["c"]) if row else 0


def delete_usage_event(event_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM usage_events WHERE id = ?", (event_id,))
        conn.commit()
        return cur.rowcount > 0


def usage_totals_by_user(limit: int = 100) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT u.id AS user_id, u.email, u.display_name, COUNT(ue.id) AS event_count
            FROM users u
            LEFT JOIN usage_events ue ON ue.user_id = u.id
            GROUP BY u.id
            ORDER BY event_count DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def token_usage_source_exists(source_key: str) -> bool:
    key = (source_key or "").strip()
    if not key:
        return False
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM token_usage_records WHERE source_key = ? LIMIT 1",
            (key,),
        ).fetchone()
    return row is not None


def get_token_usage_by_source_key(source_key: str) -> Optional[Dict[str, Any]]:
    """Return billing row for a chat message (model, stack_id, token counts)."""
    key = (source_key or "").strip()
    if not key:
        return None
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT input_tokens, output_tokens, total_tokens, query_tokens,
                   answer_tokens, llm_calls, model, stack_id
            FROM token_usage_records
            WHERE source_key = ?
            LIMIT 1
            """,
            (key,),
        ).fetchone()
    return dict(row) if row else None


def token_usage_heuristic_exists(
    user_id: str,
    *,
    created_at: str,
    total_tokens: int,
) -> bool:
    """Skip backfill when a live persist already recorded the same query."""
    ts = (created_at or "").strip()
    if not ts or not user_id:
        return False
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT 1 FROM token_usage_records
            WHERE user_id = ?
              AND total_tokens = ?
              AND source_key IS NULL
              AND substr(created_at, 1, 16) = substr(?, 1, 16)
            LIMIT 1
            """,
            (user_id, max(0, int(total_tokens or 0)), ts),
        ).fetchone()
    return row is not None


def record_token_usage(
    user_id: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    llm_calls: int = 0,
    query_tokens: int = 0,
    answer_tokens: int = 0,
    model: Optional[str] = None,
    stack_id: Optional[str] = None,
    endpoint: Optional[str] = None,
    mode: Optional[str] = None,
    source_key: Optional[str] = None,
    created_at: Optional[str] = None,
) -> bool:
    """Insert a billing row. Returns True when a new row was written."""
    key = (source_key or "").strip() or None
    if key and token_usage_source_exists(key):
        return False
    stamp = (created_at or "").strip() or _utc_now_iso()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO token_usage_records (
                user_id, input_tokens, output_tokens, total_tokens, llm_calls,
                query_tokens, answer_tokens, model, stack_id, endpoint, mode,
                source_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                max(0, int(input_tokens or 0)),
                max(0, int(output_tokens or 0)),
                max(0, int(total_tokens or 0)),
                max(0, int(llm_calls or 0)),
                max(0, int(query_tokens or 0)),
                max(0, int(answer_tokens or 0)),
                (model or "")[:128] or None,
                (stack_id or "")[:128] or None,
                (endpoint or "")[:512] or None,
                (mode or "")[:64] or None,
                key,
                stamp,
            ),
        )
        conn.commit()
        return cur.rowcount > 0


def _empty_usage_totals() -> Dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "llm_calls": 0,
        "requests": 0,
    }


def _sum_usage_row(row: Optional[sqlite3.Row]) -> Dict[str, int]:
    if not row:
        return _empty_usage_totals()
    return {
        "input_tokens": int(row["input_tokens"] or 0),
        "output_tokens": int(row["output_tokens"] or 0),
        "total_tokens": int(row["total_tokens"] or 0),
        "llm_calls": int(row["llm_calls"] or 0),
        "requests": int(row["requests"] or 0),
    }


def _usage_model_key_sql(alias: str = "tur") -> str:
    """Dynamic model id from stored chat model, then stack, then unknown."""
    return f"""
COALESCE(
    NULLIF(TRIM({alias}.model), ''),
    NULLIF(TRIM({alias}.stack_id), ''),
    'unknown'
)
"""


def _usage_row_dict(row: sqlite3.Row, *, include_model: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "input_tokens": int(row["input_tokens"] or 0),
        "output_tokens": int(row["output_tokens"] or 0),
        "total_tokens": int(row["total_tokens"] or 0),
        "llm_calls": int(row["llm_calls"] or 0),
        "requests": int(row["requests"] or 0),
    }
    if include_model:
        out["model"] = str(row["model"] or "unknown")
        if "stack_id" in row.keys():
            out["stack_id"] = row["stack_id"]
    return out


def usage_dashboard_data(
    *,
    start_iso: str,
    end_iso: str,
    user_id: Optional[str] = None,
    include_by_user: bool = False,
    by_user_limit: int = 15,
    by_user_offset: int = 0,
    by_user_models_limit: int = 15,
    by_user_models_offset: int = 0,
) -> Dict[str, Any]:
    where = "tur.created_at >= ? AND tur.created_at <= ?"
    params: List[Any] = [start_iso, end_iso]
    if user_id:
        where += " AND tur.user_id = ?"
        params.append(user_id)

    with _connect() as conn:
        totals_row = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(llm_calls), 0) AS llm_calls,
                COUNT(*) AS requests
            FROM token_usage_records tur
            WHERE {where}
            """,
            params,
        ).fetchone()
        totals = _sum_usage_row(totals_row)

        series_rows = conn.execute(
            f"""
            SELECT
                substr(tur.created_at, 1, 10) AS day,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(llm_calls), 0) AS llm_calls,
                COUNT(*) AS requests
            FROM token_usage_records tur
            WHERE {where}
            GROUP BY day
            ORDER BY day ASC
            """,
            params,
        ).fetchall()
        series = [
            {
                "date": str(r["day"]),
                "input_tokens": int(r["input_tokens"] or 0),
                "output_tokens": int(r["output_tokens"] or 0),
                "total_tokens": int(r["total_tokens"] or 0),
                "llm_calls": int(r["llm_calls"] or 0),
                "requests": int(r["requests"] or 0),
            }
            for r in series_rows
        ]

        by_user: Optional[Dict[str, Any]] = None
        if include_by_user and not user_id:
            user_limit = max(1, min(int(by_user_limit or 15), 100))
            user_offset = max(0, int(by_user_offset or 0))
            user_total_row = conn.execute(
                f"""
                SELECT COUNT(*) AS c FROM (
                    SELECT tur.user_id
                    FROM token_usage_records tur
                    WHERE {where}
                    GROUP BY tur.user_id
                )
                """,
                params,
            ).fetchone()
            user_total = int(user_total_row["c"] or 0) if user_total_row else 0
            user_rows = conn.execute(
                f"""
                SELECT
                    tur.user_id,
                    u.email,
                    u.display_name,
                    COALESCE(SUM(tur.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tur.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tur.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tur.llm_calls), 0) AS llm_calls,
                    COUNT(*) AS requests
                FROM token_usage_records tur
                LEFT JOIN users u ON u.id = tur.user_id
                WHERE {where}
                GROUP BY tur.user_id
                ORDER BY total_tokens DESC, requests DESC
                LIMIT ? OFFSET ?
                """,
                (*params, user_limit, user_offset),
            ).fetchall()
            by_user = {
                "items": [dict(r) for r in user_rows],
                "total": user_total,
                "limit": user_limit,
                "offset": user_offset,
            }

        model_key = _usage_model_key_sql("tur")
        by_model_rows = conn.execute(
            f"""
            SELECT
                {model_key} AS model,
                MAX(NULLIF(TRIM(tur.stack_id), '')) AS stack_id,
                COALESCE(SUM(tur.input_tokens), 0) AS input_tokens,
                COALESCE(SUM(tur.output_tokens), 0) AS output_tokens,
                COALESCE(SUM(tur.total_tokens), 0) AS total_tokens,
                COALESCE(SUM(tur.llm_calls), 0) AS llm_calls,
                COUNT(*) AS requests
            FROM token_usage_records tur
            WHERE {where}
            GROUP BY {model_key}
            ORDER BY total_tokens DESC, model ASC
            """,
            params,
        ).fetchall()
        by_model = [_usage_row_dict(r, include_model=True) for r in by_model_rows]

        from usage.llm_pricing import attach_cost_estimate, sum_estimated_costs

        by_model = [attach_cost_estimate(row) for row in by_model]
        totals = dict(totals)
        totals["estimated_cost_usd"] = sum_estimated_costs(by_model)

        by_user_models: Optional[Dict[str, Any]] = None
        if include_by_user and not user_id:
            um_limit = max(1, min(int(by_user_models_limit or 15), 100))
            um_offset = max(0, int(by_user_models_offset or 0))
            user_model_total_row = conn.execute(
                f"""
                SELECT COUNT(*) AS c FROM (
                    SELECT tur.user_id, {model_key} AS model
                    FROM token_usage_records tur
                    WHERE {where}
                    GROUP BY tur.user_id, {model_key}
                )
                """,
                params,
            ).fetchone()
            user_model_total = int(user_model_total_row["c"] or 0) if user_model_total_row else 0
            user_model_rows = conn.execute(
                f"""
                SELECT
                    tur.user_id,
                    u.email,
                    u.display_name,
                    {model_key} AS model,
                    MAX(NULLIF(TRIM(tur.stack_id), '')) AS stack_id,
                    COALESCE(SUM(tur.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(tur.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(tur.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(tur.llm_calls), 0) AS llm_calls,
                    COUNT(*) AS requests
                FROM token_usage_records tur
                LEFT JOIN users u ON u.id = tur.user_id
                WHERE {where}
                GROUP BY tur.user_id, {model_key}
                ORDER BY total_tokens DESC, tur.user_id ASC, model ASC
                LIMIT ? OFFSET ?
                """,
                (*params, um_limit, um_offset),
            ).fetchall()
            by_user_models = {
                "items": [attach_cost_estimate(dict(r)) for r in user_model_rows],
                "total": user_model_total,
                "limit": um_limit,
                "offset": um_offset,
            }

    return {
        "totals": totals,
        "series": series,
        "by_user": by_user,
        "by_model": by_model,
        "by_user_models": by_user_models,
    }


def count_token_usage_records(user_id: Optional[str] = None) -> int:
    with _connect() as conn:
        if user_id:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM token_usage_records WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS c FROM token_usage_records").fetchone()
    return int(row["c"]) if row else 0


# ---------------------------------------------------------------------------
# Groups (RBAC membership for corpus / feature access)
# ---------------------------------------------------------------------------


def normalize_group_name(raw: str) -> str:
    name = (raw or "").strip().lower()
    if not _GROUP_NAME_RE.match(name):
        raise ValueError(
            "Group name must be 1–64 chars: start with a letter, then lowercase letters, "
            "digits, underscore, or hyphen (e.g. oncology, clinical-ops)."
        )
    return name


def _row_to_group(row: sqlite3.Row, *, member_count: int = 0) -> GroupRow:
    return GroupRow(
        id=str(row["id"]),
        name=str(row["name"]),
        display_name=str(row["display_name"]),
        description=row["description"],
        created_at=str(row["created_at"]),
        member_count=int(member_count),
    )


def create_group(
    name: str,
    display_name: Optional[str] = None,
    description: Optional[str] = None,
) -> GroupRow:
    gid = str(uuid.uuid4())
    now = _utc_now_iso()
    name_norm = normalize_group_name(name)
    label = (display_name or "").strip() or name_norm
    desc = (description or "").strip() or None
    with _connect() as conn:
        try:
            conn.execute(
                """
                INSERT INTO groups (id, name, display_name, description, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (gid, name_norm, label, desc, now),
            )
            conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Group name already exists: {name_norm}") from exc
    out = get_group_by_id(gid)
    assert out is not None
    return out


def get_group_by_id(group_id: str) -> Optional[GroupRow]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM groups WHERE id = ?", (group_id,)).fetchone()
        if not row:
            return None
        count_row = conn.execute(
            "SELECT COUNT(*) AS c FROM user_groups WHERE group_id = ?",
            (group_id,),
        ).fetchone()
    return _row_to_group(row, member_count=int(count_row["c"] or 0) if count_row else 0)


def get_group_by_name(name: str) -> Optional[GroupRow]:
    try:
        name_norm = normalize_group_name(name)
    except ValueError:
        return None
    with _connect() as conn:
        row = conn.execute("SELECT * FROM groups WHERE name = ?", (name_norm,)).fetchone()
        if not row:
            return None
        count_row = conn.execute(
            "SELECT COUNT(*) AS c FROM user_groups WHERE group_id = ?",
            (row["id"],),
        ).fetchone()
    return _row_to_group(row, member_count=int(count_row["c"] or 0) if count_row else 0)


def list_groups(*, limit: int = 200, offset: int = 0) -> List[GroupRow]:
    limit = max(1, min(int(limit or 200), 500))
    offset = max(0, int(offset or 0))
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT g.*, COALESCE(m.c, 0) AS member_count
            FROM groups g
            LEFT JOIN (
                SELECT group_id, COUNT(*) AS c FROM user_groups GROUP BY group_id
            ) m ON m.group_id = g.id
            ORDER BY g.name ASC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    return [
        _row_to_group(r, member_count=int(r["member_count"] or 0))
        for r in rows
    ]


def count_groups() -> int:
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM groups").fetchone()
    return int(row["c"]) if row else 0


def update_group(
    group_id: str,
    *,
    name: Optional[str] = None,
    display_name: Optional[str] = None,
    description: Optional[Any] = ...,
) -> Optional[GroupRow]:
    existing = get_group_by_id(group_id)
    if not existing:
        return None
    sets: List[str] = []
    params: List[Any] = []
    if name is not None:
        name_norm = normalize_group_name(name)
        sets.append("name = ?")
        params.append(name_norm)
    if display_name is not None:
        sets.append("display_name = ?")
        params.append(display_name.strip() or existing.name)
    if description is not ...:
        desc = None if description is None else str(description).strip() or None
        sets.append("description = ?")
        params.append(desc)
    if not sets:
        return existing
    params.append(group_id)
    with _connect() as conn:
        try:
            conn.execute(f"UPDATE groups SET {', '.join(sets)} WHERE id = ?", params)
            conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("Group name already exists.") from exc
    return get_group_by_id(group_id)


def delete_group(group_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM groups WHERE id = ?", (group_id,))
        conn.commit()
        return cur.rowcount > 0


def list_groups_for_user(user_id: str) -> List[GroupRow]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT g.*
            FROM groups g
            INNER JOIN user_groups ug ON ug.group_id = g.id
            WHERE ug.user_id = ?
            ORDER BY g.name ASC
            """,
            (user_id,),
        ).fetchall()
    return [_row_to_group(r) for r in rows]


def list_group_names_for_user(user_id: str) -> List[str]:
    return [g.name for g in list_groups_for_user(user_id)]


def list_group_ids_for_users(user_ids: List[str]) -> Dict[str, List[str]]:
    """Map user_id -> list of group ids (for batch enrich)."""
    out: Dict[str, List[str]] = {uid: [] for uid in user_ids}
    if not user_ids:
        return out
    placeholders = ",".join("?" for _ in user_ids)
    with _connect() as conn:
        rows = conn.execute(
            f"""
            SELECT user_id, group_id
            FROM user_groups
            WHERE user_id IN ({placeholders})
            """,
            tuple(user_ids),
        ).fetchall()
    for row in rows:
        uid = str(row["user_id"])
        out.setdefault(uid, []).append(str(row["group_id"]))
    return out


def set_user_groups(user_id: str, group_ids: List[str]) -> List[GroupRow]:
    """Replace a user's group membership with the given group ids."""
    if not get_user_by_id(user_id):
        raise ValueError("User not found.")
    unique_ids = []
    seen = set()
    for gid in group_ids or []:
        gid = str(gid or "").strip()
        if not gid or gid in seen:
            continue
        seen.add(gid)
        unique_ids.append(gid)
    with _connect() as conn:
        if unique_ids:
            placeholders = ",".join("?" for _ in unique_ids)
            found = {
                str(r["id"])
                for r in conn.execute(
                    f"SELECT id FROM groups WHERE id IN ({placeholders})",
                    tuple(unique_ids),
                ).fetchall()
            }
            missing = [gid for gid in unique_ids if gid not in found]
            if missing:
                raise ValueError(f"Unknown group id(s): {', '.join(missing)}")
        conn.execute("DELETE FROM user_groups WHERE user_id = ?", (user_id,))
        now = _utc_now_iso()
        for gid in unique_ids:
            conn.execute(
                """
                INSERT INTO user_groups (user_id, group_id, created_at)
                VALUES (?, ?, ?)
                """,
                (user_id, gid, now),
            )
        conn.commit()
    return list_groups_for_user(user_id)


def list_group_ids_for_user(user_id: str) -> List[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT group_id FROM user_groups WHERE user_id = ? ORDER BY group_id",
            (user_id,),
        ).fetchall()
    return [str(r["group_id"]) for r in rows]


def list_corpus_scopes_for_groups(group_ids: List[str]) -> List[Any]:
    """Return CorpusScope-like objects for the union of group scopes."""
    from corpus.corpus_acl import CorpusScope

    if not group_ids:
        return []
    placeholders = ",".join("?" for _ in group_ids)
    with _connect() as conn:
        rows = conn.execute(
            f"""
            SELECT DISTINCT resource_type, category
            FROM group_corpus_scopes
            WHERE group_id IN ({placeholders})
            ORDER BY resource_type, category
            """,
            tuple(group_ids),
        ).fetchall()
    scopes = []
    for r in rows:
        cat = r["category"]
        cat_norm = None if cat is None or str(cat).strip() == "" else str(cat).strip()
        scopes.append(CorpusScope(resource_type=str(r["resource_type"]).strip(), category=cat_norm))
    return scopes


def list_group_corpus_scopes(group_id: str) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT resource_type, category, created_at
            FROM group_corpus_scopes
            WHERE group_id = ?
            ORDER BY resource_type, category
            """,
            (group_id,),
        ).fetchall()
    out = []
    for r in rows:
        cat = r["category"]
        out.append(
            {
                "resource_type": str(r["resource_type"]),
                "category": None if cat is None or str(cat).strip() == "" else str(cat),
                "created_at": str(r["created_at"]),
            }
        )
    return out


def set_group_corpus_scopes(
    group_id: str,
    scopes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Replace corpus scopes for a group. Each scope: {resource_type, category?}."""
    if not get_group_by_id(group_id):
        raise ValueError("Group not found.")
    normalized: List[Tuple[str, str]] = []
    seen = set()
    for raw in scopes or []:
        rt = str((raw or {}).get("resource_type") or "").strip()
        if not rt:
            continue
        cat = (raw or {}).get("category")
        cat_key = "" if cat is None or str(cat).strip() == "" else str(cat).strip()
        key = (rt, cat_key)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(key)
    now = _utc_now_iso()
    with _connect() as conn:
        conn.execute("DELETE FROM group_corpus_scopes WHERE group_id = ?", (group_id,))
        for rt, cat_key in normalized:
            conn.execute(
                """
                INSERT INTO group_corpus_scopes (group_id, resource_type, category, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (group_id, rt, cat_key, now),
            )
        conn.commit()
    return list_group_corpus_scopes(group_id)
