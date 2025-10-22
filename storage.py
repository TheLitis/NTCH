"""SQLite-backed storage utilities for moderation state."""
from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Optional

LOGGER = logging.getLogger(__name__)
_DB_LOCK = threading.RLock()
_CONNECTION: Optional[sqlite3.Connection] = None
_DB_PATH = Path("moderation.db")


def init_db(db_path: Path | str = _DB_PATH) -> None:
    """Initialise the SQLite database and required tables."""
    global _CONNECTION
    resolved_path = Path(db_path)
    need_create = not resolved_path.exists()
    LOGGER.debug("Initialising database at %s", resolved_path)

    _CONNECTION = sqlite3.connect(resolved_path, check_same_thread=False)
    _CONNECTION.row_factory = sqlite3.Row

    with _DB_LOCK, _CONNECTION:
        _CONNECTION.execute(
            """
            CREATE TABLE IF NOT EXISTS warns (
                chat_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (chat_id, user_id)
            )
            """
        )
        _CONNECTION.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_settings (
                chat_id INTEGER PRIMARY KEY,
                warn_limit INTEGER NOT NULL DEFAULT 3
            )
            """
        )
        _CONNECTION.execute(
            "CREATE INDEX IF NOT EXISTS idx_warns_chat_user ON warns (chat_id, user_id)"
        )

    if need_create:
        LOGGER.info("Created new moderation database at %s", resolved_path)


def _get_connection() -> sqlite3.Connection:
    if _CONNECTION is None:
        raise RuntimeError("Database is not initialised. Call init_db() first.")
    return _CONNECTION


def get_warn_count(chat_id: int, user_id: int) -> int:
    """Return warning count for a user in a chat."""
    conn = _get_connection()
    with _DB_LOCK, conn:
        cur = conn.execute(
            "SELECT count FROM warns WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        )
        row = cur.fetchone()
        return int(row["count"]) if row else 0


def increment_warn(chat_id: int, user_id: int) -> int:
    """Increment and return the warning count for a user in a chat."""
    conn = _get_connection()
    with _DB_LOCK, conn:
        current = get_warn_count(chat_id, user_id)
        new_value = current + 1
        conn.execute(
            """
            INSERT INTO warns (chat_id, user_id, count, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(chat_id, user_id)
            DO UPDATE SET count = excluded.count, updated_at = CURRENT_TIMESTAMP
            """,
            (chat_id, user_id, new_value),
        )
    LOGGER.debug(
        "Warn incremented: chat_id=%s user_id=%s new_count=%s",
        chat_id,
        user_id,
        new_value,
    )
    return new_value


def reset_warn(chat_id: int, user_id: int) -> None:
    """Reset the warning counter for a user in a chat."""
    conn = _get_connection()
    with _DB_LOCK, conn:
        conn.execute(
            "DELETE FROM warns WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        )
    LOGGER.debug("Warns reset: chat_id=%s user_id=%s", chat_id, user_id)


def get_warn_limit(chat_id: int) -> int:
    """Fetch the warning limit for the chat, falling back to default (3)."""
    conn = _get_connection()
    with _DB_LOCK, conn:
        cur = conn.execute(
            "SELECT warn_limit FROM chat_settings WHERE chat_id = ?",
            (chat_id,),
        )
        row = cur.fetchone()
        return int(row["warn_limit"]) if row else 3


def set_warn_limit(chat_id: int, limit: int) -> None:
    """Persist a new warning limit for the chat."""
    conn = _get_connection()
    with _DB_LOCK, conn:
        conn.execute(
            """
            INSERT INTO chat_settings (chat_id, warn_limit)
            VALUES (?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET warn_limit = excluded.warn_limit
            """,
            (chat_id, limit),
        )
    LOGGER.info("Warn limit updated: chat_id=%s limit=%s", chat_id, limit)


def count_warn_records(chat_id: Optional[int] = None) -> int:
    """Return the number of warn rows, optionally filtered by chat."""
    conn = _get_connection()
    query = "SELECT COUNT(*) FROM warns"
    params: tuple[int, ...] = ()
    if chat_id is not None:
        query += " WHERE chat_id = ?"
        params = (chat_id,)
    with _DB_LOCK, conn:
        cur = conn.execute(query, params)
        result = cur.fetchone()
        return int(result[0]) if result else 0
