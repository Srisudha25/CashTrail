"""
CashTrail storage (SQLite). Every table carries user_id and every query is parameterised.
Path comes from CASHTRAIL_DB (default: cashtrail.db), read on each call so tests can override it.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS payload_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    purpose TEXT,
    model TEXT,
    payload TEXT NOT NULL,
    status TEXT,
    error TEXT,
    latency_ms INTEGER,
    tokens INTEGER
);
CREATE INDEX IF NOT EXISTS idx_payload_user ON payload_log(user_id, id);

CREATE TABLE IF NOT EXISTS preferences (
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('protected', 'flexible')),
    scope TEXT NOT NULL DEFAULT 'permanent' CHECK (scope IN ('permanent', 'temporary')),
    expires_at TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, category)
);

CREATE TABLE IF NOT EXISTS goals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    target_amount REAL NOT NULL CHECK (target_amount > 0),
    months INTEGER NOT NULL CHECK (months > 0),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS debts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    balance REAL NOT NULL CHECK (balance >= 0),
    annual_rate REAL NOT NULL CHECK (annual_rate >= 0),
    min_payment REAL NOT NULL CHECK (min_payment >= 0)
);

CREATE TABLE IF NOT EXISTS budget_state (
    user_id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""
USER_TABLES = ["payload_log", "preferences", "goals", "debts", "budget_state"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path: str | None = None):
    con = sqlite3.connect(path or os.getenv("CASHTRAIL_DB", "cashtrail.db"))
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)  # idempotent, so callers never need a separate init step
        yield con
        con.commit()
    finally:
        con.close()


def log_payload(user_id: str, purpose: str, model: str, payload) -> int:
    """Record exactly what is about to be sent to the LLM. Returns the log id."""
    with connect() as con:
        cur = con.execute(
            "INSERT INTO payload_log (user_id, ts, purpose, model, payload, status) VALUES (?,?,?,?,?, 'pending')",
            (user_id, _now(), purpose, model, json.dumps(payload, ensure_ascii=False)),
        )
        return cur.lastrowid


def finish_payload(log_id: int, status: str, error: str | None = None,
                   latency_ms: int | None = None, tokens: int | None = None) -> None:
    with connect() as con:
        con.execute(
            "UPDATE payload_log SET status=?, error=?, latency_ms=?, tokens=? WHERE id=?",
            (status, error, latency_ms, tokens, log_id),
        )


def get_payload_log(user_id: str, limit: int = 50) -> list[dict]:
    """Newest first. A user can only ever read their own rows."""
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM payload_log WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, int(limit))
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d["payload"])
        out.append(d)
    return out


def delete_user_data(user_id: str) -> dict:
    """Backs the 'delete my data' button. Returns rows removed per table."""
    removed = {}
    with connect() as con:
        for table in USER_TABLES:  # table names come from a fixed list, never from input
            removed[table] = con.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,)).rowcount
    return removed
