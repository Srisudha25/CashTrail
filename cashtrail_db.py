"""SQLite storage for CashTrail (Person 3).

Rules: every table has user_id, every query is parameterised (`?` placeholders),
and the user_id always comes from the session, never from the LLM.
Table names in delete_user_data() come from the fixed USER_TABLES constant,
never from input.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone

DB_PATH = os.getenv("CASHTRAIL_DB", "cashtrail.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS preferences (
    user_id    TEXT NOT NULL,
    key        TEXT NOT NULL,
    value_json TEXT NOT NULL,
    scope      TEXT NOT NULL DEFAULT 'permanent' CHECK (scope IN ('temporary','permanent')),
    expires_on TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS goals (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          TEXT NOT NULL,
    purpose          TEXT NOT NULL,
    amount           REAL NOT NULL CHECK (amount > 0),
    deadline         TEXT NOT NULL,
    emergency_buffer REAL NOT NULL DEFAULT 0 CHECK (emergency_buffer >= 0),
    created_at       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS debts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    name        TEXT NOT NULL,
    balance     REAL NOT NULL CHECK (balance >= 0),
    apr         REAL NOT NULL CHECK (apr >= 0),
    min_payment REAL NOT NULL CHECK (min_payment >= 0),
    created_at  TEXT NOT NULL,
    UNIQUE (user_id, name)
);
CREATE TABLE IF NOT EXISTS budget_state (
    user_id      TEXT PRIMARY KEY,
    budget_json  TEXT NOT NULL,
    confirmed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    role       TEXT NOT NULL CHECK (role IN ('user','assistant')),
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_goals_user ON goals(user_id);
CREATE INDEX IF NOT EXISTS idx_debts_user ON debts(user_id);
CREATE INDEX IF NOT EXISTS idx_chat_user  ON chat_history(user_id);
"""
USER_TABLES = ("preferences", "goals", "debts", "budget_state", "chat_history")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _uid(user_id) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must come from the session and can't be empty.")
    return user_id


@contextmanager
def connect(db_path: str | None = None):
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | None = None) -> None:
    with connect(db_path) as c:
        c.executescript(SCHEMA)


# ---------- preferences ----------
def set_preference(user_id, key: str, value, scope: str = "permanent",
                   expires_on: date | str | None = None, db_path=None) -> None:
    with connect(db_path) as c:
        c.execute(
            """INSERT INTO preferences (user_id, key, value_json, scope, expires_on, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(user_id, key) DO UPDATE SET value_json=excluded.value_json,
                 scope=excluded.scope, expires_on=excluded.expires_on, updated_at=excluded.updated_at""",
            (_uid(user_id), key, json.dumps(value, default=str), scope,
             str(expires_on) if expires_on else None, _now()),
        )


def get_preferences(user_id, today: date | None = None, db_path=None) -> dict:
    """Current preferences; temporary ones past their expiry date are skipped."""
    today_s = str(today or date.today())
    with connect(db_path) as c:
        rows = c.execute(
            """SELECT key, value_json FROM preferences
               WHERE user_id = ? AND (expires_on IS NULL OR expires_on >= ?)""",
            (_uid(user_id), today_s),
        ).fetchall()
    return {r["key"]: json.loads(r["value_json"]) for r in rows}


# ---------- goals ----------
def add_goal(user_id, purpose: str, amount: float, deadline, emergency_buffer: float = 0.0,
             db_path=None) -> int:
    with connect(db_path) as c:
        cur = c.execute(
            """INSERT INTO goals (user_id, purpose, amount, deadline, emergency_buffer, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (_uid(user_id), purpose, float(amount), str(deadline), float(emergency_buffer), _now()),
        )
        return cur.lastrowid


def list_goals(user_id, db_path=None) -> list[dict]:
    with connect(db_path) as c:
        rows = c.execute(
            "SELECT id, purpose, amount, deadline, emergency_buffer FROM goals WHERE user_id = ? ORDER BY id",
            (_uid(user_id),),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_goal(user_id, goal_id: int, db_path=None) -> bool:
    with connect(db_path) as c:
        cur = c.execute("DELETE FROM goals WHERE user_id = ? AND id = ?", (_uid(user_id), int(goal_id)))
        return cur.rowcount > 0


# ---------- debts ----------
def replace_debts(user_id, debts: list[dict], db_path=None) -> None:
    """Replace the user's whole debt list in one transaction (what the debt form saves)."""
    uid = _uid(user_id)
    with connect(db_path) as c:
        c.execute("DELETE FROM debts WHERE user_id = ?", (uid,))
        c.executemany(
            """INSERT INTO debts (user_id, name, balance, apr, min_payment, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(uid, str(d["name"]).strip(), float(d["balance"]), float(d["apr"]),
              float(d["min_payment"]), _now()) for d in debts],
        )


def list_debts(user_id, db_path=None) -> list[dict]:
    with connect(db_path) as c:
        rows = c.execute(
            "SELECT name, balance, apr, min_payment FROM debts WHERE user_id = ? ORDER BY id",
            (_uid(user_id),),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------- budget ----------
def save_budget_state(user_id, budget, db_path=None) -> None:
    """Called only from the confirm path (Person 2's confirm_change)."""
    if hasattr(budget, "to_dict"):  # pandas DataFrame
        budget = budget.to_dict(orient="records")
    with connect(db_path) as c:
        c.execute(
            """INSERT INTO budget_state (user_id, budget_json, confirmed_at) VALUES (?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET budget_json=excluded.budget_json,
                 confirmed_at=excluded.confirmed_at""",
            (_uid(user_id), json.dumps(budget, default=str), _now()),
        )


def load_budget_state(user_id, db_path=None):
    with connect(db_path) as c:
        row = c.execute("SELECT budget_json FROM budget_state WHERE user_id = ?",
                        (_uid(user_id),)).fetchone()
    return json.loads(row["budget_json"]) if row else None


# ---------- chat ----------
def append_chat(user_id, role: str, content: str, db_path=None) -> None:
    with connect(db_path) as c:
        c.execute(
            "INSERT INTO chat_history (user_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (_uid(user_id), role, str(content), _now()),
        )


def load_chat(user_id, limit: int = 200, db_path=None) -> list[dict]:
    with connect(db_path) as c:
        rows = c.execute(
            """SELECT role, content FROM (
                 SELECT id, role, content FROM chat_history WHERE user_id = ?
                 ORDER BY id DESC LIMIT ?) ORDER BY id""",
            (_uid(user_id), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def clear_chat(user_id, db_path=None) -> int:
    with connect(db_path) as c:
        return c.execute("DELETE FROM chat_history WHERE user_id = ?", (_uid(user_id),)).rowcount


# ---------- delete my data ----------
def delete_user_data(user_id, db_path=None) -> dict[str, int]:
    uid = _uid(user_id)
    counts = {}
    with connect(db_path) as c:
        for table in USER_TABLES:  # fixed whitelist, not user input
            counts[table] = c.execute(f"DELETE FROM {table} WHERE user_id = ?", (uid,)).rowcount
    return counts
