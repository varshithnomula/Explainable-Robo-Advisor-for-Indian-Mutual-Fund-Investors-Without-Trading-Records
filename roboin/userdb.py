"""Persistent application data for users, profiles, and tracked funds."""
import json
import sqlite3
import uuid
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
    user_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    profile TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tracked_funds(
    user_id TEXT NOT NULL,
    scheme_code INTEGER NOT NULL,
    useful INTEGER NOT NULL DEFAULT 0,
    invested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(user_id, scheme_code),
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);
CREATE TABLE IF NOT EXISTS investments(
    investment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    scheme_code INTEGER NOT NULL,
    invested_on TEXT NOT NULL,
    amount REAL NOT NULL CHECK(amount > 0),
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);
"""


def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def get_or_create_user(con, display_name: str):
    name = " ".join(display_name.split()).strip()
    if not name:
        raise ValueError("Enter a name to create or select a user.")
    row = con.execute("SELECT * FROM users WHERE display_name = ?", (name,)).fetchone()
    if row:
        return dict(row)
    user_id = str(uuid.uuid4())
    con.execute("INSERT INTO users(user_id, display_name) VALUES (?, ?)", (user_id, name))
    con.commit()
    return dict(con.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone())


def save_profile(con, user_id: str, profile: dict):
    con.execute(
        "UPDATE users SET profile = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
        (json.dumps(profile), user_id),
    )
    con.commit()


def load_profile(con, user_id: str):
    row = con.execute("SELECT profile FROM users WHERE user_id = ?", (user_id,)).fetchone()
    return json.loads(row["profile"]) if row and row["profile"] else None


def update_tracking(con, user_id: str, scheme_code: int, useful=None, invested=None):
    current = con.execute(
        "SELECT useful, invested FROM tracked_funds WHERE user_id = ? AND scheme_code = ?",
        (user_id, int(scheme_code)),
    ).fetchone()
    values = {
        "useful": int(useful if useful is not None else (current["useful"] if current else 0)),
        "invested": int(invested if invested is not None else (current["invested"] if current else 0)),
    }
    con.execute(
        """INSERT INTO tracked_funds(user_id, scheme_code, useful, invested, updated_at)
           VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
           ON CONFLICT(user_id, scheme_code) DO UPDATE SET
           useful=excluded.useful, invested=excluded.invested, updated_at=CURRENT_TIMESTAMP""",
        (user_id, int(scheme_code), values["useful"], values["invested"]),
    )
    con.commit()


def tracked_funds(con, user_id: str):
    rows = con.execute(
        "SELECT scheme_code, useful, invested FROM tracked_funds WHERE user_id = ? ORDER BY updated_at DESC",
        (user_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def add_investment(con, user_id: str, scheme_code: int, invested_on: str, amount: float):
    con.execute(
        "INSERT INTO investments(user_id, scheme_code, invested_on, amount) VALUES (?, ?, ?, ?)",
        (user_id, int(scheme_code), invested_on, float(amount)),
    )
    con.commit()


def investments(con, user_id: str):
    rows = con.execute(
        """SELECT scheme_code, invested_on, amount
           FROM investments WHERE user_id = ? ORDER BY invested_on DESC, investment_id DESC""",
        (user_id,),
    ).fetchall()
    return [dict(row) for row in rows]
