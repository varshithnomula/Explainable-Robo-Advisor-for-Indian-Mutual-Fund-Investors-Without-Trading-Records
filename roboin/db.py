"""SQLite storage. One file holds fund master data, NAV history, benchmark and metadata."""
import sqlite3
from pathlib import Path

import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS schemes(
    scheme_code INTEGER PRIMARY KEY, name TEXT, amc TEXT, category TEXT, scheme_type TEXT, isin TEXT);
CREATE TABLE IF NOT EXISTS nav(
    scheme_code INTEGER, date TEXT, nav REAL, PRIMARY KEY(scheme_code, date));
CREATE TABLE IF NOT EXISTS benchmark(
    name TEXT, date TEXT, value REAL, PRIMARY KEY(name, date));
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


def connect(path=None):
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    return con


def set_meta(con, key, value):
    con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, str(value)))
    con.commit()


def get_meta(con, key, default=None):
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def upsert_scheme(con, row: dict):
    con.execute(
        "INSERT OR REPLACE INTO schemes(scheme_code,name,amc,category,scheme_type,isin) VALUES (?,?,?,?,?,?)",
        (row["scheme_code"], row.get("name"), row.get("amc"), row.get("category"),
         row.get("scheme_type"), row.get("isin")))


def insert_nav(con, scheme_code: int, nav: pd.DataFrame):
    """nav: DataFrame with columns date (datetime-like) and nav (float)."""
    rows = [(int(scheme_code), pd.Timestamp(d).strftime("%Y-%m-%d"), float(v))
            for d, v in zip(nav["date"], nav["nav"]) if pd.notna(v) and v > 0]
    con.executemany("INSERT OR REPLACE INTO nav(scheme_code,date,nav) VALUES (?,?,?)", rows)
    con.commit()


def insert_benchmark(con, name: str, series: pd.Series):
    rows = [(name, pd.Timestamp(d).strftime("%Y-%m-%d"), float(v)) for d, v in series.items() if pd.notna(v)]
    con.executemany("INSERT OR REPLACE INTO benchmark(name,date,value) VALUES (?,?,?)", rows)
    con.commit()


def known_codes(con):
    return {r[0] for r in con.execute("SELECT DISTINCT scheme_code FROM nav")}


def load_schemes(con) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM schemes", con)


def load_nav(con) -> pd.DataFrame:
    """Wide daily NAV: index = date, columns = scheme_code."""
    df = pd.read_sql("SELECT scheme_code, date, nav FROM nav", con, parse_dates=["date"])
    wide = df.pivot(index="date", columns="scheme_code", values="nav").sort_index()
    wide.index.name = "date"
    return wide


def load_benchmark(con, name="NIFTY50") -> pd.Series:
    df = pd.read_sql("SELECT date, value FROM benchmark WHERE name=?", con, params=(name,), parse_dates=["date"])
    s = df.set_index("date")["value"].sort_index()
    s.name = name
    return s
