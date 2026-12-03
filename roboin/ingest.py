"""Download real Indian mutual-fund data into the local SQLite database.

Run this on a machine with normal internet access (the build sandbox cannot reach these hosts):

    python -m roboin.ingest --limit 400          # quick first run
    python -m roboin.ingest                       # all Direct-Growth schemes (resumable)

Sources
  * https://api.mfapi.in/mf            list of schemes (free community API over AMFI data)
  * https://api.mfapi.in/mf/<code>     full NAV history + scheme meta for one scheme
  * Yahoo Finance ^NSEI via yfinance   Nifty 50 *price* index (no dividends) as the equity benchmark

Notes
  * NAVs are already net of the fund's expense ratio, so returns computed from them are net returns.
  * Only Direct-plan Growth-option schemes are kept (one series per fund, no dividend distortions).
  * The script is resumable: schemes already in the database are skipped.
  * Whether the list includes closed/merged schemes is NOT verified. Check `schemes` after the run;
    if dead funds are missing, backtests will carry survivorship bias (state this in the report).
"""
import argparse
import re
import sys
import time

import pandas as pd

from . import db

LIST_URL = "https://api.mfapi.in/mf"
SCHEME_URL = "https://api.mfapi.in/mf/{code}"

_BAD = re.compile(r"idcw|dividend|bonus|payout|reinvest|segregated|fixed term|fmp|interval|etf|fof", re.I)


def is_direct_growth(name: str) -> bool:
    n = name or ""
    return ("direct" in n.lower()) and ("growth" in n.lower()) and not _BAD.search(n)


def parse_mfapi(payload: dict):
    """Turn one mfapi.in response into (scheme_row, nav DataFrame[date, nav]). Pure function (tested offline)."""
    meta = payload.get("meta", {}) or {}
    rows = payload.get("data", []) or []
    nav = pd.DataFrame(rows)
    if nav.empty:
        return None, pd.DataFrame(columns=["date", "nav"])
    nav["date"] = pd.to_datetime(nav["date"], format="%d-%m-%Y", errors="coerce")
    nav["nav"] = pd.to_numeric(nav["nav"], errors="coerce")
    nav = nav.dropna().sort_values("date").drop_duplicates("date")
    row = {
        "scheme_code": int(meta.get("scheme_code")),
        "name": meta.get("scheme_name"),
        "amc": meta.get("fund_house"),
        "category": meta.get("scheme_category"),
        "scheme_type": meta.get("scheme_type"),
        "isin": meta.get("isin_growth") or meta.get("isin_div_reinvestment"),
    }
    return row, nav[["date", "nav"]]


def _get(session, url, tries=4, pause=1.5):
    last = None
    for k in range(tries):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as e:  # network hiccup
            last = repr(e)
        time.sleep(pause * (k + 1))
    raise RuntimeError(f"giving up on {url}: {last}")


def ingest_funds(con, limit=None, sleep=0.15):
    import requests
    s = requests.Session()
    listing = _get(s, LIST_URL)
    cands = [(int(x["schemeCode"]), x["schemeName"]) for x in listing if is_direct_growth(x.get("schemeName", ""))]
    print(f"{len(listing)} schemes listed, {len(cands)} are Direct-Growth candidates")
    have = db.known_codes(con)
    todo = [c for c in cands if c[0] not in have]
    if limit:
        todo = todo[:limit]
    ok = 0
    for i, (code, name) in enumerate(todo, 1):
        try:
            row, nav = parse_mfapi(_get(s, SCHEME_URL.format(code=code)))
        except Exception as e:
            print(f"  skip {code}: {e}")
            continue
        if row is None or len(nav) < 30:
            continue
        db.upsert_scheme(con, row)
        db.insert_nav(con, code, nav)
        ok += 1
        if i % 25 == 0:
            print(f"  {i}/{len(todo)} fetched ({ok} stored)")
        time.sleep(sleep)
    print(f"stored {ok} new schemes")


def ingest_benchmark(con, csv_path=None, start="2008-01-01"):
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=["date"])
        series = df.set_index("date")["value"]
    else:
        import yfinance as yf
        h = yf.download("^NSEI", start=start, progress=False, auto_adjust=False)
        if h is None or len(h) == 0:
            raise RuntimeError("yfinance returned nothing; pass --benchmark-csv with columns date,value")
        close = h["Close"]
        series = close.iloc[:, 0] if hasattr(close, "columns") else close
    db.insert_benchmark(con, "NIFTY50", series.dropna())
    print(f"benchmark rows: {len(series.dropna())}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    ap.add_argument("--limit", type=int, default=None, help="fetch at most N new schemes")
    ap.add_argument("--benchmark-csv", default=None, help="CSV with columns date,value (skips yfinance)")
    ap.add_argument("--skip-funds", action="store_true")
    ap.add_argument("--skip-benchmark", action="store_true")
    a = ap.parse_args(argv)
    con = db.connect(a.db)
    if str(db.get_meta(con, "data_source", "")).upper().startswith("SIMULATED"):
        sys.exit("refusing to write real data into a SIMULATED database; use a different --db path")
    if not a.skip_funds:
        ingest_funds(con, limit=a.limit)
    if not a.skip_benchmark:
        ingest_benchmark(con, a.benchmark_csv)
    db.set_meta(con, "data_source", "real: mfapi.in (AMFI) + Yahoo Finance")
    db.set_meta(con, "ingested_at", pd.Timestamp.now().isoformat(timespec="seconds"))
    print("done. Next: python -m roboin.pipeline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
