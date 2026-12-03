"""Simulated Indian-style fund universe, for developing and testing the code offline.

IMPORTANT: this is NOT market data. It follows the shape of real data (SEBI-style categories,
Direct-Growth names, staggered launches, some funds that stop reporting) so every module can be
exercised end to end. Fund skill ("alpha") is an ASSUMPTION built in here (slowly varying), so any
predictor accuracy measured on this data reflects that assumption, not the real market.
The database is stamped data_source = SIMULATED and all outputs carry that banner.
"""
import numpy as np
import pandas as pd

from . import db
from .config import SIMULATED_BANNER

# name: (sebi_category, kind, annual_mean, beta, category_noise_vol, n_funds)
CATS = {
    "Large Cap Fund": ("Equity Scheme - Large Cap Fund", "eq", 0.12, 0.95, 0.02, 14),
    "Flexi Cap Fund": ("Equity Scheme - Flexi Cap Fund", "eq", 0.13, 1.00, 0.03, 12),
    "Mid Cap Fund": ("Equity Scheme - Mid Cap Fund", "eq", 0.15, 1.10, 0.05, 12),
    "Small Cap Fund": ("Equity Scheme - Small Cap Fund", "eq", 0.16, 1.15, 0.08, 10),
    "ELSS": ("Equity Scheme - ELSS", "eq", 0.13, 1.00, 0.03, 10),
    "Index Fund": ("Other Scheme - Index Funds", "idx", 0.12, 1.00, 0.0, 8),
    "Liquid Fund": ("Debt Scheme - Liquid Fund", "debt", 0.060, 0.0, 0.004, 8),
    "Short Duration Fund": ("Debt Scheme - Short Duration Fund", "debt", 0.070, 0.0, 0.015, 10),
    "Corporate Bond Fund": ("Debt Scheme - Corporate Bond Fund", "debt", 0.075, 0.0, 0.020, 10),
    "Gilt Fund": ("Debt Scheme - Gilt Fund", "debt", 0.075, 0.0, 0.045, 10),
    "Gold Fund": ("Other Scheme - Gold Fund", "gold", 0.09, 0.0, 0.14, 6),
    "Aggressive Hybrid Fund": ("Hybrid Scheme - Aggressive Hybrid Fund", "hyb", 0.115, 0.65, 0.015, 8),
}
MKT_MEAN, MKT_VOL = 0.12, 0.17


def _ar_monthly_to_daily(rng, days, sd, phi=0.97):
    months = days.to_period("M")
    uniq = months.unique()
    a = np.zeros(len(uniq))
    for i in range(1, len(uniq)):
        a[i] = phi * a[i - 1] + rng.normal(0, sd)
    return pd.Series(a, index=uniq).reindex(months).to_numpy()


def build(seed=7, start="2012-01-02", end="2025-06-30"):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    T = len(days)

    m = rng.normal(MKT_MEAN / 252, MKT_VOL / np.sqrt(252), T)
    i0 = days.searchsorted(pd.Timestamp("2020-02-20"))
    m[i0:i0 + 23] = -0.0165 + rng.normal(0, 0.004, 23)        # crash
    m[i0 + 23:i0 + 143] += 0.0030                              # recovery
    gold = rng.normal(0.09 / 252, 0.14 / np.sqrt(252), T)

    catf = {}
    for c, (_, kind, mu, beta, cvol, _) in CATS.items():
        if kind == "gold":
            catf[c] = gold
        else:
            catf[c] = rng.normal(0, cvol / np.sqrt(252), T)

    amcs = [f"Sim AMC {ch}" for ch in "ABCDEFGHIJ"]
    schemes, navs, code = [], {}, 100000
    for c, (sebi, kind, mu, beta, cvol, n) in CATS.items():
        for k in range(n):
            code += 1
            amc = amcs[rng.integers(len(amcs))]
            er = rng.uniform(0.001, 0.003) if kind == "idx" else (
                rng.uniform(0.002, 0.005) if kind in ("debt", "gold") else rng.uniform(0.003, 0.012))
            skill_sd = {"eq": 0.025, "idx": 0.0, "debt": 0.004, "gold": 0.003, "hyb": 0.012}[kind]
            a0 = rng.normal(0, skill_sd)
            alpha = a0 + (_ar_monthly_to_daily(rng, days, skill_sd * 0.2) if skill_sd else 0.0)
            idio_vol = {"eq": 0.03, "idx": 0.004, "debt": 0.004, "gold": 0.01, "hyb": 0.015}[kind]
            idio = rng.normal(0, idio_vol / np.sqrt(252), T)
            if kind in ("eq", "idx", "hyb"):
                base = beta * m + (mu - beta * MKT_MEAN) / 252
            else:
                base = np.full(T, mu / 252)
            r = base + catf[c] + (alpha - er) / 252 + idio
            nav = 10.0 * np.cumprod(1 + r)
            s = pd.Series(nav, index=days)
            if rng.random() < 0.35:                       # staggered launch
                launch = days[rng.integers(250, int(T * 0.75))]
                s[s.index < launch] = np.nan
                first = s.first_valid_index()
                s = s / s.loc[first] * 10.0
            if rng.random() < 0.06:                       # stops reporting (merged / wound up)
                die = days[rng.integers(int(T * 0.4), int(T * 0.92))]
                s[s.index > die] = np.nan
            navs[code] = s
            schemes.append({"scheme_code": code, "name": f"{amc} {c} - Direct Plan - Growth", "amc": amc,
                            "category": sebi, "scheme_type": sebi.split(" - ")[0], "isin": f"SIM{code}"})
    bench = pd.Series(10000 * np.cumprod(1 + m), index=days, name="NIFTY50")
    return pd.DataFrame(schemes), pd.DataFrame(navs), bench


def write_db(path=None, **kw):
    from .config import SIM_DB_PATH
    schemes, navs, bench = build(**kw)
    con = db.connect(path or SIM_DB_PATH)
    for t in ("schemes", "nav", "benchmark", "meta"):
        con.execute(f"DELETE FROM {t}")
    con.commit()
    for row in schemes.to_dict("records"):
        db.upsert_scheme(con, row)
    con.commit()
    for code in navs.columns:
        s = navs[code].dropna()
        db.insert_nav(con, code, pd.DataFrame({"date": s.index, "nav": s.values}))
    db.insert_benchmark(con, "NIFTY50", bench)
    db.set_meta(con, "data_source", SIMULATED_BANNER)
    return con
