"""How much of the predictor evaluation is signal and how much is noise?

    python -m roboin.diagnostics            # real data in data/funds.db
    python -m roboin.diagnostics --simulate # simulated data (code test)

Reports
  1. AUC by test year (CatBoost vs the best simple baseline)
  2. mean per-month AUC difference with a 95% moving-block bootstrap interval (overlapping 12-month
     labels make months dependent, so months are resampled in blocks of 12, not one by one)
  3. CatBoost AUC across several seeds
  4. what the 12-month label drops: funds that stop reporting inside the forward window
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import db, features, predictor
from .config import DB_PATH, RESULTS, SIM_DB_PATH


def per_month_auc(scored: pd.DataFrame, col: str) -> pd.Series:
    out = {}
    d = scored.copy()
    d[col] = d[col].fillna(d[col].median())
    for date, g in d.groupby("date"):
        if g["label"].nunique() < 2:
            continue
        rk = g.groupby("category")[col].rank(pct=True)
        out[date] = roc_auc_score(g["label"].astype(int), rk)
    return pd.Series(out).sort_index()


def block_bootstrap_ci(diff: pd.Series, block=12, n=2000, seed=0):
    x = diff.dropna().to_numpy()
    if len(x) < block * 2:
        return float(x.mean()), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block))
    means = []
    for _ in range(n):
        starts = rng.integers(0, len(x) - block + 1, nb)
        means.append(np.concatenate([x[s:s + block] for s in starts])[:len(x)].mean())
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def dead_fund_gap(panel: pd.DataFrame) -> dict:
    last = panel["date"].max()
    eligible = panel[panel["date"] <= last - pd.DateOffset(months=12)]
    dropped = eligible[eligible["label"].isna()]
    kept = eligible[eligible["label"].notna()]
    return {"rows_with_full_window": int(len(eligible)),
            "rows_without_label": int(len(dropped)),
            "share_without_label": float(len(dropped) / max(1, len(eligible))),
            "mean_rank_12m_dropped": float(dropped["rank_12m"].mean()),
            "mean_rank_12m_kept": float(kept["rank_12m"].mean())}


def run(panel, years, seeds=(0, 1, 2), iterations=300):
    res = {}
    scored = predictor.walk_forward(panel, years, seed=0, iterations=iterations)
    cb = per_month_auc(scored, "p_cb")
    bases = {b: per_month_auc(scored, b) for b in ("ret_12m", "sharpe_12m", "ret_36m")}

    by_year = pd.DataFrame({"catboost": cb, **bases}).groupby(lambda d: d.year).mean().round(3)
    res["auc_by_year"] = by_year

    rows = []
    for b, s in bases.items():
        diff = (cb - s).dropna()
        m, lo, hi = block_bootstrap_ci(diff)
        rows.append({"baseline": b, "mean_auc_diff(catboost-baseline)": m, "ci95_low": lo, "ci95_high": hi,
                     "months": len(diff), "interval_excludes_zero": bool(lo > 0 or hi < 0)})
    res["paired_difference"] = pd.DataFrame(rows).round(4)

    aucs = []
    for sd in seeds:
        sc = scored if sd == 0 else predictor.walk_forward(panel, years, seed=sd, iterations=iterations)
        aucs.append(float(per_month_auc(sc, "p_cb").mean()))
    res["catboost_auc_by_seed"] = {"seeds": list(seeds), "auc": [round(a, 4) for a in aucs],
                                   "mean": round(float(np.mean(aucs)), 4), "sd": round(float(np.std(aucs)), 4)}
    res["label_gap"] = dead_fund_gap(panel)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--first-test-year", type=int, default=2019)
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args(argv)
    path = a.db or str(SIM_DB_PATH if a.simulate else DB_PATH)
    if a.simulate and not os.path.exists(path):
        from . import simulate
        simulate.write_db(path)
    con = db.connect(path)
    print("DATA SOURCE:", db.get_meta(con, "data_source", "unknown"))
    panel = features.build_panel(db.load_nav(con), db.load_schemes(con))
    years = list(range(a.first_test_year, panel["date"].max().year + 1))
    res = run(panel, years)
    print("\nAUC by year (mean of monthly within-category AUCs)\n", res["auc_by_year"])
    print("\nPaired difference with 95% block-bootstrap interval\n", res["paired_difference"].to_string(index=False))
    print("\nCatBoost AUC across seeds", res["catboost_auc_by_seed"])
    print("\nLabel gap (funds that stop reporting inside the 12-month window)", res["label_gap"])
    os.makedirs(a.out, exist_ok=True)
    res["auc_by_year"].to_csv(f"{a.out}/diag_auc_by_year.csv")
    res["paired_difference"].to_csv(f"{a.out}/diag_paired_difference.csv", index=False)
    with open(f"{a.out}/diag_summary.json", "w") as f:
        json.dump({"data_source": db.get_meta(con, "data_source", "unknown"),
                   "seeds": res["catboost_auc_by_seed"], "label_gap": res["label_gap"]}, f, indent=2)


if __name__ == "__main__":
    main()
