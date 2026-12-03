"""End-to-end run: data -> features -> CatBoost walk-forward evaluation -> portfolio backtest.

    python -m roboin.pipeline --simulate        # develop/test the code on SIMULATED data
    python -m roboin.pipeline                   # use the real data in data/funds.db (after roboin.ingest)
"""
import argparse
import json
import os
import sys

import pandas as pd

from . import backtest, db, features, predictor, riskmodel, simulate
from .config import DB_PATH, RESULTS, SIM_DB_PATH


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help="default: data/funds.db (real), or data/simulated.db with --simulate")
    ap.add_argument("--simulate", action="store_true", help="(re)create the simulated database first")
    ap.add_argument("--first-test-year", type=int, default=2019)
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--iterations", type=int, default=300)
    a = ap.parse_args(argv)

    path = a.db or str(SIM_DB_PATH if a.simulate else DB_PATH)
    if a.simulate:
        simulate.write_db(path)
    elif not os.path.exists(path):
        sys.exit(f"{path} not found: run `python -m roboin.ingest` first (or use --simulate to test the code)")
    con = db.connect(path)
    source = db.get_meta(con, "data_source", "unknown")
    print("DATA SOURCE:", source)
    nav, sch, bench = db.load_nav(con), db.load_schemes(con), db.load_benchmark(con)
    if nav.empty:
        sys.exit("no NAV data: run `python -m roboin.ingest` or use --simulate")
    print(f"{nav.shape[1]} schemes, {nav.index.min().date()} to {nav.index.max().date()}")

    panel = riskmodel.add_risk_targets(features.build_panel(nav, sch), nav)
    last_year = panel["date"].max().year
    years = list(range(a.first_test_year, last_year + 1))
    print(f"panel rows {len(panel)}; labelled {int(panel['label'].notna().sum())}; test years {years}")

    scored = predictor.walk_forward(panel, years, iterations=a.iterations)
    ev = predictor.evaluate(scored)
    # ablation: which categorical inputs help?
    for tag, cats in [("catboost_cat+amc", ["category", "amc"]), ("catboost_no_cat", [])]:
        alt = predictor.walk_forward(panel, years, iterations=a.iterations, cats=cats)
        e2 = predictor.evaluate(alt).loc[["catboost"]].rename(index={"catboost": tag})
        ev = pd.concat([ev, e2])
    ev = ev.rename(index={"catboost": "catboost_category (default)"})
    print("\nFund-quality predictor (walk-forward, 12-month embargo)\n", ev.round(3))

    rs = riskmodel.walk_forward(panel, years, iterations=a.iterations)
    rev = riskmodel.evaluate(rs)
    print("\nRisk forecaster (next-12-month volatility and drawdown)\n", rev.round(4).to_string(index=False))

    bt = backtest.run(panel, sch, nav, bench, years, iterations=a.iterations)
    summ = backtest.summarise(bt)
    print("\nBacktest by risk class\n", summ.round(3).to_string(index=False))

    out = str(a.out)
    os.makedirs(out, exist_ok=True)
    ev.to_csv(f"{out}/predictor_eval.csv")
    rev.to_csv(f"{out}/risk_eval.csv", index=False)
    summ.to_csv(f"{out}/backtest_summary.csv", index=False)
    bt.to_csv(f"{out}/backtest_monthly.csv", index=False)
    with open(f"{out}/run_info.json", "w") as f:
        json.dump({"data_source": source, "test_years": years, "n_schemes": int(nav.shape[1])}, f, indent=2)
    print("\nsaved to", out)


if __name__ == "__main__":
    main()
