"""Walk-forward backtest of the portfolio builder.

For each test year Y: as-of = Dec of Y-1. The CatBoost model is trained only on rows whose label window
ended before Y; portfolios are built from features known at the as-of date and held through Y.

Strategies compared, per risk class:
  catboost+rules   the full system
  rules            screener rules only (isolates what CatBoost adds)
  rules+risk       rules, with the CatBoost risk forecast replacing trailing volatility
  random           random funds inside the same sleeves (average of many draws)
  benchmark        Nifty 50 at the same equity weight, rest at the risk-free rate

Simplifications (state them in the report): monthly rebalancing to constant weights; no taxes, exit loads
or switching costs; debt/gold benchmark proxied by the risk-free rate; a fund that stops reporting is
assumed to move to cash at the risk-free rate.
"""
import numpy as np
import pandas as pd

from . import predictor, riskmodel
from .config import RF
from .features import monthly_nav
from .portfolio import build_portfolio, portfolio_monthly_returns, target_mix
from .profiler import CLASSES

STRATS = ["catboost+rules", "rules", "rules+risk", "random", "benchmark"]


def metrics(monthly: pd.Series) -> dict:
    m = monthly.dropna()
    if len(m) < 6:
        return {}
    growth = (1 + m).cumprod()
    years = len(m) / 12
    rf_m = (1 + RF) ** (1 / 12) - 1
    down = np.sqrt((np.minimum(m - rf_m, 0) ** 2).mean()) * np.sqrt(12)
    return {"cagr": float(growth.iloc[-1] ** (1 / years) - 1),
            "vol": float(m.std() * np.sqrt(12)),
            "sortino": float(((m.mean() - rf_m) * 12) / down) if down > 0 else np.nan,
            "max_drawdown": float((growth / growth.cummax() - 1).min()),
            "months": int(len(m))}


def run(panel, schemes, nav_wide, bench_levels: pd.Series, test_years, horizon_years=10.0,
        draws=20, seed=0, iterations=300):
    M = monthly_nav(nav_wide)
    R = M.pct_change(fill_method=None)
    bench_m = bench_levels.resample("ME").last().pct_change()
    rf_m = (1 + RF) ** (1 / 12) - 1
    rows = []
    for y in test_years:
        asof = pd.Timestamp(f"{y - 1}-12-31")
        snap = panel[panel["date"] == asof]
        tr = predictor.train_rows_before(panel, pd.Timestamp(f"{y}-01-01"))
        if snap.empty or len(tr) < 500:
            continue
        model = predictor.fit(tr, seed=seed, iterations=iterations)
        snap = snap.copy()
        snap["p_cb"] = predictor.predict(model, snap)
        use_risk = "fwd_vol" in panel.columns
        if use_risk:
            rtr = riskmodel.train_rows_before(panel, pd.Timestamp(f"{y}-01-01"))
            if len(rtr) >= 500:
                snap = snap.join(riskmodel.predict(riskmodel.fit(rtr, seed=seed, iterations=iterations), snap))
            else:
                use_risk = False
        hold_idx = [d for d in R.index if d.year == y]
        for ci, cname in enumerate(CLASSES):
            mix = target_mix(ci, horizon_years)
            eq_w = mix.get("equity_core", 0) + mix.get("equity_sat", 0)
            for strat in STRATS:
                if strat == "rules+risk" and not use_risk:
                    continue
                if strat == "benchmark":
                    ret = eq_w * bench_m.reindex(hold_idx) + (1 - eq_w) * rf_m
                elif strat == "random":
                    series = []
                    rng = np.random.default_rng(seed + y * 10 + ci)
                    for _ in range(draws):
                        h = build_portfolio(snap, schemes, ci, horizon_years, mode="random", rng=rng)
                        series.append(portfolio_monthly_returns(h, R).reindex(hold_idx).fillna(rf_m))
                    ret = pd.concat(series, axis=1).mean(axis=1)
                else:
                    h = build_portfolio(snap, schemes, ci, horizon_years, mode=strat)
                    ret = portfolio_monthly_returns(h, R).reindex(hold_idx).fillna(rf_m)
                for d, v in ret.items():
                    rows.append({"year": y, "date": d, "risk_class": cname, "strategy": strat, "ret": v})
    return pd.DataFrame(rows)


def summarise(bt: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (cname, strat), g in bt.groupby(["risk_class", "strategy"]):
        m = metrics(g.sort_values("date")["ret"])
        if m:
            out.append({"risk_class": cname, "strategy": strat, **m})
    df = pd.DataFrame(out)
    df["risk_class"] = pd.Categorical(df["risk_class"], CLASSES, ordered=True)
    return df.sort_values(["risk_class", "strategy"]).reset_index(drop=True)
