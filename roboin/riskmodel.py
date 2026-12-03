"""CatBoost risk forecaster: next-12-month volatility and worst drawdown of each fund.

Why: a robo-advisor's first duty is suitability, which is about RISK. Returns are hard to predict, but risk
tends to persist, so a risk forecast is a more defensible use of a model. Whether CatBoost beats the plain
"trailing volatility" baseline is tested, not assumed (see `evaluate`).
"""
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr

from .features import FEATURES, _long, _maxdd, monthly_nav

CAT = ["category"]
VOL_BUDGET = [0.06, 0.09, 0.12, 0.15, 0.19]   # annual volatility budget per risk class (design choice)
EPS_DD = 0.005


def add_risk_targets(panel: pd.DataFrame, nav_wide: pd.DataFrame) -> pd.DataFrame:
    M = monthly_nav(nav_wide)
    r = M.pct_change(fill_method=None)
    fwd_vol = (r.rolling(12, min_periods=12).std() * np.sqrt(12)).shift(-12)
    fwd_dd = M.rolling(13, min_periods=13).apply(_maxdd, raw=True).shift(-12)   # path M_t .. M_t+12
    out = panel.merge(_long(fwd_vol, "fwd_vol"), on=["date", "scheme_code"], how="left")
    return out.merge(_long(fwd_dd, "fwd_dd"), on=["date", "scheme_code"], how="left")


def _X(df):
    X = df[FEATURES + CAT].copy()
    X["category"] = X["category"].astype(str)
    return X


def _fit_one(train, target_log, seed, iterations):
    m = CatBoostRegressor(iterations=iterations, depth=5, learning_rate=0.05, l2_leaf_reg=5, random_seed=seed,
                          verbose=0, thread_count=2, cat_features=CAT)
    m.fit(_X(train), target_log)
    return m


def fit(train: pd.DataFrame, seed=0, iterations=300):
    t = train.dropna(subset=["fwd_vol", "fwd_dd"])
    return {"vol": _fit_one(t, np.log(t["fwd_vol"].clip(lower=1e-4)), seed, iterations),
            "dd": _fit_one(t, np.log(-t["fwd_dd"] + EPS_DD), seed, iterations)}


def predict(models, df: pd.DataFrame) -> pd.DataFrame:
    vol = np.exp(models["vol"].predict(_X(df)))
    dd = -(np.exp(models["dd"].predict(_X(df))) - EPS_DD)
    return pd.DataFrame({"pred_vol": vol, "pred_dd": np.minimum(dd, 0.0)}, index=df.index)


def train_rows_before(panel, test_start):
    cutoff = pd.Timestamp(test_start) - pd.DateOffset(months=12)
    return panel[(panel["date"] <= cutoff) & panel["fwd_vol"].notna() & panel["fwd_dd"].notna()]


def walk_forward(panel, test_years, seed=0, iterations=300):
    out = []
    for y in test_years:
        s = pd.Timestamp(f"{y}-01-01")
        tr = train_rows_before(panel, s)
        te = panel[(panel["date"] >= s) & (panel["date"] < s + pd.DateOffset(years=1))
                   & panel["fwd_vol"].notna() & panel["fwd_dd"].notna()].copy()
        if len(tr) < 500 or te.empty:
            continue
        te = te.join(predict(fit(tr, seed, iterations), te))
        out.append(te)
    return pd.concat(out) if out else pd.DataFrame()


def evaluate(scored: pd.DataFrame) -> pd.DataFrame:
    """Compare against: trailing volatility (persistence) and the category's median trailing volatility."""
    d = scored.copy()
    d["cat_med_vol"] = d.groupby(["date", "category"])["vol_12m"].transform("median")
    d["trail_dd"] = -d["maxdd_12m"]
    rows = []

    def row(target, name, pred, truth):
        ok = pred.notna() & truth.notna()
        p, t = pred[ok], truth[ok]
        # rank correlation inside each (date, category): can the score order funds against their peers?
        # NaN = undefined (the score is constant inside every category, e.g. a category median).
        frame = pd.DataFrame({"p": p, "t": t, "date": d.loc[ok, "date"], "category": d.loc[ok, "category"]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cors = [spearmanr(g["p"], g["t"])[0] for _, g in frame.groupby(["date", "category"])
                    if len(g) >= 6 and g["p"].nunique() > 1 and g["t"].nunique() > 1]
        rows.append({"target": target, "score": name, "mae": float(np.mean(np.abs(p - t))),
                     "within_category_spearman": float(np.mean(cors)) if cors else float("nan"),
                     "n": int(ok.sum())})

    row("volatility", "catboost", d["pred_vol"], d["fwd_vol"])
    row("volatility", "trailing_vol", d["vol_12m"], d["fwd_vol"])
    row("volatility", "category_median_vol", d["cat_med_vol"], d["fwd_vol"])
    row("drawdown", "catboost", -d["pred_dd"], -d["fwd_dd"])
    row("drawdown", "trailing_drawdown", d["trail_dd"], -d["fwd_dd"])
    return pd.DataFrame(rows)


def risk_check(holdings, snap_with_pred: pd.DataFrame, class_idx: int) -> dict:
    """Weighted average of predicted fund volatilities (no diversification credit) vs the class budget."""
    pv = snap_with_pred.set_index("scheme_code")["pred_vol"]
    wsum = sum(h["weight"] for h in holdings)
    est = sum(h["weight"] * float(pv.get(h["scheme_code"], np.nan)) for h in holdings) / wsum
    return {"predicted_volatility_upper_bound": est, "budget": VOL_BUDGET[class_idx],
            "within_budget": bool(est <= VOL_BUDGET[class_idx])}
