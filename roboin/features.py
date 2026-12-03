"""Point-in-time fund features and labels.

Every feature at month-end t uses NAVs up to and including t only. The label looks forward 12 months
and is used for training/evaluation only, never as a feature.

Label: does the fund beat the median fund of its SEBI category over the next 12 months?
(A relative label, so market direction does not decide it.)
"""
import numpy as np
import pandas as pd

from .config import RF

FEATURES = ["ret_3m", "ret_6m", "ret_12m", "ret_36m", "vol_12m", "dd_dev_12m", "maxdd_12m",
            "sharpe_12m", "age_years", "rel_12m", "rel_36m", "rank_12m", "rank_36m", "rank_vol",
            "beat_rate_12", "cat_size"]
CATS = ["category", "amc"]
HORIZON = 12
MIN_CAT = 5


def monthly_nav(nav_wide: pd.DataFrame) -> pd.DataFrame:
    m = nav_wide.resample("ME").last()
    m.index.name = "date"
    return m


def _maxdd(w):
    peak = np.maximum.accumulate(w)
    return np.min(w / peak - 1.0)


def _long(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    w = wide.copy()
    w.index.name = "date"
    out = w.reset_index().melt(id_vars="date", var_name="scheme_code", value_name=name)
    out["scheme_code"] = out["scheme_code"].astype(int)
    return out


def build_panel(nav_wide: pd.DataFrame, schemes: pd.DataFrame, horizon=HORIZON) -> pd.DataFrame:
    M = monthly_nav(nav_wide)
    r = M.pct_change(fill_method=None)
    rf_m = (1 + RF) ** (1 / 12) - 1

    cat = schemes.set_index("scheme_code")["category"].reindex(M.columns)
    amc = schemes.set_index("scheme_code")["amc"].reindex(M.columns)

    feats = {
        "ret_3m": M / M.shift(3) - 1,
        "ret_6m": M / M.shift(6) - 1,
        "ret_12m": M / M.shift(12) - 1,
        "ret_36m": (M / M.shift(36)) ** (1 / 3) - 1,
        "vol_12m": r.rolling(12, min_periods=12).std() * np.sqrt(12),
        "dd_dev_12m": np.sqrt((np.minimum(r - rf_m, 0) ** 2).rolling(12, min_periods=12).mean()) * np.sqrt(12),
        "maxdd_12m": M.rolling(13, min_periods=13).apply(_maxdd, raw=True),
    }
    feats["sharpe_12m"] = (feats["ret_12m"] - RF) / feats["vol_12m"].replace(0, np.nan)
    first = M.notna().cumsum().where(M.notna())
    feats["age_years"] = first / 12.0

    # fraction of last 12 months the fund beat its category's median monthly return
    cat_med = r.T.groupby(cat.values).transform("median").T
    beat = (r > cat_med).astype(float).where(r.notna() & cat_med.notna())
    feats["beat_rate_12"] = beat.rolling(12, min_periods=9).mean()

    fwd = M.shift(-horizon) / M - 1
    feats["fwd_12m"] = fwd

    panel = None
    for k, v in feats.items():
        lg = _long(v, k)
        panel = lg if panel is None else panel.merge(lg, on=["date", "scheme_code"])
    panel["category"] = panel["scheme_code"].map(cat.to_dict())
    panel["amc"] = panel["scheme_code"].map(amc.to_dict())
    panel = panel[panel["ret_12m"].notna() & panel["category"].notna()].copy()

    g = panel.groupby(["date", "category"])
    panel["cat_size"] = g["ret_12m"].transform("count")
    panel["rel_12m"] = panel["ret_12m"] - g["ret_12m"].transform("median")
    panel["rel_36m"] = panel["ret_36m"] - g["ret_36m"].transform("median")
    panel["rank_12m"] = g["ret_12m"].rank(pct=True)
    panel["rank_36m"] = g["ret_36m"].rank(pct=True)
    panel["rank_vol"] = g["vol_12m"].rank(pct=True)

    # label (needs the forward window to be observed and a big enough peer group)
    gl = panel.groupby(["date", "category"])
    fwd_n = gl["fwd_12m"].transform("count")
    panel["rel_fwd"] = panel["fwd_12m"] - gl["fwd_12m"].transform("median")
    ok = panel["fwd_12m"].notna() & (fwd_n >= MIN_CAT)
    panel["label"] = np.where(ok, (panel["rel_fwd"] > 0).astype(float), np.nan)
    panel.loc[~ok, "rel_fwd"] = np.nan

    # features are only meaningful with a big enough peer group
    small = panel["cat_size"] < MIN_CAT
    for c in ["rel_12m", "rel_36m", "rank_12m", "rank_36m", "rank_vol"]:
        panel.loc[small, c] = np.nan
    return panel.sort_values(["date", "scheme_code"]).reset_index(drop=True)
