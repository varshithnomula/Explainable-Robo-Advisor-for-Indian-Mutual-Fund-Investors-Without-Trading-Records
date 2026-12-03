"""Portfolio construction and goal simulation.

Step 1  target mix by risk class and horizon (equity core / equity satellite / debt / gold)
Step 2  choose funds inside each sleeve by a score (rule score, optionally blended with CatBoost)
Step 3  Monte Carlo: probability the SIP reaches the goal, by block-bootstrapping the portfolio's
        own historical monthly returns
"""
import math

import numpy as np
import pandas as pd

from .config import RF
from .profiler import EQUITY_TARGET, SATELLITE_SHARE, horizon_equity_cap

SLEEVES = ["equity_core", "equity_sat", "debt_short", "debt_core", "gold"]


def sleeve_of(category: str, name: str = "") -> str | None:
    """Map a SEBI category (and fund name) to a sleeve. None = not used (sectoral, hybrid, credit...)."""
    c = (category or "").split(" - ")[-1].strip().lower()
    n = (name or "").lower()
    if any(k in n for k in ("gilt", "bond", "g-sec", "sdl", "liquid", "debt", "gold", "silver")) and "index" in c:
        return None
    if "gold" in c:
        return "gold"
    if any(k in c for k in ("liquid", "overnight", "money market", "ultra short", "low duration")):
        return "debt_short"
    if any(k in c for k in ("short duration", "corporate bond", "banking and psu", "gilt")):
        return "debt_core"
    if "large & mid" in c or "large and mid" in c:
        return "equity_core"
    if any(k in c for k in ("mid cap", "small cap")):
        return "equity_sat"
    if any(k in c for k in ("large cap", "flexi", "multi cap", "elss", "index")):
        return "equity_core"
    return None


def target_mix(risk_idx: int, horizon_years: float) -> dict:
    eq = min(EQUITY_TARGET[risk_idx], horizon_equity_cap(horizon_years))
    gold = 0.05 if (risk_idx >= 1 and horizon_years >= 3) else 0.0
    debt = max(0.0, 1.0 - eq - gold)
    sat = eq * (SATELLITE_SHARE[risk_idx] if horizon_years > 5 else 0.0)
    short = 1.0 if horizon_years <= 1 else 0.4 if horizon_years <= 3 else 0.1
    mix = {"equity_core": eq - sat, "equity_sat": sat, "debt_short": debt * short,
           "debt_core": debt * (1 - short), "gold": gold}
    return {k: v for k, v in mix.items() if v > 1e-9}


def _pct(s):
    return s.rank(pct=True)


def rule_score(df: pd.DataFrame, use_pred_vol: bool = False) -> pd.Series:
    """Transparent quality score from peer-relative features (higher = better).
    use_pred_vol=True replaces trailing volatility with the CatBoost risk forecast (column pred_vol)."""
    vcol = "pred_vol" if (use_pred_vol and "pred_vol" in df) else "vol_12m"
    parts = [_pct(df["rel_36m"].fillna(df["rel_12m"]).fillna(0)),
             _pct(df["sharpe_12m"].fillna(0)),
             1 - _pct(df[vcol].fillna(df[vcol].median())),
             _pct(df["beat_rate_12"].fillna(0.5)),
             _pct(df["maxdd_12m"].fillna(df["maxdd_12m"].median()))]
    return sum(parts) / len(parts)


def _reasons(row, sleeve):
    out = []
    if pd.notna(row.get("rank_12m")) and row["rank_12m"] >= 0.75:
        out.append(f"12-month return is in the top {max(1, math.ceil((1 - row['rank_12m']) * 100))}% of its category")
    if pd.notna(row.get("rank_36m")) and row["rank_36m"] >= 0.75:
        out.append(f"3-year return is in the top {max(1, math.ceil((1 - row['rank_36m']) * 100))}% of its category")
    if pd.notna(row.get("rank_vol")) and row["rank_vol"] <= 0.4:
        out.append("less volatile than most funds in its category")
    if pd.notna(row.get("beat_rate_12")) and row["beat_rate_12"] >= 0.6:
        out.append(f"beat its category median in {round(row['beat_rate_12'] * 12)} of the last 12 months")
    if pd.notna(row.get("age_years")) and row["age_years"] >= 5:
        out.append(f"{row['age_years']:.0f}-year track record")
    if "p_cb" in row and pd.notna(row.get("p_cb")):
        out.append(f"model score {row['p_cb']:.2f} (chance of beating peers next year)")
    return out[:4] or ["meets the screening rules for its category"]


def build_portfolio(snap: pd.DataFrame, schemes: pd.DataFrame, risk_idx: int, horizon_years: float,
                    mode="catboost+rules", k_per_sleeve=2, min_age=3.0, rng=None,
                    personal=None, personal_weight=0.0):
    """snap: panel rows for ONE as-of date (features known at that date), optionally with column p_cb.

    personal: optional {scheme_code: score} from the personaliser. It only RE-RANKS funds that already passed the
    sleeve and age filters, with weight personal_weight, so it can never move a user outside their risk band."""
    names = schemes.set_index("scheme_code")["name"]
    snap = snap.copy()
    snap["name"] = snap["scheme_code"].map(names)
    snap["sleeve"] = [sleeve_of(c, n) for c, n in zip(snap["category"], snap["name"])]
    mix = target_mix(risk_idx, horizon_years)

    picks = {}
    for sl in mix:
        cand = snap[(snap["sleeve"] == sl) & (snap["age_years"] >= min_age)]
        if len(cand) < k_per_sleeve:
            cand = snap[(snap["sleeve"] == sl) & (snap["age_years"] >= 1.0)]
        if cand.empty:
            continue
        cand = cand.copy()
        if mode == "random":
            rng = rng or np.random.default_rng(0)
            cand["score"] = rng.random(len(cand))
        elif mode == "rules+risk":
            cand["score"] = rule_score(cand, use_pred_vol=True)
        elif mode == "rules" or "p_cb" not in cand:
            cand["score"] = rule_score(cand)
        else:
            cand["score"] = 0.5 * _pct(cand["p_cb"]) + 0.5 * rule_score(cand)
        if personal is not None and personal_weight > 0:
            ps = cand["scheme_code"].map(personal)
            if ps.notna().any():
                cand["personal"] = ps
                cand["score"] = (1 - personal_weight) * cand["score"] + personal_weight * _pct(ps.fillna(ps.median()))
        chosen, used = [], set()
        for _, row in cand.sort_values("score", ascending=False).iterrows():
            if row["amc"] in used and len(cand) > k_per_sleeve:
                continue
            chosen.append(row)
            used.add(row["amc"])
            if len(chosen) == k_per_sleeve:
                break
        picks[sl] = chosen

    total = sum(mix[s] for s in picks) or 1.0
    holdings = []
    for sl, rows in picks.items():
        w_sleeve = mix[sl] / total
        for row in rows:
            holdings.append({"scheme_code": int(row["scheme_code"]), "name": row["name"], "category": row["category"],
                             "sleeve": sl, "weight": w_sleeve / len(rows), "score": float(row["score"]),
                             "personal": (float(row["personal"]) if "personal" in row and pd.notna(row.get("personal")) else None),
                             "reasons": _reasons(row, sl)})
    return holdings


def portfolio_monthly_returns(holdings, monthly_ret: pd.DataFrame) -> pd.Series:
    """Weighted monthly return; weights are renormalised over funds that have data that month."""
    codes = [h["scheme_code"] for h in holdings]
    w = pd.Series({h["scheme_code"]: h["weight"] for h in holdings})
    R = monthly_ret[codes]
    wm = R.notna().mul(w, axis=1)
    return (R.fillna(0) * wm).sum(axis=1) / wm.sum(axis=1).replace(0, np.nan)


def goal_probability(port_returns: pd.Series, years: float, monthly_sip: float, lump_sum: float,
                     target_today: float, inflation=0.05, sip_stepup=0.0, n=5000, block=6, seed=0):
    """Probability of reaching an inflation-adjusted target. Block-bootstraps the portfolio's own history."""
    r = port_returns.dropna().to_numpy()
    if len(r) < 24:
        raise ValueError("need at least 24 months of portfolio history")
    rng = np.random.default_rng(seed)
    months = int(round(years * 12))
    nblocks = math.ceil(months / block)
    starts = rng.integers(0, len(r) - block + 1, size=(n, nblocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :months]
    paths = r[idx]
    value = np.full(n, float(lump_sum))
    sip = monthly_sip
    for t in range(months):
        if t > 0 and t % 12 == 0:
            sip *= 1 + sip_stepup
        value = (value + sip) * (1 + paths[:, t])
    target = target_today * (1 + inflation) ** years
    return {"probability": float((value >= target).mean()), "target": float(target),
            "median": float(np.median(value)), "p10": float(np.percentile(value, 10)),
            "p90": float(np.percentile(value, 90)), "months": months}
