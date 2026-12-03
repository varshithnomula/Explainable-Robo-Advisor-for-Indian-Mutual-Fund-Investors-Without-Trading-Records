"""SIMULATED investors and their feedback (accept / not interested).

There is no public per-investor Indian data. These personas stand in for it so the personalisation machinery
can be built and tested. Everything measured on them reflects the assumptions written here (which persona a
risk class tends to have, how strongly tastes drive acceptance), NOT real Indian investor behaviour.
When real users give feedback in the app, that feedback replaces this.
"""
import numpy as np
import pandas as pd

from .portfolio import sleeve_of, target_mix

FUND_ATTRS = ["rank_36m", "rank_12m", "rank_vol", "age_norm", "beat_rate_12", "dd_ok"]
USER_COLS = ["u_risk", "u_tol", "u_cap", "u_horizon", "u_age"]
CAT = ["category"]
FEATURE_LABELS = {"rank_36m": "3-year return rank", "rank_12m": "12-month return rank",
                  "rank_vol": "volatility (higher = more volatile)", "age_norm": "long track record",
                  "beat_rate_12": "consistency vs peers", "dd_ok": "shallow drawdowns"}

#                    rank_36m rank_12m rank_vol age_norm beat_rate dd_ok
ARCHETYPES = {
    "steady":      [0.5, 0.0, -2.5, 1.0, 1.5, 1.5],
    "performance": [1.5, 2.5, 0.5, 0.0, 0.5, -0.5],
    "veteran":     [1.0, 0.0, -0.5, 2.5, 1.0, 0.5],
    "balanced":    [1.0, 1.0, -0.8, 0.8, 1.0, 0.5],
}
PERSONA_ORDER = list(ARCHETYPES)
# probability of each persona by risk class (rows: class 0..4; columns: steady, performance, veteran, balanced)
PERSONA_P = np.array([[0.60, 0.00, 0.30, 0.10],
                      [0.40, 0.00, 0.30, 0.30],
                      [0.20, 0.10, 0.20, 0.50],
                      [0.10, 0.40, 0.10, 0.40],
                      [0.00, 0.60, 0.10, 0.30]])


def fund_attrs(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in ("rank_36m", "rank_12m", "rank_vol", "beat_rate_12"):
        out[c] = df[c].astype(float).fillna(0.5)
    out["age_norm"] = (df["age_years"].astype(float).clip(0, 15) / 15).fillna(0.5)
    out["dd_ok"] = (1 + df["maxdd_12m"].astype(float)).clip(0, 1).fillna(0.5)
    return out[FUND_ATTRS]


def sample_users(n, rng, id_prefix="u", drift_to_performance=0.0):
    """drift_to_performance moves that share of each user's persona probability to the 'performance' persona
    (a new cohort chasing recent returns); used to test online learning under a shift."""
    risk = rng.choice(5, size=n, p=[0.15, 0.25, 0.30, 0.20, 0.10])
    mid = np.array([10, 30, 50, 70, 90])[risk]
    tol = np.clip(mid + rng.normal(0, 6, n), 0, 100)
    cap = np.clip(tol + rng.normal(5, 15, n), 0, 100)
    horizon = rng.choice([3, 5, 8, 12, 20], size=n, p=[0.15, 0.2, 0.25, 0.25, 0.15]).astype(float)
    age = np.clip(rng.normal(38, 10, n), 22, 65)
    probs = PERSONA_P[risk].copy()
    if drift_to_performance:
        probs = probs * (1 - drift_to_performance)
        probs[:, 1] += drift_to_performance
    persona = np.array([rng.choice(4, p=p) for p in probs])
    W = np.array([ARCHETYPES[PERSONA_ORDER[p]] for p in persona]) + rng.normal(0, 0.3, (n, len(FUND_ATTRS)))
    users = pd.DataFrame({"user_id": [f"{id_prefix}{i}" for i in range(n)], "u_risk": risk.astype(float),
                          "u_tol": tol, "u_cap": cap, "u_horizon": horizon, "u_age": age,
                          "persona": [PERSONA_ORDER[p] for p in persona]})
    return users, W


def _snapshots(panel, schemes):
    names = schemes.set_index("scheme_code")["name"]
    snaps = {}
    for d, g in panel.groupby("date"):
        g = g[g["age_years"] >= 3].copy()
        if len(g) < 25:
            continue
        g["sleeve"] = [sleeve_of(c, names.get(k, "")) for c, k in zip(g["category"], g["scheme_code"])]
        g = g[g["sleeve"].notna()]
        fa = fund_attrs(g)
        g = g.drop(columns=[c for c in FUND_ATTRS if c in g.columns]).join(fa)
        snaps[d] = g
    return snaps


def simulate_events(panel, schemes, users, W, rng, sessions=4, shown=10, scale=2.0, bias=-1.2,
                    date_range=None, snaps=None):
    snaps = snaps or _snapshots(panel, schemes)
    dates = sorted(snaps)
    if date_range:
        dates = [d for d in dates if date_range[0] <= d <= date_range[1]]
    rows = []
    for i, u in enumerate(users.itertuples(index=False)):
        sleeves = set(target_mix(int(u.u_risk), float(u.u_horizon)))
        for s in range(sessions):
            d = dates[rng.integers(len(dates))]
            g = snaps[d]
            g = g[g["sleeve"].isin(sleeves)]
            if len(g) < shown:
                continue
            pick = g.iloc[rng.choice(len(g), shown, replace=False)]
            z = pick[FUND_ATTRS].to_numpy() - 0.5
            p = 1 / (1 + np.exp(-(scale * (z @ W[i]) + bias)))
            lab = (rng.random(shown) < p).astype(float)
            for (_, f), l in zip(pick.iterrows(), lab):
                rows.append({"user_id": u.user_id, "session": f"{u.user_id}-{s}", "date": d,
                             "scheme_code": int(f["scheme_code"]), "category": f["category"],
                             **{c: getattr(u, c) for c in USER_COLS}, **{c: f[c] for c in FUND_ATTRS},
                             "label": l})
    return pd.DataFrame(rows)
