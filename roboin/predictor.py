"""CatBoost fund-quality predictor: P(fund beats its category median over the next 12 months).

Why CatBoost: two of the inputs (SEBI category, AMC) are high-cardinality categoricals, which
CatBoost encodes with ordered target statistics, so no sample sees its own label.

Evaluation is walk-forward with a 12-month embargo: a model used for test year Y is trained only on
rows whose 12-month label window ended before Y began.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from .features import CATS, FEATURES

X_COLS = FEATURES + CATS
# Whether the categorical inputs (SEBI category, AMC) are used by default. Decided by the ablation in
# the pipeline output ("catboost" vs "catboost_no_cat"), not by assumption.
DEFAULT_CATS = ["category"]


def _frame(df, cats):
    X = df[FEATURES + list(cats)].copy()
    for c in cats:
        X[c] = X[c].astype(str)
    return X


def _model_cats(model):
    return [c for c in CATS if c in model.feature_names_]


def fit(train: pd.DataFrame, seed=0, iterations=300, cats=None):
    cats = DEFAULT_CATS if cats is None else list(cats)
    m = CatBoostClassifier(iterations=iterations, depth=5, learning_rate=0.05, l2_leaf_reg=5,
                           random_seed=seed, verbose=0, thread_count=2, cat_features=cats or None)
    m.fit(_frame(train, cats), train["label"].astype(int))
    return m


def predict(model, df):
    return model.predict_proba(_frame(df, _model_cats(model)))[:, 1]


def explain(model, df):
    """Shapley contributions per feature (log-odds). Returns (DataFrame, base_value)."""
    cats = _model_cats(model)
    pool = Pool(_frame(df, cats), cat_features=cats or None)
    sv = model.get_feature_importance(pool, type="ShapValues")
    return pd.DataFrame(sv[:, :-1], columns=FEATURES + cats, index=df.index), float(sv[0, -1])


def train_rows_before(panel, test_start):
    """Rows whose label window (12 months) ended on or before test_start."""
    cutoff = pd.Timestamp(test_start) - pd.DateOffset(months=12)
    return panel[(panel["date"] <= cutoff) & panel["label"].notna()]


def walk_forward(panel, test_years, seed=0, iterations=300, cats=None):
    out = []
    for y in test_years:
        start = pd.Timestamp(f"{y}-01-01")
        tr = train_rows_before(panel, start)
        te = panel[(panel["date"] >= start) & (panel["date"] < start + pd.DateOffset(years=1))
                   & panel["label"].notna()].copy()
        if len(tr) < 500 or te.empty:
            continue
        model = fit(tr, seed=seed, iterations=iterations, cats=cats)
        te["p_cb"] = predict(model, te)
        te["test_year"] = y
        te["n_train"] = len(tr)
        out.append(te)
    return pd.concat(out) if out else pd.DataFrame()


def _quartile_stats(df, col, min_group=8):
    hits_top, hits_bot, rel_top, rel_bot = [], [], [], []
    for _, g in df.groupby(["date", "category"]):
        if len(g) < min_group:
            continue
        n = max(1, len(g) // 4)
        s = g.sort_values(col, ascending=False)
        top, bot = s.head(n), s.tail(n)
        hits_top.append(top["label"].mean())
        hits_bot.append(bot["label"].mean())
        rel_top.append(top["rel_fwd"].mean())
        rel_bot.append(bot["rel_fwd"].mean())
    return {"hit_top": float(np.mean(hits_top)), "hit_bottom": float(np.mean(hits_bot)),
            "rel_fwd_top": float(np.mean(rel_top)), "rel_fwd_bottom": float(np.mean(rel_bot)),
            "n_groups": len(hits_top)}


def evaluate(scored: pd.DataFrame, seed=0):
    """Compare the CatBoost score with simple baselines on the same test rows."""
    rng = np.random.default_rng(seed)
    d = scored.copy()
    d["rand"] = rng.random(len(d))
    scores = {"catboost": "p_cb", "trailing_12m": "ret_12m", "trailing_36m": "ret_36m",
              "sharpe_12m": "sharpe_12m", "random": "rand"}
    rows = []
    for name, col in scores.items():
        x = d.copy()
        x[col] = x[col].fillna(x[col].median())
        st = _quartile_stats(x, col)
        # AUC on within-(date, category) percentile ranks: the task is ranking funds against their peers,
        # and raw trailing returns are not comparable across categories.
        rk = x.groupby(["date", "category"])[col].rank(pct=True)
        st["auc"] = float(roc_auc_score(x["label"].astype(int), rk)) if x["label"].nunique() > 1 else np.nan
        st["model"] = name
        rows.append(st)
    return pd.DataFrame(rows).set_index("model")[["auc", "hit_top", "hit_bottom", "rel_fwd_top", "rel_fwd_bottom", "n_groups"]]
