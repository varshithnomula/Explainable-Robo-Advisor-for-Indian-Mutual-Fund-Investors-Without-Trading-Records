"""Personalisation with CatBoostNN: who tends to accept which kind of fund.

    python -m roboin.personalise --simulate     # run the experiment on simulated users

Pieces (paper Section mapping)
  Personaliser.fit            CatBoost teacher -> CatBoostNN student
  Personaliser.online_update  SGD on new feedback, step C/sqrt(t)
  preference vectors          Shapley (TreeSHAP of the teacher) averaged over the user's accepted funds,
                              signed and L1-normalised (signed because some attributes, e.g. volatility,
                              are preferred LOW; the paper's vector is unsigned)
  cold start                  a new user with no feedback gets the kernel-weighted average preference vector of
                              the most similar existing users (similarity on the questionnaire profile)

IMPORTANT: all feedback in the experiment is SIMULATED (see personas.py). Results show that the machinery works
against the stated assumptions, not how real Indian investors behave.
"""
import argparse
import copy
import os
import pickle

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from . import db, features
from .cbnn import CatBoostNN
from .config import DATA, DB_PATH, RESULTS, SIM_DB_PATH
from .personas import (CAT, FUND_ATTRS, USER_COLS, _snapshots, fund_attrs, sample_users,
                       simulate_events)

COLS = USER_COLS + FUND_ATTRS + CAT


class Personaliser:
    def __init__(self, seed=0, K=60, k=3):
        self.model = CatBoostNN(cat_names=CAT, K=K, k=k, seed=seed)
        self.table = None

    # ---- learning
    def fit(self, events: pd.DataFrame, epochs=6, log=None):
        self.model.fit(events[COLS], events["label"].values, epochs=epochs, log=log)
        self.build_user_table(events)
        return self

    def p_accept(self, df):
        return self.model.predict_proba(df[COLS])

    def online_update(self, df, C=1.0, passes=2):
        self.model.online_update(df[COLS], df["label"].values, C=C, passes=passes)
        return self

    # ---- Shapley preference vectors
    def preference_rows(self, rows: pd.DataFrame) -> np.ndarray:
        """Signed, L1-normalised preference vector from a set of accepted rows (one user's, or a group's)."""
        sv = self.model.shap(rows[COLS])[FUND_ATTRS].to_numpy()
        z = rows[FUND_ATTRS].to_numpy() - 0.5
        pref = (sv * z).mean(0)
        return pref / max(np.abs(pref).sum(), 1e-9)

    def build_user_table(self, events: pd.DataFrame, min_accepts=2):
        acc = events[events["label"] == 1]
        sv = self.model.shap(acc[COLS])[FUND_ATTRS]
        prod = pd.DataFrame(sv.to_numpy() * (acc[FUND_ATTRS].to_numpy() - 0.5), columns=FUND_ATTRS, index=acc.index)
        prod["user_id"] = acc["user_id"].values
        g = prod.groupby("user_id")
        mean, cnt = g[FUND_ATTRS].mean(), g.size()
        mean = mean[cnt >= min_accepts]
        mean = mean.div(mean.abs().sum(axis=1).clip(lower=1e-9), axis=0)
        prof = events.drop_duplicates("user_id").set_index("user_id")[USER_COLS].loc[mean.index]
        self.u_mu, self.u_sd = prof.mean(), prof.std().replace(0, 1)
        self.table = pd.concat([prof, mean.add_prefix("pref_")], axis=1)
        return self.table

    # ---- cold start
    def cold_start_weights(self, user_vec: dict, k=20, bandwidth=1.0) -> np.ndarray:
        """Kernel-weighted average preference vector of the k most similar existing users."""
        T = self.table
        Z = ((T[USER_COLS] - self.u_mu) / self.u_sd).to_numpy()
        q = ((pd.Series(user_vec)[USER_COLS] - self.u_mu) / self.u_sd).to_numpy(float)
        d2 = ((Z - q) ** 2).sum(1)
        idx = np.argsort(d2)[:k]
        r = np.exp(-d2[idx] / (2 * bandwidth ** 2))
        pref = T[[f"pref_{c}" for c in FUND_ATTRS]].to_numpy()[idx]
        return (r[:, None] * pref).sum(0) / r.sum()

    def global_weights(self) -> np.ndarray:
        return self.table[[f"pref_{c}" for c in FUND_ATTRS]].mean().to_numpy()

    def describe(self, w: np.ndarray, top=2):
        """Plain-language summary of a preference vector."""
        from .personas import FEATURE_LABELS
        order = np.argsort(-np.abs(w))[:top]
        out = []
        for i in order:
            name = FUND_ATTRS[i]
            if name == "rank_vol":
                out.append("prefers lower volatility" if w[i] < 0 else "tolerates higher volatility")
            else:
                out.append(("favours " if w[i] > 0 else "discounts ") + FEATURE_LABELS[name])
        return out

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------------------------------
def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan


def _logreg(train, cols_num=USER_COLS + FUND_ATTRS):
    X = pd.concat([train[cols_num], pd.get_dummies(train["category"])], axis=1)
    mu, sd = train[cols_num].mean(), train[cols_num].std().replace(0, 1)
    cats = list(X.columns[len(cols_num):])
    lr = LogisticRegression(max_iter=500, C=1.0)

    def prep(df):
        Xn = (df[cols_num] - mu) / sd
        Xc = pd.get_dummies(df["category"]).reindex(columns=cats, fill_value=0).astype(float)
        return pd.concat([Xn, Xc], axis=1).to_numpy()
    lr.fit(prep(train), train["label"])
    return lambda df: lr.predict_proba(prep(df))[:, 1]


def choose_C(base: Personaliser, val_events: pd.DataFrame, grid=(0.25, 1.0, 4.0), n_batches=4):
    """Pick the online step size on a separate validation cohort (never on the test cohort)."""
    batches = _batches(val_events, n_batches)
    best, best_auc = grid[0], -1
    for C in grid:
        m = copy.deepcopy(base)
        aucs = []
        for b, bt in enumerate(batches):
            if b >= 1:
                aucs.append(_auc(bt["label"], m.p_accept(bt)))
            m.online_update(bt, C=C)
        if np.nanmean(aucs) > best_auc:
            best, best_auc = C, float(np.nanmean(aucs))
    return best


def _batches(events, n):
    dates = np.sort(events["date"].unique())
    parts = np.array_split(dates, n)
    return [events[events["date"].isin(p)] for p in parts if len(p)]


def _session_metrics(sessions, scorer):
    aucs, hits = [], []
    for _, g in sessions:
        if g["label"].nunique() < 2:
            continue
        s = np.asarray(scorer(g), float)
        aucs.append(roc_auc_score(g["label"], s))
        top = np.argsort(-s, kind="stable")[:3]
        hits.append(float(g["label"].to_numpy()[top].max()))
    return float(np.mean(aucs)), float(np.mean(hits)), len(aucs)


def run_experiment(panel, schemes, n_train=400, n_holdout=150, n_val=100, n_test=200, seed=0, epochs=6, log=print):
    rng = np.random.default_rng(seed)
    snaps = _snapshots(panel, schemes)
    utr, Wtr = sample_users(n_train, rng, "tr")
    uho, Who = sample_users(n_holdout, rng, "ho")
    uva, Wva = sample_users(n_val, rng, "va", drift_to_performance=0.25)
    ute, Wte = sample_users(n_test, rng, "te", drift_to_performance=0.25)
    ev = {k: simulate_events(panel, schemes, u, W, rng, snaps=snaps)
          for k, (u, W) in {"tr": (utr, Wtr), "ho": (uho, Who), "va": (uva, Wva), "te": (ute, Wte)}.items()}
    log(f"events: train {len(ev['tr'])}, holdout {len(ev['ho'])}, validation {len(ev['va'])}, test {len(ev['te'])}; "
        f"accept rate {ev['tr']['label'].mean():.3f}")

    P = Personaliser(seed=seed).fit(ev["tr"], epochs=epochs)
    res = {}

    # ---- 1. offline (same distribution)
    ho = ev["ho"]
    pop = ev["tr"].groupby("scheme_code")["label"].agg(["sum", "count"])
    prior = ev["tr"]["label"].mean()
    pop_rate = ((pop["sum"] + 2 * prior) / (pop["count"] + 2))
    lr_pred = _logreg(ev["tr"])
    t_log = P.model.teacher.predict(P.model._pool(ho[COLS]), prediction_type="RawFormulaVal")
    s_log = P.model.logits(ho[COLS])
    off = [("popularity (fund-level rate)", ho["scheme_code"].map(pop_rate).fillna(prior).to_numpy()),
           ("logistic regression", lr_pred(ho)),
           ("CatBoost teacher", P.model.teacher_proba(ho[COLS])),
           ("CatBoostNN student", P.p_accept(ho))]
    res["offline"] = pd.DataFrame([{"model": n, "auc": _auc(ho["label"], p), "logloss": float(log_loss(ho["label"], np.clip(p, 1e-6, 1 - 1e-6)))}
                                   for n, p in off]).set_index("model")
    res["distillation"] = {"stageA_r2_per_group": [round(x, 4) for x in P.model.stageA_r2],
                           "teacher_student_logit_corr": round(float(np.corrcoef(t_log, s_log)[0, 1]), 4)}

    # ---- 2. online under a cohort shift (new cohort chases returns)
    C = choose_C(P, ev["va"])
    log(f"online step size C chosen on the validation cohort: {C}")
    batches = _batches(ev["te"], 6)
    static, online = copy.deepcopy(P), copy.deepcopy(P)
    rows = []
    seen = ev["tr"].copy()
    for b, bt in enumerate(batches):
        if b >= 1:
            refit = CatBoostClassifier(iterations=P.model.K, depth=P.model.depth, learning_rate=P.model.tree_lr,
                                       random_seed=seed, verbose=0, thread_count=2, cat_features=CAT)
            refit.fit(seen[COLS], seen["label"].astype(int))
            rows.append({"batch": b, "no_updates": _auc(bt["label"], static.p_accept(bt)),
                         "online_sgd (CatBoostNN)": _auc(bt["label"], online.p_accept(bt)),
                         "refit_catboost": _auc(bt["label"], refit.predict_proba(bt[COLS])[:, 1]),
                         "n_events": len(bt)})
        online.online_update(bt, C=C)
        seen = pd.concat([seen, bt])
    on = pd.DataFrame(rows).set_index("batch")
    res["online"] = on
    res["online_mean"] = on.drop(columns="n_events").mean().round(4)
    res["online_C"] = C

    # ---- 3. cold start: users with NO feedback, scored from the questionnaire only
    sessions = list(ho.groupby("session"))
    user_vec = {u: ho[ho["user_id"] == u].iloc[0][USER_COLS] for u in ho["user_id"].unique()}
    Wmap = {uid: Who[i] for i, uid in enumerate(uho["user_id"])}
    w_cache = {u: P.cold_start_weights(v) for u, v in user_vec.items()}
    gw = P.global_weights()
    rng2 = np.random.default_rng(seed + 1)

    def attrs(g):
        return g[FUND_ATTRS].to_numpy() - 0.5

    methods = {
        "random": lambda g: rng2.random(len(g)),
        "popularity": lambda g: g["scheme_code"].map(pop_rate).fillna(prior).to_numpy(),
        "global preference vector": lambda g: attrs(g) @ gw,
        "neighbour preference vector (cold start)": lambda g: attrs(g) @ w_cache[g["user_id"].iloc[0]],
        "CatBoostNN from profile": lambda g: P.p_accept(g),
        "oracle (true tastes, unattainable)": lambda g: attrs(g) @ Wmap[g["user_id"].iloc[0]],
    }
    out = []
    for name, fn in methods.items():
        a, h, n = _session_metrics(sessions, fn)
        out.append({"method": name, "session_auc": a, "hit_at_3": h, "sessions": n})
    res["coldstart"] = pd.DataFrame(out).set_index("method")
    res["pref_example"] = {"persona_true": uho.iloc[0]["persona"],
                           "estimated_summary": P.describe(w_cache[uho.iloc[0]["user_id"]])}
    res["persona_check"] = _persona_alignment(P, uho, ev["ho"])
    res["personaliser"] = P
    return res


def _persona_alignment(P, users, events):
    """Do neighbour preference vectors point the same way as the true persona weights?"""
    from .personas import ARCHETYPES
    cors = []
    for u in users.itertuples(index=False):
        w = P.cold_start_weights(pd.Series({c: getattr(u, c) for c in USER_COLS}))
        t = np.array(ARCHETYPES[u.persona])
        if w.std() > 0:
            cors.append(np.corrcoef(w, t)[0, 1])
    return {"mean_correlation_with_true_persona_weights": round(float(np.nanmean(cors)), 3),
            "share_positive": round(float(np.mean(np.array(cors) > 0)), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    path = a.db or str(SIM_DB_PATH if a.simulate else DB_PATH)
    if a.simulate and not os.path.exists(path):
        from . import simulate
        simulate.write_db(path)
    con = db.connect(path)
    src = db.get_meta(con, "data_source", "unknown")
    print("FUND DATA:", src, "\nFEEDBACK: SIMULATED personas (see personas.py)")
    panel = features.build_panel(db.load_nav(con), db.load_schemes(con))
    res = run_experiment(panel, db.load_schemes(con), seed=a.seed)
    print("\nOffline (held-out users, same distribution)\n", res["offline"].round(4))
    print("distillation:", res["distillation"])
    print(f"\nOnline learning under a cohort shift (C={res['online_C']})\n", res["online"].round(4))
    print("mean over batches\n", res["online_mean"])
    print("\nCold start (no feedback from the user)\n", res["coldstart"].round(4))
    print("\nneighbour vectors vs true persona weights:", res["persona_check"])
    print("example:", res["pref_example"])
    os.makedirs(a.out, exist_ok=True)
    res["offline"].to_csv(f"{a.out}/personaliser_offline.csv")
    res["online"].to_csv(f"{a.out}/personaliser_online.csv")
    res["coldstart"].to_csv(f"{a.out}/personaliser_coldstart.csv")
    res["personaliser"].save(str(DATA / "personaliser.pkl"))
    print("saved results and data/personaliser.pkl")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------------------------------
# helpers used by the app
def user_vec_from_profile(profile: dict, age) -> dict:
    return {"u_risk": float(profile["class_index"]), "u_tol": float(profile["tolerance"]),
            "u_cap": float(profile["capacity"]), "u_horizon": float(profile["horizon_years"]), "u_age": float(age)}


def candidate_frame(snap: pd.DataFrame, user_vec: dict) -> pd.DataFrame:
    """One row per fund in the latest snapshot, with this user's profile attached (input to the personaliser)."""
    df = fund_attrs(snap).copy()
    df["category"] = snap["category"].astype(str).values
    df["scheme_code"] = snap["scheme_code"].values
    for c in USER_COLS:
        df[c] = float(user_vec[c])
    return df


def train_for_context(ctx, n_users=400, epochs=6, seed=0, cache_path=None, log=print):
    """Pretrain on SIMULATED personas over this fund universe (or load a cached model for the same data)."""
    if cache_path and os.path.exists(cache_path):
        try:
            P = Personaliser.load(cache_path)
            if getattr(P, "trained_on", None) == (ctx.source, str(ctx.asof.date())):
                return P
        except Exception:
            pass
    rng = np.random.default_rng(seed)
    users, W = sample_users(n_users, rng, "tr")
    ev = simulate_events(ctx.panel, ctx.sch, users, W, rng)
    log(f"pretraining personaliser on {len(ev)} simulated feedback events")
    P = Personaliser(seed=seed).fit(ev, epochs=epochs)
    P.trained_on = (ctx.source, str(ctx.asof.date()))
    if cache_path:
        P.save(cache_path)
    return P
