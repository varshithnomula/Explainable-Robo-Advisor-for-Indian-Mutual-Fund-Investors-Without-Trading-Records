import numpy as np
import pandas as pd
import pytest

from roboin import cbnn, diagnostics, personalise, personas, riskmodel
from roboin.portfolio import build_portfolio, target_mix, sleeve_of

torch = pytest.importorskip("torch")


# ---------------- ordered target statistics ----------------
def test_ordered_ts_never_uses_own_label():
    rng = np.random.default_rng(0)
    cats = np.zeros((50, 1), dtype=np.int64)
    y = rng.integers(0, 2, 50).astype(np.float32)
    perm = rng.permutation(50)
    ts = cbnn.ordered_ts(cats, y, perm)
    assert ts[perm[0], 0] == pytest.approx(y.mean())            # first in order sees only the prior
    y2 = y.copy(); y2[perm[-1]] = 1 - y2[perm[-1]]
    ts2 = cbnn.ordered_ts(cats, y2, perm)
    # flipping a row's own label changes nobody BEFORE it, and not its own encoding
    assert ts2[perm[-1], 0] == pytest.approx(ts[perm[-1], 0], abs=0.02)
    assert np.allclose(ts[perm[:-1], 0], ts2[perm[:-1], 0], atol=0.02)


def test_tsstate_unseen_level_gets_prior():
    st = cbnn.TSState([3])
    st.update(np.array([[0], [0], [1]]), np.array([1.0, 1.0, 0.0]))
    enc = st.encode(np.array([[0], [1], [-1]]))
    assert enc[2, 0] == pytest.approx(st.prior)
    assert enc[0, 0] > enc[1, 0]


# ---------------- CatBoostNN ----------------
def _toy(n, rng, shift=0.0):
    x0, x1 = rng.normal(size=n), rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], n)
    logit = 1.5 * x0 - 1.0 * x1 + np.where(cat == "a", 1.0, -0.5) + shift * x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return pd.DataFrame({"x0": x0, "x1": x1, "cat": cat}), y


def test_catboostnn_distils_teacher_and_updates_online():
    rng = np.random.default_rng(1)
    Xtr, ytr = _toy(4000, rng)
    m = cbnn.CatBoostNN(cat_names=["cat"], K=40, depth=4, k=2, seed=0).fit(Xtr, ytr, epochs=30)
    Xte, yte = _toy(2000, rng)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(yte, m.predict_proba(Xte)) > 0.72
    t = m.teacher.predict(m._pool(Xte), prediction_type="RawFormulaVal")
    assert np.corrcoef(t, m.logits(Xte))[0, 1] > 0.92          # student reproduces the teacher (needs enough epochs)
    assert min(m.stageA_r2) > 0.75                               # leaf embeddings reproduce tree outputs
    # a shifted world: online SGD must keep predictions finite and not make a fit-to-new-data much worse
    Xs, ys = _toy(1500, rng, shift=2.0)
    before = roc_auc_score(ys, m.predict_proba(Xs))
    m.online_update(Xs[:800], ys[:800], C=1.0)
    after = roc_auc_score(ys[800:], m.predict_proba(Xs[800:]))
    assert np.isfinite(m.predict_proba(Xs)).all() and after >= before - 0.03


def test_catboostnn_shap_columns_and_additivity():
    rng = np.random.default_rng(2)
    X, y = _toy(1500, rng)
    m = cbnn.CatBoostNN(cat_names=["cat"], K=30, depth=4, k=2).fit(X, y, epochs=2)
    sv = m.shap(X.iloc[:50])
    assert list(sv.columns) == ["x0", "x1", "cat"]
    raw = m.teacher.predict(m._pool(X.iloc[:50]), prediction_type="RawFormulaVal")
    from catboost import Pool
    full = m.teacher.get_feature_importance(Pool(m._frame(X.iloc[:50]), cat_features=["cat"]), type="ShapValues")
    assert np.allclose(full.sum(1), raw, atol=1e-4)               # Shapley values add up to the model output


# ---------------- risk targets ----------------
def test_risk_targets_are_forward_and_correct():
    idx = pd.date_range("2018-01-31", periods=30, freq="ME")
    rng = np.random.default_rng(3)
    nav = pd.DataFrame({1: 10 * np.cumprod(1 + rng.normal(0.01, 0.03, 30))}, index=idx)
    nav.index.name = "date"
    panel = pd.DataFrame({"date": idx, "scheme_code": 1})
    out = riskmodel.add_risk_targets(panel, nav)
    r = nav[1].pct_change()
    t = 5
    expect_vol = r.iloc[t + 1:t + 13].std() * np.sqrt(12)
    window = nav[1].iloc[t:t + 13].to_numpy()
    expect_dd = (window / np.maximum.accumulate(window) - 1).min()
    assert out["fwd_vol"].iloc[t] == pytest.approx(expect_vol)
    assert out["fwd_dd"].iloc[t] == pytest.approx(expect_dd)
    assert out["fwd_vol"].iloc[-12:].isna().all()                 # no target without a full future window


# ---------------- diagnostics ----------------
def test_block_bootstrap_ci_behaves():
    rng = np.random.default_rng(0)
    s = pd.Series(0.02 + rng.normal(0, 0.005, 96))
    m, lo, hi = diagnostics.block_bootstrap_ci(s)
    assert lo > 0 and m == pytest.approx(s.mean())
    z = pd.Series(rng.normal(0, 0.02, 96))
    _, lo, hi = diagnostics.block_bootstrap_ci(z)
    assert lo < 0 < hi


def test_dead_fund_gap_reports_dropped_rows(sim_env):
    g = diagnostics.dead_fund_gap(sim_env["panel"])
    assert 0 <= g["share_without_label"] < 0.5 and g["rows_with_full_window"] > 0


# ---------------- personas and personaliser ----------------
@pytest.fixture(scope="module")
def trained(sim_env):
    rng = np.random.default_rng(0)
    users, W = personas.sample_users(250, rng, "t")
    ev = personas.simulate_events(sim_env["panel"], sim_env["sch"], users, W, rng, sessions=3)
    P = personalise.Personaliser(K=40, k=2).fit(ev, epochs=3)
    return P, ev, users


def test_simulated_feedback_follows_persona_tastes(trained):
    P, ev, users = trained
    ev = ev.merge(users[["user_id", "persona"]], on="user_id")
    corr = lambda p: np.corrcoef(ev[ev.persona == p]["rank_vol"], ev[ev.persona == p]["label"])[0, 1]
    assert corr("steady") < 0 < corr("performance")
    assert 0.1 < ev["label"].mean() < 0.7


def test_cold_start_preference_vector_reflects_risk_class(trained):
    P, _, _ = trained
    base = {"u_tol": 50.0, "u_cap": 60.0, "u_horizon": 8.0, "u_age": 38.0}
    w_cons = P.cold_start_weights({**base, "u_risk": 0.0, "u_tol": 10.0})
    w_aggr = P.cold_start_weights({**base, "u_risk": 4.0, "u_tol": 90.0})
    iv = personas.FUND_ATTRS.index("rank_vol")
    assert w_cons[iv] < w_aggr[iv]                       # conservative users prefer lower volatility
    assert 0.5 < np.abs(w_cons).sum() <= 1.0 + 1e-9      # an average of L1-normalised vectors cannot exceed norm 1


def test_personalisation_only_reranks_inside_the_risk_band(sim_env, trained):
    P, _, _ = trained
    panel, sch = sim_env["panel"], sim_env["sch"]
    snap = panel[panel["date"] == panel["date"].max()].copy()
    snap["p_cb"] = 0.5
    base = build_portfolio(snap, sch, 2, 10.0, mode="rules")
    rng = np.random.default_rng(0)
    pers = {int(c): float(rng.random()) for c in snap["scheme_code"]}
    reranked = build_portfolio(snap, sch, 2, 10.0, mode="rules", personal=pers, personal_weight=0.5)
    assert {h["sleeve"] for h in base} == {h["sleeve"] for h in reranked}
    assert sum(h["weight"] for h in reranked) == pytest.approx(1.0)
    for h in reranked:
        assert sleeve_of(h["category"]) in target_mix(2, 10.0)


def test_online_update_moves_predictions_toward_feedback(sim_env, trained):
    import copy
    P, ev, _ = trained
    P2 = copy.deepcopy(P)
    batch = ev.head(300).copy()
    batch["label"] = 1.0                                   # a user who accepts everything
    before = P2.p_accept(batch).mean()
    P2.online_update(batch, C=1.0)
    assert P2.p_accept(batch).mean() > before


# ---------------- the app, headless ----------------
def test_app_builds_plan_and_learns_from_feedback(sim_env, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import roboin.config as cfg
    monkeypatch.setattr(cfg, "DB_PATH", tmp_path / "missing_real.db")
    monkeypatch.setattr(cfg, "SIM_DB_PATH", sim_env["path"])
    monkeypatch.setattr(cfg, "DATA", tmp_path)
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    assert any("SIMULATED" in e.value for e in at.error)       # banner must be shown
    [b for b in at.button if b.label == "Build my plan"][0].click()
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Chance, these funds" in labels and "Capacity for risk" in labels
    for i in range(3):
        [b for b in at.button if b.label == "Useful"][i].click()
        at.run()
    assert not at.exception
    assert at.session_state["n_updates"] == 1 and len(at.session_state["events"]) == 3
    assert (tmp_path / "feedback.db").exists()
