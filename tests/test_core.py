import numpy as np
import pandas as pd
import pytest

from roboin import db, features, ingest, predictor, simulate
from roboin.portfolio import goal_probability, sleeve_of, target_mix
from roboin.profiler import CLASSES, build_profile, tolerance_score


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "t.db"
    con = simulate.write_db(p, seed=3, start="2014-01-01", end="2022-12-31")
    return con, db.load_nav(con), db.load_schemes(con)


# ---- ingestion parsing (offline, with a fabricated mfapi-shaped payload) ----
def test_parse_mfapi_shape_and_sorting():
    payload = {"meta": {"scheme_code": 119551, "scheme_name": "X Fund - Direct Plan - Growth", "fund_house": "X AMC",
                        "scheme_category": "Equity Scheme - Large Cap Fund", "scheme_type": "Open Ended Schemes",
                        "isin_growth": "INF000"},
               "data": [{"date": "05-01-2024", "nav": "12.5"}, {"date": "04-01-2024", "nav": "12.0"},
                        {"date": "06-01-2024", "nav": "N.A."}]}
    row, nav = ingest.parse_mfapi(payload)
    assert row["scheme_code"] == 119551 and row["amc"] == "X AMC"
    assert list(nav["nav"]) == [12.0, 12.5]          # sorted, bad row dropped
    assert nav["date"].is_monotonic_increasing


def test_direct_growth_filter():
    assert ingest.is_direct_growth("ABC Large Cap Fund - Direct Plan - Growth Option")
    assert not ingest.is_direct_growth("ABC Large Cap Fund - Regular Plan - Growth")
    assert not ingest.is_direct_growth("ABC Fund - Direct Plan - IDCW")


# ---- features: no look-ahead ----
def test_features_do_not_change_when_future_navs_change(sim):
    _, nav, sch = sim
    base = features.build_panel(nav, sch)
    cut = pd.Timestamp("2019-06-30")
    altered = nav.copy()
    altered.loc[altered.index > cut] *= np.random.default_rng(0).uniform(0.5, 1.5, altered.loc[altered.index > cut].shape)
    other = features.build_panel(altered, sch)
    cols = [c for c in features.FEATURES if c != "cat_size"] + ["scheme_code", "date"]
    a = base[base["date"] <= cut].set_index(["date", "scheme_code"])[[c for c in cols if c not in ("scheme_code", "date")]]
    b = other[other["date"] <= cut].set_index(["date", "scheme_code"])[[c for c in cols if c not in ("scheme_code", "date")]]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_label_is_relative_and_balanced(sim):
    _, nav, sch = sim
    p = features.build_panel(nav, sch)
    lab = p["label"].dropna()
    assert set(lab.unique()) <= {0.0, 1.0}
    assert 0.35 < lab.mean() < 0.6                      # relative to category median, so near 0.5


# ---- predictor: embargo ----
def test_walk_forward_training_never_sees_unresolved_labels(sim):
    _, nav, sch = sim
    p = features.build_panel(nav, sch)
    tr = predictor.train_rows_before(p, "2020-01-01")
    assert tr["date"].max() + pd.DateOffset(months=12) <= pd.Timestamp("2020-01-01")


# ---- profiler ----
def test_profile_uses_lower_of_tolerance_and_capacity():
    bold = {"drop_reaction": 3, "priority": 3, "experience": 3, "max_loss": 3}
    p = build_profile(bold, age=58, horizon_years=1, emergency_months=0, income_stable=False, dependants=3, debt_ratio=0.5)
    assert p.tolerance == 100 and p.risk_class == "Conservative"
    assert p.equity_target <= 0.10 and p.notes


def test_profile_monotone_in_answers():
    kw = dict(age=30, horizon_years=12, emergency_months=6, income_stable=True, dependants=0, debt_ratio=0.1)
    lo = build_profile({"drop_reaction": 0, "priority": 0, "experience": 0, "max_loss": 0}, **kw)
    hi = build_profile({"drop_reaction": 3, "priority": 3, "experience": 3, "max_loss": 3}, **kw)
    assert CLASSES.index(hi.risk_class) > CLASSES.index(lo.risk_class)
    with pytest.raises(ValueError):
        tolerance_score({"drop_reaction": 4, "priority": 0, "experience": 0, "max_loss": 0})


# ---- allocation ----
@pytest.mark.parametrize("risk", range(5))
@pytest.mark.parametrize("h", [0.5, 2, 4, 8, 15])
def test_target_mix_sums_to_one_and_respects_horizon(risk, h):
    mix = target_mix(risk, h)
    assert sum(mix.values()) == pytest.approx(1.0)
    eq = mix.get("equity_core", 0) + mix.get("equity_sat", 0)
    if h <= 2:
        assert eq <= 0.10 + 1e-9


def test_sleeve_mapping():
    assert sleeve_of("Equity Scheme - Mid Cap Fund") == "equity_sat"
    assert sleeve_of("Equity Scheme - Large & Mid Cap Fund") == "equity_core"
    assert sleeve_of("Debt Scheme - Liquid Fund") == "debt_short"
    assert sleeve_of("Equity Scheme - Sectoral/Thematic") is None
    assert sleeve_of("Other Scheme - Index Funds", "Foo Gilt Index Fund") is None


# ---- goal simulation: known answers ----
def test_goal_probability_matches_annuity_formula_when_returns_are_constant():
    r = pd.Series(np.full(120, 0.01))
    out = goal_probability(r, years=5, monthly_sip=1000, lump_sum=0, target_today=1, inflation=0.0, n=200)
    fv = sum(1000 * 1.01 ** (60 - t) for t in range(60))        # SIP at start of each month
    assert out["median"] == pytest.approx(fv, rel=1e-9)
    hi = goal_probability(r, 5, 1000, 0, target_today=fv * 0.99, inflation=0.0, n=200)
    lo = goal_probability(r, 5, 1000, 0, target_today=fv * 1.01, inflation=0.0, n=200)
    assert hi["probability"] == 1.0 and lo["probability"] == 0.0


def test_goal_probability_rejects_short_history():
    with pytest.raises(ValueError):
        goal_probability(pd.Series(np.zeros(10)), 5, 1000, 0, 1e6)


# ---- end-to-end advice flow on a small simulated database ----
def test_advise_flow_end_to_end(sim):
    from roboin import advise as adv
    con, _, _ = sim
    res = adv.advise(con, **{**adv._demo_args(), "horizon_years": 8}, iterations=60)
    assert "SIMULATED" in res["data_source"]
    assert sum(h["weight"] for h in res["holdings"]) == pytest.approx(1.0)
    assert sum(h["monthly_sip"] for h in res["holdings"]) == pytest.approx(20000, rel=0.01)
    assert 0.0 <= res["goal"]["probability"] <= 1.0
    for h in res["holdings"]:
        assert h["reasons"]
        assert all(f not in ("fund category", "fund house") for f, _, _ in h["model_factors"])
    # chosen-fund history is selected for strength, so it should not look worse than the peer average
    if res["goal_peer_average"]:
        assert res["goal"]["median"] >= res["goal_peer_average"]["median"] * 0.8
