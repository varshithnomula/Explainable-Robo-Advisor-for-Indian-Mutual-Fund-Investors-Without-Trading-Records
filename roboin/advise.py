"""One-call advice flow: questionnaire -> risk class -> allocation -> funds -> goal probability -> reasons.

    python -m roboin.advise --demo

`make_context` trains the models once (CatBoost quality predictor, CatBoost risk forecaster); `run_advice` can then
be called many times (this is what the app does). `advise` = both in one call.
"""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import db, features, predictor, riskmodel
from .config import DB_PATH, SIM_DB_PATH
from .portfolio import (build_portfolio, goal_probability, portfolio_monthly_returns, sleeve_of,
                        target_mix)
from .profiler import build_profile

READABLE = {"ret_3m": "3-month return", "ret_6m": "6-month return", "ret_12m": "12-month return",
            "ret_36m": "3-year return", "vol_12m": "volatility", "dd_dev_12m": "downside risk",
            "maxdd_12m": "worst fall in the last year", "sharpe_12m": "return per unit of risk",
            "age_years": "track record length", "rel_12m": "12-month return vs peers",
            "rel_36m": "3-year return vs peers", "rank_12m": "12-month rank in category",
            "rank_36m": "3-year rank in category", "rank_vol": "volatility rank in category",
            "beat_rate_12": "consistency vs peers", "cat_size": "category size",
            "category": "fund category", "amc": "fund house"}


@dataclass
class Context:
    con: object
    sch: pd.DataFrame
    R: pd.DataFrame            # monthly fund returns
    panel: pd.DataFrame        # full feature panel (used to train the personaliser)
    snap: pd.DataFrame         # latest month-end features + p_cb + pred_vol + pred_dd
    asof: pd.Timestamp
    model: object              # CatBoost quality predictor
    source: str


def top_factors(model, rows: pd.DataFrame, k=3):
    sv, _ = predictor.explain(model, rows)
    sv = sv.drop(columns=[c for c in ("category", "amc") if c in sv.columns])   # not interpretable as a "reason"
    out = {}
    for code, (_, r) in zip(rows["scheme_code"], sv.iterrows()):
        top = r.reindex(r.abs().sort_values(ascending=False).index)[:k]
        out[int(code)] = [(READABLE.get(f, f), "raises" if v > 0 else "lowers", float(v)) for f, v in top.items()]
    return out


def make_context(con, iterations=300) -> Context:
    nav, sch = db.load_nav(con), db.load_schemes(con)
    panel = riskmodel.add_risk_targets(features.build_panel(nav, sch), nav)
    asof = panel["date"].max()
    model = predictor.fit(panel[panel["label"].notna()], iterations=iterations)
    snap = panel[panel["date"] == asof].copy()
    snap["p_cb"] = predictor.predict(model, snap)
    rmodels = riskmodel.fit(panel[panel["fwd_vol"].notna() & panel["fwd_dd"].notna()], iterations=iterations)
    snap = snap.join(riskmodel.predict(rmodels, snap))
    R = features.monthly_nav(nav).pct_change(fill_method=None)
    return Context(con, sch, R, panel, snap, asof, model, db.get_meta(con, "data_source", "unknown"))


def run_advice(ctx: Context, a: dict, personal=None, personal_weight=0.0) -> dict:
    prof = build_profile(a["answers"], a["age"], a["horizon_years"], a["emergency_months"],
                         a["income_stable"], a["dependants"], a["debt_ratio"])
    snap, sch = ctx.snap, ctx.sch
    holdings = build_portfolio(snap, sch, prof.class_index, a["horizon_years"], mode="rules+risk",
                               personal=personal, personal_weight=personal_weight)
    if not holdings:
        raise RuntimeError("no eligible funds in the database for this profile")
    codes = [h["scheme_code"] for h in holdings]
    why = top_factors(ctx.model, snap[snap["scheme_code"].isin(codes)])
    pv = snap.set_index("scheme_code")[["pred_vol", "pred_dd"]]
    for h in holdings:
        h["pred_vol"] = float(pv.loc[h["scheme_code"], "pred_vol"])
        h["pred_dd"] = float(pv.loc[h["scheme_code"], "pred_dd"])
        h["model_factors"] = why.get(h["scheme_code"], [])
        h["monthly_sip"] = round(a["monthly_sip"] * h["weight"], 2)

    port = portfolio_monthly_returns(holdings, ctx.R)
    args = (a["horizon_years"], a["monthly_sip"], a["lump_sum"], a["target_today"],
            a.get("inflation", 0.05), a.get("sip_stepup", 0.0))
    goal = goal_probability(port, *args)
    # The chosen funds were picked for strong past returns, so re-sampling their own history is optimistic.
    # Second estimate: equal-weight ALL eligible funds in each sleeve (no selection), same target mix.
    names = sch.set_index("scheme_code")["name"]
    sn = snap.copy()
    sn["sleeve"] = [sleeve_of(c, names.get(k, "")) for c, k in zip(sn["category"], sn["scheme_code"])]
    mix = target_mix(prof.class_index, a["horizon_years"])
    peers = []
    for sl, w in mix.items():
        cs = sn.loc[(sn["sleeve"] == sl) & (sn["age_years"] >= 3), "scheme_code"].tolist()
        peers += [{"scheme_code": int(c), "weight": w / len(cs)} for c in cs]
    peer_goal = None
    if peers:
        pr = portfolio_monthly_returns(peers, ctx.R)
        if pr.notna().sum() >= 24:
            peer_goal = goal_probability(pr, *args)
    return {"as_of": str(ctx.asof.date()), "data_source": ctx.source, "profile": prof.__dict__, "mix": mix,
            "holdings": holdings, "risk_check": riskmodel.risk_check(holdings, snap, prof.class_index),
            "goal": goal, "goal_peer_average": peer_goal, "history_months": int(port.notna().sum()),
            "disclaimer": "Educational tool. Not investment advice. Past performance does not predict future returns."}


def advise(con, answers, age, horizon_years, emergency_months, income_stable, dependants, debt_ratio,
           monthly_sip, lump_sum, target_today, inflation=0.05, sip_stepup=0.0, iterations=300):
    ctx = make_context(con, iterations)
    return run_advice(ctx, dict(answers=answers, age=age, horizon_years=horizon_years,
                                emergency_months=emergency_months, income_stable=income_stable,
                                dependants=dependants, debt_ratio=debt_ratio, monthly_sip=monthly_sip,
                                lump_sum=lump_sum, target_today=target_today, inflation=inflation,
                                sip_stepup=sip_stepup))


def _demo_args():
    return dict(answers={"drop_reaction": 2, "priority": 2, "experience": 1, "max_loss": 2},
                age=30, horizon_years=12, emergency_months=6, income_stable=True, dependants=0,
                debt_ratio=0.1, monthly_sip=20000, lump_sum=100000, target_today=5_000_000)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help="default: data/funds.db if it exists, else data/simulated.db")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    path = a.db or str(DB_PATH if DB_PATH.exists() else SIM_DB_PATH)
    con = db.connect(path)
    res = advise(con, **_demo_args())
    print("DATA SOURCE:", res["data_source"], "| as of", res["as_of"])
    print(json.dumps({"profile": res["profile"], "mix": res["mix"], "risk_check": res["risk_check"],
                      "goal_chosen_funds": res["goal"], "goal_peer_average": res["goal_peer_average"]},
                     indent=2, default=float))
    for h in res["holdings"]:
        print(f"\n{h['weight']:.0%}  {h['name']}  [{h['category']}]  SIP Rs {h['monthly_sip']:,.0f}"
              f"  (predicted vol {h['pred_vol']:.0%}, drawdown {h['pred_dd']:.0%})")
        for r in h["reasons"]:
            print("   -", r)
        for f, d, v in h["model_factors"]:
            print(f"   model: {f} {d} the score ({v:+.2f})")
    print("\n" + res["disclaimer"])


if __name__ == "__main__":
    main()
