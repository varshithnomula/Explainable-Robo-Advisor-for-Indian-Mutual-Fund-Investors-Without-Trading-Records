"""Streamlit app: profile -> plan -> reasons -> feedback -> personalised re-ranking.

viratula env activation C:\venvs\robo_india311\Scripts\Activate.ps1

activate virtual environment, then run:
    python -m streamlit run app.py
"""
import copy
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from roboin import db
from roboin.advise import make_context, run_advice
from roboin.config import DATA, DB_PATH, RESULTS, ROOT, SIM_DB_PATH
from roboin.personalise import (FUND_ATTRS, Personaliser, candidate_frame, train_for_context,
                                user_vec_from_profile)
from roboin.personas import FEATURE_LABELS
from roboin.profiler import QUESTIONS, CLASSES
from roboin import userdb

st.set_page_config(page_title="Robo-advisor for Indian mutual funds", page_icon="📈", layout="wide")

FEEDBACK_DB = DATA / "feedback.db"
USER_DB = DATA / "users.db"


# ------------------------------------------------------------------ data and models (trained once)
@st.cache_resource(show_spinner="Loading fund data and training models (first run only)...")
def load_everything(db_path: str):
    con = db.connect(db_path)
    ctx = make_context(con, iterations=200)
    benchmark = db.load_benchmark(con)
    try:
        P = train_for_context(ctx, cache_path=str(DATA / f"personaliser_{Path(db_path).stem}.pkl"), log=lambda *_: None)
        err = None
    except Exception as e:      # e.g. PyTorch missing or blocked
        P, err = None, repr(e)
    return ctx, P, err, benchmark


def log_feedback(user_id, code, label, uvec):
    con = sqlite3.connect(str(FEEDBACK_DB))
    con.execute("CREATE TABLE IF NOT EXISTS feedback(ts TEXT, user_id TEXT, scheme_code INTEGER, accepted INTEGER, profile TEXT)")
    con.execute("INSERT INTO feedback VALUES (datetime('now'), ?, ?, ?, ?)", (user_id, int(code), int(label), json.dumps(uvec)))
    con.commit()
    con.close()


def persist_tracking(code, useful=None, invested=None):
    con = userdb.connect(USER_DB)
    userdb.update_tracking(con, st.session_state.user_id, code, useful=useful, invested=invested)
    tracked = userdb.tracked_funds(con, st.session_state.user_id)
    con.close()
    st.session_state.tracked = tracked


def record_investment(code, amount, invested_on):
    con = userdb.connect(USER_DB)
    userdb.add_investment(con, st.session_state.user_id, code, invested_on.isoformat(), amount)
    userdb.update_tracking(con, st.session_state.user_id, code, invested=1)
    st.session_state.tracked = userdb.tracked_funds(con, st.session_state.user_id)
    st.session_state.investments = userdb.investments(con, st.session_state.user_id)
    con.close()


def apply_fund_action(code, action):
    if action == "Useful":
        on_feedback(code, 1)
    elif action == "Not for me":
        on_feedback(code, 0)
    elif action == "Watchlist":
        persist_tracking(code, useful=1)
    elif action == "Invested":
        persist_tracking(code, invested=1)


def fund_metrics(codes):
    columns = ["scheme_code", "name", "category", "ret_12m", "ret_36m", "vol_12m", "maxdd_12m"]
    available = [column for column in columns if column in ctx.snap.columns or column == "name"]
    result = ctx.snap[ctx.snap["scheme_code"].isin(codes)].copy()
    result["name"] = result["scheme_code"].map(ctx.sch.set_index("scheme_code")["name"])
    return result[available]


def performance_chart(codes, include_benchmark=False):
    if not codes:
        return None
    returns = ctx.R
    selected = [code for code in codes if code in returns.columns]
    if not selected:
        return None
    chart = (1 + returns[selected].fillna(0)).cumprod().mul(100)
    if include_benchmark and benchmark is not None and not benchmark.empty:
        benchmark_returns = benchmark.resample("ME").last().pct_change().fillna(0)
        chart["Nifty 50"] = (1 + benchmark_returns.reindex(chart.index).fillna(0)).cumprod().mul(100)
    names = ctx.sch.set_index("scheme_code")["name"].to_dict()
    chart.columns = [names.get(code, str(code)) for code in selected] + (
        ["Nifty 50"] if "Nifty 50" in chart.columns else []
    )
    return chart


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Settings")
choices = {}
if DB_PATH.exists():
    choices["Real data (data/funds.db)"] = str(DB_PATH)
if SIM_DB_PATH.exists():
    choices["SIMULATED data (code test only)"] = str(SIM_DB_PATH)
if not choices:
    st.error("No data found. Run `python -m roboin.ingest` for real data, or `python -m roboin.pipeline --simulate` "
             "to create simulated data for testing.")
    st.stop()
choice = st.sidebar.radio("Data", list(choices))
ctx, P_base, p_err, benchmark = load_everything(choices[choice])
if "SIMULATED" in ctx.source.upper():
    st.error("SIMULATED DATA. These are not real funds. Nothing here is a finding about the Indian market.")
st.sidebar.caption(f"Fund data as of {ctx.asof.date()} · {ctx.snap['scheme_code'].nunique()} funds scored")
lam = st.sidebar.slider("Personalisation weight", 0.0, 0.6, 0.3, 0.05,
                        help="How much your feedback can re-rank funds INSIDE your risk band. "
                             "It can never move you outside the band.")
if P_base is None:
    st.sidebar.warning("Personalisation is off: PyTorch is not available. "
                       "Install it with: python -m pip install torch --index-url https://download.pytorch.org/whl/cpu")
    lam = 0.0
st.sidebar.caption("Educational tool. Not investment advice. In India, personalised advice normally needs SEBI registration.")

user_con = userdb.connect(USER_DB)
if "user_id" not in st.session_state:
    default_user = userdb.get_or_create_user(user_con, "Investor")
    st.session_state.user_id = default_user["user_id"]
    st.session_state.display_name = default_user["display_name"]
    st.session_state.saved_profile = userdb.load_profile(user_con, st.session_state.user_id)
    st.session_state.tracked = userdb.tracked_funds(user_con, st.session_state.user_id)
    st.session_state.investments = userdb.investments(user_con, st.session_state.user_id)
    st.session_state.events, st.session_state.pending, st.session_state.n_updates = [], [], 0
    st.session_state.P_user = copy.deepcopy(P_base) if P_base is not None else None
user_name = st.sidebar.text_input("User", value=st.session_state.display_name)
if st.session_state.get("saved_profile"):
    st.sidebar.caption("Saved profile loaded. Update it in Your plan.")
if st.sidebar.button("Save / switch user"):
    try:
        selected_user = userdb.get_or_create_user(user_con, user_name)
        st.session_state.user_id = selected_user["user_id"]
        st.session_state.display_name = selected_user["display_name"]
        st.session_state.saved_profile = userdb.load_profile(user_con, st.session_state.user_id)
        st.session_state.tracked = userdb.tracked_funds(user_con, st.session_state.user_id)
        st.session_state.investments = userdb.investments(user_con, st.session_state.user_id)
        st.session_state.pop("plan", None)
        st.session_state.events, st.session_state.pending, st.session_state.n_updates = [], [], 0
        st.rerun()
    except ValueError as e:
        st.sidebar.error(str(e))
user_con.close()
if st.session_state.get("data_choice") != choice:
    st.session_state.data_choice = choice
    st.session_state.pop("plan", None)
    st.session_state.P_user = copy.deepcopy(P_base) if P_base is not None else None
    st.session_state.events, st.session_state.pending, st.session_state.n_updates = [], [], 0

tab_dashboard, tab_plan, tab_pers, tab_evidence = st.tabs(["Dashboard", "Your plan", "Personalisation", "Evidence"])


# ------------------------------------------------------------------ helpers
def personal_scores(uvec):
    P = st.session_state.P_user
    if P is None or lam <= 0:
        return None
    cf = candidate_frame(ctx.snap, uvec)
    return dict(zip(cf["scheme_code"], P.p_accept(cf)))


def compute_plan():
    a = st.session_state.inputs
    prof_pre = None
    res = run_advice(ctx, a)                                  # first pass: gives the profile
    uvec = user_vec_from_profile(res["profile"], a["age"])
    st.session_state.uvec = uvec
    if lam > 0 and st.session_state.P_user is not None:
        res = run_advice(ctx, a, personal=personal_scores(uvec), personal_weight=lam)
    st.session_state.plan = res


def on_feedback(code, label):
    uvec = st.session_state.uvec
    row = candidate_frame(ctx.snap[ctx.snap["scheme_code"] == code], uvec).iloc[[0]].copy()
    row["label"] = float(label)
    row["user_id"] = st.session_state.user_id
    st.session_state.events.append(row)
    st.session_state.pending.append(row)
    log_feedback(st.session_state.user_id, code, label, uvec)
    P = st.session_state.P_user
    if P is not None and len(st.session_state.pending) >= 3:
        batch = pd.concat(st.session_state.pending)
        P.online_update(batch, C=1.0, passes=2)
        st.session_state.n_updates += 1
        st.session_state.pending = []
        st.session_state.stale = True


# ------------------------------------------------------------------ tab 1: plan
with tab_dashboard:
    st.header(f"{st.session_state.display_name}'s dashboard")
    tracked = st.session_state.get("tracked", [])
    investments = st.session_state.get("investments", [])
    useful_count = sum(item["useful"] for item in tracked)
    invested_count = sum(item["invested"] for item in tracked)
    total_invested = sum(item["amount"] for item in investments)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tracked funds", len(tracked))
    m2.metric("Useful funds", useful_count)
    m3.metric("Invested funds", invested_count)
    m4.metric("Recorded investments", f"Rs {total_invested:,.0f}")
    if not tracked:
        st.info("No funds are tracked yet. Open Your plan and choose Watchlist or Invested.")
    else:
        codes = [item["scheme_code"] for item in tracked]
        tracked_frame = ctx.sch[ctx.sch["scheme_code"].isin(codes)][["scheme_code", "name", "category"]].copy()
        flags = pd.DataFrame(tracked).set_index("scheme_code")
        tracked_frame["Useful"] = tracked_frame["scheme_code"].map(flags["useful"]).fillna(0).astype(bool)
        tracked_frame["Invested"] = tracked_frame["scheme_code"].map(flags["invested"]).fillna(0).astype(bool)
        st.dataframe(tracked_frame.drop(columns=["scheme_code"]), hide_index=True)
        compare_codes = st.multiselect(
            "Compare funds", codes, default=codes[:min(3, len(codes))],
            format_func=lambda code: ctx.sch.set_index("scheme_code").loc[code, "name"],
            help="Select up to three tracked funds for a readable comparison.",
        )
        if compare_codes:
            st.subheader("Fund comparison")
            comparison = fund_metrics(compare_codes).set_index("name")
            comparison = comparison.rename(columns={
                "ret_12m": "1Y return", "ret_36m": "3Y return",
                "vol_12m": "Volatility", "maxdd_12m": "Max drawdown",
            })
            st.dataframe(
                comparison.drop(columns=["scheme_code", "category"], errors="ignore").round(3),
                hide_index=False,
            )
        else:
            st.info("Select at least one fund to compare.")
        chart = performance_chart(compare_codes, include_benchmark=True)
        if chart is not None:
            st.subheader("Tracked fund performance")
            st.caption("Indexed monthly performance, starting at 100. Nifty 50 is a reference, not a forecast.")
            st.line_chart(chart, y_label="Indexed NAV")
        else:
            st.info("Performance history is unavailable for the selected funds.")
        if investments:
            st.subheader("Investment history")
            history = pd.DataFrame(investments)
            history["name"] = history["scheme_code"].map(ctx.sch.set_index("scheme_code")["name"])
            st.dataframe(
                history[["invested_on", "name", "amount"]].rename(
                    columns={"invested_on": "Date", "name": "Fund", "amount": "Amount (Rs)"}
                ),
                hide_index=True,
            )
        for item in tracked:
            row = tracked_frame[tracked_frame["scheme_code"] == item["scheme_code"]]
            if not row.empty:
                st.caption(f"{row.iloc[0]['name']} · {'Invested' if item['invested'] else 'Watchlist'}")

# ------------------------------------------------------------------ tab 2: plan
with tab_plan:
    st.header("Tell us about you and your goal")
    st.progress(0.33, text="Step 1 of 3 · Risk, situation, and goal")
    saved = st.session_state.get("saved_profile") or {}
    with st.form("profile"):
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Step 1: Risk and goal")
            st.caption("These answers set a suitable risk band and time horizon.")
            answers = {}
            for k, (q, opts) in QUESTIONS.items():
                default_answer = saved.get("answers", {}).get(k, 1 if k != "drop_reaction" else 2)
                answers[k] = opts.index(st.selectbox(q, opts, index=min(default_answer, len(opts) - 1), key=f"q_{k}_{st.session_state.user_id}"))
            st.subheader("Goal")
            horizon = st.slider("Years until you need the money", 1, 30, int(saved.get("horizon_years", 10)), key=f"horizon_{st.session_state.user_id}")
            target = st.number_input("Goal amount in today's rupees", 100_000, 500_000_000, int(saved.get("target_today", 3_000_000)), 100_000, key=f"target_{st.session_state.user_id}")
            inflation = st.slider("Expected inflation (%/yr)", 2.0, 9.0, float(saved.get("inflation", 0.05)) * 100, 0.5, key=f"inflation_{st.session_state.user_id}") / 100
        with c2:
            st.subheader("Step 2: Your situation")
            st.caption("This prevents recommendations that conflict with your emergency needs.")
            age = st.slider("Age", 20, 70, int(saved.get("age", 30)), key=f"age_{st.session_state.user_id}")
            emergency = st.slider("Emergency fund (months of expenses)", 0, 12, int(saved.get("emergency_months", 6)), key=f"emergency_{st.session_state.user_id}")
            stable = st.checkbox("Stable income", saved.get("income_stable", True), key=f"stable_{st.session_state.user_id}")
            dependants = st.slider("Dependants", 0, 5, int(saved.get("dependants", 0)), key=f"dependants_{st.session_state.user_id}")
            debt = st.slider("EMIs as % of income", 0, 70, int(saved.get("debt_ratio", 0.1) * 100), key=f"debt_{st.session_state.user_id}") / 100
            st.subheader("Step 3: Investing")
            sip = st.number_input("Monthly SIP (Rs)", 500, 1_000_000, int(saved.get("monthly_sip", 20_000)), 500, key=f"sip_{st.session_state.user_id}")
            lump = st.number_input("Lump sum today (Rs)", 0, 50_000_000, int(saved.get("lump_sum", 100_000)), 10_000, key=f"lump_{st.session_state.user_id}")
            stepup = st.slider("Yearly SIP step-up (%)", 0, 15, int(saved.get("sip_stepup", 0) * 100), key=f"stepup_{st.session_state.user_id}") / 100
        go = st.form_submit_button("Build my plan", type="primary")
    if go:
        st.session_state.inputs = dict(answers=answers, age=age, horizon_years=float(horizon),
                                       emergency_months=float(emergency), income_stable=stable, dependants=dependants,
                                       debt_ratio=debt, monthly_sip=float(sip), lump_sum=float(lump),
                                       target_today=float(target), inflation=inflation, sip_stepup=stepup)
        user_con = userdb.connect(USER_DB)
        userdb.save_profile(user_con, st.session_state.user_id, st.session_state.inputs)
        user_con.close()
        st.session_state.saved_profile = st.session_state.inputs
        st.session_state.profile_saved_at = pd.Timestamp.now().strftime("%d %b %Y, %I:%M %p")
        st.session_state.events, st.session_state.pending, st.session_state.n_updates = [], [], 0
        st.session_state.P_user = copy.deepcopy(P_base) if P_base is not None else None
        st.session_state.stale = False
        try:
            compute_plan()
            st.success(f"Profile saved at {st.session_state.profile_saved_at}. Your plan is ready.")
        except Exception as e:
            st.error(f"Could not build a plan. Check your values and try again: {e}")

    res = st.session_state.get("plan")
    if res:
        if st.session_state.get("stale"):
            st.info("The model has learned from your feedback.")
            if st.button("Re-rank my funds with what you've learned"):
                compute_plan()
                st.session_state.stale = False
                res = st.session_state.plan
        p = res["profile"]
        st.subheader(f"Risk class: {p['risk_class']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Comfort with risk", f"{p['tolerance']:.0f}/100")
        m2.metric("Capacity for risk", f"{p['capacity']:.0f}/100")
        m3.metric("Target equity", f"{p['equity_target']:.0%}")
        for n in p["notes"]:
            st.warning(n)

        mix = pd.Series(res["mix"]).rename(index={"equity_core": "Equity: core", "equity_sat": "Equity: mid/small cap",
                                                  "debt_short": "Debt: short", "debt_core": "Debt: core", "gold": "Gold"})
        st.bar_chart((mix * 100).round(1), y_label="% of portfolio")

        st.subheader("Your Recommended Funds")
        st.caption("Use the action menu inside each fund to give feedback, save it to your watchlist, or mark it invested.")
        rc = res["risk_check"]
        (st.success if rc["within_budget"] else st.warning)(
            f"Risk check: forecast volatility of this mix is at most {rc['predicted_volatility_upper_bound']:.1%} a year "
            f"(budget for your class {rc['budget']:.0%}). It ignores diversification, so it is a ceiling.")
        for h in res["holdings"]:
            with st.expander(f"{h['weight']:.0%} · {h['name']} · SIP Rs {h['monthly_sip']:,.0f}", expanded=False):
                st.caption(
                    f"{h['category']} · forecast volatility {h['pred_vol']:.0%} · "
                    f"forecast worst fall {h['pred_dd']:.0%}"
                )
                st.markdown("**Why this fund**")
                for r in h["reasons"]:
                    st.write("• " + r)
                if h["model_factors"]:
                    st.markdown("**What the CatBoost model weighed**")
                    for f, d, v in h["model_factors"]:
                        st.write(f"• {f} {d} its score ({v:+.2f})")
                if h.get("personal") is not None:
                    st.caption(f"Personalisation score {h['personal']:.2f}")
                feedback_1, feedback_2, _ = st.columns([1, 1, 4])
                feedback_1.button("Useful", key=f"y{h['scheme_code']}",
                                  on_click=on_feedback, args=(h["scheme_code"], 1))
                feedback_2.button("Not for me", key=f"n{h['scheme_code']}",
                                  on_click=on_feedback, args=(h["scheme_code"], 0))
                action = st.selectbox(
                    "Save fund as", ["No action", "Watchlist", "Invested"],
                    key=f"action{h['scheme_code']}",
                    help="Watchlist and Invested save this fund to your dashboard.",
                )
                st.button(
                    "Apply action", key=f"apply{h['scheme_code']}",
                    on_click=apply_fund_action, args=(h["scheme_code"], action),
                )
                if action == "Invested":
                    amount = st.number_input(
                        "Investment amount (Rs)", min_value=1.0, value=10000.0,
                        step=500.0, key=f"amount{h['scheme_code']}",
                    )
                    invested_on = st.date_input(
                        "Investment date", value=date.today(), key=f"date{h['scheme_code']}",
                    )
                    st.button(
                        "Record investment", key=f"record{h['scheme_code']}",
                        on_click=record_investment,
                        args=(h["scheme_code"], amount, invested_on),
                    )
                chart = performance_chart([h["scheme_code"]], include_benchmark=True)
                if chart is not None:
                    st.caption("Historical indexed performance (100 = starting point).")
                    st.line_chart(chart, y_label="Indexed NAV")
                else:
                    st.info("Performance history is unavailable for this fund.")

        st.subheader("Will you reach your goal?")
        g, gp = res["goal"], res["goal_peer_average"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Target (inflation-adjusted)", f"Rs {g['target']:,.0f}")
        c2.metric("Chance, these funds", f"{g['probability']:.0%}")
        c3.metric("Chance, average fund in each sleeve", f"{gp['probability']:.0%}" if gp else "n/a")
        st.caption(f"Typical outcome Rs {g['median']:,.0f} (bad case Rs {g['p10']:,.0f}, good case Rs {g['p90']:,.0f}). "
                   "Method: re-samples the past monthly returns of these funds. They were picked for strong past returns, "
                   "so the first number is optimistic; the second uses the average fund and is the safer reading.")
        st.caption(res["disclaimer"])
    else:
        st.info("Fill in the form and press Build my plan.")


# ------------------------------------------------------------------ tab 2: personalisation
with tab_pers:
    st.header("What the system has learned about you")
    P = st.session_state.P_user
    if P is None:
        st.warning("Personalisation needs PyTorch (see the sidebar).")
    elif "uvec" not in st.session_state:
        st.info("Build a plan first.")
    else:
        ev = pd.concat(st.session_state.events) if st.session_state.events else None
        acc = ev[ev["label"] == 1] if ev is not None else None
        if acc is not None and len(acc) >= 2:
            w, src = P.preference_rows(acc), "from your 'Useful' clicks (Shapley values of the CatBoost teacher)"
        else:
            w, src = P.cold_start_weights(st.session_state.uvec), "estimated from the most similar investors (cold start: you have given no feedback yet)"
        st.caption(f"Preference vector {src}")
        st.bar_chart(pd.Series(w, index=[FEATURE_LABELS[c] for c in FUND_ATTRS]), horizontal=True)
        st.write("Reading: " + "; ".join(P.describe(w)) + ".")
        c1, c2, c3 = st.columns(3)
        c1.metric("Feedback events", len(st.session_state.events))
        c2.metric("Online updates applied", st.session_state.n_updates)
        c3.metric("Waiting for next update", len(st.session_state.pending))
        st.caption("The network is updated by SGD every 3 feedback events (step size C/sqrt(t), as in the paper). "
                   "The base model was pretrained on SIMULATED investors, so early personalisation reflects assumptions, "
                   "not real behaviour. Your clicks are saved to data/feedback.db and become real training data.")
        if st.button("Reset what the system learned about me"):
            st.session_state.P_user = copy.deepcopy(P_base)
            st.session_state.events, st.session_state.pending, st.session_state.n_updates = [], [], 0
            st.rerun()


# ------------------------------------------------------------------ tab 3: evidence
with tab_evidence:
    st.header("Evidence from the evaluation runs")
    res_dir = RESULTS if (RESULTS / "run_info.json").exists() else ROOT / "results_simulated_example"
    info_path = res_dir / "run_info.json"
    if res_dir != RESULTS and info_path.exists():
        st.info("You have not run the evaluation yet, so the bundled SIMULATED example results are shown. "
                "Run `python -m roboin.pipeline` (then `roboin.diagnostics`, `roboin.personalise`) on your real data.")
    if info_path.exists():
        info = json.loads(info_path.read_text())
        src = info.get("data_source", "unknown")
        (st.error if "SIMULATED" in src.upper() else st.success)(f"Results below were produced on: {src}")
    else:
        st.info("Run `python -m roboin.pipeline` to produce results.")

    def show(title, fname, note):
        f = res_dir / fname
        if f.exists():
            st.subheader(title)
            st.caption(note)
            st.dataframe(pd.read_csv(f).round(4), hide_index=True)

    show("Fund-quality predictor (CatBoost vs simple rules)", "predictor_eval.csv",
         "Walk-forward with a 12-month gap. AUC is on within-category ranks. random = no skill (0.5).")
    show("Risk forecaster", "risk_eval.csv",
         "Next-12-month volatility and drawdown; lower MAE and higher rank correlation are better. NaN = undefined.")
    show("Paired difference with 95% interval", "diag_paired_difference.csv",
         "If the interval includes 0, CatBoost is not distinguishable from that baseline.")
    show("Backtest by risk class", "backtest_summary.csv",
         "benchmark = Nifty 50 price index plus cash. Monthly rebalancing, no taxes or exit loads.")
    show("Personaliser: offline", "personaliser_offline.csv", "SIMULATED feedback. Held-out users.")
    show("Personaliser: online learning under a cohort shift", "personaliser_online.csv", "SIMULATED feedback.")
    show("Personaliser: cold start", "personaliser_coldstart.csv", "SIMULATED feedback. Users with no history.")


