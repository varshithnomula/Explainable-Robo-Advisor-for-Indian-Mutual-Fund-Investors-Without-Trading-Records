# roboin - a suitability-first robo-advisor for Indian mutual funds

**Input:** questionnaire (risk answers, age, savings, debts), goal (amount, years), monthly SIP.
**Output:** risk class, target allocation, named Direct-Growth funds with SIP split, reasons per fund, a risk check,
the probability of reaching the goal, and recommendations that adapt to the user's feedback.
**Data:** AMFI NAV history (via mfapi.in) and the Nifty 50 (Yahoo Finance). No investor transaction data is needed.

## Architecture

```
roboin.ingest      real data  -> data/funds.db          (run on your machine)
roboin.simulate    fake data  -> data/simulated.db      (code testing only; everything is stamped SIMULATED)
        |
roboin.features    point-in-time features at month-end + 12-month-forward label
roboin.predictor   CatBoost quality predictor: P(fund beats its category median next 12 months)
roboin.riskmodel   CatBoost risk forecaster: next-12-month volatility and drawdown (suitability check)
roboin.profiler    risk class = LOWER of comfort (answers) and capacity (horizon, savings, debts, ...)
roboin.portfolio   target mix -> sleeves -> funds -> Monte Carlo goal probability
roboin.cbnn        CatBoostNN: CatBoost distilled into small networks, online SGD updates
roboin.personas    SIMULATED investors and feedback (stand-in for real users)
roboin.personalise preference vectors (Shapley), neighbour cold start, online learning experiment
roboin.backtest    walk-forward backtest vs random-in-sleeve, rules-only, Nifty+cash
roboin.diagnostics confidence intervals, seeds, what the label drops
roboin.advise      whole flow in one call;   app.py = Streamlit interface
```

Suitability comes first: personalisation only re-ranks funds that already fit the user's risk band and horizon.

## Run (Windows PowerShell)

```powershell
#activate virtual env first
C:\venvs\robo_india311\Scripts\Activate.ps1
python -m streamlit run app.py           # the application

#no need of below command for review 
cd robo_india
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu    # for personalisation

python -m roboin.ingest --limit 300      # real data, first run;  then:  python -m roboin.ingest

python -m roboin.pipeline                # predictor + risk model evaluation + backtest   -> results/
python -m roboin.diagnostics             # confidence intervals, seeds, label gap          -> results/
python -m roboin.personalise             # personalisation experiment (simulated feedback) -> results/
python -m streamlit run app.py           # the application
python -m pytest -q tests                # 48 tests, no internet needed
```
No internet yet? Add `--simulate` to pipeline / diagnostics / personalise to run on simulated data.
`results_simulated_example/` holds example output from simulated data (the app shows it until you produce your own).

## What each result file means

| File | Question it answers |
|---|---|
| predictor_eval.csv | Does CatBoost rank funds within a category better than trailing return, Sharpe, or chance? |
| diag_paired_difference.csv | Is that difference bigger than noise? (95% block-bootstrap interval) |
| risk_eval.csv | Does CatBoost forecast next-year volatility/drawdown better than trailing risk? |
| backtest_summary.csv | How do portfolios built from each method compare with Nifty+cash, per risk class? |
| personaliser_offline.csv | Does the CatBoostNN student reproduce the CatBoost teacher and beat simpler models? |
| personaliser_online.csv | Do online updates help when a new cohort behaves differently? |
| personaliser_coldstart.csv | For a user with no feedback, which method ranks funds best? |

## Findings so far

On REAL data (480 funds, 218 of which stopped reporting, so closed funds are included):
- CatBoost's fund-quality AUC (0.573) was below trailing 12-month return (0.618), Sharpe (0.596) and trailing 3-year return (0.578).
- In the backtest every strategy beat Nifty+cash, but random funds inside the same sleeves did about as well, so the
  gain came from the allocation (mid/small caps, gold, debt), not from picking funds.
- Treat this as a result: fund-level performance persistence is weak, and a transparent rule score does at least as well.

On SIMULATED data only (code checks, not findings): CatBoostNN reproduces its CatBoost teacher (logit correlation
0.986); online updates gave a small gain under a cohort shift that is within noise; neighbour-based cold start beat
popularity and a global vector but not the profile-conditioned model. All of this follows from the assumptions in `personas.py`.

## Known limits (state these in the report)

- No public per-investor Indian data exists. The personaliser is pretrained on simulated investors; real feedback
  collected by the app (data/feedback.db) is what makes it real over time.
- Labels drop funds that stop reporting inside the forward window (about 5% of rows in the simulation, and those funds
  had weaker past returns), so predictor evaluation is slightly optimistic. The backtest keeps dead funds (moved to cash).
- Backtest simplifications: monthly rebalancing, no taxes/exit loads, debt and gold benchmark = risk-free rate,
  Nifty 50 price index (no dividends) as the benchmark, so the benchmark is understated by roughly the dividend yield.
- Overlapping 12-month windows make results look more precise than they are.
- The goal probability re-samples history; chosen funds were picked for strong past returns, so it is also shown for the
  average fund in each sleeve.
- CatBoostNN here is a compact version: few categorical columns, small teacher, categoricals encoded from past statistics
  in online batches. Preference vectors are signed (the paper's are unsigned) so "prefers LOW volatility" is expressible.
- Expense ratio is already inside NAV returns; riskometer and AUM are not collected.
- Educational tool, not investment advice. Personalised advice in India normally needs SEBI registration.
