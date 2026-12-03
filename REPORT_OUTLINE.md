# Report outline (fill the numbers from YOUR real-data results/)

1. **Problem and users** - Indian retail investors, SIP culture, need for suitability and explanations.
2. **Related work** - Hu et al. 2025 (CatBoostNN, Shapley preferences, cold start); Jency & Anto Kumar 2025 (explainable
   advisory chatbot; note its data is synthetic/US); DEA study of Indian funds (risk and cost features, CRISIL check);
   Frontiers survey of Indian investors (inertia, complexity, privacy -> simple, explained advice); SEBI bulletin (scale).
3. **Data** - AMFI NAVs via mfapi.in, Nifty 50, scheme master. Table: funds, period, closed funds (218/480). State what is NOT
   available (investor transactions, expense ratio history, riskometer).
4. **Method** - profiler (min of tolerance, capacity); allocation by class and horizon; features and the 12-month relative
   label; CatBoost quality predictor; CatBoost risk forecaster; portfolio builder; goal simulation; CatBoostNN personaliser
   (leaf-embedding distillation, ordered target statistics, online SGD, Shapley preference vectors, neighbour cold start).
5. **Evaluation design** - walk-forward with 12-month embargo; within-category AUC; paired block bootstrap; backtest vs
   random/rules/benchmark; personaliser on simulated feedback (offline, online under shift, cold start).
6. **Results** - real data: predictor_eval, diag_paired_difference, risk_eval, backtest_summary. Simulated: personaliser_*.
   Report negative results plainly (CatBoost did not beat trailing return; gain came from allocation).
7. **Application** - architecture figure, screenshots of: plan, reasons, feedback, preference vector, evidence tab.
8. **Limitations** - copy the list in README.
9. **Future work** - real user feedback loop, expense ratio/AUM/riskometer, tax-aware switching, SEBI compliance path,
   real referral graph for the paper's Katz cold start.
