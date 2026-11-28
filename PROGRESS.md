# Progress

## Current state (2026-09-26)

- **Part 1 (repo/env): done.** uv env on Python 3.11.9; shared metrics and
  `io.write_metrics` pass their sanity checks (`make check`).
- **Part 2 (credit data + target): done.** Amex statements in parquet
  (`data/processed/credit_statements.parquet`, 3.0 GB), target table, and a
  fixed stratified 80/20 customer split (seed 42). `make credit-data`.
  The raw `train_data.csv` has been deleted; re-extract it from the Kaggle
  zip only if the ingest has to be rerun.
- **Part 3 (EDA): credit done** (`make credit-eda`,
  `notebooks/03_eda_credit.ipynb`). Fraud EDA comes with Part 10.
- **Part 4 (credit features): done.** `credit_features.parquet`: 458,913
  customers × 1,086 columns (1.5 GB, ~19 min). `make credit-features`, or
  `uv run python -m src.credit.features --skip-build` to recheck only.
- **Part 5 (WoE/IV): done**, with audit. 266-feature shortlist
  (`make credit-woe`, `make credit-woe-audit`). Two recorded FAILs,
  explained in EXPERIMENT_SUMMARY: 5.3 (R_5_delta, excluded) and A2 (IV vs
  Gini rank agreement 0.85 < 0.9).
- **Part 6 (scorecard): run 2 kept** (owner moved on to Part 7; B_18_last drop still possible). 17 features,
  holdout Gini 0.900. The sign bar fails only on B_18_last (+0.002,
  p = 0.77). The holdout has been scored twice (run 1 at c78ca49 was
  unusable). `make credit-scorecard`.
- **Open:** byte-diff the Amex reference metric against Kaggle (needs
  Kaggle credentials; low priority). `uv` isn't on PATH, and `make` isn't
  installed.
- **Part 7 (GBM challenger): done.** LightGBM, holdout Gini 0.924, Amex
  metric 0.793 (`make credit-gbm`). Model in `data/processed/credit_gbm.txt`;
  scores with fit/val/holdout roles in `credit_gbm_scores.parquet`.
- **Part 9 (SHAP reason codes): done.** `make credit-explain`; per-customer
  reasons in `data/processed/credit_gbm_reasons.parquet`.
- **Part 7b (Keras MLP): done.** Holdout Gini 0.9225 (`make credit-mlp`).
- **Final scope (owner's decision, 2026-11-28): credit only. Parts 1–7, plus
  9 (SHAP) and 7b (Keras MLP).** Fraud, calibration, thresholds, PSI and SQL
  are not built.
- **Open (owner's call):** scorecard B_18_last coefficient +0.002 (p = 0.77),
  keep run 2 or drop and refit.
- **Next:** presentation and learning (README, `PREP.html`, `NOTES.md`).

## Current numbers

| What | Value | Source |
|---|---|---|
| Customers / defaults | 458,913 / 118,828 (rate 0.2589) | `results/credit/target.json` |
| Train / holdout customers | 367,130 / 91,783 (both 0.2589) | `results/credit/split.json` |
| Statement rows | 5,531,451 (1–13 per customer, 84% have 13) | `results/credit/ingest.json`, `eda.json` |
| Features >50% missing (raw columns) | 30 of 188 | `results/credit/eda.json` |
| Engineered features | 1,085 (+ customer_ID) | `results/credit/features.json` |
| Best single feature (train) | P_2_last, Gini −0.833 | `results/credit/feature_signal.json` |
| Strongest aggregate type (median abs Gini) | mean 0.211 (last 0.174, delta 0.054); same order like-for-like | `results/credit/feature_signal.json` |
| WoE/IV (train) | 1,085 binned, 0 failures; 312 with IV > 0.5; top P_2_last 3.70; shortlist 266 | `results/credit/woe.json` |
| Scorecard run 2 (17 features) | Holdout Gini 0.900 (CV 0.897, train 0.897); KS 0.765; Amex metric 0.745 | `results/credit/scorecard.json` |
| Scorecard run 1 (unusable, 113 features, no P_2_last) | Holdout Gini 0.913 | `EXPERIMENT_SUMMARY` 6.1, commit c78ca49 |
| GBM (LightGBM, 1,085 features) | Holdout Gini 0.924 (val 0.922); KS 0.796; Amex metric 0.793; best iteration 413 | `results/credit/gbm.json` |
| SHAP reason codes (holdout) | Additivity error 7e-14; P_2 first reason for 95% of riskiest 10%; scorecard agreement 99% (36% excl. P_2) | `results/credit/explain.json` |
| Keras MLP (300 raw features + 144 indicators) | Holdout Gini 0.9225 (val 0.920); KS 0.793; Amex metric 0.789 | `results/credit/mlp.json` |
