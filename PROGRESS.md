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
- **Open:** byte-diff the Amex reference metric against Kaggle (needs
  Kaggle credentials; low priority). `uv` isn't on PATH, and `make` isn't
  installed.
- **Next:** Part 5, WoE binning + IV (fitted on train customers only).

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
