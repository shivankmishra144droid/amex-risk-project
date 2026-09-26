# Progress

## Current state (2026-09-26)

- **Part 1 (repo/env): done.** uv env on Python 3.11.9; shared metrics and
  `io.write_metrics` pass their sanity checks (`make check`).
- **Part 2 (credit data + target): done.** Amex statements in parquet
  (`data/processed/credit_statements.parquet`, 3.0 GB), target table, and a
  fixed stratified 80/20 customer split (seed 42). `make credit-data`.
- **Part 3 (EDA): credit done** (`make credit-eda`,
  `notebooks/03_eda_credit.ipynb`). Fraud EDA comes with Part 10.
- **Open:** byte-diff the Amex reference metric against Kaggle (needs
  Kaggle credentials; low priority, metric already matches exactly on
  synthetic data). `uv` isn't on PATH, and `make` isn't installed.
- **Next:** Part 4, credit feature engineering (per-customer aggregates).

## Current numbers

| What | Value | Source |
|---|---|---|
| Customers / defaults | 458,913 / 118,828 (rate 0.2589) | `results/credit/target.json` |
| Train / holdout customers | 367,130 / 91,783 (both 0.2589) | `results/credit/split.json` |
| Statement rows | 5,531,451 (1–13 per customer, 84% have 13) | `results/credit/ingest.json`, `eda.json` |
| Features >50% missing | 30 of 188 | `results/credit/eda.json` |
| Best single feature (train, last statement) | P_2, Gini −0.83 | `results/credit/eda/univariate_gini_last_statement.csv` |
