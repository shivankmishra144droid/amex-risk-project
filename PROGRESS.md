# Progress

## Current state (2026-09-25)

- **Part 1 (repo/env): done.** uv env on Python 3.11.9; `src/common/metrics.py`
  (gini, ks, amex_metric, pr_auc, recall_at_fpr, psi) and `io.write_metrics`
  pass their sanity checks (`make check`, or run the two `uv run python -m
  src.common.check_*` commands directly).
- **Open:** byte-diff the Amex reference metric against Kaggle once
  credentials exist. `uv` isn't on PATH yet
  (`%APPDATA%\Python\Python314\Scripts`), and `make` isn't installed.
- **Next:** M1: data download, parquet conversion, targets, EDA.

## Current numbers

None yet (metric sanity values only: `results/common/metrics_sanity.json`).
