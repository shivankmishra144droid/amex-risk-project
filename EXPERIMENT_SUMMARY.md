# Experiment summary

Per-step pass/fail log. One row per step; see PROJECT.md §8.

| Step | What | Pass bar | Result | Status | Notes |
|---|---|---|---|---|---|
| 1.1 | Install uv, `uv sync` on Python 3.11 | `uv run python -V` starts with 3.11 | Python 3.11.9 (uv 0.12.19) | PASS | uv installed via `pip install --user uv`; exe at `%APPDATA%\Python\Python314\Scripts`, not on PATH yet. `uv.lock` created |
| 1.2 | `src/common/metrics.py` (gini, ks, amex_metric, pr_auc, recall_at_fpr, psi) + `check_metrics.py` | Gini perfect=1, random within ±0.01, inverted=−1; psi(x,x)=0; amex_metric matches Kaggle reference to 1e-6 | Gini 1 / −0.00037 / −1; psi(x,x)=0 on 6 distributions (incl. ties, constant); amex max abs diff 0 over 4 score qualities | PASS | Reference transcribed from Kaggle notebook `inversion/amex-competition-metric-python` (cited in code). Page is JS-rendered, so it wasn't byte-diffed. Re-verify via `kaggle kernels pull` in Part 2 |
| 1.3 | `src/common/io.py` `write_metrics()` stamps commit + date; `check_io.py` | JSON has `commit` and `date`; commit == `git rev-parse HEAD` | keys present; commit 5190ecf… == HEAD; date 2026-09-25 | PASS | Also stamps a `dirty` boolean (uncommitted tracked changes). `metrics_sanity.json` now written via `write_metrics` |
