# Refactor decision log (untangle-codebase)

Scope: amex-risk-project only (`stochastic/` excluded). Additions chosen: none
(no comment or test pruning). Behaviour must be unchanged: same split, same
validation fold, same WoE/IV, same scorecard and GBM numbers.

## Fixes, each above the problems it solves

- **Make the validation fold part of the saved split.** `credit_split.parquet`
  gets roles `fit` / `val` / `holdout` (config `credit.val_frac`, derived once
  in `split.py`). Every step reads roles instead of re-deriving the fold from
  row order and a seed.
  - `woe.py:162`, `scorecard.py:146` and `gbm.py:62` each rebuild "the fixed 20%
    fold" with `default_rng(seed).random(n) < stability_fold`. They only agree
    because all three see train rows in the same parquet order (hidden link,
    call-order convention).
  - `gbm.py` and `scorecard.py` read `cfg["woe"]["stability_fold"]`, so the
    GBM depends on the WoE config for its own split (needless link, misnamed).

- **One credit data module (`src/credit/data.py`) owns row alignment.** It reads
  the feature table's row order once, joins roles and labels, and serves
  per-role ids, labels and feature columns.
  - `woe.py:42 Features`, `scorecard.py:135-140` and `gbm.py:52-61` each
    re-read ids, re-index split and labels to parquet order, and build masks.
  - `woe.py:65`, `scorecard.py:65` and `gbm.py:73` each decide by hand which
    columns become object vs float arrays (special case repeated three times).

- **One feature schema (`src/credit/schema.py`) owns feature naming and kinds,**
  derived from config. `features.py` generates names with it; consumers parse
  with it.
  - `features.py:49 select_sql` invents the `{source}_{agg}` naming.
    `feature_signal.py:38-43` re-parses it with `rsplit("_")` and needs two
    special cases (`n_statements`, `cat_last`). `woe.py:55`, `scorecard.py:141`
    and `gbm.py:67` each rebuild `{x}_last` sets from config lists.
  - `credit.yaml` keeps `string_cols` and `categorical_cols` as two lists, and
    every consumer combines them itself.

- **The WoE step exposes its binning and transform; the scorecard uses them.**
  - `scorecard.py:60-68 woe_matrix` re-implements pickle loading and the
    `metric="woe", metric_missing="empirical"` transform from `woe.py:77-78/138`.
    Change the missing-value rule in one and the scorecard silently diverges.

- **Univariate Gini moves to shared metrics; feature groups come from the schema.**
  - `feature_signal.py:17` imports `univariate_gini` from the EDA script
    (`eda.py:53`), so a step depends on another step's internals.
  - `eda.py:25-29` owns the D/S/P/B/R group map, which is a property of the
    feature naming.

- **Steps read earlier steps' numbers from their result files, not constants.**
  - `scorecard.py:57 BEST_SINGLE_GINI = 0.833` copies `feature_signal.json`.
  - `gbm.py:39 SCORECARD_HOLDOUT = {0.9002, 0.7451}` copies `scorecard.json`.

- **All produced artifacts get their paths from config.**
  - `woe_audit.py:39` hardcodes `feature_signal.py`'s output path.
  - `scorecard.py:163` writes `credit_scorecard_scores.parquet` inline, and
    `gbm.py:37-38` keeps `MODEL` / `SCORES` constants. Part 8 must read both,
    so it would have to know both spellings.

- **`write_metrics` handles numpy types, and "dirty" ignores generated outputs.**
  - `split.py:44`, `scorecard.py:170-171`, `woe.py:155/242-243` and
    `feature_signal.py:73` cast `bool(...)` by hand, because the JSON writer
    can't serialise numpy bools.
  - A results JSON is stamped `dirty: True` whenever its own step rewrote a
    tracked CSV first (`eda.py`, `feature_signal.py`, `woe.py`, `woe_audit.py`,
    `scorecard.py`). Only `gbm.py:125` knows the "write JSON before outputs"
    convention.

- **One `report()` helper prints the checks, writes the JSON and returns the
  exit code.**
  - Ten scripts repeat the same check → print → `write_metrics({"all_pass",
    "checks", ...})` → `return 0/1` block.

- **Shared DuckDB settings live in base config, with one helper to name a parquet
  table.**
  - `common/io.duck()` reads `cfg["duckdb"]`, which only exists in `credit.yaml`,
    so the common layer depends on the credit config (the fraud side would need
    a copy).
  - 13 copies of `f"read_parquet('{resolve(...).as_posix()}')"` across
    `eda.py`, `features.py`, `ingest.py` and `target.py`.

- **Remove dead code.**
  - `common/config.py:21 path()` and `base.yaml paths:` are unused.

- **Keep, deliberately (special cases the system still needs):**
  - `woe.py:112` catches binning failures. It's logged and counted against
    the 1% bar, so it's a requirement, not swallowing.
  - `features.py check_recompute` re-implements the aggregations in pandas.
    It's an independent check, so the duplication is the point.
  - `woe.py:144` always rechecks the four smoke-test features. They're
    known-trap regression probes; they move to config `woe.known_traps`.
  - `woe.py:39` / `scorecard.py:49` `filterwarnings("ignore")` stays global
    for now (optbinning/statsmodels noise). Narrowing it is out of scope.

## Not code: noted for the owner
- `AGENTS.md` (untracked) is a full copy of `CLAUDE.md`. Any edit to one must
  be repeated in the other.

## Verification plan
- Rerun `split`, `feature_signal`, `woe` (cached binnings),
  `woe_audit`, `scorecard`, `gbm`, `eda`, and `features --skip-build`.
- Every number in `results/credit/*.json` must match the pre-refactor value
  (except `commit`, `date`, `dirty`).
- The new `val` role must equal the old fold exactly.
