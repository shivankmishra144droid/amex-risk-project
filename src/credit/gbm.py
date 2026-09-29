"""Part 7: LightGBM challenger on all 1,085 credit features.

Run: uv run python -u -m src.credit.gbm   (after src.credit.features; ~10-20 min)

Design (fixed before the run; hyperparameters NOT tuned against anything):
- Train on the 80% FIT part of train; early stopping on the fixed 20% VAL part of
  train (the same fold as the Part 5 stability check and Part 6 selection).
- The shipped model is that fit-fold model. No refit on all train, so the
  validation Gini belongs to exactly the model that is scored.
- The holdout never touches training or early stopping, and is scored once. This
  is the GBM's first and only holdout look (the scorecard's two looks are its own).
- Text categoricals D_63_last / D_64_last -> integer codes from a TRAIN-only
  mapping (a holdout-only level becomes missing). Numeric-coded categoricals stay
  numeric; trees split them fine. No class weighting: calibration is Part 8's job.
- Memory: columns are read one at a time into preallocated float32 arrays.

Pass bars: holdout Gini > 0.900 and holdout Amex metric > 0.745 (beat scorecard
run 2 on the same holdout); holdout Amex metric >= 0.77 (plan target);
|val Gini - holdout Gini| < 0.01; holdout AUC < 0.99 (leakage sanity).
"""

import gc
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.config import load_config
from src.common.io import resolve, write_metrics
from src.common.metrics import amex_metric, gini, ks
from src.common.seed import set_seed

OUT = "results/credit/gbm"
MODEL = "data/processed/credit_gbm.txt"
SCORES = "data/processed/credit_gbm_scores.parquet"
SCORECARD_HOLDOUT = {"gini": 0.9002, "amex": 0.7451}  # Part 6 run 2
PLAN_AMEX = 0.77

PARAMS = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.05,
    "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.5,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "max_bin": 255, "num_threads": 4, "verbose": -1,
}
NUM_ROUNDS = 5000
EARLY_STOP = 100


def load_arrays(c: dict, w: dict, seed: int):
    """Fill fit / val / holdout float32 matrices one feature column at a time."""
    idc = c["id_col"]
    pf = pq.ParquetFile(resolve(c["features"]))
    ids = pf.read(columns=[idc]).column(0).to_pandas()
    split = pd.read_parquet(resolve(c["split"])).set_index(idc)["split"].loc[ids].to_numpy()
    y = pd.read_parquet(resolve(c["labels"])).set_index(idc)["target"].loc[ids].to_numpy().astype(int)

    train_idx = np.flatnonzero(split == "train")
    ho_idx = np.flatnonzero(split == "holdout")
    val_mask = np.random.default_rng(seed).random(len(train_idx)) < w["stability_fold"]
    fit_idx, val_idx = train_idx[~val_mask], train_idx[val_mask]
    assert not set(ho_idx) & (set(fit_idx) | set(val_idx)), "holdout row in fit/val"

    names = [n for n in pf.schema_arrow.names if n != idc]
    text = {f"{x}_last" for x in c["string_cols"]}
    X = {k: np.empty((len(ix), len(names)), dtype=np.float32)
         for k, ix in (("fit", fit_idx), ("val", val_idx), ("holdout", ho_idx))}
    mappings = {}
    t0 = time.time()
    for j, f in enumerate(names):
        col = pf.read(columns=[f]).column(0).to_pandas()
        if f in text:
            levels = sorted(col.iloc[train_idx].dropna().unique())
            mappings[f] = {lvl: i for i, lvl in enumerate(levels)}
            v = col.map(mappings[f]).to_numpy(dtype=np.float32)  # unseen / missing -> NaN
        else:
            v = col.to_numpy(dtype=np.float32)
        X["fit"][:, j], X["val"][:, j], X["holdout"][:, j] = v[fit_idx], v[val_idx], v[ho_idx]
        if (j + 1) % 200 == 0:
            print(f"  loaded {j + 1}/{len(names)} columns ({time.time() - t0:.0f}s)", flush=True)
    idx = {"fit": fit_idx, "val": val_idx, "holdout": ho_idx}
    return X, y, ids, idx, names, mappings


def main() -> int:
    cfg = load_config("credit")
    c, w = cfg["credit"], cfg["woe"]
    seed = set_seed()
    X, y, ids, idx, names, mappings = load_arrays(c, w, seed)
    y_fit, y_val, y_ho = y[idx["fit"]], y[idx["val"]], y[idx["holdout"]]
    print(f"fit {len(y_fit):,} / val {len(y_val):,} / holdout {len(y_ho):,}; {len(names)} features")

    dfit = lgb.Dataset(X["fit"], y_fit, feature_name=names, free_raw_data=True).construct()
    dval = lgb.Dataset(X["val"], y_val, reference=dfit).construct()
    del X["fit"]; gc.collect()

    t0 = time.time()
    booster = lgb.train({**PARAMS, "seed": seed}, dfit, NUM_ROUNDS, valid_sets=[dval], valid_names=["val"],
                        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(100)])
    train_s = time.time() - t0
    booster.save_model(str(resolve(MODEL)), num_iteration=booster.best_iteration)
    print(f"best iteration {booster.best_iteration} in {train_s:.0f}s")

    p_val = booster.predict(X["val"], num_iteration=booster.best_iteration)
    p_ho = booster.predict(X["holdout"], num_iteration=booster.best_iteration)  # the one holdout look
    g_val, g_ho = gini(y_val, p_val), gini(y_ho, p_ho)
    amex_val, amex_ho = amex_metric(y_val, p_val), amex_metric(y_ho, p_ho)
    ks_ho = ks(y_ho, p_ho)

    imp = pd.DataFrame({"feature": names,
                        "gain": booster.feature_importance("gain", iteration=booster.best_iteration),
                        "splits": booster.feature_importance("split", iteration=booster.best_iteration)})
    imp = imp.sort_values("gain", ascending=False, ignore_index=True)
    imp["gain_share"] = imp.gain / imp.gain.sum()

    checks = {
        "holdout_gini_beats_scorecard": g_ho > SCORECARD_HOLDOUT["gini"],
        "holdout_amex_beats_scorecard": amex_ho > SCORECARD_HOLDOUT["amex"],
        "holdout_amex_ge_0.77": amex_ho >= PLAN_AMEX,
        "val_holdout_gini_gap_lt_0.01": abs(g_val - g_ho) < 0.01,
        "holdout_auc_lt_0.99": (g_ho + 1) / 2 < 0.99,
    }
    # Metrics JSON first, so its commit stamp reflects the code, not this run's own outputs.
    write_metrics({
        "all_pass": all(checks.values()), "checks": checks, "holdout_look": 1,
        "params": PARAMS, "best_iteration": booster.best_iteration, "train_seconds": round(train_s),
        "fit_customers": int(len(y_fit)), "val_customers": int(len(y_val)), "holdout_customers": int(len(y_ho)),
        "val_gini": g_val, "holdout_gini": g_ho, "val_holdout_gap": g_val - g_ho,
        "holdout_auc": (g_ho + 1) / 2, "holdout_ks": ks_ho,
        "val_amex_metric": amex_val, "holdout_amex_metric": amex_ho,
        "vs_scorecard_run2": {"gini": g_ho - SCORECARD_HOLDOUT["gini"],
                              "amex": amex_ho - SCORECARD_HOLDOUT["amex"]},
        "features_used": int((imp.splits > 0).sum()),
        "top10_gain": imp.head(10)[["feature", "gain_share"]].to_dict("records"),
        "text_category_levels": {k: list(v) for k, v in mappings.items()},
    }, "results/credit/gbm.json")

    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    imp.head(30).to_csv(out / "top30_gain.csv", index=False)
    role = np.empty(len(y), dtype=object)
    score = np.full(len(y), np.nan)
    for k in ("val", "holdout"):
        role[idx[k]] = k
    score[idx["val"]], score[idx["holdout"]] = p_val, p_ho
    role[idx["fit"]] = "fit"  # fit-fold scores left out: in-sample GBM scores are overconfident
    pd.DataFrame({c["id_col"]: ids, "role": role, "target": y, "score": score}).to_parquet(
        resolve(SCORES), index=False)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(f"best iter {booster.best_iteration}; val Gini {g_val:.4f}; holdout Gini {g_ho:.4f} "
          f"(scorecard {SCORECARD_HOLDOUT['gini']}); holdout KS {ks_ho:.4f}; "
          f"holdout Amex {amex_ho:.4f} (val {amex_val:.4f}, scorecard {SCORECARD_HOLDOUT['amex']})")
    print(f"features used: {(imp.splits > 0).sum()} of {len(names)}")
    print(imp.head(15)[["feature", "gain_share", "splits"]].to_string(index=False))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
