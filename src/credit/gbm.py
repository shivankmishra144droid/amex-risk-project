"""Part 7: LightGBM challenger on all 1,085 credit features.

Run: uv run python -u -m src.credit.gbm   (order: make credit-all); ~3 min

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

Pass bars: holdout Gini and Amex metric above scorecard run 2's (0.900 / 0.745, read
from scorecard.json: beat the baseline on the same holdout); holdout Amex metric >= 0.77 (plan target);
|val Gini - holdout Gini| < 0.01; holdout AUC < 0.99 (leakage sanity).
"""

import gc
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.io import report, resolve
from src.common.metrics import amex_metric, gini, ks
from src.common.seed import set_seed
from src.credit import artifacts as A
from src.credit.artifacts import Artifacts
from src.credit.data import FIT, HOLDOUT, ROLES, TRAIN, VAL, CreditData

PLAN_AMEX = 0.77

PARAMS = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.05,
    "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.5,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "max_bin": 255, "num_threads": 4, "verbose": -1,
}
NUM_ROUNDS = 5000
EARLY_STOP = 100


def load_arrays(d: CreditData, roles=ROLES, features: list[str] | None = None) -> tuple[dict, dict]:
    """One float32 matrix per role, filled one feature column at a time.
    Text categories become integer codes from a train-only mapping, so every model
    and explanation that reads these arrays sees the same encoding."""
    features = d.names if features is None else features
    rows = {r: d.rows(r) for r in roles}
    train = d.rows(*TRAIN)
    X = {r: np.empty((int(m.sum()), len(features)), dtype=np.float32) for r, m in rows.items()}
    mappings = {}
    t0 = time.time()
    for j, f in enumerate(features):
        x = d.column(f)
        if d.schema.kind(f) == "text":
            levels = sorted({v for v in x[train] if not pd.isna(v)})
            mappings[f] = {lvl: i for i, lvl in enumerate(levels)}
            x = pd.Series(x).map(mappings[f]).to_numpy(dtype=np.float32)  # unseen / missing -> NaN
        for r, m in rows.items():
            X[r][:, j] = x[m]
        if (j + 1) % 200 == 0:
            print(f"  loaded {j + 1}/{len(features)} columns ({time.time() - t0:.0f}s)", flush=True)
    return X, mappings


def gain_table(booster: lgb.Booster) -> pd.DataFrame:
    """Every feature's total gain and split count, highest gain first."""
    imp = pd.DataFrame({"feature": booster.feature_name(),
                        "gain": booster.feature_importance("gain"),
                        "splits": booster.feature_importance("split")})
    imp = imp.sort_values("gain", ascending=False, ignore_index=True)
    imp["gain_share"] = imp.gain / imp.gain.sum()
    return imp


def load_model(c: dict) -> lgb.Booster:
    """The shipped GBM (saved at its best iteration)."""
    return lgb.Booster(model_file=str(resolve(c["gbm_model"])))


def main() -> int:
    cfg = load_config("credit")
    c = cfg["credit"]
    seed = set_seed(cfg)
    art = Artifacts(cfg)
    baseline = art.metrics(A.SCORECARD)
    base = {"gini": baseline["holdout_gini"], "amex": baseline["holdout_amex_metric"]}

    d = CreditData(cfg)
    X, mappings = load_arrays(d)
    y_fit, y_val, y_ho = d.y(FIT), d.y(VAL), d.y(HOLDOUT)
    print(f"fit {len(y_fit):,} / val {len(y_val):,} / holdout {len(y_ho):,}; {len(d.names)} features")

    dfit = lgb.Dataset(X[FIT], y_fit, feature_name=d.names, free_raw_data=True).construct()
    dval = lgb.Dataset(X[VAL], y_val, reference=dfit).construct()
    del X[FIT]; gc.collect()

    t0 = time.time()
    booster = lgb.train({**PARAMS, "seed": seed}, dfit, NUM_ROUNDS, valid_sets=[dval], valid_names=["val"],
                        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(100)])
    train_s = time.time() - t0
    booster.save_model(str(resolve(c["gbm_model"])), num_iteration=booster.best_iteration)
    print(f"best iteration {booster.best_iteration} in {train_s:.0f}s")

    p_val = booster.predict(X[VAL], num_iteration=booster.best_iteration)
    p_ho = booster.predict(X[HOLDOUT], num_iteration=booster.best_iteration)  # the one holdout look
    g_val, g_ho = gini(y_val, p_val), gini(y_ho, p_ho)
    amex_val, amex_ho = amex_metric(y_val, p_val), amex_metric(y_ho, p_ho)
    ks_ho = ks(y_ho, p_ho)

    imp = gain_table(load_model(c))

    imp.head(30).to_csv(art.dir("gbm") / "top30_gain.csv", index=False)
    score = np.full(len(d.ids), np.nan)  # fit-fold scores left out: in-sample GBM scores are overconfident
    score[d.rows(VAL)], score[d.rows(HOLDOUT)] = p_val, p_ho
    d.write_scores(score, c["gbm_scores"])

    print(f"best iter {booster.best_iteration}; val Gini {g_val:.4f}; holdout Gini {g_ho:.4f} "
          f"(scorecard {base['gini']:.4f}); holdout KS {ks_ho:.4f}; "
          f"holdout Amex {amex_ho:.4f} (val {amex_val:.4f}, scorecard {base['amex']:.4f})")
    print(f"features used: {(imp.splits > 0).sum()} of {len(d.names)}")
    print(imp.head(15)[["feature", "gain_share", "splits"]].to_string(index=False))
    return report(art.metrics_file(A.GBM), {
        "holdout_gini_beats_scorecard": g_ho > base["gini"],
        "holdout_amex_beats_scorecard": amex_ho > base["amex"],
        f"holdout_amex_ge_{PLAN_AMEX:g}": amex_ho >= PLAN_AMEX,
        "val_holdout_gini_gap_lt_0.01": abs(g_val - g_ho) < 0.01,
        "holdout_auc_lt_0.99": (g_ho + 1) / 2 < 0.99,
    }, {
        "holdout_look": 1,
        "params": PARAMS, "best_iteration": booster.best_iteration, "train_seconds": round(train_s),
        "fit_customers": int(len(y_fit)), "val_customers": int(len(y_val)), "holdout_customers": int(len(y_ho)),
        "val_gini": g_val, "holdout_gini": g_ho, "val_holdout_gap": g_val - g_ho,
        "holdout_auc": (g_ho + 1) / 2, "holdout_ks": ks_ho,
        "val_amex_metric": amex_val, "holdout_amex_metric": amex_ho,
        "vs_scorecard_run2": {"gini": g_ho - base["gini"], "amex": amex_ho - base["amex"]},
        "features_used": int((imp.splits > 0).sum()),
        "top10_gain": imp.head(10)[["feature", "gain_share"]].to_dict("records"),
        "text_category_levels": {k: list(v) for k, v in mappings.items()},
    })


if __name__ == "__main__":
    sys.exit(main())
