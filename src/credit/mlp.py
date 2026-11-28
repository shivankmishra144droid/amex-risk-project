"""Part 7b: Keras MLP challenger on raw features.

Run: uv run python -u -m src.credit.mlp   (order: make credit-all)

Design (fixed before the run; architecture and settings NOT tuned against anything):
- Inputs: the top 300 raw features by the GBM's gain (selection uses only the GBM,
  which was trained on the fit fold). Text categories use the GBM's train-only codes.
- Preprocessing fitted on the FIT fold only: median imputation, a missing-indicator
  column for every feature more than 1% missing, then standardisation.
- Dense 256 -> 128 -> 64 (ReLU, dropout 0.2) -> sigmoid. Adam 1e-3, batch 2048,
  binary cross-entropy. Early stopping on val AUC (patience 5, max 50 epochs,
  best weights restored). Trained on fit; the shipped model is that model.
- The holdout is scored once. This is the MLP's first and only holdout look.

Pass bars: holdout Gini > the best single feature's train Gini; |val Gini -
holdout Gini| < 0.01; holdout Gini within 0.03 of the GBM's.
Reported, not graded: KS, Amex metric, epochs used.
"""

import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

from src.common.config import load_config
from src.common.io import report, resolve
from src.common.metrics import amex_metric, gini, ks
from src.common.seed import set_seed
from src.credit import artifacts as A
from src.credit.artifacts import Artifacts
from src.credit.data import FIT, HOLDOUT, ROLES, VAL, CreditData
from src.credit.gbm import gain_table, load_arrays, load_model

N_FEATURES = 300
MISSING_INDICATOR_MIN = 0.01
GBM_GAP = 0.03
LAYERS = (256, 128, 64)
DROPOUT = 0.2
LEARNING_RATE = 1e-3
BATCH = 2048
MAX_EPOCHS = 50
PATIENCE = 5


def preprocess(X: dict) -> tuple[dict, int]:
    """Impute, add missing indicators and standardise, every statistic from the fit fold."""
    fit = X[FIT]
    miss = np.isnan(fit).mean(axis=0)
    flag = np.flatnonzero(miss > MISSING_INDICATOR_MIN)
    med = np.nanmedian(fit, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    filled = {r: np.where(np.isnan(x), med, x) for r, x in X.items()}
    mu, sd = filled[FIT].mean(axis=0), filled[FIT].std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    out = {r: np.hstack([(filled[r] - mu) / sd, np.isnan(X[r][:, flag])]).astype(np.float32)
           for r in X}
    return out, len(flag)


def build(n_inputs: int) -> keras.Model:
    layers = [keras.Input((n_inputs,))]
    for units in LAYERS:
        layers += [keras.layers.Dense(units, activation="relu"), keras.layers.Dropout(DROPOUT)]
    model = keras.Sequential(layers + [keras.layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    return model


def main() -> int:
    cfg = load_config("credit")
    c = cfg["credit"]
    seed = set_seed(cfg)
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    art = Artifacts(cfg)
    best_single = abs(art.metrics(A.FEATURE_SIGNAL)["best_single_gini"])
    gbm_gini = art.metrics(A.GBM)["holdout_gini"]

    d = CreditData(cfg)
    feats = gain_table(load_model(c)).head(N_FEATURES).feature.tolist()
    raw, _ = load_arrays(d, roles=ROLES, features=feats)
    X, n_flags = preprocess(raw)
    del raw
    y_fit, y_val, y_ho = d.y(FIT), d.y(VAL), d.y(HOLDOUT)
    print(f"fit {len(y_fit):,} / val {len(y_val):,} / holdout {len(y_ho):,}; "
          f"{len(feats)} features + {n_flags} missing indicators", flush=True)

    model = build(X[FIT].shape[1])
    stop = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=PATIENCE,
                                         restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(X[FIT], y_fit, validation_data=(X[VAL], y_val), epochs=MAX_EPOCHS,
                     batch_size=BATCH, callbacks=[stop], verbose=2)
    train_s = time.time() - t0
    model.save(resolve(c["mlp_model"]))
    best_epoch = int(np.argmax(hist.history["val_auc"])) + 1

    p_val = model.predict(X[VAL], batch_size=8192, verbose=0).ravel()
    p_ho = model.predict(X[HOLDOUT], batch_size=8192, verbose=0).ravel()  # the one holdout look
    g_val, g_ho = gini(y_val, p_val), gini(y_ho, p_ho)
    ks_ho, amex_ho = ks(y_ho, p_ho), amex_metric(y_ho, p_ho)

    score = np.full(len(d.ids), np.nan)  # fit-fold scores left out, as for the GBM
    score[d.rows(VAL)], score[d.rows(HOLDOUT)] = p_val, p_ho
    d.write_scores(score, c["mlp_scores"])

    print(f"best epoch {best_epoch} of {len(hist.history['val_auc'])} ({train_s:.0f}s); "
          f"val Gini {g_val:.4f}; holdout Gini {g_ho:.4f} (GBM {gbm_gini:.4f}); "
          f"holdout KS {ks_ho:.4f}; holdout Amex {amex_ho:.4f}")
    return report(art.metrics_file("mlp"), {
        "holdout_gini_beats_best_single": g_ho > best_single,
        "val_holdout_gini_gap_lt_0.01": abs(g_val - g_ho) < 0.01,
        f"holdout_gini_within_{GBM_GAP:g}_of_gbm": g_ho >= gbm_gini - GBM_GAP,
    }, {
        "holdout_look": 1,
        "features": len(feats), "missing_indicators": n_flags, "inputs": int(X[FIT].shape[1]),
        "layers": list(LAYERS), "dropout": DROPOUT, "learning_rate": LEARNING_RATE, "batch": BATCH,
        "best_epoch": best_epoch, "epochs_run": len(hist.history["val_auc"]), "train_seconds": round(train_s),
        "val_gini": g_val, "holdout_gini": g_ho, "val_holdout_gap": g_val - g_ho,
        "holdout_auc": (g_ho + 1) / 2, "holdout_ks": ks_ho, "holdout_amex_metric": amex_ho,
        "vs_gbm_gini": g_ho - gbm_gini,
    })


if __name__ == "__main__":
    sys.exit(main())
