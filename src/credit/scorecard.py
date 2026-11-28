"""Part 6: WoE logistic-regression scorecard (the baseline every later model must beat).

Run: uv run python -m src.credit.scorecard   (order: make credit-all)

RUN 2. Run 1 (commit c78ca49) used post-hoc clean-up rules on a CV-chosen k: CV Gini
rose all the way to k = 266, then dropping positive-sign / high-VIF features one
by one cascaded through 153 collinear features and removed the strongest ones
(P_2_last, IV 3.70). It passed its bars but wasn't a usable scorecard, and its
0.9137 CV Gini belonged to the 266-feature model, not the 113 that shipped.

Run 2 selection (training data only; designed before this run's holdout scoring):
1. Candidates = the Part 5 shortlist, in IV order.
2. Forward selection that protects incumbents. Each candidate is added
   tentatively and the model refitted on the FIT part of train. The candidate is
   REJECTED if any coefficient turns positive (optbinning WoE is ln(%good/%bad),
   so all must be negative), if validation Gini improves by < 0.001, or if max
   VIF >= 5. Features already selected are never dropped.
   Validation = the fixed 20% train fold used for the Part 5 stability check.
3. Stop at 30 features (scorecard convention; keeps Part 9 reason codes readable).
4. Final model refitted on all train; 5-fold CV Gini reported on the FINAL set.
5. Holdout transformed with train-fitted bins and scored once in this run. It is the
   holdout's second look overall (logged). No run 3 will be tuned against it.

Pass bars: holdout Gini > the best single feature's train Gini (P_2_last, 0.833, read
from feature_signal.json); |train - holdout Gini| < 0.03;
all coefficients negative; max VIF < 5; 10 <= features <= 30.
Expected: holdout Gini a little below run 1's 0.913 with far fewer features, which
is not a reason to iterate.
Reported, not graded: KS, Amex metric (for comparison with Part 7).
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.common.config import load_config
from src.common.io import report
from src.common.metrics import amex_metric, gini, ks
from src.common.seed import set_seed
from src.credit import artifacts as A
from src.credit.artifacts import Artifacts
from src.credit.data import FIT, HOLDOUT, TRAIN, VAL, CreditData
from src.credit.woe import load_binning, woe

warnings.filterwarnings("ignore")

RUN = 2
MAX_FEATURES = 30
MIN_FEATURES = 10
MIN_GAIN = 0.001
MAX_VIF = 5.0
VIF_SAMPLE = 100_000  # customers used to compute VIF (exact VIF on 294k rows is slow)


def woe_matrix(d: CreditData, feats: list[str], w: dict) -> pd.DataFrame:
    """WoE-transform features for ALL customers with the train-fitted binnings."""
    return pd.DataFrame({f: woe(load_binning(w, f), d.column(f)).astype(np.float32) for f in feats})


def fit_logit(X: pd.DataFrame, y: np.ndarray):
    return sm.Logit(y, sm.add_constant(X.astype(float), has_constant="add")).fit(disp=0, maxiter=200)


def vifs(X: pd.DataFrame, seed: int) -> pd.Series:
    if X.shape[1] < 2:
        return pd.Series(1.0, index=X.columns)
    s = sm.add_constant(X.sample(min(VIF_SAMPLE, len(X)), random_state=seed).astype(float))
    return pd.Series([variance_inflation_factor(s.values, i) for i in range(1, s.shape[1])],
                     index=s.columns[1:])


def forward_select(Xfit, yfit, Xval, yval, cands, seed) -> tuple[list[str], pd.DataFrame]:
    feats, best, log = [], 0.0, []
    t0 = time.time()
    for i, f in enumerate(cands, 1):
        if len(feats) >= MAX_FEATURES:
            break
        trial = feats + [f]
        m = fit_logit(Xfit[trial], yfit)
        coef = m.params.drop("const")
        row = {"candidate": f, "n_selected_before": len(feats)}
        if (coef > 0).any():
            row.update(decision="reject", reason=f"positive coefficient: {coef[coef > 0].index.tolist()}")
        else:
            g = gini(yval, m.predict(sm.add_constant(Xval[trial].astype(float), has_constant="add")))
            row["val_gini"] = g
            if g - best < MIN_GAIN:
                row.update(decision="reject", reason=f"gain {g - best:.4f} < {MIN_GAIN}")
            else:
                v = vifs(Xfit[trial], seed).max()
                row["max_vif"] = v
                if v >= MAX_VIF:
                    row.update(decision="reject", reason=f"VIF {v:.2f} >= {MAX_VIF}")
                else:
                    row.update(decision="accept", reason=f"gain {g - best:.4f}")
                    feats, best = trial, g
        log.append(row)
        if i % 25 == 0:
            print(f"  {i} candidates tried, {len(feats)} selected, val Gini {best:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return feats, pd.DataFrame(log)


def cv_gini(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    for tr, va in skf.split(X, y):
        m = LogisticRegression(penalty=None, max_iter=2000).fit(X[tr], y[tr])
        scores.append(gini(y[va], m.decision_function(X[va])))
    return float(np.mean(scores))


def main() -> int:
    cfg = load_config("credit")
    c, w = cfg["credit"], cfg["woe"]
    seed = set_seed(cfg)
    art = Artifacts(cfg)
    out = art.dir(A.SCORECARD)
    # Must beat the best single feature on train (Part 4), or the scorecard adds nothing.
    best_single = abs(art.metrics(A.FEATURE_SIGNAL)["best_single_gini"])

    shortlist = pd.read_csv(art.table(A.WOE_SHORTLIST))
    iv = shortlist.set_index("feature")["iv"]
    cands = shortlist.feature.tolist()

    d = CreditData(cfg)
    tr, ho, y_all = d.rows(*TRAIN), d.rows(HOLDOUT), d.target
    W = woe_matrix(d, cands, w)
    print(f"run {RUN}: train {tr.sum():,} / holdout {ho.sum():,}; {len(cands)} shortlisted features")

    Xtr, ytr = W[tr].reset_index(drop=True), y_all[tr]
    fit, val = d.rows(FIT), d.rows(VAL)
    feats, log = forward_select(W[fit].reset_index(drop=True), y_all[fit],
                                W[val].reset_index(drop=True), y_all[val], cands, seed)
    log.to_csv(out / "selection_log.csv", index=False)
    print(f"selected {len(feats)}: {feats}")

    model = fit_logit(Xtr[feats], ytr)
    v = vifs(Xtr[feats], seed)
    coefs = pd.DataFrame({"coef": model.params.drop("const"), "std_err": model.bse.drop("const"),
                          "p_value": model.pvalues.drop("const"), "vif": v, "iv": iv.loc[feats]})
    coefs.index.name = "feature"
    coefs.to_csv(art.table(A.SCORECARD_COEFS))
    cv_final = cv_gini(Xtr[feats].to_numpy(), ytr, seed)

    X_all = sm.add_constant(W[feats].astype(float), has_constant="add")
    score = model.predict(X_all).to_numpy()  # default probability, uncalibrated (Amex subsampled goods at 5%)
    d.write_scores(score, c["scorecard_scores"])

    g_tr, g_ho = gini(ytr, score[tr]), gini(y_all[ho], score[ho])
    ks_ho, amex_ho = ks(y_all[ho], score[ho]), amex_metric(y_all[ho], score[ho])
    print(f"features {len(feats)}; 5-fold CV Gini (final set, train) {cv_final:.4f}; train Gini {g_tr:.4f}; "
          f"holdout Gini {g_ho:.4f}; holdout KS {ks_ho:.4f}; holdout Amex metric {amex_ho:.4f}")
    print(coefs.round(4).to_string())
    print(log.decision.value_counts().to_string())

    return report(art.metrics_file(A.SCORECARD), {
        "holdout_gini_beats_best_single": g_ho > best_single,
        "train_holdout_gap_lt_0.03": abs(g_tr - g_ho) < 0.03,
        "all_coefficients_negative": (coefs.coef < 0).all(),
        f"max_vif_lt_{MAX_VIF:g}": coefs.vif.max() < MAX_VIF,
        f"feature_count_{MIN_FEATURES}_to_{MAX_FEATURES}": MIN_FEATURES <= len(feats) <= MAX_FEATURES,
    }, {
        "run": RUN, "holdout_look": 2, "run1_commit": "c78ca49",
        "best_single_gini": best_single,
        "shortlist_size": len(cands), "candidates_tried": int(len(log)),
        "rejections": log.loc[log.decision == "reject", "reason"].str.split(":").str[0]
                         .str.split(" ").str[0].value_counts().to_dict(),
        "n_features": len(feats), "features": feats,
        "cv_gini_final_set": cv_final, "train_gini": g_tr, "holdout_gini": g_ho,
        "train_holdout_gap": g_tr - g_ho, "holdout_auc": (g_ho + 1) / 2,
        "holdout_ks": ks_ho, "holdout_amex_metric": amex_ho,
        "max_vif": float(coefs.vif.max()), "max_p_value": float(coefs.p_value.max()),
    })


if __name__ == "__main__":
    sys.exit(main())
