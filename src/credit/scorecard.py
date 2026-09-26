"""Part 6: WoE logistic-regression scorecard (the baseline every later model must beat).

Run: uv run python -m src.credit.scorecard   (after src.credit.woe)

Rules fixed BEFORE the holdout is scored (logged in results/credit/scorecard/):
1. Candidates = the Part 5 shortlist, in IV order.
2. Number of features: 5-fold stratified CV on TRAIN only, over k in a fixed grid;
   pick the smallest k whose mean CV Gini is within 0.002 of the best.
3. Sign rule: optbinning WoE is ln(%good/%bad) (higher = safer), so every
   coefficient must be NEGATIVE. While any is positive, drop the positive one with
   the lowest IV and refit.
4. VIF rule: while the max VIF (train sample) >= 5, drop the highest-VIF feature
   and refit (then re-apply the sign rule).
5. The holdout is transformed with train-fitted bins and scored ONCE, at the end.

Pass bars: holdout Gini > 0.833 (must beat P_2_last alone, the best single feature
on train); |train - holdout Gini| < 0.03; all coefficients negative; max VIF < 5.
Reported, not graded: KS, Amex metric (for comparison with Part 7).
"""

import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.common.config import load_config
from src.common.io import resolve, write_metrics
from src.common.metrics import amex_metric, gini, ks
from src.common.seed import set_seed

warnings.filterwarnings("ignore")

OUT = "results/credit/scorecard"
K_GRID = [5, 10, 15, 20, 25, 30, 40, 50, 60, 80]
CV_TOLERANCE = 0.002
MAX_VIF = 5.0
BEST_SINGLE_GINI = 0.833  # P_2_last on train (Part 4)


def woe_matrix(pf, feats: list[str], w: dict, cats: set[str]) -> pd.DataFrame:
    """WoE-transform features for ALL customers with the train-fitted binnings."""
    cols = {}
    for f in feats:
        ob = pickle.loads((resolve(w["binnings_dir"]) / f"{f}.pkl").read_bytes())["ob"]
        col = pf.read(columns=[f]).column(0).to_pandas()
        x = col.to_numpy(dtype=object) if f in cats else col.to_numpy(dtype=float)
        cols[f] = ob.transform(x, metric="woe", metric_missing="empirical").astype(np.float32)
    return pd.DataFrame(cols)


def cv_gini(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    for tr, va in skf.split(X, y):
        m = LogisticRegression(penalty=None, max_iter=2000).fit(X[tr], y[tr])
        scores.append(gini(y[va], m.decision_function(X[va])))
    return float(np.mean(scores))


def fit_logit(X: pd.DataFrame, y: np.ndarray):
    return sm.Logit(y, sm.add_constant(X.astype(float))).fit(disp=0, maxiter=200)


def vifs(X: pd.DataFrame, seed: int, n: int = 100_000) -> pd.Series:
    s = X.sample(min(n, len(X)), random_state=seed).astype(float)
    s = sm.add_constant(s)
    return pd.Series([variance_inflation_factor(s.values, i) for i in range(1, s.shape[1])],
                     index=s.columns[1:])


def main() -> int:
    cfg = load_config("credit")
    c, w = cfg["credit"], cfg["woe"]
    seed = set_seed()
    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    idc = c["id_col"]

    shortlist = pd.read_csv(resolve(w["out_dir"]) / "shortlist.csv")
    iv = shortlist.set_index("feature")["iv"]
    cands = shortlist.feature.tolist()

    pf = pq.ParquetFile(resolve(c["features"]))
    ids = pf.read(columns=[idc]).column(0).to_pandas()
    split = pd.read_parquet(resolve(c["split"])).set_index(idc)["split"].loc[ids].to_numpy()
    y_all = pd.read_parquet(resolve(c["labels"])).set_index(idc)["target"].loc[ids].to_numpy().astype(int)
    tr, ho = split == "train", split == "holdout"
    W = woe_matrix(pf, cands, w, {f"{x}_last" for x in c["categorical_cols"]})
    Xtr, ytr = W[tr].reset_index(drop=True), y_all[tr]
    print(f"train {tr.sum():,} / holdout {ho.sum():,} customers; {len(cands)} shortlisted features")

    # Rule 2: number of features by CV on train (IV order).
    grid = sorted({k for k in K_GRID if k < len(cands)} | {len(cands)})
    cv = pd.DataFrame([{"k": k, "cv_gini": cv_gini(Xtr[cands[:k]].to_numpy(), ytr, seed)} for k in grid])
    best = cv.cv_gini.max()
    k = int(cv.loc[cv.cv_gini >= best - CV_TOLERANCE, "k"].min())
    cv.to_csv(out / "cv_by_k.csv", index=False)
    print(cv.to_string(index=False)); print(f"chosen k = {k} (best CV Gini {best:.4f})")

    # Rules 3-4: sign and VIF clean-up, every drop logged.
    feats, drops = cands[:k], []
    while True:
        model = fit_logit(Xtr[feats], ytr)
        coef = model.params.drop("const")
        wrong = coef[coef > 0]
        if len(wrong):
            f = iv.loc[wrong.index].idxmin()
            drops.append({"feature": f, "reason": "positive coefficient", "coef": float(coef[f]),
                          "iv": float(iv[f])})
            feats.remove(f); continue
        v = vifs(Xtr[feats], seed)
        if v.max() >= MAX_VIF:
            f = v.idxmax()
            drops.append({"feature": f, "reason": "VIF", "vif": float(v[f]), "iv": float(iv[f])})
            feats.remove(f); continue
        break
    pd.DataFrame(drops).to_csv(out / "drops.csv", index=False)

    coefs = pd.DataFrame({"coef": model.params.drop("const"), "std_err": model.bse.drop("const"),
                          "p_value": model.pvalues.drop("const"), "vif": v, "iv": iv.loc[feats]})
    coefs.index.name = "feature"
    coefs.to_csv(out / "coefficients.csv")

    # Rule 5: score everyone once with the final train model.
    X_all = sm.add_constant(W[feats].astype(float), has_constant="add")
    score = model.predict(X_all).to_numpy()  # predicted default probability (uncalibrated for Amex's 5% subsampling)
    scores = pd.DataFrame({idc: ids, "split": split, "target": y_all, "score": score})
    scores.to_parquet(resolve("data/processed/credit_scorecard_scores.parquet"), index=False)

    g_tr, g_ho = gini(ytr, score[tr]), gini(y_all[ho], score[ho])
    ks_ho, amex_ho = ks(y_all[ho], score[ho]), amex_metric(y_all[ho], score[ho])
    checks = {
        "holdout_gini_beats_best_single": g_ho > BEST_SINGLE_GINI,
        "train_holdout_gap_lt_0.03": abs(g_tr - g_ho) < 0.03,
        "all_coefficients_negative": bool((coefs.coef < 0).all()),
        "max_vif_lt_5": bool(coefs.vif.max() < MAX_VIF),
    }
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(f"features {len(feats)} (after {len(drops)} drops); train Gini {g_tr:.4f}  holdout Gini {g_ho:.4f}  "
          f"holdout KS {ks_ho:.4f}  holdout Amex metric {amex_ho:.4f}")
    print(coefs.sort_values("coef").round(4).to_string())
    if drops:
        print("drops:"); print(pd.DataFrame(drops).to_string(index=False))

    write_metrics({
        "all_pass": all(checks.values()), "checks": checks,
        "shortlist_size": len(cands), "cv_by_k": cv.to_dict("records"), "chosen_k": k,
        "drops": drops, "n_features": len(feats), "features": feats,
        "train_gini": g_tr, "holdout_gini": g_ho, "train_holdout_gap": g_tr - g_ho,
        "holdout_auc": (g_ho + 1) / 2, "holdout_ks": ks_ho, "holdout_amex_metric": amex_ho,
        "max_vif": float(coefs.vif.max()), "max_p_value": float(coefs.p_value.max()),
    }, "results/credit/scorecard.json")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
