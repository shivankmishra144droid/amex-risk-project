"""Part 9: SHAP reason codes for the GBM, compared with the scorecard's.

Run: uv run python -m src.credit.explain   (order: make credit-all)

For every holdout customer, LightGBM's built-in exact TreeSHAP
(`pred_contrib=True`) splits the GBM's log-odds into one contribution per
feature plus a bias. The features pushing hardest towards default become the
customer's top-3 reason codes, which a bank needs for adverse-action notices.

The scorecard's own reasons come from its points: per feature, the risk added
versus that feature's safest bin, coef * (WoE - best WoE), which is >= 0 because
coefficients are negative and WoE <= best.

This explains decisions already made; no model is fitted or changed, so scoring the
holdout here is not a new holdout look.

Pass bars:
- additivity: max |sum(contributions) + bias - raw log-odds| < 1e-6;
- direction: the best single feature's SHAP moves against its value the way its
  univariate Gini says (same sign, |Spearman| > 0.5);
- global vs gain: >= 5 of the top-10 features by mean |SHAP| are in the GBM's
  top-10 by gain.
Reported, not graded: how often the GBM and the scorecard share a reason source
among the riskiest 10% of holdout customers.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common.config import load_config
from src.common.io import report, resolve
from src.common.seed import set_seed
from src.credit import artifacts as A
from src.credit.artifacts import Artifacts
from src.credit.data import HOLDOUT, CreditData
from src.credit.gbm import gain_table, load_arrays, load_model
from src.credit.schema import FeatureSchema
from src.credit.woe import load_binning, woe

TOP_REASONS = 3
CHUNK = 10_000
RISKIEST_SHARE = 0.10


def top_k(values: np.ndarray, names: np.ndarray, k: int) -> list[list]:
    """Per row, the k names with the largest positive values (None where <= 0)."""
    order = np.argsort(-values, axis=1)[:, :k]
    top = np.take_along_axis(values, order, axis=1)
    return [[names[j] if v > 0 else None for j, v in zip(o, vals)] for o, vals in zip(order, top)]


def gbm_contributions(booster, X: np.ndarray, keep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Mean |SHAP| per feature, top-k reasons per row, the SHAP column of feature
    `keep`, and the worst additivity error. Chunked, so the full contribution
    matrix is never held in memory."""
    names = np.array(booster.feature_name())
    abs_sum = np.zeros(len(names))
    reasons, max_err, kept = [], 0.0, []
    for s in range(0, len(X), CHUNK):
        xb = X[s:s + CHUNK]
        contrib = booster.predict(xb, pred_contrib=True)
        raw = booster.predict(xb, raw_score=True)
        max_err = max(max_err, float(np.abs(contrib.sum(axis=1) - raw).max()))
        feat = contrib[:, :-1]
        abs_sum += np.abs(feat).sum(axis=0)
        reasons += top_k(feat, names, TOP_REASONS)
        kept.append(feat[:, keep])
    return abs_sum / len(X), np.array(reasons, dtype=object), np.concatenate(kept), max_err


def scorecard_reasons(d: CreditData, coefs: pd.DataFrame, w: dict) -> np.ndarray:
    """Top-k features where each holdout customer lost the most scorecard points."""
    feats = coefs.index.tolist()
    risk = np.empty((int(d.rows(HOLDOUT).sum()), len(feats)))
    for j, f in enumerate(feats):
        ob = load_binning(w, f)
        bt = ob.binning_table.build().drop(index="Totals")
        best = float(bt.loc[bt["Count"] > 0, "WoE"].astype(float).max())
        risk[:, j] = coefs.loc[f, "coef"] * (woe(ob, d.column(f, HOLDOUT)) - best)
    return np.array(top_k(risk, np.array(feats), TOP_REASONS), dtype=object)


def main() -> int:
    cfg = load_config("credit")
    c, w = cfg["credit"], cfg["woe"]
    seed = set_seed(cfg)
    art = Artifacts(cfg)
    out = art.dir("explain")
    schema = FeatureSchema(c)

    d = CreditData(cfg)
    booster = load_model(c)
    names = booster.feature_name()
    X, _ = load_arrays(d, roles=(HOLDOUT,), features=names)
    X = X[HOLDOUT]
    p = booster.predict(X)
    print(f"holdout customers {len(X):,}, features {len(names)}")

    # Direction check on the best single feature (Part 4): SHAP should move against its value
    # the same way its univariate Gini does.
    fs = art.metrics(A.FEATURE_SIGNAL)
    best, best_gini = fs["best_single_feature"], fs["best_single_gini"]
    j = names.index(best)

    mean_abs, gbm_top, best_shap, max_err = gbm_contributions(booster, X, keep=j)
    imp = (pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
           .sort_values("mean_abs_shap", ascending=False, ignore_index=True))
    imp["label"] = imp.feature.map(FeatureSchema.describe)
    imp.to_csv(out / "global_importance.csv", index=False)

    top20 = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top20.label, top20.mean_abs_shap)
    ax.set(xlabel="mean |SHAP| (log-odds), holdout", title="GBM: top 20 features by SHAP")
    fig.tight_layout(); fig.savefig(out / "global_importance_top20.png", dpi=120); plt.close(fig)

    m = ~np.isnan(X[:, j])
    rho = float(spearmanr(X[m, j], best_shap[m]).statistic)

    gain_top = set(gain_table(booster).head(10).feature)
    overlap = len(gain_top & set(imp.head(10).feature))

    coefs = pd.read_csv(art.table(A.SCORECARD_COEFS), index_col="feature")
    sc_top = scorecard_reasons(d, coefs, w)
    riskiest = p >= np.quantile(p, 1 - RISKIEST_SHARE)
    src = lambda fs_: {schema.parse(f)[0] for f in fs_ if f is not None}
    shared = np.array([bool(src(g) & src(s)) for g, s in zip(gbm_top[riskiest], sc_top[riskiest])])
    # The best single feature tops both models' reasons for most risky customers, so also
    # report agreement on the other reasons.
    lead = schema.parse(best)[0]
    shared_other = np.array([bool((src(g) & src(s)) - {lead})
                             for g, s in zip(gbm_top[riskiest], sc_top[riskiest])])
    lead_first = float(np.mean([schema.parse(f)[0] == lead for f in gbm_top[riskiest, 0] if f is not None]))

    reasons = pd.DataFrame({c["id_col"]: d.ids[d.rows(HOLDOUT)], "target": d.y(HOLDOUT), "gbm_score": p})
    for k in range(TOP_REASONS):
        reasons[f"gbm_reason_{k + 1}"] = gbm_top[:, k]
        reasons[f"scorecard_reason_{k + 1}"] = sc_top[:, k]
    reasons.to_parquet(resolve(c["gbm_reasons"]), index=False)
    sample = reasons[riskiest].sample(20, random_state=seed).copy()
    for k in range(TOP_REASONS):
        sample[f"gbm_reason_{k + 1}"] = sample[f"gbm_reason_{k + 1}"].map(
            lambda f: FeatureSchema.describe(f) if f else None)
    sample.to_csv(out / "reason_codes_sample.csv", index=False)

    print(f"additivity max error {max_err:.2e}; {best} Spearman(value, SHAP) {rho:.3f} "
          f"(univariate Gini {best_gini:.3f}); top-10 SHAP & gain overlap {overlap}/10; "
          f"riskiest 10%: GBM and scorecard share a reason source for {shared.mean():.1%} "
          f"({shared_other.mean():.1%} excluding {lead}, which is the GBM's first reason for {lead_first:.1%})")
    print(imp.head(10)[["label", "mean_abs_shap"]].to_string(index=False))
    return report(art.metrics_file("explain"), {
        "additivity_error_lt_1e-6": max_err < 1e-6,
        "best_feature_direction_matches": np.sign(rho) == np.sign(best_gini) and abs(rho) > 0.5,
        "top10_shap_gain_overlap_ge_5": overlap >= 5,
    }, {
        "holdout_customers": len(X),
        "additivity_max_error": max_err,
        "best_single_feature": best, "best_feature_spearman_value_shap": rho,
        "top10_shap_gain_overlap": overlap,
        "top10_mean_abs_shap": imp.head(10)[["feature", "mean_abs_shap"]].to_dict("records"),
        "riskiest_share": RISKIEST_SHARE,
        "riskiest_customers": int(riskiest.sum()),
        "riskiest_shared_reason_source_rate": float(shared.mean()),
        "riskiest_shared_reason_source_rate_excl_lead": float(shared_other.mean()),
        "riskiest_lead_feature_first_reason_rate": lead_first,
        "riskiest_default_rate": float(d.y(HOLDOUT)[riskiest].mean()),
        "customers_with_no_positive_reason": int(pd.isna(gbm_top[:, 0]).sum()),
    })


if __name__ == "__main__":
    sys.exit(main())
