"""Part 5 audit: interrogate the WoE/IV output before building the scorecard on it.

Run: uv run python -m src.credit.woe_audit   (order: make credit-all)

The IV > 0.5 "suspicious" rule of thumb fires on many Amex features, so rather
than counting flags, each flagged feature is checked with evidence:
- stability ratio (from 5.3)
- how much of its IV comes from the Missing bin
- whether its IV sits in a single bin
- whether IV and Part 4's univariate Gini agree on its rank
Plus whole-table checks: WoE monotonic for every numerical feature, and
Missing bins that are tiny but carry extreme WoE (noisy values that the
empirical missing transform would hand straight to the scorecard).

Pass bars:
A1 every numerical feature's WoE is monotonic across its regular bins.
A2 Spearman(IV rank, |Gini| rank) >= 0.9 (two measures of the same thing).
Everything else is reported as evidence, not graded.
"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common.config import load_config
from src.common.io import report
from src.credit import artifacts as A
from src.credit.artifacts import Artifacts
from src.credit.schema import FeatureSchema

MOSTLY_MISSING = 0.95  # raw columns this empty: their aggregates' IV rests on few customers


def main() -> int:
    cfg = load_config("credit")
    c, w = cfg["credit"], cfg["woe"]
    art = Artifacts(cfg)
    schema = FeatureSchema(c)
    iv = pd.read_csv(art.table(A.WOE_IV))
    stab = pd.read_csv(art.table(A.WOE_STABILITY))
    bins = pd.read_csv(art.table(A.WOE_BINS))
    sl = pd.read_csv(art.table(A.WOE_SHORTLIST))
    uni = pd.read_csv(art.table(A.GINI_ALL))
    raw_missing = pd.read_csv(art.table(A.MISSINGNESS)).set_index("feature")["missing_share"]
    n_train = art.metrics(A.WOE)["train_customers"]
    out = art.dir("woe")

    # A1: monotonic WoE across regular bins (excluding Special / Missing).
    regular = bins[~bins.Bin.isin(["Special", "Missing"]) & (bins.Count > 0)]
    num_feats = {f for f in iv.feature if schema.kind(f) == "numeric"}

    def monotonic(s: pd.Series) -> bool:
        d = np.diff(s.to_numpy(float))
        return bool((d >= -1e-9).all() or (d <= 1e-9).all())

    mono = regular[regular.feature.isin(num_feats)].groupby("feature")["WoE"].apply(monotonic)
    non_mono = mono[~mono].index.tolist()

    # A2: IV rank vs |univariate Gini| rank (Part 4, train only).
    both = iv.merge(uni[["feature", "abs_gini"]], on="feature").dropna(subset=["iv", "abs_gini"])
    rho = float(spearmanr(both.iv, both.abs_gini).statistic)
    both["iv_rank"] = both.iv.rank(ascending=False)
    both["gini_rank"] = both.abs_gini.rank(ascending=False)
    both["rank_gap"] = (both.iv_rank - both.gini_rank).abs()
    top = both[(both.iv_rank <= 200) | (both.gini_rank <= 200)]
    disagree = top.sort_values("rank_gap", ascending=False).head(15)

    # Tiny Missing bins with extreme WoE.
    miss = bins[bins.Bin == "Missing"].copy()
    miss["share"] = miss.Count / n_train
    tiny_extreme = miss[(miss.Count > 0) & (miss.Count < 500) & (miss.WoE.abs() > 1)]

    # Evidence table for every IV > 0.5 feature.
    flagged = (iv[iv.iv > w["stable_iv_threshold"]]
               .merge(stab[["feature", "ratio", "stable"]], on="feature", how="left")
               .merge(both[["feature", "abs_gini", "iv_rank", "gini_rank"]], on="feature", how="left"))
    flagged["missing_driven"] = flagged.missing_iv_share > 0.5
    flagged["single_bin_driven"] = flagged.max_bin_iv_share > 0.8
    flagged.to_csv(out / "audit_flagged.csv", index=False)
    disagree.to_csv(out / "audit_rank_disagreements.csv", index=False)
    tiny_extreme.to_csv(out / "audit_tiny_missing_bins.csv", index=False)

    # Aggregates of mostly-empty raw columns (B_42 and the like): high single-feature
    # numbers there rest on very few customers.
    sources = iv.feature.map(lambda f: FeatureSchema.parse(f)[0])
    empty = sources.map(raw_missing).fillna(0) > MOSTLY_MISSING
    mostly_missing = iv[empty][["feature", "iv", "missing_iv_share", "max_bin_iv_share", "n_bins"]]

    sl_tiny = sorted(set(sl.feature) & set(tiny_extreme.feature))
    print(f"non-monotonic numerical features: {non_mono[:20]}")
    print(f"Spearman(IV, |Gini|) = {rho:.4f} over {len(both)} features")
    print(f"IV > {w['stable_iv_threshold']}: {len(flagged)} features; unstable {int((flagged.stable == False).sum())}; "
          f"missing-driven {int(flagged.missing_driven.sum())}; single-bin-driven {int(flagged.single_bin_driven.sum())}")
    print(flagged[flagged.missing_driven | flagged.single_bin_driven | (flagged.stable == False)]
          [["feature", "iv", "ratio", "missing_iv_share", "max_bin_iv_share", "n_bins"]].head(20).to_string(index=False))
    print(f"tiny (<500) Missing bins with |WoE| > 1: {len(tiny_extreme)}; in shortlist: {sl_tiny}")
    print("largest IV-vs-Gini rank disagreements (top-200 of either):")
    print(disagree[["feature", "iv", "abs_gini", "iv_rank", "gini_rank"]].to_string(index=False))
    print(f"aggregates of raw columns > {MOSTLY_MISSING:.0%} missing: {len(mostly_missing)}, "
          f"max IV {mostly_missing.iv.max():.3f}")

    return report(art.metrics_file("woe_audit"),
                  {"A1_woe_monotonic": not non_mono, "A2_iv_gini_rank_agree": rho >= 0.9}, {
        "non_monotonic": non_mono, "spearman_iv_gini": rho,
        f"flagged_iv_gt_{w['stable_iv_threshold']}": int(len(flagged)),
        "flagged_unstable": flagged.loc[flagged.stable == False, "feature"].tolist(),
        "flagged_missing_driven": flagged.loc[flagged.missing_driven, "feature"].tolist(),
        "flagged_single_bin_driven": flagged.loc[flagged.single_bin_driven, "feature"].tolist(),
        "tiny_extreme_missing_bins": int(len(tiny_extreme)),
        "tiny_extreme_missing_in_shortlist": sl_tiny,
        "rank_disagreements": disagree[["feature", "iv", "abs_gini", "iv_rank", "gini_rank"]].to_dict("records"),
        "mostly_missing_aggregates": mostly_missing.to_dict("records"),
    })


if __name__ == "__main__":
    sys.exit(main())
