"""Step 4.3: which aggregates carry signal? Univariate Gini of every feature, TRAIN only.

Run: uv run python -m src.credit.feature_signal   (order: make credit-all)

Answers "did aggregating the history add anything over the latest statement?"
by comparing, per source column, the best aggregate's |Gini| with last's.
Pass bar: report written, and n_statements has negative Gini (more history ->
lower risk, as the Part 3 EDA found).
"""

import sys

from src.common.config import load_config
from src.common.io import report
from src.common.metrics import univariate_gini
from src.credit import artifacts as A
from src.credit.artifacts import Artifacts
from src.credit.data import TRAIN, CreditData
from src.credit.schema import COUNT_FEATURE


def main() -> int:
    cfg = load_config("credit")
    art = Artifacts(cfg)
    d = CreditData(cfg)
    s = d.schema

    # Text categoricals have no order to rank by, so they are left out.
    scored = [f for f in d.names if s.kind(f) != "text"]
    uni = univariate_gini(((f, d.column(f, *TRAIN)) for f in scored), d.y(*TRAIN))
    uni["group"] = uni["feature"].map(s.group)
    uni[["source", "agg"]] = uni["feature"].map(s.parse).tolist()
    # Numeric-coded categoricals: a Gini of category codes treats them as ordinal, so keep
    # them out of the numeric comparison (reported separately as cat_last).
    uni.loc[uni["feature"].map(s.kind) == "categorical", "agg"] = "cat_last"

    out = art.dir("features")
    uni.to_csv(art.table(A.GINI_ALL), index=False)

    by_agg = (uni.groupby("agg")["abs_gini"]
              .agg(features="count", median_abs_gini="median", max_abs_gini="max")
              .sort_values("median_abs_gini", ascending=False).reset_index())
    by_agg.to_csv(out / "gini_by_aggregate.csv", index=False)

    num = uni[uni["feature"].map(s.is_numeric_source)]
    per_source = num.pivot_table(index="source", columns="agg", values="abs_gini")
    best_agg = per_source.idxmax(axis=1).value_counts().rename("sources_where_best").reset_index()
    best_agg.to_csv(out / "best_aggregate_per_source.csv", index=False)
    lift = (per_source.max(axis=1) - per_source["last"]).dropna()

    # Like-for-like: each Gini is scored on that feature's non-null rows, and _last is null
    # more often than _mean. Restrict to sources where both are <5% missing, so the
    # last-vs-mean comparison is on (nearly) the same customers.
    miss = num.pivot_table(index="source", columns="agg", values="missing_share")
    comparable = miss.index[(miss["last"] < 0.05) & (miss["mean"] < 0.05)]
    like_for_like = (per_source.loc[comparable].median()
                     .sort_values(ascending=False).rename("median_abs_gini"))

    n_stat = uni.loc[uni.feature == COUNT_FEATURE, "gini"].iloc[0]
    best = uni.iloc[0]
    print(by_agg.to_string(index=False))
    print(best_agg.to_string(index=False))
    print(f"n_statements gini={n_stat:.4f}; median lift of best agg over last = {lift.median():.4f}; "
          f"sources where some agg beats last by >0.02: {(lift > 0.02).sum()} of {len(lift)}")
    print(f"like-for-like ({len(comparable)} sources with last and mean <5% missing):")
    print(like_for_like.to_string())
    print(uni.head(10)[["feature", "gini", "missing_share"]].to_string(index=False))

    return report(art.metrics_file("feature_signal"), {
        "report_written": all((out / f).exists() for f in
                              ["univariate_gini_all.csv", "gini_by_aggregate.csv",
                               "best_aggregate_per_source.csv"]),
        "n_statements_gini_negative": n_stat < 0,
    }, {
        "train_customers": int(d.rows(*TRAIN).sum()), "features_scored": len(uni),
        "n_statements_gini": n_stat,
        "best_single_feature": best.feature, "best_single_gini": best.gini,
        "features_abs_gini_over_0.5": int((uni["abs_gini"] > 0.5).sum()),
        "median_lift_best_agg_over_last": float(lift.median()),
        "sources_where_agg_beats_last_by_0.02": int((lift > 0.02).sum()),
        "numeric_sources_compared": int(len(lift)),
        "like_for_like_sources": int(len(comparable)),
        "like_for_like_median_abs_gini": like_for_like.to_dict(),
        "by_aggregate": by_agg.to_dict("records"),
        "top10": uni.head(10)[["feature", "gini"]].to_dict("records"),
    })


if __name__ == "__main__":
    sys.exit(main())
