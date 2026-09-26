"""Step 4.3: which aggregates carry signal? Univariate Gini of every feature, TRAIN only.

Run: uv run python -m src.credit.feature_signal   (after src.credit.features)

Answers "did aggregating the history add anything over the latest statement?"
by comparing, per source column, the best aggregate's |Gini| with last's.
Pass bar: report written, and n_statements has negative Gini (more history ->
lower risk, as the Part 3 EDA found).
"""

import sys

import pandas as pd

from src.common.config import load_config
from src.common.io import resolve, write_metrics
from src.credit.eda import univariate_gini

OUT = "results/credit/features"


def main() -> int:
    cfg = load_config("credit")
    c = cfg["credit"]
    idc = c["id_col"]

    split = pd.read_parquet(resolve(c["split"]))
    train_ids = split.loc[split["split"] == "train", idc]
    feats = pd.read_parquet(resolve(c["features"]))
    feats = feats[feats[idc].isin(set(train_ids))]
    labels = pd.read_parquet(resolve(c["labels"]))
    df = feats.merge(labels, on=idc, validate="one_to_one")

    numeric = [x for x in df.columns
               if x not in (idc, "target") and pd.api.types.is_numeric_dtype(df[x])]
    uni = univariate_gini(df, numeric)
    uni["source"] = uni["feature"].str.rsplit("_", n=1).str[0]
    uni["agg"] = uni["feature"].str.rsplit("_", n=1).str[1]
    uni.loc[uni.feature == "n_statements", ["source", "agg"]] = ["n_statements", "count"]
    # Numeric-coded categoricals: a Gini of category codes treats them as ordinal, so keep
    # them out of the numeric comparison (reported separately as cat_last).
    is_cat = uni["source"].isin(c["categorical_cols"])
    uni.loc[is_cat & (uni["agg"] == "last"), "agg"] = "cat_last"

    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    uni.to_csv(out / "univariate_gini_all.csv", index=False)

    by_agg = (uni.groupby("agg")["abs_gini"]
              .agg(features="count", median_abs_gini="median", max_abs_gini="max")
              .sort_values("median_abs_gini", ascending=False).reset_index())
    by_agg.to_csv(out / "gini_by_aggregate.csv", index=False)

    num = uni[uni["agg"].isin(c["numeric_aggs"])]  # numeric sources only
    per_source = num.pivot_table(index="source", columns="agg", values="abs_gini")
    best_agg = per_source.idxmax(axis=1).value_counts().rename("sources_where_best").reset_index()
    best_agg.to_csv(out / "best_aggregate_per_source.csv", index=False)
    lift = (per_source.max(axis=1) - per_source["last"]).dropna()

    # Like-for-like: each Gini is scored on that feature's non-null rows, and _last is null
    # more often than _mean. Restrict to sources where both are <5% missing, so the
    # last-vs-mean comparison is on (nearly) the same customers.
    miss = num.pivot_table(index="source", columns="agg", values="missing_share_last")
    comparable = miss.index[(miss["last"] < 0.05) & (miss["mean"] < 0.05)]
    like_for_like = (per_source.loc[comparable].median()
                     .sort_values(ascending=False).rename("median_abs_gini"))

    n_stat = uni.loc[uni.feature == "n_statements", "gini"].iloc[0]
    checks = {
        "report_written": all((out / f).exists() for f in
                              ["univariate_gini_all.csv", "gini_by_aggregate.csv",
                               "best_aggregate_per_source.csv"]),
        "n_statements_gini_negative": bool(n_stat < 0),
    }
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(by_agg.to_string(index=False))
    print(best_agg.to_string(index=False))
    print(f"n_statements gini={n_stat:.4f}; median lift of best agg over last = {lift.median():.4f}; "
          f"sources where some agg beats last by >0.02: {(lift > 0.02).sum()} of {len(lift)}")
    print(f"like-for-like ({len(comparable)} sources with last and mean <5% missing):")
    print(like_for_like.to_string())
    print(uni.head(10)[["feature", "gini", "missing_share_last"]].to_string(index=False))

    write_metrics({
        "all_pass": all(checks.values()), "checks": checks,
        "train_customers": len(df), "features_scored": len(uni),
        "n_statements_gini": n_stat,
        "features_abs_gini_over_0.5": int((uni["abs_gini"] > 0.5).sum()),
        "median_lift_best_agg_over_last": float(lift.median()),
        "sources_where_agg_beats_last_by_0.02": int((lift > 0.02).sum()),
        "numeric_sources_compared": int(len(lift)),
        "like_for_like_sources": int(len(comparable)),
        "like_for_like_median_abs_gini": like_for_like.to_dict(),
        "by_aggregate": by_agg.to_dict("records"),
        "top10": uni.head(10)[["feature", "gini"]].to_dict("records"),
    }, "results/credit/feature_signal.json")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
