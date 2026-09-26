"""Step 2.4: fixed customer-level train/holdout split for every credit model.

Run: uv run python -m src.credit.split   (after src.credit.target)

The split is saved once and reused, so the scorecard, GBM and MLP are all
scored on exactly the same holdout customers. Pass bar: default rates of the
two sides differ by < 0.005, no customer on both sides, holdout share within
0.001 of the configured fraction, and a rerun reproduces the split exactly.
"""

import sys

import pandas as pd

from src.common.config import load_config
from src.common.io import resolve, write_metrics
from src.common.seed import set_seed
from src.common.splits import stratified_entity_split


def main() -> int:
    cfg = load_config("credit")
    c = cfg["credit"]
    seed = set_seed()
    idc = c["id_col"]

    labels = pd.read_parquet(resolve(c["labels"]))
    split = stratified_entity_split(labels[idc], labels["target"], c["holdout_frac"], seed)
    rerun = stratified_entity_split(labels[idc], labels["target"], c["holdout_frac"], seed)
    split.to_parquet(resolve(c["split"]), index=False)

    df = labels.merge(split, on=idc, validate="one_to_one")
    rates = df.groupby("split")["target"].mean()
    counts = df["split"].value_counts()
    holdout_share = counts["holdout"] / len(df)
    overlap = len(set(df.loc[df.split == "train", idc]) & set(df.loc[df.split == "holdout", idc]))

    checks = {
        "default_rate_gap_lt_0.005": abs(rates["train"] - rates["holdout"]) < 0.005,
        "no_customer_on_both_sides": overlap == 0,
        "holdout_share_ok": abs(holdout_share - c["holdout_frac"]) < 0.001,
        "reproducible": split.equals(rerun),
    }
    checks = {k: bool(v) for k, v in checks.items()}  # numpy bools aren't JSON-serialisable
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(f"train={counts['train']:,} (rate {rates['train']:.4f})  "
          f"holdout={counts['holdout']:,} (rate {rates['holdout']:.4f})  seed={seed}")

    write_metrics(
        {
            "all_pass": all(checks.values()),
            "checks": checks,
            "seed": seed,
            "train_customers": int(counts["train"]),
            "holdout_customers": int(counts["holdout"]),
            "train_default_rate": rates["train"],
            "holdout_default_rate": rates["holdout"],
        },
        "results/credit/split.json",
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
