"""Step 2.4: fixed customer-level roles for every credit model.

Run: uv run python -m src.credit.split   (order: make credit-all)

Each customer gets one role, saved once and reused by every step:
- 'holdout': stratified 20%, scored once per model at the very end;
- 'val': a fixed 20% of the remaining (train) customers, for the Part 5 stability
  check, Part 6 forward selection and Part 7 early stopping;
- 'fit': the rest of train.
Train = fit + val. Pass bar: train/holdout default rates differ by < 0.005, no
customer on both sides, holdout share within 0.001 of the configured fraction,
and a rerun reproduces the roles exactly.
"""

import sys

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.io import report, resolve
from src.common.seed import set_seed
from src.common.splits import stratified_entity_split
from src.credit.artifacts import Artifacts
from src.credit.data import FIT, HOLDOUT, ROLE_COL, VAL


def assign_roles(labels: pd.DataFrame, c: dict, seed: int) -> pd.DataFrame:
    labels = labels.sort_values(c["id_col"], ignore_index=True)
    split = stratified_entity_split(labels[c["id_col"]], labels["target"], c["holdout_frac"], seed)
    train = np.flatnonzero(split["split"].to_numpy() == "train")
    val = train[np.random.default_rng(seed).random(len(train)) < c["val_frac"]]
    role = np.full(len(split), HOLDOUT, dtype=object)
    role[train] = FIT
    role[val] = VAL
    return pd.DataFrame({c["id_col"]: split[c["id_col"]], ROLE_COL: role})


def main() -> int:
    cfg = load_config("credit")
    c = cfg["credit"]
    seed = set_seed(cfg)
    idc = c["id_col"]

    labels = pd.read_parquet(resolve(c["labels"]))
    roles = assign_roles(labels, c, seed)
    roles.to_parquet(resolve(c["split"]), index=False)

    df = labels.merge(roles, on=idc, validate="one_to_one")
    df["side"] = np.where(df[ROLE_COL] == HOLDOUT, "holdout", "train")
    rates = df.groupby("side")["target"].mean()
    counts = df["side"].value_counts()
    holdout_share = counts["holdout"] / len(df)
    overlap = len(set(df.loc[df.side == "train", idc]) & set(df.loc[df.side == "holdout", idc]))
    n_val = int((df[ROLE_COL] == VAL).sum())

    print(f"train={counts['train']:,} (rate {rates['train']:.4f}; val {n_val:,})  "
          f"holdout={counts['holdout']:,} (rate {rates['holdout']:.4f})  seed={seed}")
    return report(Artifacts(cfg).metrics_file("split"), {
        "default_rate_gap_lt_0.005": abs(rates["train"] - rates["holdout"]) < 0.005,
        "no_customer_on_both_sides": overlap == 0,
        "holdout_share_ok": abs(holdout_share - c["holdout_frac"]) < 0.001,
        "reproducible": roles.equals(assign_roles(labels, c, seed)),
    }, {
        "seed": seed,
        "train_customers": int(counts["train"]),
        "holdout_customers": int(counts["holdout"]),
        "val_customers": n_val,
        "train_default_rate": rates["train"],
        "holdout_default_rate": rates["holdout"],
    })


if __name__ == "__main__":
    sys.exit(main())
