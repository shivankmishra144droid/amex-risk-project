"""Step 3.1: credit EDA. Writes tables and plots to results/credit/eda/.

Run: uv run python -m src.credit.eda   (after src.credit.split)
The notebook notebooks/03_eda_credit.ipynb calls run() and walks through the output.

Anything involving the target uses TRAIN customers only, so no decision made
from EDA (which features look useful) has peeked at the holdout.
Descriptive, target-free facts (missingness, statement counts) use everyone.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.io import duck, resolve, write_metrics
from src.common.metrics import gini

OUT = "results/credit/eda"
GROUPS = {"D": "Delinquency", "S": "Spend", "P": "Payment", "B": "Balance", "R": "Risk"}


def feature_group(col: str) -> str:
    return GROUPS.get(col.split("_")[0], "Other")


def missingness(con, stmts: str, features: list[str]) -> pd.DataFrame:
    """Share of statement rows where each feature is null."""
    exprs = ", ".join(f'1 - count("{f}") / count(*) AS "{f}"' for f in features)
    row = con.execute(f"SELECT {exprs} FROM {stmts}").fetchdf().iloc[0]
    df = row.rename("missing_share").rename_axis("feature").reset_index()
    df["group"] = df["feature"].map(feature_group)
    return df.sort_values("missing_share", ascending=False, ignore_index=True)


def last_statement_train(con, stmts: str, labels: str, split: str, idc: str, datec: str) -> pd.DataFrame:
    """Each train customer's most recent statement, joined to their target."""
    return con.execute(f"""
        SELECT s.*, l.target
        FROM (SELECT * FROM {stmts} QUALIFY row_number() OVER
              (PARTITION BY {idc} ORDER BY {datec} DESC) = 1) s
        JOIN {labels} l USING ({idc})
        JOIN {split} sp USING ({idc})
        WHERE sp.split = 'train'
    """).fetchdf()


def univariate_gini(last: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Gini of each numeric feature on its own (non-null rows only), sign kept.

    Negative means higher values go with *lower* default risk. The ranking uses |Gini|.
    """
    y = last["target"].to_numpy()
    rows = []
    for f in features:
        x = last[f].to_numpy(dtype=float)
        m = ~np.isnan(x)
        if m.sum() < 1000 or len(np.unique(y[m])) < 2 or np.nanstd(x) == 0:
            g = np.nan
        else:
            g = gini(y[m], x[m])
        rows.append((f, feature_group(f), g, 1 - m.mean()))
    df = pd.DataFrame(rows, columns=["feature", "group", "gini", "missing_share_last"])
    df["abs_gini"] = df["gini"].abs()
    return df.sort_values("abs_gini", ascending=False, ignore_index=True)


def run() -> dict:
    cfg = load_config("credit")
    c = cfg["credit"]
    idc, datec = c["id_col"], c["date_col"]
    stmts = f"read_parquet('{resolve(c['statements']).as_posix()}')"
    labels = f"read_parquet('{resolve(c['labels']).as_posix()}')"
    split = f"read_parquet('{resolve(c['split']).as_posix()}')"
    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    con = duck(cfg)

    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {stmts}").fetchall()]
    features = [f for f in cols if f not in (idc, datec)]
    numeric = [f for f in features if f not in c["string_cols"]]

    # 1. Missingness (all customers; no target involved).
    miss = missingness(con, stmts, features)
    miss.to_csv(out / "missingness.csv", index=False)
    group_miss = (miss.groupby("group")["missing_share"]
                  .agg(features="count", median_missing="median",
                       over_50pct=lambda s: int((s > 0.5).sum()))
                  .reset_index())

    # 2. Statements per customer (all customers), and default rate by count (train only).
    per_cust = con.execute(f"""
        SELECT n_statements, count(*) AS customers,
               avg(target) FILTER (WHERE split = 'train') AS train_default_rate
        FROM (SELECT {idc}, count(*) AS n_statements FROM {stmts} GROUP BY {idc})
        JOIN {labels} USING ({idc}) JOIN {split} USING ({idc})
        GROUP BY n_statements ORDER BY n_statements
    """).fetchdf()
    per_cust.to_csv(out / "statements_per_customer.csv", index=False)

    # 3. Univariate predictive power on each train customer's last statement.
    last = last_statement_train(con, stmts, labels, split, idc, datec)
    uni = univariate_gini(last, numeric)
    uni.to_csv(out / "univariate_gini_last_statement.csv", index=False)
    group_power = (uni.groupby("group")["abs_gini"]
                   .agg(features="count", median_abs_gini="median", max_abs_gini="max")
                   .reset_index().sort_values("median_abs_gini", ascending=False))
    summary_by_group = group_miss.merge(group_power.drop(columns="features"), on="group")
    summary_by_group.to_csv(out / "feature_groups.csv", index=False)

    # 4. The two text categoricals: default rate per level (train only).
    cats = {}
    for col in c["string_cols"]:
        t = (last.assign(**{col: last[col].fillna("<missing>")})
             .groupby(col)["target"].agg(customers="count", default_rate="mean").reset_index())
        t.to_csv(out / f"categorical_{col}.csv", index=False)
        cats[col] = t

    # Plots.
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(per_cust["n_statements"], per_cust["customers"])
    ax[0].set(xlabel="statements per customer", ylabel="customers", title="History length")
    ax[1].plot(per_cust["n_statements"], per_cust["train_default_rate"], marker="o")
    ax[1].set(xlabel="statements per customer", ylabel="default rate (train)",
              title="Default rate by history length")
    fig.tight_layout(); fig.savefig(out / "statements_per_customer.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    colors = {g: plt.cm.tab10(i) for i, g in enumerate(sorted(miss["group"].unique()))}
    ax.bar(range(len(miss)), miss["missing_share"], color=miss["group"].map(colors), width=1.0)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="features (sorted)", ylabel="share missing", title="Missingness per feature")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=v) for v in colors.values()],
              labels=list(colors), ncol=len(colors), fontsize=8)
    fig.tight_layout(); fig.savefig(out / "missingness.png", dpi=120); plt.close(fig)

    top = uni.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["feature"], top["gini"], color=top["group"].map(colors))
    ax.axvline(0, color="grey", lw=0.8)
    ax.set(xlabel="univariate Gini (last statement, train)", title="Top 20 single features")
    fig.tight_layout(); fig.savefig(out / "univariate_gini_top20.png", dpi=120); plt.close(fig)

    return {
        "customers": int(per_cust["customers"].sum()),
        "train_customers_last_statement": len(last),
        "features": len(features),
        "features_over_50pct_missing": int((miss["missing_share"] > 0.5).sum()),
        "share_with_13_statements": float(
            per_cust.loc[per_cust.n_statements == 13, "customers"].sum() / per_cust["customers"].sum()),
        "top5_univariate": uni.head(5)[["feature", "gini"]].to_dict("records"),
        "features_abs_gini_over_0.5": int((uni["abs_gini"] > 0.5).sum()),
        "group_summary": summary_by_group.to_dict("records"),
        "categoricals": {k: v.to_dict("records") for k, v in cats.items()},
    }


def main() -> int:
    summary = run()
    expected = ["missingness.csv", "statements_per_customer.csv", "feature_groups.csv",
                "univariate_gini_last_statement.csv", "missingness.png",
                "statements_per_customer.png", "univariate_gini_top20.png"]
    checks = {"outputs_written": all((resolve(OUT) / f).exists() for f in expected)}
    print(f"{'PASS' if checks['outputs_written'] else 'FAIL'}  outputs_written")
    for k in ("customers", "features", "features_over_50pct_missing",
              "share_with_13_statements", "features_abs_gini_over_0.5"):
        print(f"{k} = {summary[k]}")
    print("top5:", summary["top5_univariate"])
    write_metrics({"all_pass": all(checks.values()), "checks": checks, **summary},
                  "results/credit/eda.json")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
