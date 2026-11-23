"""Steps 4.1-4.2: per-customer credit features from the statement history.

Run: uv run python -m src.credit.features   (order: make credit-all)

Each customer's up-to-13 monthly statements are collapsed to one row:
- numeric columns: last, mean, min, max, std, delta (= last - first statement)
- categorical columns: last value and number of distinct values
- n_statements

"last" is the value on the latest statement even when it's null (arg_max_null),
because missing carries information (see the Part 3 EDA). No labels are used and
nothing is fitted, so the table is safe to build for train and holdout alike.

Pass bars: 4.1 one row per labelled customer, expected column count, no
all-null or infinite columns. 4.2 an independent pandas recomputation on a
random sample of customers matches (float32 tolerance).
"""

import argparse
import shutil
import sys
import time

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.io import duck, parquet, report, resolve
from src.common.seed import set_seed
from src.credit.artifacts import Artifacts
from src.credit.schema import COUNT_FEATURE, FeatureSchema

# SQL per aggregate; keys must cover schema.NUMERIC_AGGS / CATEGORICAL_AGGS.
NUMERIC_SQL = {
    "last": "arg_max_null({f}, {d})",
    "mean": "avg({f})",
    "min": "min({f})",
    "max": "max({f})",
    "std": "stddev_samp({f})",
    "delta": "arg_max_null({f}, {d}) - arg_min_null({f}, {d})",
}
CATEGORICAL_SQL = {
    "last": "arg_max_null({f}, {d})",
    "nunique": "CAST(count(DISTINCT {f}) AS SMALLINT)",
}


def column_plan(con, c: dict) -> tuple[list[str], list[str]]:
    """(numeric, categorical) source columns of the statements table."""
    s = FeatureSchema(c)
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {parquet(c['statements'])}").fetchall()]
    feats = [x for x in cols if x not in (c["id_col"], c["date_col"])]
    return [x for x in feats if x not in s.categorical], [x for x in feats if x in s.categorical]


def select_sql(nums: list[str], cats: list[str], c: dict) -> str:
    s, d = FeatureSchema(c), c["date_col"]
    exprs = [f"{c['id_col']}", f"CAST(count(*) AS SMALLINT) AS {COUNT_FEATURE}"]
    for f in nums:
        for agg in s.aggs(f):
            exprs.append(f'CAST({NUMERIC_SQL[agg].format(f=f, d=d)} AS FLOAT) AS "{s.name(f, agg)}"')
    for f in cats:
        for agg in s.aggs(f):
            exprs.append(f'{CATEGORICAL_SQL[agg].format(f=f, d=d)} AS "{s.name(f, agg)}"')
    return ",\n    ".join(exprs)


def build(con, cfg: dict) -> tuple[list[str], list[str]]:
    c = cfg["credit"]
    stmts = parquet(c["statements"])
    out = resolve(c["features"])
    parts = out.with_name(out.stem + "_parts")
    shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir(parents=True)

    nums, cats = column_plan(con, c)
    sel = select_sql(nums, cats, c)
    k = c["feature_chunks"]
    for i in range(k):
        t0 = time.time()
        con.execute(f"""
            COPY (
                SELECT {sel}
                FROM {stmts}
                WHERE hash({c['id_col']}) % {k} = {i}
                GROUP BY {c['id_col']}
            ) TO '{(parts / f'part_{i}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)
        """)
        print(f"chunk {i + 1}/{k} in {time.time() - t0:.0f}s")
    con.execute(f"""
        COPY (SELECT * FROM {parquet(parts / '*.parquet')} ORDER BY {c['id_col']})
        TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    shutil.rmtree(parts)
    return nums, cats


def check_shape(con, cfg: dict, nums: list[str], cats: list[str]) -> dict:
    """4.1: one row per labelled customer, expected columns, no all-null or inf columns."""
    c = cfg["credit"]
    idc = c["id_col"]
    feats, labels = parquet(c["features"]), parquet(c["labels"])

    n, n_unique = con.execute(f"SELECT count(*), count(DISTINCT {idc}) FROM {feats}").fetchone()
    only_f, only_l = con.execute(f"""
        SELECT (SELECT count(*) FROM {feats} ANTI JOIN {labels} USING ({idc})),
               (SELECT count(*) FROM {labels} ANTI JOIN {feats} USING ({idc}))
    """).fetchone()
    schema = con.execute(f"DESCRIBE SELECT * FROM {feats}").fetchall()
    cols = [r[0] for r in schema]
    float_cols = [r[0] for r in schema if r[1] == "FLOAT"]
    s = FeatureSchema(c)
    expected_cols = len([idc, COUNT_FEATURE]) + sum(len(s.aggs(x)) for x in nums + cats)

    count_exprs = ", ".join('count("' + x + '")' for x in cols)
    non_null = con.execute(f"SELECT {count_exprs} FROM {feats}").fetchone()
    all_null = [x for x, nn in zip(cols, non_null) if nn == 0]
    inf_exprs = ", ".join('count(*) FILTER (WHERE isinf("' + x + '"))' for x in float_cols)
    infs = con.execute(f"SELECT {inf_exprs} FROM {feats}").fetchone()
    inf_cols = [x for x, k in zip(float_cols, infs) if k > 0]

    checks = {
        "one_row_per_labelled_customer": n == n_unique == c["expected_customers"]
        and only_f == 0 and only_l == 0,
        "expected_column_count": len(cols) == expected_cols,
        "no_all_null_columns": not all_null,
        "no_infinite_values": not inf_cols,
    }
    info = {"rows": n, "columns": len(cols), "expected_columns": expected_cols,
            "numeric_source_cols": len(nums), "categorical_source_cols": len(cats),
            "all_null_columns": all_null, "inf_columns": inf_cols,
            "parquet_gb": resolve(c["features"]).stat().st_size / 1e9}
    return {"checks": checks, **info}


def check_recompute(con, cfg: dict, nums: list[str], cats: list[str], seed: int) -> dict:
    """4.2: recompute every feature in pandas for a random customer sample and compare."""
    c = cfg["credit"]
    idc, d = c["id_col"], c["date_col"]
    stmts, feats = parquet(c["statements"]), parquet(c["features"])
    name = FeatureSchema.name
    labels = pd.read_parquet(resolve(c["labels"]), columns=[idc])
    ids = labels[idc].sample(c["feature_check_sample"], random_state=seed).tolist()
    con.register("sample_ids", pd.DataFrame({idc: ids}))

    raw = con.execute(f"SELECT s.* FROM {stmts} s SEMI JOIN sample_ids USING ({idc})").fetchdf()
    ours = con.execute(f"SELECT f.* FROM {feats} f SEMI JOIN sample_ids USING ({idc})").fetchdf()
    raw = raw.sort_values([idc, d])
    g = raw.groupby(idc, sort=True)
    first, last = g.head(1).set_index(idc), g.tail(1).set_index(idc)  # keep NaNs, unlike .last()

    ref = {COUNT_FEATURE: g.size()}
    for f in nums:
        ref[name(f, "last")] = last[f]
        ref[name(f, "mean")] = g[f].mean()
        ref[name(f, "min")] = g[f].min()
        ref[name(f, "max")] = g[f].max()
        ref[name(f, "std")] = g[f].std(ddof=1)
        ref[name(f, "delta")] = last[f] - first[f]
    for f in cats:
        ref[name(f, "last")] = last[f]
        ref[name(f, "nunique")] = g[f].nunique()
    ref = pd.DataFrame(ref).loc[sorted(ids)]
    ours = ours.set_index(idc).loc[ref.index, ref.columns]

    mismatched = []
    for col in ref.columns:
        a, b = ours[col], ref[col]
        numeric = pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
        if not numeric:
            same = (a.fillna("<NA>").astype(str) == b.fillna("<NA>").astype(str)).all()
        else:
            same = np.allclose(a.to_numpy(float), b.to_numpy(float),
                               rtol=1e-4, atol=1e-5, equal_nan=True)
        if not same:
            mismatched.append(col)
    return {
        "checks": {"pandas_recompute_matches": not mismatched},
        "sample_customers": len(ref),
        "columns_compared": len(ref.columns),
        "mismatched_columns": mismatched[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-build", action="store_true",
                        help="re-run the checks on the existing feature table (~20 min saved)")
    args = parser.parse_args()

    cfg = load_config("credit")
    seed = set_seed(cfg)
    con = duck(cfg)

    t0 = time.time()
    if args.skip_build:
        nums, cats = column_plan(con, cfg["credit"])
    else:
        nums, cats = build(con, cfg)
    build_s = time.time() - t0
    shape = check_shape(con, cfg, nums, cats)
    recompute = check_recompute(con, cfg, nums, cats, seed)
    checks = {**shape.pop("checks"), **recompute.pop("checks")}

    built = "" if args.skip_build else f" built in {build_s:.0f}s"
    print(f"rows={shape['rows']:,} columns={shape['columns']} (expected {shape['expected_columns']}) "
          f"size={shape['parquet_gb']:.2f} GB{built}")
    print(f"all-null columns: {shape['all_null_columns']}  inf columns: {shape['inf_columns']}")
    print(f"recompute: {recompute['columns_compared']} columns x {recompute['sample_customers']} "
          f"customers, mismatches: {recompute['mismatched_columns']}")

    timing = {} if args.skip_build else {"build_seconds": round(build_s)}
    return report(Artifacts(cfg).metrics_file("features"), checks, {**timing, **shape, **recompute})


if __name__ == "__main__":
    sys.exit(main())
