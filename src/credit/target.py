"""Step 2.3: build the credit target table (one row per customer: customer_ID, target).

Run: uv run python -m src.credit.target   (after src.credit.ingest)

Target = 1 if the customer failed to pay within 120 days of their latest
statement (Amex's definition; the labels file carries it, we don't derive it).
Pass bar: expected customer count, unique IDs, target in {0, 1}, default rate
in the configured range, and the labelled customers are exactly the customers
in the statements table.
"""

import sys

from src.common.config import load_config
from src.common.io import duck, resolve, write_metrics


def main() -> int:
    cfg = load_config("credit")
    c = cfg["credit"]
    raw, out = resolve(c["raw_labels"]), resolve(c["labels"])
    stmts = f"read_parquet('{resolve(c['statements']).as_posix()}')"
    idc = c["id_col"]

    con = duck(cfg)
    con.execute(f"""
        COPY (
            SELECT {idc}, CAST(target AS TINYINT) AS target
            FROM read_csv('{raw.as_posix()}', header = true,
                          columns = {{'{idc}': 'VARCHAR', 'target': 'VARCHAR'}})
            ORDER BY {idc}
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """)
    labels = f"read_parquet('{out.as_posix()}')"

    n, n_unique, bad_values, rate = con.execute(f"""
        SELECT count(*), count(DISTINCT {idc}),
               count(*) FILTER (WHERE target IS NULL OR target NOT IN (0, 1)),
               avg(target)
        FROM {labels}
    """).fetchone()
    only_labels, only_stmts = con.execute(f"""
        WITH s AS (SELECT DISTINCT {idc} FROM {stmts})
        SELECT
            (SELECT count(*) FROM {labels} l ANTI JOIN s USING ({idc})),
            (SELECT count(*) FROM s ANTI JOIN {labels} l USING ({idc}))
    """).fetchone()

    lo, hi = c["default_rate_range"]
    checks = {
        "expected_customer_count": n == c["expected_customers"],
        "one_row_per_customer": n_unique == n,
        "target_is_binary": bad_values == 0,
        "default_rate_in_range": lo <= rate <= hi,
        "labels_match_statements": only_labels == 0 and only_stmts == 0,
    }
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(f"customers={n:,} default_rate={rate:.4f} defaults={round(rate * n):,} "
          f"labels_without_statements={only_labels} statements_without_label={only_stmts}")

    write_metrics(
        {
            "all_pass": all(checks.values()),
            "checks": checks,
            "customers": n,
            "defaults": round(rate * n),
            "default_rate": rate,
            "labels_without_statements": only_labels,
            "statements_without_label": only_stmts,
        },
        "results/credit/target.json",
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
