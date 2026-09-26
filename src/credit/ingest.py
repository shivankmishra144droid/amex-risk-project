"""Step 2.2: convert the raw Amex statements CSV to parquet with DuckDB.

Run: uv run python -m src.credit.ingest

The 16 GB CSV doesn't fit in RAM, so DuckDB streams it straight to parquet.
Types are fixed explicitly rather than sniffed: customer_ID and D_63/D_64 are
text, S_2 is a date, and every other feature is float32. Pass bar: parquet
row count equals the CSV's data-line count, and each (customer_ID, S_2) pair
appears once.
"""

import sys
import time

from src.common.config import load_config
from src.common.io import duck, resolve, write_metrics


def count_data_lines(path, chunk=1 << 24) -> int:
    """Newline count minus the header, read in binary chunks (independent of DuckDB)."""
    n = 0
    last = b"\n"
    with open(path, "rb") as f:
        while block := f.read(chunk):
            n += block.count(b"\n")
            last = block[-1:]
    if last != b"\n":  # final line without a trailing newline
        n += 1
    return n - 1


def main() -> int:
    cfg = load_config("credit")
    c = cfg["credit"]
    src, out = resolve(c["raw_train"]), resolve(c["statements"])
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(src) as f:
        header = f.readline().strip().split(",")
    types = {}
    for col in header:
        if col in (c["id_col"], *c["string_cols"]):
            types[col] = "VARCHAR"
        elif col == c["date_col"]:
            types[col] = "DATE"
        else:
            types[col] = "FLOAT"
    cols_sql = "{" + ", ".join(f"'{k}': '{v}'" for k, v in types.items()) + "}"

    con = duck(cfg)
    t0 = time.time()
    con.execute(f"""
        COPY (
            SELECT * FROM read_csv('{src.as_posix()}', header = true, columns = {cols_sql})
        ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 122880)
    """)
    convert_s = time.time() - t0
    print(f"converted in {convert_s:.0f}s -> {out.name} ({out.stat().st_size / 1e9:.2f} GB)")

    csv_rows = count_data_lines(src)
    pq = f"read_parquet('{out.as_posix()}')"
    pq_rows, n_customers, n_pairs = con.execute(f"""
        SELECT count(*), count(DISTINCT {c['id_col']}),
               count(DISTINCT ({c['id_col']}, {c['date_col']}))
        FROM {pq}
    """).fetchone()
    n_cols = len(con.execute(f"DESCRIBE SELECT * FROM {pq}").fetchall())
    stmts = con.execute(f"""
        SELECT min(n), median(n), max(n) FROM (
            SELECT count(*) AS n FROM {pq} GROUP BY {c['id_col']}
        )
    """).fetchone()
    dates = con.execute(f"SELECT min({c['date_col']}), max({c['date_col']}) FROM {pq}").fetchone()

    checks = {
        "rows_match_csv": pq_rows == csv_rows,
        "one_row_per_customer_statement": n_pairs == pq_rows,
        "all_columns_kept": n_cols == len(header),
    }
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(f"csv_rows={csv_rows:,} parquet_rows={pq_rows:,} customers={n_customers:,} "
          f"unique(customer,date)={n_pairs:,} columns={n_cols}")
    print(f"statements per customer min/median/max = {stmts}; dates {dates[0]} .. {dates[1]}")

    write_metrics(
        {
            "all_pass": all(checks.values()),
            "checks": checks,
            "csv_rows": csv_rows,
            "parquet_rows": pq_rows,
            "customers": n_customers,
            "unique_customer_statement": n_pairs,
            "columns": n_cols,
            "statements_per_customer": {"min": stmts[0], "median": stmts[1], "max": stmts[2]},
            "date_range": [str(dates[0]), str(dates[1])],
            "csv_gb": src.stat().st_size / 1e9,
            "parquet_gb": out.stat().st_size / 1e9,
            "convert_seconds": round(convert_s),
        },
        "results/credit/ingest.json",
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
