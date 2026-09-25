# Notes

Q / A / If pushed — written the day each decision is made. Numbers carry a
date or commit hash.

## Part 1 — Repo and environment

Q: Why DuckDB for the SQL layer rather than SQLite or Postgres?
A: It reads the parquet outputs directly with no load step and is fast on
aggregate-heavy window queries; SQLite is slow there and Postgres adds server
overhead that doesn't serve the learning goal.
If pushed: At production scale the same queries would run on a warehouse
(Snowflake/BigQuery/Spark SQL); the SQL is standard enough to port, but
DuckDB's `RANGE BETWEEN INTERVAL` syntax may need adapting.
