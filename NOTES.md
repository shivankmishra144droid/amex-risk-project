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

Q: Your PR-AUC: trapezoidal or average precision? Why does it matter?
A: Average precision (sklearn `average_precision_score`), which is step-wise.
Trapezoidal interpolation of the PR curve is optimistic, because linear
interpolation between PR points isn't achievable. (2026-09-25)
If pushed: AP and trapezoidal PR-AUC differ mostly with few positives. For
reporting fraud, Recall@fixed-FPR is the number that maps to an operating point.

Q: How does your PSI bin, and what happens with tied or zero-inflated scores?
A: Bin edges are the inner deciles of the reference distribution, deduplicated,
with open outer edges, so ties collapse bins instead of creating empty ones.
Empty bins are floored at 1e-6. PSI(x,x)=0 on six distribution shapes; a
0.5-sd shift reads 0.236. (2026-09-25)
If pushed: PSI depends on the number of bins and the floor. With fewer bins
(heavy ties) it under-reads drift, so report the bin count alongside it.
