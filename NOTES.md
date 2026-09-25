# Notes — interview prep

Q / A / If pushed, written the day each decision is made. Numbers carry a
date or commit hash.

**Ordered by how likely the question is to be asked, not by build order.**
Revise top-down: Tier 1 first. Each time an entry is added, place it in its
tier and re-rank within the tier. Move existing entries when a new one
changes their relative likelihood.

- **Tier 1 — Almost certainly asked.** Fundamentals that any credit/fraud
  risk interviewer knows and will probe: architecture, the target
  definition, leakage and validation, model choice, core metrics
  (Gini/KS/PR-AUC), calibration, thresholds.
- **Tier 2 — Likely if the conversation goes deeper.** Specific method or
  tool choices that a practitioner would recognise: WoE vs raw features,
  isotonic vs Platt, PSI, the choice of DuckDB, and so on.
- **Tier 3 — Niche.** Implementation details that most interviewers won't
  raise. Know them, but revise them last.

Each entry is tagged `Part N · date/commit`.

---

## Tier 1 — Almost certainly asked

### Q: Why use Gini and KS for the credit model rather than accuracy?
`Part 1 · 2026-09-25 · numbers pending Parts 6–7`

A: Gini (2×AUC−1) measures how well the score ranks bads above goods, across
every cut-off, which is what a credit scorecard is used for. It's the
convention in credit risk. KS is the maximum gap between the cumulative
score distributions of goods and bads. Accuracy is misleading with a ~26%
default rate and says nothing about ranking.
If pushed: Gini says nothing about whether the probabilities are right. A
model can rank perfectly and still be badly miscalibrated. That's why
calibration (Part 8) comes before cost-based thresholds (Part 13).

### Q: Why PR-AUC rather than ROC-AUC for fraud?
`Part 1 · 2026-09-25 · numbers pending Part 12`

A: Fraud is rare (IEEE-CIS is ~3.5% fraud). ROC-AUC's false-positive rate
divides by the huge number of legitimate transactions, so a model can score
a high ROC-AUC while most of its alerts are false. Precision measures alert
quality directly, and a random model's PR-AUC equals the fraud rate, which
makes the baseline obvious.
If pushed: Operationally, the question is how much fraud you catch within an
alert budget. That's Recall@fixed-FPR, which is also reported. See the
Tier 3 entry on how PR-AUC is computed.

---

## Tier 2 — Likely if the conversation goes deeper

### Q: Why DuckDB for the SQL layer rather than SQLite or Postgres?
`Part 1 · 2026-09-25`

A: It reads the parquet outputs directly with no load step and is fast on
aggregate-heavy window queries; SQLite is slow there and Postgres adds server
overhead that doesn't serve the learning goal.
If pushed: At production scale the same queries would run on a warehouse
(Snowflake/BigQuery/Spark SQL); the SQL is standard enough to port, but
DuckDB's `RANGE BETWEEN INTERVAL` syntax may need adapting.

---

## Tier 3 — Niche

### Q: How does your PSI bin, and what happens with tied or zero-inflated scores?
`Part 1 · 2026-09-25`

A: Bin edges are the inner deciles of the reference distribution, deduplicated,
with open outer edges, so ties collapse bins instead of creating empty ones.
Empty bins are floored at 1e-6. PSI(x,x)=0 on six distribution shapes; a
0.5-sd shift reads 0.236. (2026-09-25)
If pushed: PSI depends on the number of bins and the floor. With fewer bins
(heavy ties) it under-reads drift, so report the bin count alongside it.

### Q: Your PR-AUC: trapezoidal or average precision? Why does it matter?
`Part 1 · 2026-09-25`

A: Average precision (sklearn `average_precision_score`), which is step-wise.
Trapezoidal interpolation of the PR curve is optimistic, because linear
interpolation between PR points isn't achievable. (2026-09-25)
If pushed: AP and trapezoidal PR-AUC differ mostly with few positives. For
reporting fraud, Recall@fixed-FPR is the number that maps to an operating point.
