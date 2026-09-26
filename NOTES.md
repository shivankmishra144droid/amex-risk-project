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

### Q: How is "default" defined in your credit model?
`Part 2 · 2026-09-26 · commit 06d16eb`

A: Following Amex's definition, a customer defaults if they fail to pay the
amount due within 120 days of their latest statement, observed over an
18-month performance window after that statement. The features come from the
observation window before it: up to 13 monthly statements (Mar 2017 to Mar
2018). 118,828 of 458,913 customers (25.9%) default.
If pushed: The definition is a choice, not a fact. A 90-day definition would
label different customers bad and give a different model. The 25.9% rate is
inflated, because Amex subsampled non-defaulters at 5%, so predicted
probabilities need re-weighting before they mean anything for a real
portfolio. This is also a behavioural model of approved customers only, so
there's no reject inference.

### Q: How did you validate? Why a random split and not out-of-time?
`Part 2 · 2026-09-26 · commit 06d16eb`

A: 20% of customers (91,783) are held out once, stratified so both sides have
the same 25.9% default rate, and split by customer rather than by row, so no
customer's statements are on both sides. It's saved with a fixed seed so
every model is scored on the same holdout. All tuning happens on the 80%.
If pushed: Out-of-time validation is the industry standard, because
populations drift. Here every labelled customer shares the same statement
window (2017-03 to 2018-03). Kaggle's later-period test set was never
released with labels, so a clean out-of-time split isn't possible. That's a
stated limitation, and PSI monitoring (Part 18) partly covers drift.

### Q: How did you make sure your features don't leak the target?
`Part 4 · 2026-09-26 · commit ded4bae`

A: Four things. (1) Each customer's features summarise only their own
statements (latest, mean, min, max, std, change). (2) All of those
statements predate the default performance window. (3) The target isn't
used and nothing is fitted, so building features for train and holdout
together can't leak across the split. Anything that learns from the data
(WoE bins, scalers) is fitted on training customers only. (4) The split is
by customer, so no customer's statements are on both sides.
If pushed: Point 2 rests on Amex's data description and can't be checked
independently. Separately from leakage, the aggregation was checked for
correctness: an independent pandas recomputation of all 1,085 features for
1,000 random customers matched to float32 precision (rtol 1e-4).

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

### Q: A single feature has Gini 0.83. Isn't that leakage?
`Part 3 · 2026-09-26 · commit 06d16eb`

A: P_2 alone scores Gini −0.83 on train customers' latest statement, and 32
features exceed 0.5 on their own. It was checked rather than assumed: the
features come from statements before the performance window, and the Amex
data is known to be highly predictive (top competition models reach AUC
≈ 0.96). The negative sign just means a higher P_2 goes with lower risk.
If pushed: It isn't proven clean, only plausible. Part 5 flags every
IV > 0.5 for a closer look. Some high univariate Ginis are fragile: B_42
scores 0.69 but is 99% missing, so that number rests on about 1% of
customers.

### Q: Why aggregate the statement history instead of using the latest statement?
`Part 4 · 2026-09-26 · commit 7d76e71`

A: A single month can be noisy, and the trend often matters more than the
level. On train customers, the history mean was the strongest aggregate
overall (median |Gini| 0.21 against 0.17 for the latest value), and the
ordering holds like-for-like on the 137 columns where both are under 5%
missing. For 100 of 175 numeric source columns, some aggregate beats the
latest value by more than 0.02 Gini. The single best feature is still
P_2's latest value (Gini −0.83).
If pushed: These are univariate numbers. Aggregates are highly correlated
with each other, so the real test is whether the multivariate model improves,
which Part 7 answers. "Change" (latest minus first) was weakest (0.05),
partly because it covers different time spans: 12 months for most
customers, fewer for the ~16% with short histories, and it's 0 by
construction for single-statement customers.

### Q: How do you handle missing values?
`Part 3 · 2026-09-26 · commit 06d16eb`

A: 30 of 188 features are more than 50% missing, mostly delinquency (D_)
fields. That's likely informative, since a delinquency field is empty when
there was nothing to record. So missing isn't imputed away: WoE binning gives
it its own bin (and its own default rate), and GBMs route missing values
natively. For example, D_64 missing defaults at 29.9% against 17.8% for
`O`.
If pushed: For the Keras MLP, missing values do need filling. The plan is to
fill them and add a missing-indicator column, so the information isn't lost.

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

### Q: How did you build ~1,100 features from 5.5M rows on a 16 GB laptop?
`Part 4 · 2026-09-26 · commit 437c0e3`

A: DuckDB aggregated the parquet in 32 customer hash buckets with 4 threads
and an 8 GB memory cap (about 19 minutes). The first attempt, with 12 threads
and 8 buckets, ran out of memory, because each thread keeps its own
aggregation state for roughly 1,100 columns per customer. Output: 1.5 GB of
float32 parquet.
If pushed: "Latest value" uses `arg_max_null`, which returns the latest
statement's value even when it's null. Plain `arg_max` skips nulls and
would silently replace a missing latest value with an older one.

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
