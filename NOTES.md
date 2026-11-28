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

### Q: What are WoE and IV, and why build the scorecard on them?
`Part 5 · 2026-09-27 · commit dcb91a7`

A: Each feature is cut into bins (for example, ranges of P_2). A bin's WoE
(weight of evidence) is the log of its share of goods over its share of
bads, so it measures how strongly that bin points to "safe" or "risky".
IV (information value) adds up how different the goods and bads are
across the bins: one number for how predictive the feature is. A WoE
scorecard feeds the bins' WoE values into a logistic regression. That
turns non-linear, missing-heavy features into a linear, monotonic and
explainable model, which is why it's the regulatory standard. Here, 1,085
features were binned on 367,130 train customers. P_2_last has the top IV,
3.70.
If pushed: The sign convention varies. optbinning uses ln(%good/%bad), so
a higher WoE means safer and every scorecard coefficient should be
negative. Binning also throws away within-bin ranking, which is one reason
a GBM usually beats a scorecard.

### Q: Your GBM beats the scorecard. Which would you deploy, and why?
`Part 7 · 2026-09-29 · commit 8eecee2`

A: On the same 91,783 holdout customers, LightGBM scores Gini 0.924 and
Amex metric 0.793. The 17-feature WoE scorecard scores 0.900 and 0.745.
That's a real gap, especially in the top-4% capture that the Amex metric
rewards. But it isn't automatically a deployment decision. The scorecard is
monotonic by construction, every point is explainable, and it's easy to
validate and get past model-risk review and adverse-action rules. I built
SHAP reason codes for the GBM (Part 9), which closes much of that gap; it
would still need monotonic constraints and stability evidence before a
regulator would accept it. In practice I'd use the scorecard as the
decision model and run the GBM as a challenger in parallel, until the GBM's
explanations and stability are proven.
If pushed: The GBM's edge is larger on the Amex metric than on Gini. It
comes from ranking the riskiest few percent better, which is exactly where
a credit-limit or collections decision acts. All three models are
uncalibrated, because Amex subsampled non-defaulters, so none of their
probabilities can be used directly without calibration.

### Q: Your GBM is a black box. How does it give reasons for a decline?
`Part 9 · 2026-11-28 · commit ac665dc`

A: SHAP. LightGBM's built-in exact TreeSHAP splits each customer's log-odds
into a baseline plus one contribution per feature, and the three features
pushing hardest towards default are that customer's reason codes. I
checked it three ways:
- **Additivity:** the contributions add up to the model output to 7e-14.
- **Direction:** P_2's SHAP moves against its value (Spearman −0.96), as its
  Gini says it should.
- **Consistency:** 8 of the top-10 features by mean |SHAP| are also top-10
  by gain.
If pushed: Among the riskiest 10% of holdout customers, the GBM and the
scorecard share a reason 99% of the time. That's mostly P_2, the GBM's first
reason for 95% of them; excluding P_2, they share one only 36% of the time.
So the models agree on the main driver but differ on secondary reasons, and
correlated features can split SHAP credit between them. SHAP explains the
model, not causation.

### Q: How did you choose the scorecard's features and handle multicollinearity?
`Part 6 · 2026-09-27 · commit 7fee9f2 (run 2)`

A: Forward selection in IV order from the 266-feature Part 5 shortlist,
which already had pairwise WoE correlation capped at 0.8. A candidate is
added only if it keeps every coefficient negative (the expected sign under
optbinning's WoE convention), keeps VIF under 5, and adds at least 0.001 to
Gini on a fixed 20% validation slice of train. Features already selected
are never dropped, and the model is capped at 30 features. Result: 17
features, P_2_last first. Holdout Gini 0.900 against 5-fold CV 0.897, KS
0.765.
If pushed: My first attempt went wrong in an instructive way. I let CV pick
the feature count (it kept rising to all 266) and then dropped wrong-signed
or high-VIF features one at a time. With 266 collinear features, signs flip
because of multicollinearity rather than because a feature is wrong. The
drops cascaded and removed P_2_last, the strongest feature (IV 3.70). The
result passed every metric but wasn't a usable scorecard. The fix was to
reject new candidates rather than remove existing features. One residue:
B_18_last's coefficient is +0.002 (p = 0.77) on the final refit, because
the correlated balance features that entered after it absorbed its effect.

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
`Part 1 · 2026-09-25 · concept only: the fraud pipeline wasn't built (final scope is credit)`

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

### Q: Did you try deep learning? Why didn't it beat the GBM?
`Part 7b · 2026-11-28 · commit d8868b9`

A: Yes, a Keras MLP on the top 300 raw features by GBM gain:
- **Preprocessing:** missing values filled with fit-fold medians, a
  missing-indicator column for each feature more than 1% missing,
  standardisation.
- **Network:** 256-128-64 with dropout, early-stopped on the validation fold.
- **Result:** holdout Gini 0.9225, just 0.002 below LightGBM (0.9244) and
  well above the scorecard (0.900), after 21 seconds of training.
That's typical for tabular data: trees already handle missing values,
non-linearity and interactions, and a neural net mostly catches up with
them. It's also harder to explain.
If pushed: The settings were fixed in advance, not tuned. It also had only
the GBM's top 300 features, so its result partly rests on the GBM's
feature ranking (fitted on the fit fold only, so it doesn't leak). Embeddings
would add little here, because the categoricals are low-cardinality.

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

### Q: 312 features have IV > 0.5, the "suspicious" threshold. How did you check them?
`Part 5 · 2026-09-27 · commit dcb91a7`

A: The rule of thumb says IV > 0.5 may mean leakage. On Amex it fires on
312 of 1,085 features because the data is genuinely very predictive. So
each flagged feature got evidence rather than a verdict:
- **Stability:** I fitted the bins on 80% of train and measured IV on the
  other 20%. 311 of 312 fell within 0.8–1.25 (the 1st–99th percentile was
  0.93–1.04).
- **Recomputation:** the IV was recomputed independently to 1e-16.
- **Monotonicity:** every numeric feature's WoE is monotonic.
- **Where the IV comes from:** I checked whether it sits in the Missing bin
  or in one small bin.
If pushed: The one failure, R_5_delta, was fragile binning rather than
leakage. Its IV of 0.62 came from one bin holding 5.003% of customers,
right at the 5% minimum bin size. On the 80% refit that bin isn't
allowed, and IV drops to 0.005. It's excluded. None of this proves there's
no leakage; it rules out the usual symptoms.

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
`O`. In the scorecard, D_77_last (47% missing) gets its own Missing-bin
WoE of −0.50, rather than the neutral 0 that optbinning uses by default.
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

### Q: Why do IV and univariate Gini rank some features very differently?
`Part 5 · 2026-09-27 · commit dcb91a7`

A: The rank correlation is 0.85 over 1,070 features, but 0.94 on the 801
features that are under 5% missing. Two things drive the gap.
- Univariate Gini was scored on non-missing rows only, while IV includes
  the Missing bin. B_42 has Gini 0.69 on the 1% of customers where it's
  filled in, but IV 0.01 across everyone.
- On sparse, tie-heavy features, IV rewards a small, very pure tail while
  Gini loses to the ties. R_5_max has 87% of values identical, IV 0.84 and
  Gini 0.27.
If pushed: Neither measure is wrong; they answer different questions.
For a scorecard, IV is the relevant one, because the model sees the bins,
missing included.

### Q: Does Amex's subsampling of non-defaulters bias WoE and IV?
`Part 5 · 2026-09-27`

A: Not in expectation. WoE and IV use only within-class shares (% of
goods and % of bads in each bin). Uniform random subsampling of goods
leaves the goods' distribution unchanged; it just adds noise. What it does
bias is the default rate (25.9%) and the logistic intercept, so predicted
probabilities are too high until they're re-weighted or calibrated.
If pushed: This assumes the 5% subsample was uniform random, which Amex
states but can't be verified.

### Q: What's the trap with missing values in optbinning's WoE transform?
`Part 5 · 2026-09-27 · commit ddb25b2`

A: By default, `transform(metric="woe")` maps missing values to WoE 0, not
to the Missing bin's WoE. The binning table's IV counts the missing-value
signal, but the model input silently drops it. D_77_last is 47% missing,
and its Missing bin has WoE −0.50. A smoke test caught this before the full
run. The fix is `metric_missing="empirical"`, and a recompute check
confirms IV from the transformed column matches the table.
If pushed: Tiny Missing bins get noisy empirical WoE. 5 features have a
Missing bin under 500 customers with |WoE| > 1, and 2 of those are
shortlisted (S_23_last, S_25_max). The effect is small, but worth watching.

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
