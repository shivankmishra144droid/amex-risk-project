# What's going on, in plain English

A running, jargon-free explanation of what this project does, step by step:
what was done, why, and what it's for. New sections are added as each step
is built, so reading top to bottom follows the project's story.

For interview answers, see `NOTES.md`. For raw pass/fail numbers, see
`EXPERIMENT_SUMMARY.md`. This file is for understanding.

---

> **Final scope:** credit only. Parts 1–7, plus SHAP reason codes (Part 9)
> and a Keras neural network (Part 7b). The fraud pipeline and the other later
> parts described below were planned but not built.

## The big picture

A bank has two everyday risk questions:

1. **Credit:** "Will this customer fail to pay back what they owe?" If the
   bank can predict it, it can lower a credit limit, offer a payment plan, or
   decline more credit before the loss happens.
2. **Fraud:** "Is this card transaction really the cardholder?" If the bank
   can predict it, it can block or check the payment before money is lost.

This project builds a model for each question using real, public data:

- **Credit:** Amex's own dataset of monthly credit card statements, with a
  label saying which customers later defaulted.
- **Fraud:** the IEEE-CIS dataset of online card transactions, with a label
  saying which ones were fraud.

Then it turns the models' scores into actual decisions (approve, flag,
block), checks whether the models stay stable over time, and re-examines
everything with SQL, which is how risk-analytics teams do much of their work.

---

## Part 1 — Setting up (done)

**What:** Created the project folder, the Python environment, and the shared
code that both pipelines use.

**Why:** So every number can be reproduced exactly. Anyone can clone the repo,
run the same code with the same random seed, and get the same result.

**Things worth knowing:**

- **`uv`** installs the exact Python packages listed in `pyproject.toml`
  (and pins their versions in `uv.lock`), so the environment is identical
  every time.
- **Random seed:** many ML steps involve randomness (shuffling, splitting,
  initialising a neural network). Fixing the "seed" makes the randomness
  repeat identically, so results don't change between runs by accident.
- **Shared metrics (`src/common/metrics.py`):** the functions that score a
  model are written once and used by both the credit and the fraud side, so
  "Gini" means exactly the same thing everywhere. They were tested on fake
  data where the right answer is known (for example, a perfect model must
  score Gini = 1) before being trusted.
- Every results file records the **commit** (the exact code version) and
  **date** that produced it, so an old number can never be confused with a
  new one.

### What the metrics mean

Every model gives each customer or transaction a **score**: higher means
riskier.

| Metric | Plain-English meaning |
|---|---|
| **AUC** | Pick one bad and one good customer at random. AUC is the chance the model scores the bad one higher. 0.5 = coin flip, 1.0 = perfect. |
| **Gini** | 2 × AUC − 1. Same information, rescaled so random = 0 and perfect = 1. The traditional number in credit risk. |
| **KS** | Sort everyone by score and track the running % of bads found and % of goods found. KS is the biggest gap between the two, i.e. how cleanly the model separates them at its best cut-off. |
| **Amex metric** | Amex's competition score: half weighted Gini, half "what share of all defaulters are in our riskiest 4% of customers". |
| **Precision** | Of the transactions we flagged, how many really were fraud? |
| **Recall** | Of all the fraud, how much did we catch? |
| **PR-AUC** | How well the model keeps precision and recall high together. Used for fraud because fraud is rare. A random model scores about the fraud rate (~0.035). |
| **Recall@FPR** | "If we may wrongly flag only 1% of genuine transactions, how much fraud do we catch?" The number an operations team cares about. |
| **PSI** | Has the population changed since the model was trained? Below 0.1 is stable; above 0.25 means retraining is likely needed. |

---

## Part 2 — Getting the credit data ready (done)

### The raw data

The Amex training file (`train_data.csv`, 16.4 GB) has one row per customer
per monthly statement: about 5.5 million rows for roughly 459,000 customers,
with up to 13 statements each. It has 190 columns:

- `customer_ID`: an anonymised customer code.
- `S_2`: the statement date.
- 188 anonymised features, grouped by their first letter: **D** =
  delinquency (late payments), **S** = spend, **P** = payment, **B** =
  balance, **R** = risk. Amex hid the real meaning of each column, so the
  model has to learn from patterns rather than from knowing, say, "this
  column is the credit limit".

A separate small file, `train_labels.csv`, says for each customer whether they
defaulted (1) or not (0).

### What is parquet, and why convert to it?

A **CSV** is plain text: every number is stored as characters, row by row.
To read one column, the computer has to read the whole file.

**Parquet** is a compressed file format that stores data **column by column**,
with each column's type (number, date, text) recorded. That means:

- **Much smaller:** the 16.4 GB CSV should shrink to a few GB.
- **Much faster to read:** if a query only needs 5 of the 190 columns, only
  those 5 are read from disk.
- **No type guessing:** a date stays a date and a number stays a number,
  instead of being re-parsed from text every time.

Your laptop has about 16 GB of memory, so loading the 16.4 GB CSV directly
with pandas would crash it. Converting it once to parquet solves that for
every later step.

### What is DuckDB?

**DuckDB** is a database that runs inside Python, with no server to install
or manage. You write SQL and it runs directly on CSV or parquet files.

It's useful here for two reasons:

1. **It can process files bigger than memory.** It reads the CSV in pieces
   and writes the parquet as it goes, instead of loading everything at once.
   That's how the 16.4 GB file gets converted on a 16 GB laptop.
2. **It's the tool for the SQL layer later** (Part 21), where the same data
   gets analysed with SQL queries, a core skill for risk-analytics roles.

### What is the target table?

The **target** is the thing the model is trying to predict. Here it's
"did this customer default?": 1 for yes, 0 for no.

The **target table** is a clean, one-row-per-customer table:
`customer_ID` → `target`. Every model in the credit pipeline learns from it
and is scored against it.

"Default" has a precise definition: **the customer failed to pay the amount
due within 120 days of their latest statement**. That's Amex's choice, not a
law of nature. A different definition (say, 90 days) would label different
customers as bad and produce a different model. So the definition is written
down and checked, not assumed.

About **26%** of customers in this data defaulted. That's far higher than a
real credit card portfolio, because Amex deliberately included more
defaulters to make the data useful for learning.

### What is a holdout split?

If you test a model on the same customers it learned from, it looks
brilliant, because it has partly memorised them. That tells you nothing about
how it will do on new customers.

So before any modelling, the customers are split once, at random:

- **Training set (80%):** the model learns from these, and all tuning happens
  here.
- **Holdout set (20%):** locked away and used only at the very end, to get
  an honest score on customers the model has never seen.

Rules that make the holdout trustworthy:

- **Split by customer, not by row.** Each customer has up to 13 statement
  rows. If some rows went to training and others to holdout, the model would
  already "know" that customer when tested, which is a form of cheating
  called **leakage**.
- **Stratified:** both sets keep the same ~26% default rate, so neither side
  is accidentally easier.
- **Fixed seed:** the split is saved to a file and reused by every model, so
  the scorecard, GBM and neural network are all compared on exactly the same
  holdout customers.

### What happened when we ran it

- **Conversion:** the 16.4 GB CSV became a **3.0 GB** parquet file in about
  80 seconds. The row counts were checked on both sides: 5,531,451 rows in,
  5,531,451 rows out, nothing lost or duplicated.
- **Target table:** 458,913 customers, of whom **118,828 defaulted (25.9%)**.
  Every customer with statements has a label and vice versa, so no one is
  silently dropped.
- **Holdout split:** **367,130 training** customers and **91,783 holdout**
  customers, both with exactly a 25.9% default rate. Running it again gives
  exactly the same split.

**Why a random split rather than a date-based one?** Banks usually test on a
*later* time period ("out-of-time"), because customers change over time.
Here, every labelled customer comes from the same 13-month window, so there's
no later period to test on. That's a known limitation of this dataset, and
it's written down as one.

---

## Part 3 — Exploring the credit data (done)

**What:** Before building any model, we looked at the data to learn what's
in it: what's missing, how much history each customer has, and which columns
seem to matter. This is called **EDA** (exploratory data analysis). The
walkthrough with charts is in `notebooks/03_eda_credit.ipynb`.

**Why:** So that modelling decisions are based on what the data actually
looks like, not assumptions. Also, surprisingly good results are more often
a bug than a breakthrough, so it helps to know early what "normal" looks like.

**One rule we followed:** anything that uses the default labels was worked
out on the **training customers only**. If we'd looked at the holdout
customers to decide which columns are useful, the final holdout score would
be slightly flattering, because we'd have peeked at the answers.

### What we found

1. **Most customers have a full year of history, and they're safer.** 84%
   of customers have all 13 monthly statements, and they default at 23%.
   Customers with shorter histories default at 31–46%. So "how many
   statements does this customer have?" is itself a useful piece of
   information, and it'll become a feature.

2. **Lots of gaps, and the gaps mean something.** 30 of the 188 columns are
   more than half empty, mostly delinquency (late-payment) columns. A
   delinquency field is probably empty because there was no delinquency to
   record. So an empty value is information in itself, and we won't just
   fill it in with an average (which would erase that information).

3. **Some columns are very predictive on their own.** We measured each
   column's Gini *by itself*, using each customer's most recent statement.
   The best, **P_2 (a payment column), scores −0.83**. The minus sign means
   "higher P_2 = safer customer". 32 columns score above 0.5 on their own.

   Numbers that good can be a warning sign of **leakage** (the data
   accidentally containing the answer). Here it looks genuine: these
   columns come from before the default period, and this dataset is known
   to be very predictive. We'll keep checking in the next parts.

4. **A strong number from very few customers isn't trustworthy.** Column
   B_42 scores 0.69, but it's filled in for only about 1% of customers. A
   good score on 1% of people says little about everyone else.

5. **The two text columns matter too.** For example, customers with D_63 =
   "CR" default at 18%, while "CL" defaults at 31%. These columns have only
   4–6 possible values, which is why the credit model doesn't need the
   fancier "embedding" technique that the fraud side will use.

**What this means for the next step (features):** add the statement count,
keep "missing" as information, and summarise each customer's history (latest
value, average, lowest, highest, how much it varies, and whether it's rising
or falling).

---

## Part 4 — Turning each customer's history into features (done)

**What:** Each customer has up to 13 monthly statements, but a model needs
**one row per customer**. So each customer's history was summarised into a
single row of **features** (the inputs a model learns from).

For each of the 177 numeric columns, we worked out six summaries:

| Summary | What it captures | Everyday analogy |
|---|---|---|
| **last** | The value on the most recent statement | Your latest bank balance |
| **mean** | The average over the whole history | Your typical balance |
| **min** / **max** | The lowest and highest values | Your worst and best month |
| **std** | How much it bounces around | Steady earner vs. up-and-down |
| **delta** | Latest minus first | Getting better or worse over the year |

For the 11 **categorical** columns (labels such as "CO" or "CR" rather than
amounts), an average makes no sense, so we kept the **latest value** and **how
many different values** the customer had. We also added **n_statements**
(how many statements the customer has).

That's **1,085 features per customer**, in a 1.5 GB file.

**Why:** The model can't learn from 13 separate rows per person. Summarising
also captures things a single month can't: a customer whose balance keeps
climbing is different from one who had a single bad month.

### Is this cheating (leakage)?

No. Each customer's features are built only from **their own** statements,
which all come from **before** the period when default was measured. The
default labels weren't used at all, and nothing "learned" from the data.
So it's safe to build these features for training and holdout customers
alike.

(That changes in Part 5. Anything that learns from the data, such as
choosing bins based on default rates, must be fitted on the training
customers only.)

### How we checked it's correct

- **Shape:** exactly one row for each of the 458,913 customers, with the
  expected 1,086 columns. No column is completely empty, and there are no
  infinite values (a sign of dividing by zero somewhere).
- **Independent re-calculation:** we picked 1,000 random customers and
  re-calculated all 1,085 features a completely different way, with plain
  pandas instead of DuckDB. Every one matched. If the fast method had a bug,
  the two would disagree.

### What went wrong along the way

- **The first attempt ran out of memory.** DuckDB was using 12 threads (12
  workers in parallel), and each worker kept its own running totals for
  about 1,100 columns. Together that exceeded the 8 GB cap. The fix was
  fewer workers (4) and smaller batches of customers (32 batches instead
  of 8). Slower, about 19 minutes, but it fits on a laptop.
- **A subtle trap:** for "latest value", the obvious DuckDB function skips
  empty values and returns the most recent **non-empty** one. That would
  quietly replace "missing this month" with an old number. Since we
  learned in Part 3 that missing means something, we used a version that
  keeps the gap (`arg_max_null`).

### What we learned (training customers only)

We measured each feature's Gini on its own:

- **History helps.** For 100 of the 175 numeric source columns, some summary beats
  the latest value by a noticeable margin (more than 0.02 Gini).
- **The average is the most useful summary overall**, then max, then last.
  We double-checked this on the 137 columns that are almost never empty, so
  that both summaries are judged on the same customers, and the order held.
  **Delta is the weakest.** Partly that's because "change over the year"
  means different things for customers with 13 months of history and
  customers with 2.
- **The single best feature is still P_2's latest value** (Gini −0.83),
  with its min and mean close behind.
- **Customers with more statements are safer** (n_statements Gini −0.12),
  matching what Part 3 found.

These are one-feature-at-a-time numbers. Many of these features overlap
heavily (P_2's mean and min tell similar stories), so the real test of
whether all this helps is when the models combine them in Parts 6–7.

---

## Part 5 — Bins, WoE and IV: finding the useful features (done)

**What:** A traditional credit **scorecard** doesn't use raw numbers. It
first chops each feature into a handful of ranges called **bins** (for
example, "P_2 below 0.22", "0.22 to 0.35", and so on), then scores each bin
by how risky its customers are.

- **WoE (weight of evidence)** is that score for one bin. It compares the
  share of good customers in the bin with the share of bad customers. In
  the convention used here, **a positive WoE means safer than average and a
  negative WoE means riskier**. For P_2, the riskiest bin (89% of those
  customers defaulted) has WoE −3.16.
- **IV (information value)** adds up how different the good and bad
  customers look across all the bins of one feature. **One number for "how
  useful is this feature?"** Rough guide: below 0.02 useless, 0.1–0.3
  medium, above 0.5 very strong (or suspiciously strong).

**Why bins?** They make the model simple and explainable: "you lost points
because your payment ratio falls in the riskiest band". Regulators and risk
teams like that. Bins also handle messy data: missing values get their own
bin, and extreme values don't distort anything.

**One rule:** the bins are **fitted on training customers only**. Choosing
bins involves looking at who defaulted, so fitting them on holdout
customers would leak the answers.

### Two traps we caught before running it

A quick test on 4 features, before touching all 1,085, found:

1. **The tool quietly ignores missing values unless told otherwise.** When
   converting data into WoE, it gives every missing value a neutral score
   of 0 by default. But in D_77, 47% of customers are missing, and those
   customers are noticeably riskier (their bin's real WoE is −0.50). Using
   the default would have thrown that information away. We switched the
   setting so missing values keep their real score.
2. **The sign is flipped compared with some textbooks.** Here, higher WoE
   means safer. That matters for Part 6: every weight in the scorecard
   should come out **negative** (riskier bins push the default probability
   up). A positive weight will be a red flag.

### What we found

- **All 1,085 features were binned**, with no failures, in about 9 minutes.
  The data was read one column at a time because the laptop had only about
  1 GB of free memory at the time.
- **Spread of usefulness:** 203 features are basically useless (IV below
  0.02), and **312 are "very strong" (IV above 0.5)**. The strongest is
  P_2's latest value, with IV 3.70.
- **Is "very strong" suspicious?** The textbook says IV above 0.5 might
  mean leakage. So we tested every one of those 312:
  - **Stable?** We re-fitted each on 80% of the training customers and
    measured it on the other 20%. **311 of 312 held up.** The odd one out,
    R_5_delta, depended on a bin sitting exactly at the minimum allowed
    size (5.003% of customers against a 5% limit). With slightly less
    data, that bin wasn't allowed any more and the feature's value
    collapsed. That's a fragile feature, not leakage, and it was dropped.
  - **Correct?** We re-calculated IV a different way for 20 features, and
    every one matched.
  - **Sensible?** Every feature's bins go steadily from risky to safe (or
    the reverse), with no zig-zags.
- **Shortlist for the scorecard:** features with IV of at least 0.1 that
  aren't near-copies of each other. When two features were more than 80%
  correlated, we kept the more useful one. **266 features** made it.

### The audit, and one check that "failed"

We compared each feature's IV rank with its Gini rank from Part 4, expecting
the two to agree (the pass bar was a correlation of at least 0.9). They
agreed at **0.85**, so the check technically failed. Looking into why:

- **Mostly-empty features.** Part 4's Gini only looked at customers who had
  a value, while IV looks at everyone, missing included. B_42 looked
  brilliant in Part 4 (Gini 0.69), but it's filled in for only 1% of
  customers, so across everyone its IV is a tiny 0.01. IV is the more honest
  number here. On features that are rarely missing, the two agree at 0.94.
- **Features that are mostly one value.** For R_5, 87% of customers have
  the same value, but a small group at the extreme defaults 91% of the
  time. IV loves that small, very risky group. Gini, which ranks everyone,
  gets little from all the tied values.

So the "failure" is two measuring sticks behaving differently, not a bug.
It's recorded as a FAIL with the explanation, rather than quietly
changing the pass bar after the fact.

**A small trade-off to know about:** bins must hold at least 5% of
customers, which keeps them stable. The cost is that a very rare but very
risky group (under 5%) can't get its own bin. That cost one feature,
R_5_last, its signal.

---

## Part 6 — The scorecard (run 2 done; one small decision open)

**What:** The first real model. A **logistic regression** takes each
customer's WoE values (from Part 5), multiplies each by a **weight**, adds
them up and turns the total into a probability of default. This is the
classic bank **scorecard**: simple, explainable, and the baseline every
fancier model has to beat.

**How good is it?** On the 91,783 holdout customers it has never seen, it
scores **Gini 0.900**. That's much better than the best single feature
(0.833), and about the same as on training customers (0.897), so it isn't
just memorising.

### What went wrong the first time (and why it's worth knowing)

The first attempt (run 1) used these rules:

1. Try different numbers of features and keep the fewest that score about
   as well as the best.
2. Every weight must be negative (in our WoE convention, a positive weight
   would mean "safer bin = riskier customer", which makes no sense). If
   any is positive, remove that feature and refit.
3. If two features overlap too much (VIF, a measure of overlap, of 5 or
   more), remove one.

That went wrong. The score kept creeping up with more features, so rule 1
kept **all 266**. With 266 heavily overlapping features, the weights go
haywire. Features "fight" over the same information, so some weights flip
positive for no real reason. Rules 2 and 3 then removed features one at a
time and set off a chain reaction. **153 features were removed, including
P_2, the single best feature in the dataset.** The result passed every
numerical check (holdout Gini 0.913) but wasn't a scorecard anyone would
use: 113 features and no P_2.

**The fix (run 2)** turned it around: instead of starting big and removing
features, **start empty and add features one at a time**, best first. A
new feature is only let in if it makes the model noticeably better, keeps
every weight negative, and doesn't overlap too much. Features already in
are never kicked out, and the model stops at 30. Result: **17 features,
with P_2 first**, and a model you could explain line by line.

This meant scoring the holdout customers a **second time**, which is
recorded openly. Every look at the holdout slightly weakens its honesty,
so this is the last one for this model.

### The one open issue

One feature, **B_18_last**, ended up with a weight of +0.002. That's
technically positive, but statistically indistinguishable from zero. It
got in early, and then later features about similar balance information
took over its job. So it now contributes nothing. The rule says every
weight must be negative, so this counts as a failed check. The obvious fix
is to remove it, which would mean re-fitting.

**Decision:** we moved on to Part 7 with run 2 as it is. B_18_last's
failure stays on record, and dropping it is still an option later.

---

## Part 7 — The challenger: a gradient-boosted model (done)

**What:** A **GBM (gradient boosting machine)**, here **LightGBM**, builds
hundreds of small decision trees one after another. Each tree focuses on
the customers the previous trees got wrong. It uses **all 1,085 features
directly**, with no bins or WoE, and it handles missing values and
non-linear patterns by itself.

**Why:** The scorecard is the "safe, explainable" baseline. The GBM
answers the question every risk team asks: **how much accuracy are we
giving up for that explainability?**

### How it was trained (and kept honest)

- It learned from **80% of the training customers**.
- The other **20% of training customers** acted as a referee, and training
  stopped when the referee's score stopped improving (**early stopping**).
  That happened after 413 trees, in about 2 minutes. Stopping there prevents
  the model from memorising the training customers.
- The **holdout customers were used exactly once**, at the very end.
- The settings (tree size, learning speed and so on) were fixed in advance
  and not tweaked to chase a better holdout score.

### Results on the holdout

| | Scorecard | GBM |
|---|---|---|
| Gini | 0.900 | **0.924** |
| KS | 0.765 | **0.796** |
| Amex metric | 0.745 | **0.793** |

- **The GBM wins clearly.** The biggest gap is on the Amex metric (+0.048),
  which rewards catching defaulters among the riskiest 4% of customers,
  exactly where a bank acts.
- **It isn't overfitting.** The referee customers scored 0.922 and the
  holdout 0.924, nearly identical.
- **It isn't suspiciously good.** An AUC of 0.962 is in the expected range
  for this dataset. A leakage bug usually shows up as something like 0.99.
- **It agrees with everything so far.** P_2 is by far its most useful
  feature (38% of all its learning), just as in Parts 3–5.

### So why not just use the GBM?

Because a bank has to **explain** its decisions. If a customer's credit
limit is cut, regulators require a reason ("your balance has been rising").
A scorecard gives that for free: each feature adds or removes a known
number of points. A GBM is a black box of 413 trees. **Part 9 (SHAP)**
opens that box, working out for each customer which features pushed their
score up or down, so the GBM can give reasons too.

One more thing both models still lack: their probabilities aren't
trustworthy yet. Amex kept only 5% of the good customers, so the models
think defaults are far more common than they really are. **Part 8
(calibration)** fixes that before any money-based decisions.

---

## Part 9 — Making the GBM explain itself: SHAP (done)

**What:** For every holdout customer, **SHAP** splits the GBM's score into
one piece per feature: "this customer's low P_2 pushed their risk up by
this much, their balance pushed it down by that much". The three biggest
pushes towards default are that customer's **reason codes**, the "because..."
a bank must give when it declines someone or cuts their limit.

**Why:** The GBM was the most accurate model but a black box. A bank can't
use a model it can't explain, so this closes the main gap between "accurate"
and "usable".

**How we checked it works:**
- **The pieces add up.** Each customer's pieces add up exactly to the
  model's output (error 0.00000000000007).
- **It makes sense.** For P_2, the strongest feature, a higher value always
  pushes risk down, matching everything we found in Parts 3–5.
- **It agrees with the GBM's own importance ranking** for 8 of the top 10
  features.

**What we learned:** among the riskiest 10% of customers, both the GBM and
the scorecard name a shared reason 99% of the time. But that's mostly P_2,
which tops the GBM's list for 95% of them. Leave P_2 out, and their other
reasons overlap only 36% of the time. Both models agree on the main driver
but tell slightly different stories after that.

---

## Part 7b — A neural network: Keras MLP (done)

**What:** A third model, a small **neural network**, given the 300 most
useful raw features. Neural nets need tidy inputs, so:
- **Missing values** were filled with typical (median) values.
- **A yes/no "was missing" column** was added for 144 features, so the
  information isn't lost.
- **Everything was rescaled** to a similar range.

All of that used the fit customers only.

**Results on the holdout:**

| | Scorecard | Neural net | GBM |
|---|---|---|---|
| Gini | 0.900 | **0.9225** | 0.924 |

**Why it matters:** the neural net almost matches the GBM, but doesn't beat
it, and it's harder to explain. That's the usual finding on table-shaped
data like this. It gives a solid, evidence-backed answer to "did you try
deep learning?".
