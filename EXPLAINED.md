# What's going on, in plain English

A running, jargon-free explanation of what this project does, step by step:
what was done, why, and what it's for. New sections are added as each step
is built, so reading top to bottom follows the project's story.

For interview answers, see `NOTES.md`. For raw pass/fail numbers, see
`EXPERIMENT_SUMMARY.md`. This file is for understanding.

---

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

## Part 2 — Getting the credit data ready (in progress)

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
