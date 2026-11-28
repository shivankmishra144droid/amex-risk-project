# Credit & Fraud Risk Decisioning Engine

> **Final scope (owner's decision, 2026-11-28): credit only. Parts 1–7, plus
> 9 (SHAP reason codes) and 7b (Keras MLP).**
> Built: data and target, EDA, 1,085 behavioural features, WoE/IV, the WoE
> scorecard, the LightGBM challenger, SHAP reason codes and a Keras MLP.
> Not built: the fraud pipeline, calibration, cost thresholds, PSI
> monitoring and the SQL layer. This file is kept as the original design spec; the README describes
> what exists.

A two-pipeline ML project for credit default prediction and transaction fraud
detection, built to develop working knowledge of credit and fraud risk
modelling for credit/fraud risk and risk-analytics roles (Amex, JPMC, and
similar).

---

## 1. Goal

- Build real, defensible expertise in credit risk (PD modelling, scorecards,
  WoE/IV) and fraud risk (temporal validation, cost-sensitive decisioning,
  anomaly detection).
- Build working SQL analytics fluency on top of the modelling work (vintage
  analysis, roll-rates, score-band monitoring) — the skill risk-analytics
  roles screen for that pure ML projects usually skip.
- Produce a resume-worthy project with real, reproducible numbers.
- Keep a running `NOTES.md` in `Q / A / if pushed` form, written at the moment
  each decision is made, so the reasoning survives past the day it was fresh.

---

## 2. Architecture

Two parallel pipelines (credit, fraud) that share common infrastructure,
converge into a decision layer, and land in a SQL analytics layer.

```
                    ┌───────────────┐         ┌───────────────┐
                    │  Credit data  │         │  Fraud data   │
                    │ Amex default  │         │  IEEE-CIS     │
                    │  prediction   │         │  transactions │
                    └───────┬───────┘         └───────┬───────┘
                            │                          │
                    ┌───────▼───────┐         ┌───────▼───────┐
                    │Credit features│         │Fraud features │
                    │ Aggregates,   │         │ Velocity,     │
                    │ WoE bins      │         │ behavioural   │
                    └───────┬───────┘         └───────┬───────┘
                            │                          │
                    ┌───────▼───────┐         ┌───────▼───────┐
                    │Credit models  │         │Fraud models   │
                    │ Scorecard,    │         │ GBM (lite     │
                    │ GBM, SHAP     │         │ scope, §4)    │
                    │               │         │               │
                    └───────┬───────┘         └───────┬───────┘
                            │                          │
                    ┌───────▼──────────────────────────▼───────┐
                    │              Decision layer               │
                    │  Calibration → cost-sensitive thresholds  │
                    └───────────────────┬───────────────────────┘
                                         │
                          ┌──────────────┼──────────────┐
                          ▼                              ▼
                ┌──────────────────┐          ┌──────────────────┐
                │ Monitoring (PSI) │          │   SQL layer       │
                │ score drift check│          │  (DuckDB)         │
                └──────────────────┘          │  vintage, roll-   │
                                               │  rate, score-band │
                                               │  monitoring,      │
                                               │  velocity-in-SQL  │
                                               └──────────────────┘

        Shared infra:  src/common/  (config, seeds, metrics, splits)
                       NOTES.md      (Q/A/if-pushed, written live)
                       PROGRESS.md   (state: what's done, current numbers)
                       EXPERIMENT_SUMMARY.md (per-step pass/fail log, see §8)
```

**Design principle:** credit and fraud are built as separate pipelines with
one shared `src/common/` layer for metrics, seeding, and split logic, so a
Gini or PSI function is written once and never drifts between the two. The
SQL layer sits on top of both — it queries the parquet outputs, it doesn't
duplicate the modelling logic.

---

## 3. Repo structure

```
amex-risk-project/
├── data/                     # gitignored — never committed
│   ├── raw/                  # Kaggle downloads
│   └── processed/            # parquet feature tables
├── src/
│   ├── common/               # config, seeds, metrics.py, split logic, io
│   ├── credit/               # feature engineering, scorecard, GBM, Keras MLP
│   ├── fraud/                # temporal split, velocity features, GBM (lite scope)
│   ├── decision/             # calibration, cost-sensitive thresholds
│   ├── monitoring/           # PSI chart
│   └── sql/                  # .sql files: vintage, roll-rate, score-band, cohort PSI, velocity
├── notebooks/                # EDA and exploration, one per part
├── results/                  # metrics json, plots — committed
├── configs/                  # seeds, paths, hyperparameters
├── CLAUDE.md                 # standing conventions for Claude Code
├── NOTES.md                  # Q / A / if-pushed, written per part
├── PROGRESS.md               # current state and numbers
├── EXPERIMENT_SUMMARY.md     # per-step pass/fail log (Claude Code writes this)
├── Makefile
└── pyproject.toml
```

---

## 4. Learning path (chosen sequence)

Full sequence, in build order. Depth marked per part.

| # | Part | Depth |
|---|---|---|
| 1 | Repo, environment, reproducibility | Full |
| 2 | Data acquisition + target definition | Full |
| 3 | EDA and data profiling | Full |
| 4 | Credit feature engineering | Full |
| 5 | WoE binning + IV analysis | Full |
| 6 | Scorecard baseline (logistic + WoE) | Full |
| 7 | GBM challenger (XGBoost/LightGBM) | Full |
| 9 | SHAP + reason codes | Full |
| — | **Keras credit challenger** (MLP, plain features) | Undecided (owner's call) |
| 10 | Fraud temporal split (+ fraud EDA) | Lite |
| 11 | Velocity features (+ leakage asserts) | Lite — a few, done properly |
| 12 | Fraud model: LightGBM only | Lite |
| 8 | Calibration (isotonic/Platt) | Light — skip points-scaling |
| 13 | Cost-sensitive thresholds | Full — the risk-native core |
| 18 | Monitoring | Light — one PSI chart only |
| **21** | **SQL analytics layer** (new — see §7) | Full |
| 20 | Docs | Ongoing — `NOTES.md`, not a polished writeup |

**Fraud is lite scope (decided 2026-11-27).** The fraud side keeps what
interviews probe: an out-of-time split, PR-AUC / Recall@FPR, a few velocity
features with leakage asserts, one LightGBM model, and a cost-based
block/allow threshold (Part 13). Cut: Isolation Forest, the Keras
autoencoder, and entity embeddings. They add build time but little
interview value over the lite version.

**Skipped (ops, not ML learning):** model registry (15), FastAPI serving (16),
analyst review queue (17), testing/CI (19), AML rules layer (14). These are
already demonstrated by the GeM Copilot project on the resume.

**Note on part order:** calibration (8) is sequenced right before cost
thresholds (13), not after part 9, because cost-sensitive thresholding
requires real probabilities — an uncalibrated GBM score of 0.8 doesn't mean
80%, so the cost sweep would be arithmetic on a meaningless number without
calibration first.

**Note on SQL layer placement:** it comes after the modelling and decision
layer are done, because it queries their outputs (scores, features) rather
than duplicating the modelling logic. It's not a rebuild — it's a second way
of interrogating the same results, which is its own skill.

---

## 5. Tool stack

| Layer | Core |
|---|---|
| Environment | Python 3.11, `uv`, git, make |
| Data | `pandas`, `numpy`, `pyarrow` |
| Credit modelling | `scikit-learn`, `optbinning`, `statsmodels` |
| GBM | `lightgbm`, `xgboost` |
| Neural nets | `keras` / `tensorflow` |
| Explainability | `shap` |
| Calibration | `sklearn.calibration` |
| Metrics / drift | custom PSI + `scipy` |
| SQL analytics | `duckdb` (queries parquet directly, no server) |
| Viz | `matplotlib`, `seaborn` |

Kept deliberately small — enough for every part above, nothing added before
it's needed. DuckDB was chosen over SQLite (too slow on aggregate-heavy
queries) and Postgres (server overhead disproportionate to the learning
goal) — it reads parquet directly with zero load step.

---

## 6. Core theory reference

### Credit risk

- **PD × LGD × EAD = expected loss.** This project models PD only.
- **Default is a chosen definition, not a fact.** Amex's target: failure to
  pay within 120 days of the latest statement. The observation window
  (history used as features) and performance window (future period watched
  for default) are both choices that shape the model.
- **Behavioural scoring** (this project) uses existing statement history;
  application scoring decides at origination with little history.

### Fraud & payments

- **Four-party model:** cardholder → merchant → acquirer → network → issuer.
  Amex is closed-loop (issuer + network), giving it richer data than a
  typical issuer.
- **Fraud types:** card-not-present (dominant), counterfeit, account
  takeover, application fraud, first-party fraud.
- **AML typologies:** structuring (splitting deposits under a reporting
  threshold), rapid in/out movement, fan-in/fan-out.

### Metrics

| Metric | Use |
|---|---|
| AUC / Gini (2×AUC−1) | Ranking quality, credit convention |
| KS | Max separation between good/bad score distributions |
| PR-AUC, Recall@fixed FPR | Rare-event problems (fraud) |
| Amex metric | 0.5 × (weighted Gini + top-4% capture) |

### WoE / IV

WoE = ln(%bads in bin ÷ %goods in bin). IV sums separation across bins.

| IV | Meaning |
|---|---|
| <0.02 | Useless |
| 0.02–0.1 | Weak |
| 0.1–0.3 | Medium |
| 0.3–0.5 | Strong |
| >0.5 | Suspicious — check leakage |

### Leakage & validation

| Type | Example |
|---|---|
| Target leakage | Feature only exists after default |
| Temporal leakage | Future data used to compute a past feature |
| Preprocessing leakage | Scaler/binning fit on train+test combined |
| Group leakage | Same entity in both train and test |

As-of features: sort by time, group by entity, `shift(1)` before any rolling
window. A suspiciously high metric (AUC 0.99) is leakage far more often than
genius.

### Cost-sensitive thresholds

Optimal threshold ≈ `c_FP / (c_FP + c_FN)`, derived by setting expected cost
of flagging equal to expected cost of not flagging. Requires calibrated
probabilities to be meaningful in currency terms.

### Monitoring

| PSI | Action |
|---|---|
| <0.1 | Stable |
| 0.1–0.25 | Investigate |
| >0.25 | Retrain likely |

---

## 7. SQL analytics layer (Part 21)

Sits on top of the parquet outputs from the modelling parts. Not a rebuild
of the modelling logic — a second, relational way of interrogating the same
results. This is the skill that risk-analytics roles (JPMC-style) screen for
more heavily than pure model-building.

**Tool:** DuckDB, querying `results/*.parquet` directly.

| Query | What it answers | Core SQL skill |
|---|---|---|
| Vintage analysis | For each origination cohort, how does cumulative default rate evolve as the cohort ages? | `GROUP BY vintage, months_on_book` + running `SUM` |
| Roll-rate matrix | What fraction of "current" customers become 30/60-days-late next month, and what fraction cure? | `LAG()` / self-join, transition matrix |
| Score-band monitoring | Per score decile: population share, observed default rate, drift over time | `NTILE()`, windowed aggregation — this is Part 18's PSI, written relationally |
| Cohort-level PSI | Score distribution shift across acquisition channel or time cohort | `NTILE()` + windowed comparison |
| Velocity-in-SQL | Recompute a Part 11 velocity feature (txns per card in trailing 24h) as a window function, leakage-safe | `COUNT(*) OVER (PARTITION BY card_id ORDER BY ts RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW)` |

**Why these five specifically:** vintage analysis and roll-rates are
bank-specific analyses a pure ML background usually hasn't touched. Score-band
monitoring and cohort PSI are the same concept as Part 18, deliberately
re-expressed in SQL to prove the concept isn't tied to one tool. Velocity-in-
SQL is a direct test of whether the leakage discipline from Part 11 survives
translation into window-function syntax — a live-coding-round staple.

**Skills this demonstrates, named plainly:** window functions (`LAG`, `LEAD`,
`NTILE`, `OVER (PARTITION BY ... ORDER BY ...)`), CTEs for multi-step logic,
self-joins for transition matrices.

**Deliberately skipped:** a full dimensional warehouse model (fact/dimension
tables, slowly changing dimensions). Disproportionate to the learning goal —
a handful of tables (`customer_features`, `scores`, `labels`) is enough to
support all five queries.

---

## 8. Claude Code autonomy workflow

Batches of steps are handed to Claude Code with an explicit autonomy
instruction, so it can run them unattended and they get reviewed only at
checkpoints rather than step by step. `CLAUDE.md` in the repo root carries
the standing conventions, so each batch prompt only needs the steps.

**Prompt template for Claude Code (used per batch of 3–5 steps):**

```
Execute steps 1–N sequentially without stopping for confirmation between
them, unless a pass-bar result is ambiguous or a run is NOT_RUNNABLE — in
those cases, stop and summarize before continuing.

For each step:
- Run it.
- Record its result against the pass bar defined for that step.
- Append one row to EXPERIMENT_SUMMARY.md (create it if it doesn't exist).
- If it passes, continue to the next step immediately.
- If it fails or is ambiguous, stop, write what you tried and why it's
  ambiguous, and wait.

Do not narrate intermediate reasoning back to the user chat between steps.
Do not ask "should I proceed?" if the pass bar was clearly met.

[STEP 1]
What: <one line>
Pass bar: <the specific number/condition that means "this worked">
...
```

**Rules for writing a step:**
- The pass bar must be a number or boolean, never a vibe. "Scorecard trains
  successfully" is not gradeable unattended; "holdout Gini in [0.35, 0.55]
  and train–holdout gap < 0.05" is.
- `NOT_RUNNABLE` (couldn't run at all — missing package, bad path) is kept
  distinct from `FAIL` (ran, result missed the bar). They need different
  responses.
- Start with small batches (3–5 steps) until Claude Code's judgment on what
  counts as "ambiguous" is trusted; widen later.

**`EXPERIMENT_SUMMARY.md` schema** (Claude Code appends to this table):

```markdown
| Step | What | Pass bar | Result | Status | Notes |
|---|---|---|---|---|---|
| 4.1 | Build customer aggregates | Row count matches labels | 458,913 rows | PASS | |
| 6.1 | Scorecard baseline | Holdout Gini 0.35–0.55 | 0.412 | PASS | train-holdout gap 0.03 |
| 6.2 | Check coef signs | All directionally sensible | 1 inverted | FAIL | B_9 negative, investigate |
```

**What comes back at the checkpoint:** the whole table after a batch finishes,
not a running narration. Reviewed as one arc — anything too-good, sign-
flipped, or off its own pass bar gets flagged before the next batch starts.
Full detail (the actual error) is only pasted for `NOT_RUNNABLE` or
genuinely ambiguous results.

---

## 9. NOTES.md format

Each part produces one or two entries, written the day the decision is made:

```
Q: [sharpest adversarial question about this part]
A: [2-3 sentences, with the actual number if there is one]
If pushed: [the follow-up question, and where the answer's honest limit is]
```

Entries with numbers should carry a date/commit hash, since retuning a model
later can make an old number quietly wrong.

**Ordering:** the file is ranked by how likely each question is to be asked,
not by build order, so revision starts with what matters most. It has three
tiers. Tier 1 holds fundamentals almost certainly asked (architecture, target,
leakage, model choice, core metrics, calibration, thresholds). Tier 2 holds
method choices that come up in a deeper conversation. Tier 3 holds niche
implementation details. Every new entry is placed in its tier and the file is
re-ranked.

---

## 10. Known, stated limitations

- PaySim/IEEE-CIS fraud data is not real production data; AML typologies
  (if added) are illustrative, not validated.
- Fraud-loss and friction-cost figures used in threshold optimization are
  assumptions, not measured figures.
- No reject inference — the credit model only sees approved-customer
  outcomes (a limitation of the Amex Kaggle data itself).
- Ops layer (serving, monitoring at scale, analyst tooling) intentionally
  not rebuilt here since it's already demonstrated in the GeM Copilot
  project.
- SQL layer queries pre-computed model outputs; it does not re-derive
  features from raw data independently of the Python pipeline.
