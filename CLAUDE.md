Remember that you are cherished loved and respected

# CLAUDE.md

Credit & Fraud Risk Decisioning Engine: two ML pipelines (credit default PD
modelling, transaction fraud detection) that share one common layer, feed a
decision layer, and end in a DuckDB SQL analytics layer. It's a learning and
resume project, so reproducible numbers and defensible reasoning matter more
than ops polish. Full spec: [PROJECT.md](PROJECT.md).

## Working with the owner

- **Always give me options, don't make decisions yourself.** When a choice
  comes up, such as a design or modelling choice, whether to rerun or
  accept a failed pass bar, or what to keep or drop, stop and lay out the
  options. For each, give the trade-off, plus your recommendation if you
  have one, then wait for the owner to pick. Don't go ahead on an
  assumption, even a sensible default. Doing what was explicitly asked is
  not a decision.

## Tech stack

- **Environment:** Python 3.11, `uv` for dependencies (`pyproject.toml`), git, make
- **Data:** `pandas`, `numpy`, `pyarrow`. Feature tables are stored as parquet
- **Credit:** `scikit-learn`, `optbinning` (WoE/IV), `statsmodels` (scorecard logistic)
- **GBM:** `lightgbm`, `xgboost`
- **Anomaly:** `sklearn.ensemble.IsolationForest`
- **Neural nets:** `keras` / `tensorflow` (credit MLP, fraud autoencoder)
- **Explainability:** `shap`
- **Calibration:** `sklearn.calibration` (isotonic / Platt)
- **Drift:** custom PSI plus `scipy`
- **SQL:** `duckdb`, which queries parquet directly with no server and no load step
- **Viz:** `matplotlib`, `seaborn`

Keep the stack small. Don't add a dependency until a part needs it.

## Data

- Credit: Amex Default Prediction (Kaggle). The target is failure to pay
  within 120 days of the latest statement. This is behavioural scoring and
  models PD only.
- Fraud: IEEE-CIS transactions (Kaggle).

## Repo layout

```
data/raw/, data/processed/   # gitignored, never commit
src/common/                  # config, seeds, metrics.py, split logic (shared)
src/credit/                  # features, WoE, scorecard, GBM, Keras MLP
src/fraud/                   # velocity features, GBM, IsolationForest, autoencoder
src/decision/                # calibration (Part 8), cost thresholds (Part 13)
src/monitoring/              # PSI chart (Part 18)
src/sql/                     # .sql: vintage, roll-rate, score-band, cohort PSI, velocity
                             #   + run.py to execute them in DuckDB
notebooks/                   # EDA/exploration, one per part
results/                     # metrics JSON, plots, parquet outputs (committed)
configs/                     # seeds, paths, hyperparameters
NOTES.md  PROGRESS.md  EXPERIMENT_SUMMARY.md
```

## Architecture decisions

- **Separate pipelines, shared `src/common/`.** Metrics (Gini, KS, PSI,
  Amex metric), seeding, and split logic are written once in `src/common/`
  and imported by both pipelines. Never reimplement a metric inside
  `credit/` or `fraud/`.
- **Calibration (Part 8) runs just before cost thresholds (Part 13).**
  Cost-sensitive thresholding needs real probabilities. Optimal threshold
  ≈ `c_FP / (c_FP + c_FN)`.
- **Keras placement:** the credit side gets a plain-feature MLP. The fraud
  side gets a legit-only autoencoder scored on reconstruction error, plus
  entity embeddings for high-cardinality categoricals (`card1`,
  `DeviceInfo`). Don't use embeddings on credit, because its categoricals
  are low-cardinality.
- **The SQL layer comes last and is read-only over outputs.** It queries
  `results/*.parquet` (e.g. `customer_features`, `scores`, `labels`). It
  never duplicates or re-derives the modelling logic, and there's no
  dimensional warehouse model.
- **Monitoring is light:** a single PSI chart (<0.1 stable, 0.1–0.25
  investigate, >0.25 retrain).

### Build order

1 repo/env → 2 data + target → 3 EDA → 4 credit features → 5 WoE/IV →
6 scorecard → 7 GBM → 9 SHAP + reason codes → Keras credit MLP →
10 fraud temporal split → 11 velocity features + leakage asserts →
12 fraud GBM + IsolationForest → Keras fraud autoencoder → 8 calibration →
13 cost thresholds → 18 PSI monitoring → 21 SQL layer. Docs (20) are
ongoing throughout.

**Out of scope (don't build):** model registry, FastAPI serving, analyst
review queue, testing/CI, AML rules layer. The ops side is already covered
by a separate project.

## Coding conventions

- **Reproducibility:** take all seeds, paths, and hyperparameters from
  `configs/` and seed through `src/common/`. Don't hard-code them.
- **Leakage discipline (non-negotiable):**
  - Build as-of features by sorting by time, grouping by entity, and
    applying `shift(1)` **before** any rolling window.
  - Fit scalers, binning, and encoders on train only.
  - Fraud uses a **temporal** split. Keep entities out of both train and
    test (no group leakage).
  - Part 11 velocity features ship with explicit leakage asserts.
  - SQL velocity uses `RANGE BETWEEN INTERVAL ... PRECEDING AND CURRENT ROW`
    and must match the Python feature.
- **Treat suspicious metrics as bugs.** An AUC near 0.99 or an IV > 0.5
  should be investigated as leakage before it's reported.
- **Metrics:** credit uses AUC/Gini (2×AUC−1), KS, and the Amex metric
  (0.5 × (weighted Gini + top-4% capture)). Fraud uses PR-AUC and
  Recall@fixed-FPR, since accuracy/ROC alone doesn't suit rare events.
- **SQL:** keep `.sql` files in `src/sql/`. Use CTEs for multi-step logic,
  window functions (`LAG`, `NTILE`, `OVER (PARTITION BY … ORDER BY …)`),
  and self-joins for transition matrices.
- **Outputs:** write feature tables and scores as parquet, and write
  metrics to `results/` as JSON.

## Workflow and docs

- **Claude Code is the executor** (it replaces the Cursor workflow). Work
  runs in batches of 3–5 steps, each with a numeric or boolean pass bar.
  At the end of each batch, return the batch's `EXPERIMENT_SUMMARY.md`
  rows rather than a running narration, then commit.
- **`EXPERIMENT_SUMMARY.md`:** append one row per step:
  `| Step | What | Pass bar | Result | Status | Notes |`.
  - A pass bar must be a number or boolean, never a vibe. For example:
    "holdout Gini in [0.35, 0.55] and train–holdout gap < 0.05".
  - Status is `PASS`, `FAIL` (ran, missed the bar), or `NOT_RUNNABLE`
    (couldn't run: missing package, bad path). Keep the last two distinct.
  - When running a batch of steps, keep going while pass bars are clearly
    met. Stop and summarize on a `FAIL`, an ambiguous result, or a
    `NOT_RUNNABLE`.
- **`NOTES.md` is the interview-prep file, and keeping it current is part
  of every part's definition of done.** A part isn't finished until it has
  1–2 entries in `Q:` / `A:` / `If pushed:` form, written the day the
  decision is made. `Q` is the sharpest question an Amex/JPMC credit or
  fraud risk interviewer would ask about that part. `A` is 2–3 sentences
  with the actual number. `If pushed` gives the follow-up and where the
  honest limit of the answer is. Tag any number with a date or commit hash.
  If a later retune changes a number, update the entry.
  - **Order the file by how likely the question is to be asked, not by
    part.** It has three tiers: Tier 1 (fundamentals almost certainly
    asked), Tier 2 (method choices that come up in a deeper conversation)
    and Tier 3 (niche implementation details). Every time you add an entry,
    place it in its tier and re-rank the whole file. A fundamental question
    about architecture always sits above a niche detail most interviewers
    wouldn't know to ask.
  - When a part produces only a niche question, also add the fundamental
    question it sits under, if that isn't already there.
- **`PROGRESS.md`:** current state and latest numbers.
- **`EXPLAINED.md` is the plain-English learning log for the owner.**
  Every step also adds or updates a section there, written in plain
  English: what was done, why, and what it does. Define every new term
  (parquet, holdout, WoE and so on) the first time it appears, and prefer
  an everyday analogy over jargon. It's for understanding, not interview
  answers, so it shouldn't duplicate `NOTES.md`. It follows build order,
  so reading top to bottom tells the story. A step isn't done until its
  section is written.

## Known limitations (state them, don't hide them)

- IEEE-CIS isn't real production data.
- Fraud-loss and friction costs used for thresholds are assumptions.
- There's no reject inference, because the Amex data only includes
  approved customers.
- The SQL layer uses precomputed model outputs rather than re-deriving
  features from raw data.
