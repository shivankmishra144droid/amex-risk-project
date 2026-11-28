# Credit Default Risk Modelling — Amex Default Prediction

An end-to-end behavioural **probability-of-default (PD)** pipeline on American
Express's credit card statement data. It builds a classic **WoE logistic
scorecard** and a **LightGBM challenger** on the same leakage-safe holdout, and
records every decision and failure along the way.

## Results (91,783 holdout customers, never used for training or tuning)

| Model | Features | Gini | AUC | KS | Amex metric |
|---|---|---|---|---|---|
| Best single feature (P_2, train) | 1 | 0.833 | — | — | — |
| **WoE logistic scorecard** | 17 | **0.900** | 0.950 | 0.765 | 0.745 |
| **Keras MLP** (raw features) | 300 | **0.9225** | 0.961 | 0.793 | 0.789 |
| **LightGBM challenger** | 1,085 | **0.924** | 0.962 | 0.796 | 0.793 |

- The GBM's biggest edge is on the Amex metric (+0.048), which rewards ranking
  the **riskiest 4%** of customers, where credit-limit and collections
  decisions act.
- **No overfitting:** scorecard CV Gini 0.897 vs holdout 0.900; GBM validation
  0.922 vs holdout 0.924; MLP validation 0.920 vs holdout 0.9225.
- **The neural net nearly matches the GBM, but doesn't beat it.** That's
  typical for tabular data, and it's harder to explain.
- **Plausible, not leaky:** AUC 0.962 is in the known range for this dataset.

## Pipeline

```
16.4 GB statements CSV ──DuckDB──▶ parquet (5.5M statements, 458,913 customers)
        │
        ├─ target: default = unpaid 120 days after latest statement (25.9%)
        ├─ split:  stratified, by CUSTOMER — fit 64% / val 16% / holdout 20%
        ▼
1,085 behavioural features per customer
(last, mean, min, max, std, delta of 177 columns + categoricals + history length)
        │
        ├──▶ WoE binning + IV (train only) ──▶ 266-feature shortlist
        │        └──▶ forward-selected 17-feature logistic scorecard
        ├──▶ LightGBM on all features, early-stopped on the val fold
        │        └──▶ SHAP reason codes: top-3 "why" per holdout customer
        └──▶ Keras MLP on the top-300 raw features (imputed, scaled)
```

## What I'd highlight

- **Leakage-safe by design.** The split is by customer, not by statement row,
  so no customer's history is on both sides. Anything that learns (bins,
  feature selection, early stopping) uses train only. The holdout is scored at
  the end and every look at it is logged.
- **Missing values treated as information.** 30 of 188 raw columns are more
  than half empty. A smoke test caught that optbinning maps missing values to
  WoE 0 by default, which would silently erase that signal (D_77: 47% missing,
  true WoE −0.50).
- **A failure I kept on record.** My first scorecard passed every metric
  (Gini 0.913) but was unusable. Multicollinearity among 266 features flipped
  coefficient signs, and my drop rules cascaded until they removed **P_2**, the
  strongest feature. I redesigned selection to add features one at a time and
  never drop an incumbent: 17 features, P_2 first.
- **Explainable GBM.** Exact TreeSHAP gives every holdout customer three
  reason codes; the contributions add up to the model output to 7e-14. The
  reasons agree with the scorecard's on the main driver (P_2), and differ
  more on the secondary reasons (36% overlap excluding P_2).
- **Audited, not assumed.** 312 features had IV > 0.5, the "suspicious"
  threshold. Each got evidence instead of a verdict: a fit-vs-val stability
  check (311/312 stable), independent recomputation, and monotonicity checks.
- **Built on a 16 GB laptop.** Out-of-core DuckDB aggregation and
  column-at-a-time modelling. Every number is stamped with the git commit that
  produced it.

## Limitations (stated, not hidden)

- **No out-of-time validation.** All labelled customers share one 13-month
  window, so the holdout is a random customer split.
- **Probabilities are uncalibrated.** Amex kept only 5% of non-defaulters, so
  the 25.9% default rate is inflated. Scores rank well but aren't real PDs.
- **No reject inference.** Only approved customers appear in the data.
- **Holdout looked at twice for the scorecard** (run 1 unusable, run 2 final),
  logged with the reason. The GBM's holdout was used once.
- **One open scorecard issue:** B_18_last ends with a +0.002 coefficient
  (p = 0.77, effectively zero) after later correlated features absorbed its
  effect.

## Documentation

| File | What it is |
|---|---|
| [EXPLAINED.md](EXPLAINED.md) | Plain-English walkthrough of every step |
| [NOTES.md](NOTES.md) | Interview Q&A, ranked by how likely each question is |
| [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md) | Every step's pre-set pass bar, result, and PASS/FAIL |
| [PROGRESS.md](PROGRESS.md) | Final numbers and where each comes from |
| [PROJECT.md](PROJECT.md) | Original design spec (wider scope than what was built) |
| [notebooks/03_eda_credit.ipynb](notebooks/03_eda_credit.ipynb) | EDA walkthrough with charts |

## Run it

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). Data isn't included
(Kaggle terms): put the Amex Default Prediction `train_data.csv` and
`train_labels.csv` in `data/raw/amex/`.

```bash
uv sync
make credit-all     # or run each `uv run python -m src.credit.<step>` in Makefile order
```

Code: `src/common/` (metrics, IO, seeding, splits) and `src/credit/`
(schema, data access, artifacts, and one module per step).
