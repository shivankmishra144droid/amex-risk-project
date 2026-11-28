# Thin wrappers around `uv run`. Targets are added as each part is built.
# On Windows, run from Git Bash with make installed, or call the uv commands directly.

.PHONY: setup check sanity-results credit-all credit-data credit-eda credit-features credit-woe credit-woe-audit credit-scorecard credit-gbm credit-explain credit-mlp

setup:
	uv sync

# Read-only: never modifies tracked files.
check:
	uv run python -m src.common.check_metrics
	uv run python -m src.common.check_io

# Re-stamp results/common/metrics_sanity.json (commit the result afterwards).
sanity-results:
	uv run python -m src.common.check_metrics --write

# The whole credit pipeline, in dependency order. This is the one place the order is
# declared: each step reads the outputs of the ones before it (see src/credit/artifacts.py).
credit-all: credit-data credit-eda credit-features credit-woe credit-woe-audit credit-scorecard credit-gbm credit-explain credit-mlp

# Part 2: raw Amex CSV -> statements parquet -> target table -> fixed holdout split.
credit-data:
	uv run python -m src.credit.ingest
	uv run python -m src.credit.target
	uv run python -m src.credit.split

# Part 3: credit EDA tables/plots, then re-execute the notebook that walks through them.
credit-eda:
	uv run python -m src.credit.eda
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_eda_credit.ipynb

# Part 4: per-customer aggregates (+ correctness checks), then train-only signal report.
credit-features:
	uv run python -m src.credit.features
	uv run python -m src.credit.feature_signal

# Part 5: WoE binning + IV (train only), recompute/stability checks, shortlist. Restartable.
credit-woe:
	uv run python -m src.credit.woe

# Part 5 audit: evidence for every IV > 0.5 feature, monotonicity, IV vs Gini ranks.
credit-woe-audit:
	uv run python -m src.credit.woe_audit

# Part 6 (run 2): WoE logistic scorecard; forward selection (sign, VIF < 5, gain >= 0.001), max 30.
credit-scorecard:
	uv run python -m src.credit.scorecard

# Part 7: LightGBM challenger; early stopping on the 20% train fold, holdout scored once.
credit-gbm:
	uv run python -u -m src.credit.gbm

# Part 9: SHAP reason codes for the GBM (LightGBM TreeSHAP), compared with the scorecard's.
credit-explain:
	uv run python -m src.credit.explain

# Part 7b: Keras MLP on raw features; early stopping on the val fold, holdout scored once.
credit-mlp:
	uv run python -u -m src.credit.mlp
