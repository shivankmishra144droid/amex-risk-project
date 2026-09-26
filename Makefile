# Thin wrappers around `uv run`. Targets are added as each part is built.
# On Windows, run from Git Bash with make installed, or call the uv commands directly.

.PHONY: setup check sanity-results credit-data

setup:
	uv sync

# Read-only: never modifies tracked files.
check:
	uv run python -m src.common.check_metrics
	uv run python -m src.common.check_io

# Re-stamp results/common/metrics_sanity.json (commit the result afterwards).
sanity-results:
	uv run python -m src.common.check_metrics --write

# Part 2: raw Amex CSV -> statements parquet -> target table -> fixed holdout split.
credit-data:
	uv run python -m src.credit.ingest
	uv run python -m src.credit.target
	uv run python -m src.credit.split
