# Thin wrappers around `uv run`. Targets are added as each part is built.
# On Windows, run from Git Bash with make installed, or call the uv commands directly.

.PHONY: setup check

setup:
	uv sync

check:
	uv run python -m src.common.check_metrics
	uv run python -m src.common.check_io
