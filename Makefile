# Thin wrappers around `uv run`. Targets are added as each part is built.
# On Windows, run from Git Bash with make installed, or call the uv commands directly.

.PHONY: setup check

setup:
	uv sync

check:
	uv run python -c "import src.common.config, src.common.seed; print('ok')"
