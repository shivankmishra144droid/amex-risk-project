# Credit & Fraud Risk Decisioning Engine

Two ML pipelines — credit default prediction (Amex Default Prediction) and
transaction fraud detection (IEEE-CIS) — sharing a common metrics/splits
layer, converging into a calibrated, cost-sensitive decision layer, and
interrogated through a DuckDB SQL analytics layer (vintage, roll-rate,
score-band monitoring, velocity-in-SQL).

**Status:** Part 1 (repo and environment). Current numbers live in
[PROGRESS.md](PROGRESS.md); per-step results in
[EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md). Design and rationale:
[PROJECT.md](PROJECT.md).

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Data is not included (Kaggle terms). Download the Amex Default Prediction and
IEEE-CIS Fraud Detection datasets into `data/raw/amex/` and `data/raw/ieee/`.
