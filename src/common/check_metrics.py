"""Sanity checks for src/common/metrics.py. Run: uv run python -m src.common.check_metrics

Exits non-zero if any check fails. Read-only by default; pass --write to record
the numbers in results/common/metrics_sanity.json (a committed file, so only
re-stamp it deliberately, e.g. after changing metrics.py).
"""

import argparse
import sys

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_config
from src.common.io import write_metrics
from src.common.metrics import amex_metric, gini, ks, pr_auc, psi, recall_at_fpr
from src.common.seed import set_seed


# Kaggle reference implementation of the competition metric, copied verbatim
# (signature and body) from the notebook linked on the competition's
# Evaluation page:
#   https://www.kaggle.com/competitions/amex-default-prediction/overview/evaluation
#   -> "Amex Competition Metric (Python)", https://www.kaggle.com/code/inversion/amex-competition-metric-python
# Expects DataFrames with columns 'target' and 'prediction'.
# Transcribed, not byte-diffed: the page is JS-rendered and couldn't be fetched
# (2026-09-25). Re-verify with `kaggle kernels pull inversion/amex-competition-metric-python`
# once Kaggle credentials exist (Part 2).
def amex_metric_reference(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> float:

    def top_four_percent_captured(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> float:
        df = (pd.concat([y_true, y_pred], axis='columns')
              .sort_values('prediction', ascending=False))
        df['weight'] = df['target'].apply(lambda x: 20 if x==0 else 1)
        four_pct_cutoff = int(0.04 * df['weight'].sum())
        df['weight_cumsum'] = df['weight'].cumsum()
        df_cutoff = df.loc[df['weight_cumsum'] <= four_pct_cutoff]
        return (df_cutoff['target'] == 1).sum() / (df['target'] == 1).sum()

    def weighted_gini(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> float:
        df = (pd.concat([y_true, y_pred], axis='columns')
              .sort_values('prediction', ascending=False))
        df['weight'] = df['target'].apply(lambda x: 20 if x==0 else 1)
        df['random'] = (df['weight'] / df['weight'].sum()).cumsum()
        total_pos = (df['target'] * df['weight']).sum()
        df['cum_pos_found'] = (df['target'] * df['weight']).cumsum()
        df['lorentz'] = df['cum_pos_found'] / total_pos
        df['gini'] = (df['lorentz'] - df['random']) * df['weight']
        return df['gini'].sum()

    def normalized_weighted_gini(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> float:
        y_true_pred = y_true.rename(columns={'target': 'prediction'})
        return weighted_gini(y_true, y_pred) / weighted_gini(y_true, y_true_pred)

    g = normalized_weighted_gini(y_true, y_pred)
    d = top_four_percent_captured(y_true, y_pred)

    return 0.5 * (g + d)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write", action="store_true",
        help="write results/common/metrics_sanity.json (default: print only)",
    )
    args = parser.parse_args()

    cfg = load_config()
    seed = set_seed(cfg)
    rng = np.random.default_rng(seed)
    checks = {}

    # Gini: perfect / random / inverted, on a ~26% default rate like Amex.
    n = 200_000
    y = (rng.random(n) < 0.26).astype(int)
    perfect = y + rng.random(n) * 0.5  # every bad above every good, no ties
    checks["gini_perfect"] = (gini(y, perfect), abs(gini(y, perfect) - 1) < 1e-12)
    g_rand = gini(y, rng.random(n))
    checks["gini_random"] = (g_rand, abs(g_rand) <= 0.01)
    checks["gini_inverted"] = (gini(y, -perfect), abs(gini(y, -perfect) + 1) < 1e-12)

    # PSI(x, x) = 0 across differently shaped distributions, incl. heavy ties and a constant.
    dists = {
        "normal": rng.normal(size=50_000),
        "lognormal": rng.lognormal(size=50_000),
        "bimodal": np.r_[rng.normal(-3, 1, 25_000), rng.normal(3, 0.5, 25_000)],
        "discrete_ties": rng.integers(0, 3, 50_000).astype(float),
        "zero_inflated": np.where(rng.random(50_000) < 0.7, 0.0, rng.exponential(size=50_000)),
        "constant": np.full(1_000, 5.0),
    }
    for name, x in dists.items():
        v = psi(x, x)
        checks[f"psi_self_{name}"] = (v, v == 0.0)
    # Direction check (not in pass bar): a 0.5-sd mean shift should read as drift.
    shifted = psi(dists["normal"], dists["normal"] + 0.5)
    checks["psi_shift_0.5sd_gt_0.1"] = (shifted, shifted > 0.1)

    # Amex metric vs the Kaggle reference, on several score qualities (continuous, no ties).
    amex_diffs = []
    for i, signal in enumerate([0.0, 0.5, 1.5, 3.0]):
        yy = (rng.random(50_000) < 0.26).astype(int)
        score = signal * yy + rng.normal(size=yy.size)
        ours = amex_metric(yy, score)
        ref = amex_metric_reference(
            pd.DataFrame({"target": yy}), pd.DataFrame({"prediction": score})
        )
        amex_diffs.append(abs(ours - ref))
        checks[f"amex_signal_{signal}"] = (ours, abs(ours - ref) < 1e-6)
    checks["amex_max_abs_diff"] = (max(amex_diffs), max(amex_diffs) < 1e-6)

    # Smoke values for the rest (no hard bar in 1.2, just finite and in range).
    s = 1.5 * y + rng.normal(size=n)
    for name, fn in {"ks": ks, "pr_auc": pr_auc, "recall_at_fpr_0.01": recall_at_fpr}.items():
        v = fn(y, s)
        checks[name] = (v, 0.0 <= v <= 1.0)

    ok = all(passed for _, passed in checks.values())
    for name, (value, passed) in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name:28s} {value:.10g}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")

    if args.write:
        out = write_metrics(
            {"all_pass": ok, "checks": {k: float(v) for k, (v, _) in checks.items()}},
            f"{cfg['results_root']}/common/metrics_sanity.json",
        )
        print(f"wrote {out.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
