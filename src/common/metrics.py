"""Shared metrics for both pipelines. Never reimplement these in credit/ or fraud/.

All functions take `y_true` (0/1, 1 = default/fraud) and `y_score` (higher =
riskier) as array-likes.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def gini(y_true, y_score) -> float:
    """Gini = 2*AUC - 1. 1 = perfect ranking, 0 = random, -1 = inverted."""
    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def univariate_gini(columns: Iterable[tuple[str, np.ndarray]], y_true,
                    min_rows: int = 1000) -> pd.DataFrame:
    """Gini of each (name, values) column on its own, scored on its non-null rows; sign kept.

    Negative = higher values go with LOWER risk. Columns: feature, gini, missing_share,
    abs_gini. NaN Gini when there are fewer than `min_rows` non-null rows, one class
    only, or no variation. Sorted by abs_gini, descending. Takes columns lazily, so
    callers can stream them one at a time.
    """
    y = np.asarray(y_true)
    rows = []
    for f, values in columns:
        x = np.asarray(values, dtype=float)
        m = ~np.isnan(x)
        if m.sum() < min_rows or len(np.unique(y[m])) < 2 or np.nanstd(x) == 0:
            g = np.nan
        else:
            g = gini(y[m], x[m])
        rows.append((f, g, 1 - m.mean()))
    out = pd.DataFrame(rows, columns=["feature", "gini", "missing_share"])
    out["abs_gini"] = out["gini"].abs()
    return out.sort_values("abs_gini", ascending=False, ignore_index=True)


def ks(y_true, y_score) -> float:
    """KS statistic: max separation between the bad and good score CDFs (= max |TPR - FPR|)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def pr_auc(y_true, y_score) -> float:
    """Area under the precision-recall curve, as average precision (step-wise, no interpolation)."""
    return float(average_precision_score(y_true, y_score))


def recall_at_fpr(y_true, y_score, fpr: float = 0.01) -> float:
    """Highest recall (TPR) achievable at a false-positive rate <= `fpr`."""
    fprs, tprs, _ = roc_curve(y_true, y_score)
    return float(tprs[fprs <= fpr].max())


def amex_metric(y_true, y_score) -> float:
    """Amex Default Prediction metric: 0.5 * (normalized weighted Gini + top-4% capture).

    Negatives carry weight 20 (they were subsampled at 5% in the competition
    data). Vectorised port of the Kaggle reference implementation; see
    src/common/check_metrics.py for the reference and the equivalence check.
    Ties in `y_score` are broken by input order (stable sort).
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_score, dtype=float)

    def _sorted(key):
        order = np.argsort(-key, kind="stable")
        ys = y[order]
        return ys, np.where(ys == 0, 20.0, 1.0)

    def _weighted_gini(key):
        ys, w = _sorted(key)
        random = np.cumsum(w / w.sum())
        lorentz = np.cumsum(ys * w) / (ys * w).sum()
        return np.sum((lorentz - random) * w)

    ys, w = _sorted(p)
    cutoff = int(0.04 * w.sum())
    top4 = ys[np.cumsum(w) <= cutoff].sum() / ys.sum()

    g = _weighted_gini(p) / _weighted_gini(y)
    return float(0.5 * (g + top4))


def psi(expected, actual, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index of `actual` against the `expected` (reference) distribution.

    Bin edges are quantiles of `expected` (duplicates dropped, so heavily tied
    distributions get fewer bins), with open outer edges. Empty bins are
    floored at `eps`. <0.1 stable, 0.1-0.25 investigate, >0.25 retrain.
    """
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    inner = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    e_pct = np.maximum(np.histogram(e, edges)[0] / len(e), eps)
    a_pct = np.maximum(np.histogram(a, edges)[0] / len(a), eps)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))
