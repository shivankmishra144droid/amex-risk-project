"""Where every credit step writes its outputs. Producers and consumers both go
through here, so an output's name lives in one place.

Layout: <results_root>/credit/<step>.json for each step's metrics, and
<results_root>/credit/<step>/<table> for its tables.
"""

from pathlib import Path

from src.common.io import read_metrics, resolve

# Steps whose metrics JSON a later step reads.
FEATURE_SIGNAL = "feature_signal"  # -> scorecard (best single feature)
WOE = "woe"                        # -> woe_audit (train customers)
SCORECARD = "scorecard"            # -> gbm (baseline to beat)
GBM = "gbm"                        # -> mlp (model to come within reach of)

# Tables read by a later step: (folder, filename).
GINI_ALL = ("features", "univariate_gini_all.csv")   # feature_signal -> woe_audit
MISSINGNESS = ("eda", "missingness.csv")             # eda -> woe_audit
WOE_IV = (WOE, "iv.csv")                             # woe -> woe_audit
WOE_BINS = (WOE, "bin_tables.csv")                   # woe -> woe_audit
WOE_STABILITY = (WOE, "stability.csv")               # woe -> woe_audit
WOE_SHORTLIST = (WOE, "shortlist.csv")               # woe -> scorecard, woe_audit
SCORECARD_COEFS = (SCORECARD, "coefficients.csv")    # scorecard -> explain


class Artifacts:
    def __init__(self, cfg: dict):
        self.root = resolve(cfg["results_root"]) / "credit"

    def metrics_file(self, step: str) -> Path:
        return self.root / f"{step}.json"

    def metrics(self, step: str) -> dict:
        return read_metrics(self.metrics_file(step))

    def dir(self, step: str) -> Path:
        d = self.root / step
        d.mkdir(parents=True, exist_ok=True)
        return d

    def table(self, spec: tuple[str, str]) -> Path:
        step, name = spec
        return self.dir(step) / name
