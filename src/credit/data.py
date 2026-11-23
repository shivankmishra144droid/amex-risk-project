"""The credit feature table aligned with each customer's role and label.

Roles are saved once by the split step (column ROLE_COL) and read by every later
step: 'fit' and 'val' are train (val = the fixed validation fold), 'holdout' is
held out. Columns are read one at a time, so memory stays small however many
features there are.
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.io import resolve
from src.credit.schema import FeatureSchema

ROLE_COL = "role"
FIT, VAL, HOLDOUT = "fit", "val", "holdout"
ROLES = (FIT, VAL, HOLDOUT)
TRAIN = (FIT, VAL)


def role_sql(*roles: str) -> str:
    """SQL predicate selecting rows of the split table with any of `roles`."""
    return f"{ROLE_COL} IN ({', '.join(repr(r) for r in roles)})"


class CreditData:
    def __init__(self, cfg: dict):
        c = cfg["credit"]
        self.id_col = c["id_col"]
        self.schema = FeatureSchema(c)
        self._pf = pq.ParquetFile(resolve(c["features"]))
        self.ids = self._pf.read(columns=[self.id_col]).column(0).to_pandas().to_numpy()
        roles = pd.read_parquet(resolve(c["split"])).set_index(self.id_col)[ROLE_COL]
        labels = pd.read_parquet(resolve(c["labels"])).set_index(self.id_col)["target"]
        self.role = roles.loc[self.ids].to_numpy()
        self.target = labels.loc[self.ids].to_numpy().astype(int)
        self.names = [n for n in self._pf.schema_arrow.names if n != self.id_col]

    def rows(self, *roles: str) -> np.ndarray:
        """Boolean mask of the rows with any of `roles`."""
        return np.isin(self.role, roles)

    def y(self, *roles: str) -> np.ndarray:
        return self.target[self.rows(*roles)]

    def column(self, feature: str, *roles: str) -> np.ndarray:
        """One feature for the rows with `roles` (all rows if none given).
        Text categories come back as objects (missing = None); everything else as float."""
        col = self._pf.read(columns=[feature]).column(0).to_pandas()
        x = col.to_numpy(dtype=object) if self.schema.kind(feature) == "text" else col.to_numpy(dtype=float)
        return x[self.rows(*roles)] if roles else x

    def write_scores(self, score: np.ndarray, path) -> None:
        """A model's scores, one row per customer: id, role, target, score.
        NaN where the model chose not to score (e.g. a GBM's own fit rows)."""
        pd.DataFrame({self.id_col: self.ids, ROLE_COL: self.role, "target": self.target,
                      "score": score}).to_parquet(resolve(path), index=False)
