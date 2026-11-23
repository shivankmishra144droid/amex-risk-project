"""The credit feature table aligned with each customer's role and label.

Rows follow the feature table's order. Roles come from the saved split:
'fit' and 'val' are train (val = the fixed validation fold), 'holdout' is held out.
Columns are read one at a time, so memory stays small however many features
there are.
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.io import resolve
from src.credit.schema import FeatureSchema

TRAIN = ("fit", "val")


class CreditData:
    def __init__(self, cfg: dict):
        c = cfg["credit"]
        idc = c["id_col"]
        self.schema = FeatureSchema(c)
        self._pf = pq.ParquetFile(resolve(c["features"]))
        self.ids = self._pf.read(columns=[idc]).column(0).to_pandas().to_numpy()
        split = pd.read_parquet(resolve(c["split"])).set_index(idc)["split"]
        labels = pd.read_parquet(resolve(c["labels"])).set_index(idc)["target"]
        self.role = split.loc[self.ids].to_numpy()
        self.target = labels.loc[self.ids].to_numpy().astype(int)
        self.names = [n for n in self._pf.schema_arrow.names if n != idc]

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
