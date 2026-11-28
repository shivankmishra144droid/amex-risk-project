"""Credit feature naming and kinds, derived from config. The feature build names
columns with it and every consumer parses them with it, so the convention lives
in one place.

Names are `{source}_{agg}` (e.g. P_2_last, D_63_nunique), plus `n_statements`.
"""

GROUPS = {"D": "Delinquency", "S": "Spend", "P": "Payment", "B": "Balance", "R": "Risk"}
# Per-customer aggregates. delta = last - first statement.
NUMERIC_AGGS = ["last", "mean", "min", "max", "std", "delta"]
# A mean of category codes is meaningless, so categoricals get these only.
CATEGORICAL_AGGS = ["last", "nunique"]
COUNT_FEATURE = "n_statements"
AGG_LABELS = {"last": "latest value", "mean": "average", "min": "lowest", "max": "highest",
              "std": "variability", "delta": "change over the year", "nunique": "distinct values",
              "count": "number of statements"}


class FeatureSchema:
    def __init__(self, c: dict):
        self.categorical = set(c["categorical_cols"])
        self.text = set(c["string_cols"])
        self._not_features = {c["id_col"], c["date_col"]}

    def source_columns(self, statement_columns: list[str]) -> list[str]:
        """The statement columns that features are built from (everything but id and date)."""
        return [x for x in statement_columns if x not in self._not_features]

    @staticmethod
    def name(source: str, agg: str) -> str:
        return f"{source}_{agg}"

    @staticmethod
    def parse(feature: str) -> tuple[str, str]:
        """(source column, aggregate) of a feature name."""
        if feature == COUNT_FEATURE:
            return COUNT_FEATURE, "count"
        source, agg = feature.rsplit("_", 1)
        return source, agg

    def aggs(self, source: str) -> list[str]:
        return CATEGORICAL_AGGS if source in self.categorical else NUMERIC_AGGS

    def kind(self, feature: str) -> str:
        """'text' | 'categorical' | 'numeric'. Only a categorical's latest value is a
        category; its nunique (and every other aggregate) is numeric."""
        source, agg = self.parse(feature)
        if agg != "last" or source not in self.categorical:
            return "numeric"
        return "text" if source in self.text else "categorical"

    def is_numeric_source(self, feature: str) -> bool:
        source, _ = self.parse(feature)
        return source != COUNT_FEATURE and source not in self.categorical

    @staticmethod
    def group(feature: str) -> str:
        return GROUPS.get(feature.split("_")[0], "Other")

    @classmethod
    def describe(cls, feature: str) -> str:
        """Readable label for a reason code, e.g. 'P_2 · latest value (Payment)'."""
        source, agg = cls.parse(feature)
        if source == COUNT_FEATURE:
            return AGG_LABELS["count"]
        return f"{source} · {AGG_LABELS[agg]} ({cls.group(feature)})"
