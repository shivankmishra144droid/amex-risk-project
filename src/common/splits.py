"""Split logic shared by both pipelines. Splits are made at entity level (customer,
card), never at row level, so no entity lands on both sides."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_entity_split(
    ids: pd.Series, y: pd.Series, holdout_frac: float, seed: int
) -> pd.DataFrame:
    """One row per entity with split in {'train', 'holdout'}, stratified on y.

    `ids` must be unique: pass one row per entity (e.g. the target table).
    """
    if not ids.is_unique:
        raise ValueError("ids must be unique: split entities, not rows")
    train_ids, _ = train_test_split(
        ids.to_numpy(), test_size=holdout_frac, stratify=y.to_numpy(), random_state=seed
    )
    split = np.where(ids.isin(set(train_ids)), "train", "holdout")
    return pd.DataFrame({ids.name: ids.to_numpy(), "split": split})


def random_fold(n: int, frac: float, seed: int) -> np.ndarray:
    """Boolean mask choosing ~`frac` of `n` rows at random (seeded): a validation fold."""
    return np.random.default_rng(seed).random(n) < frac
