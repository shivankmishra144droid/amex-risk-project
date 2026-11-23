"""Single entry point for seeding, so every run is reproducible."""

import os
import random

import numpy as np


def set_seed(cfg: dict) -> int:
    """Seed python and numpy from `cfg["seed"]`. Returns the seed used."""
    seed = cfg["seed"]
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed
