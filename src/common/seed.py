"""Single entry point for seeding, so every run is reproducible."""

import os
import random

import numpy as np

from src.common.config import load_config


def set_seed(seed: int | None = None) -> int:
    """Seed python, numpy and (if installed) tensorflow. Returns the seed used."""
    if seed is None:
        seed = load_config()["seed"]
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass
    return seed
