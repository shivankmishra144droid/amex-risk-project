"""Load YAML configs from configs/. All paths are resolved against the repo root."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_config(name: str = "base") -> dict:
    """Load configs/<name>.yaml, layered on top of configs/base.yaml."""
    with open(CONFIG_DIR / "base.yaml") as f:
        cfg = yaml.safe_load(f) or {}
    if name != "base":
        with open(CONFIG_DIR / f"{name}.yaml") as f:
            cfg.update(yaml.safe_load(f) or {})
    return cfg


def path(key: str) -> Path:
    """Absolute path for a key under `paths:` in base.yaml."""
    return ROOT / load_config()["paths"][key]
