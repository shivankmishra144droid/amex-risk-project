"""Output helpers. Every metrics JSON is stamped with the commit and date that produced it."""

import json
import subprocess
from datetime import date
from pathlib import Path

from src.common.config import ROOT


def git_state() -> tuple[str, bool]:
    """(HEAD hash, whether tracked files have uncommitted changes)."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return head, bool(dirty)


def write_metrics(metrics: dict, file: str | Path) -> Path:
    """Write `metrics` as JSON with 'commit', 'dirty' and 'date' keys added. Relative paths resolve against the repo root."""
    file = Path(file)
    if not file.is_absolute():
        file = ROOT / file
    file.parent.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_state()
    payload = {"commit": commit, "dirty": dirty, "date": date.today().isoformat(), **metrics}
    file.write_text(json.dumps(payload, indent=2, default=float))
    return file
