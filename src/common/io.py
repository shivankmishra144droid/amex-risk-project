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


def resolve(p: str | Path) -> Path:
    """Absolute path; relative paths resolve against the repo root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def duck(cfg: dict):
    """DuckDB connection with the memory cap and spill directory from config, so
    larger-than-RAM files are processed out of core instead of crashing."""
    import duckdb

    tmp = resolve(cfg["duckdb"]["temp_dir"])
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{cfg['duckdb']['memory_limit']}'")
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")  # order is set explicitly where it matters
    if "threads" in cfg["duckdb"]:
        con.execute(f"SET threads = {cfg['duckdb']['threads']}")
    return con


def write_metrics(metrics: dict, file: str | Path) -> Path:
    """Write `metrics` as JSON with 'commit', 'dirty' and 'date' keys added. Relative paths resolve against the repo root."""
    file = resolve(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_state()
    payload = {"commit": commit, "dirty": dirty, "date": date.today().isoformat(), **metrics}
    file.write_text(json.dumps(payload, indent=2, default=float))
    return file
