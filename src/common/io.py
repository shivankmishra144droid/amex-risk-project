"""Output helpers. Every metrics JSON is stamped with the commit and date that produced it."""

import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np

from src.common.config import ROOT

# Generated outputs. Rewriting them doesn't make the code that produced them dirty.
OUTPUT_DIRS = ("results", "data")


def git_state() -> tuple[str, bool]:
    """(HEAD hash, whether tracked code/config has uncommitted changes)."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", ".",
         *[f":!{d}" for d in OUTPUT_DIRS]],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return head, bool(dirty)


def resolve(p: str | Path) -> Path:
    """Absolute path; relative paths resolve against the repo root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def parquet(p: str | Path) -> str:
    """SQL expression reading a parquet file, for use inside DuckDB queries."""
    return f"read_parquet('{resolve(p).as_posix()}')"


def duck(cfg: dict):
    """DuckDB connection with the memory cap and spill directory from config, so
    larger-than-RAM files are processed out of core instead of crashing."""
    import duckdb

    d = cfg["duckdb"]
    tmp = resolve(d["temp_dir"])
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{d['memory_limit']}'")
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")  # order is set explicitly where it matters
    con.execute(f"SET threads = {d['threads']}")
    return con


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return float(o)


def write_metrics(metrics: dict, file: str | Path) -> Path:
    """Write `metrics` as JSON with 'commit', 'dirty' and 'date' keys added. Relative paths resolve against the repo root."""
    file = resolve(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_state()
    payload = {"commit": commit, "dirty": dirty, "date": date.today().isoformat(), **metrics}
    file.write_text(json.dumps(payload, indent=2, default=_json_default))
    return file


def read_metrics(file: str | Path) -> dict:
    """A metrics JSON written by an earlier step."""
    return json.loads(resolve(file).read_text())


def report(file: str | Path, checks: dict, info: dict) -> int:
    """Print each pass bar, write the step's metrics JSON, and return the exit code."""
    checks = {k: bool(v) for k, v in checks.items()}
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    ok = all(checks.values())
    write_metrics({"all_pass": ok, "checks": checks, **info}, file)
    return 0 if ok else 1
