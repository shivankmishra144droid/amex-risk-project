"""Sanity check for src/common/io.py. Run: uv run python -m src.common.check_io"""

import json
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

from src.common.config import ROOT
from src.common.io import write_metrics


def main() -> int:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        out = json.loads(write_metrics({"gini": 0.5}, Path(tmp) / "m.json").read_text())

    checks = {
        "has_commit_and_date": {"commit", "date"} <= out.keys(),
        "commit_matches_HEAD": out["commit"] == head,
        "date_is_today": out["date"] == date.today().isoformat(),
        "payload_kept": out["gini"] == 0.5,
    }
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(f"commit={out['commit']} dirty={out['dirty']} date={out['date']} HEAD={head}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
