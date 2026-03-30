#!/usr/bin/env python3
"""
One-click runner — FINAL

Just run:
    python run_all.py

It will:
1) Run ranker.py (creates ranked_out.csv)
2) Run beautify_ranked.py (creates ranked_pretty.xlsx)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("\n> " + " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def main() -> int:
    here = Path(__file__).resolve().parent
    py = sys.executable

    run([py, str(here / "ranker.py")])
    run([py, str(here / "beautify_ranked.py")])

    print("\nDone. Open ranked_pretty.xlsx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
