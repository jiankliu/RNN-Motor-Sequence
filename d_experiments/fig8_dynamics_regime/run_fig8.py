#!/usr/bin/env python3
"""Run fig8 metrics then summary plots.

``uv run python run_fig8.py --run-seed 44 --tags velocity_pca_ei_short_until_go``
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_FIG8 = Path(__file__).resolve().parent


def _run(script: str, extra: list[str]) -> None:
    cmd = [sys.executable, str(_FIG8 / script), *extra]
    print(f"\n=== {script} {' '.join(extra)} ===", flush=True)
    code = subprocess.call(cmd, cwd=_FIG8)
    if code != 0:
        raise SystemExit(code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-seed", type=int, default=None)
    parser.add_argument("--tags", nargs="+", default=None)
    parser.add_argument("--checkpoint", choices=("mse", "cca"), default="mse")
    parser.add_argument("--force", action="store_true")
    args, unknown = parser.parse_known_args()
    extra: list[str] = []
    if args.run_seed is not None:
        extra.extend(["--run-seed", str(args.run_seed)])
    if args.tags:
        extra.extend(["--tags", *args.tags])
    extra.extend(["--checkpoint", args.checkpoint])
    if args.force:
        extra.append("--force")
    extra.extend(unknown)

    _run("a_run_regime_metrics.py", extra)
    _run("b_plot_regime_summary.py", [])


if __name__ == "__main__":
    main()
