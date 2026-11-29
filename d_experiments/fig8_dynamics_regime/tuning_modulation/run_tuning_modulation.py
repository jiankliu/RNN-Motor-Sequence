#!/usr/bin/env python3
"""Run modulation analysis, scatter plot, optional w_EE sweep."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_TM = Path(__file__).resolve().parent


def _run(script: str, extra: list[str]) -> None:
    cmd = [sys.executable, str(_TM / script), *extra]
    print(f"\n=== {script} {' '.join(extra)} ===", flush=True)
    if subprocess.call(cmd, cwd=_TM) != 0:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-seed", type=int, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--target", choices=("som", "pv"), default="som")
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--conditions", choices=("sr", "dr7-18", "all36"), default="sr")
    parser.add_argument("--wee-sweep", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    extra: list[str] = ["--target", args.target, "--delta", str(args.delta), "--conditions", args.conditions]
    if args.run_seed is not None:
        extra.extend(["--run-seed", str(args.run_seed)])
    if args.tag:
        extra.extend(["--tag", args.tag])
    if args.force:
        extra.append("--force")

    _run("a_run_modulation.py", extra)
    _run("c_plot_scatter.py", [])
    if args.wee_sweep:
        _run("b_run_wee_sweep.py", extra)
        _run("d_plot_wee_trajectory.py", [])


if __name__ == "__main__":
    main()
