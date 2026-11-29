#!/usr/bin/env python3
"""Scatter r_mod vs r_base with OLS fit line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from common import DATA_DIR, PerturbTarget, scatter_svg_path  # noqa: E402
from drnn.utils import FIGURE_FONTSIZE, save_figure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    for json_path in sorted(args.data_dir.glob("*/*/modulation_*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        npz_path = json_path.with_suffix(".npz")
        if not npz_path.is_file():
            continue
        data = np.load(npz_path)
        r_base = np.asarray(data["R_base"], dtype=np.float64)
        r_mod = np.asarray(data["R_mod"], dtype=np.float64)
        x = r_base.reshape(-1)
        y = r_mod.reshape(-1)
        use = np.isfinite(x) & np.isfinite(y)
        x, y = x[use], y[use]
        ols = payload["ols_pooled"]
        slope, intercept = ols["slope"], ols["intercept"]

        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(x, y, s=8, alpha=0.35, c="#2166ac", edgecolors="none")
        if np.isfinite(slope) and np.isfinite(intercept) and x.size > 0:
            xx = np.linspace(x.min(), x.max(), 50)
            ax.plot(xx, slope * xx + intercept, "r-", lw=1.5, label="OLS fit")
            lim = max(x.max(), y.max()) * 1.05 + 1e-6
            ax.plot([0, lim], [0, lim], "k--", alpha=0.35, lw=0.8, label="y=x")
        ax.set_xlabel(r"$r^{\mathrm{base}}$ (E rate)")
        ax.set_ylabel(r"$r^{\mathrm{mod}}$ (E rate)")
        ax.set_title(
            f"{payload['modulation_class']}  slope={slope:.3f}  intercept={intercept:.3f}\n"
            f"{payload['tag']} seed {payload['seed']}  {payload['perturbation_target']} Δ={payload['perturbation_delta_bx']}",
            fontsize=FIGURE_FONTSIZE - 1,
        )
        ax.legend(fontsize=FIGURE_FONTSIZE - 2)
        target = payload["perturbation_target"]
        run_stub = type("R", (), {"tag": payload["tag"], "seed": payload["seed"]})()
        out = scatter_svg_path(
            run_stub,
            target=target,
            delta=payload["perturbation_delta_bx"],
            conditions=payload["condition_set"],
        )
        save_figure(fig, out)
        plt.close(fig)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
