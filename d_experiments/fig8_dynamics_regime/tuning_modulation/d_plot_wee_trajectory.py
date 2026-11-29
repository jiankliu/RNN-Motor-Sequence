#!/usr/bin/env python3
"""Plot slope and intercept vs e_to_e alpha with ISN markers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from common import DATA_DIR, wee_svg_path  # noqa: E402
from drnn.utils import FIGURE_FONTSIZE, save_figure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    for json_path in sorted(args.data_dir.glob("*/*/wee_sweep_*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rows = payload["rows"]
        alphas = [r["e_to_e_alpha"] for r in rows]
        slopes = [r["slope"] for r in rows]
        intercepts = [r["intercept"] for r in rows]
        isn = [r["isn_label"] for r in rows]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
        ax1.plot(alphas, slopes, "o-", c="#2166ac")
        ax1.axhline(1.0, color="k", ls=":", alpha=0.4)
        ax1.set_ylabel("OLS slope")
        ax2.plot(alphas, intercepts, "o-", c="#b2182b")
        ax2.axhline(0.0, color="k", ls=":", alpha=0.4)
        ax2.set_xlabel(r"$e\_to\_e$ scale $\alpha$")
        ax2.set_ylabel("OLS intercept")
        for i, label in enumerate(isn):
            if label == "ISN":
                ax2.scatter([alphas[i]], [intercepts[i]], s=120, facecolors="none", edgecolors="green", lw=2)
        fig.suptitle(
            f"{payload['tag']} seed {payload['seed']}  {payload['perturbation_target']} Δ={payload['perturbation_delta_bx']}",
            fontsize=FIGURE_FONTSIZE,
        )
        run_stub = type("R", (), {"tag": payload["tag"], "seed": payload["seed"]})()
        out = wee_svg_path(run_stub, payload["perturbation_target"], payload["perturbation_delta_bx"])
        save_figure(fig, out)
        plt.close(fig)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
