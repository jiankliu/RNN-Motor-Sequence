"""Plot model-free interaction occupancy vs ladder combination share."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_aggregate(aggregate: dict[str, Any], out_path: Path, *, title: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[2, 1])
    ax0, ax1 = axes

    if "contrasts" in aggregate:
        t = np.asarray(aggregate["contrasts"]["occupancy"]["bin_time"], dtype=float)
        occ = aggregate["contrasts"]["occupancy"]
        y = np.asarray(occ["mean"], dtype=float)
        ci = occ.get("ci95")
        ax0.plot(t, y, color="#d62728", lw=2, label="contrast occupancy")
        if ci:
            ax0.fill_between(t, np.asarray(ci[0]), np.asarray(ci[1]), color="#d62728", alpha=0.2)
        noise = aggregate["contrasts"].get("noise_occupancy_p95")
        if noise:
            ax0.plot(
                t,
                np.asarray(noise["mean"], dtype=float),
                color="0.5",
                ls="--",
                lw=1,
                label="noise p95",
            )

    if "ladder" in aggregate:
        comb = aggregate["ladder"]["combination_share_pct"]
        t2 = np.asarray(comb["bin_time"], dtype=float)
        y2 = np.asarray(comb["mean"], dtype=float)
        ax0.plot(t2, y2 / 100.0, color="#1f77b4", lw=1.5, alpha=0.85, label="ladder combination share")
        ax0.set_ylabel("Occupancy / share")
    else:
        ax0.set_ylabel("Contrast occupancy")

    rob = aggregate.get("robustness")
    if rob:
        ang = rob.get("mean_principal_angle_deg", {}).get("mean", float("nan"))
        corr = rob.get("occupancy_combination_corr", {}).get("mean", float("nan"))
        ax0.set_title(f"{title}\nangle={ang:.1f}°  occ–comb r={corr:.2f}")
    else:
        ax0.set_title(title)
    ax0.legend(fontsize=8, loc="upper right")
    ax0.set_ylim(0, min(1.05, ax0.get_ylim()[1]))

    if "contrasts" in aggregate and "contrast_energy" in aggregate["contrasts"]:
        en = aggregate["contrasts"]["contrast_energy"]
        ax1.plot(
            np.asarray(en["bin_time"], dtype=float),
            np.asarray(en["mean"], dtype=float),
            color="0.3",
            lw=1.2,
        )
        ax1.set_ylabel("Contrast energy")
    ax1.set_xlabel("Time (s)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=150)
    plt.close(fig)
