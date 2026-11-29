#!/usr/bin/env python3
"""SR / CCW / CW reach-type schematic (fig1)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from drnn.constants import EXPERIMENTS_DIR
from drnn.data.dataloader import CONDITION_DF
from drnn.utils import finish_figure

SAVE_DIR = EXPERIMENTS_DIR / "fig1_schematics" / "hand_trajectories"
OUT_PATH = SAVE_DIR / "reach_type_schematic.svg"


def plot_reach_type_schematic(
    *,
    first_reach_angle: int = 60,
    save_path: Path | str | None = None,
    show: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    sr = ccw = cw = None
    for cid in range(1, 19):
        if int(CONDITION_DF.at[cid, "theta1"]) != first_reach_angle:
            continue
        if cid <= 6:
            sr = cid
        elif cid <= 12:
            ccw = cid
        else:
            cw = cid
    if sr is None or ccw is None or cw is None:
        raise ValueError(f"No SR/CCW/CW triplet for first reach {first_reach_angle}\N{DEGREE SIGN}")

    def point(radius: float, angle_deg: float) -> np.ndarray:
        theta = np.deg2rad(angle_deg)
        return np.array([radius * np.cos(theta), radius * np.sin(theta)])

    radius = 0.78
    offset = 0.09
    theta = np.deg2rad(first_reach_angle + 90.0)
    perp = offset * np.array([np.cos(theta), np.sin(theta)])
    start = np.zeros(2)
    reach1 = point(radius, first_reach_angle)
    reach2_ccw = point(radius, int(CONDITION_DF.at[ccw, "theta2"]))
    reach2_cw = point(radius, int(CONDITION_DF.at[cw, "theta2"]))
    colors = {"sr": "black", "ccw": "#d62728", "cw": "#1f77b4"}

    fig, ax = plt.subplots(figsize=(4, 4))
    for key, lane in (("sr", np.zeros(2)), ("ccw", perp), ("cw", -perp)):
        color = colors[key]
        r1 = reach1 + lane
        ax.add_patch(FancyArrowPatch(start + lane, r1, arrowstyle="-|>", mutation_scale=28, linewidth=4.5, color=color, zorder=4))
        if key == "ccw":
            ax.add_patch(FancyArrowPatch(reach1, reach2_ccw, arrowstyle="-|>", mutation_scale=28, linewidth=4.5, color=color, zorder=4))
        elif key == "cw":
            ax.add_patch(FancyArrowPatch(reach1, reach2_cw, arrowstyle="-|>", mutation_scale=28, linewidth=4.5, color=color, zorder=4))

    for xy, marker in ((start, "o"), (reach1, "s"), (reach2_ccw, "^"), (reach2_cw, "v")):
        ax.plot(xy[0], xy[1], marker=marker, markersize=22, markerfacecolor="none", markeredgecolor="0.35", markeredgewidth=3.2, linestyle="none", zorder=5)

    points = np.vstack([start, reach1, reach2_ccw, reach2_cw, start + perp, start - perp, reach1 + perp, reach1 - perp])
    half = float(np.max(np.abs(points))) * 1.12 + 0.05
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", adjustable="box", title=f"Reach-type schematic (first reach = {first_reach_angle}\N{DEGREE SIGN})", xlabel="-X", ylabel="Z")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(
        handles=[
            Line2D([0], [0], color=colors["sr"], lw=4, label="SR"),
            Line2D([0], [0], color=colors["ccw"], lw=4, label="DR 120\N{DEGREE SIGN} CCW"),
            Line2D([0], [0], color=colors["cw"], lw=4, label="DR 120\N{DEGREE SIGN} CW"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=9,
    )
    fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show)
    return fig, ax


def main() -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    plot_reach_type_schematic(save_path=OUT_PATH, show=False)


if __name__ == "__main__":
    main()
