#!/usr/bin/env python3
"""All trials on a compact direction dial (fig1 schematic)."""

from __future__ import annotations

import sys
from pathlib import Path

_SCHEMATICS_DIR = Path(__file__).resolve().parent
if str(_SCHEMATICS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCHEMATICS_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from dial_common import draw_direction_dial, square_limits
from drnn.constants import EXPERIMENTS_DIR, WANG_FIG1B_CONDITION_COLOURS
from drnn.data import load_event, load_kinematics_trials
from drnn.utils import finish_figure

FIG_SIZE_PT = 100.0
FIG_SIZE_IN = FIG_SIZE_PT / 72.0
# Wider axis limits → dial + trajectories use less of the square.
LIMITS_PAD = 0.34
SAVE_DIR = EXPERIMENTS_DIR / "fig1_schematics" / "hand_trajectories"
OUT_PATH = SAVE_DIR / "kinematics_all_trials_direction_dial.svg"


def plot_kinematics_all_trials_direction_dial(
    kinematics: np.ndarray,
    conditions: np.ndarray,
    *,
    trajectory_alpha: float = 0.5,
    trajectory_color: str | tuple[float, float, float] | None = None,
    save_path: Path | str | None = None,
    show: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    kin = np.asarray(kinematics, dtype=np.float64)
    conds = np.asarray(conditions)
    if kin.ndim != 3 or kin.shape[2] < 2:
        raise ValueError(f"kinematics must be (n_trials, n_time, >=2), got {kin.shape}")
    if len(conds) != kin.shape[0]:
        raise ValueError(f"conditions length {len(conds)} != n_trials {kin.shape[0]}")

    xlim, ylim, dial_radius = square_limits(kin[:, :, 0], kin[:, :, 1], pad=LIMITS_PAD)
    fig, ax = plt.subplots(figsize=(FIG_SIZE_IN, FIG_SIZE_IN))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    draw_direction_dial(
        ax,
        dial_radius,
        label_fontsize=8.0,
        show_concentric_rings=False,
        show_crosshair=False,
        show_sector_dividers=False,
    )

    for i in range(kin.shape[0]):
        color = (
            trajectory_color
            if trajectory_color is not None
            else WANG_FIG1B_CONDITION_COLOURS.get(int(conds[i]), (0.2, 0.2, 0.2))
        )
        ax.plot(kin[i, :, 0], kin[i, :, 1], color=color, alpha=trajectory_alpha, linewidth=0.4, zorder=2)

    ax.set(xlim=xlim, ylim=ylim, aspect="equal", adjustable="box")
    ax.axis("off")
    finish_figure(fig, save_path=save_path, show=show, bbox_inches=None)
    return fig, ax


def main() -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    kin, _time = load_kinematics_trials()
    trial_conditions = load_event()["condition"].to_numpy()
    plot_kinematics_all_trials_direction_dial(kin, trial_conditions, save_path=OUT_PATH, show=False)


if __name__ == "__main__":
    main()
