#!/usr/bin/env python3
"""3×2 hand trajectories grouped by first-reach target direction."""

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

from dial_common import cond_to_trials, draw_direction_dial, square_limits
from drnn.constants import EXPERIMENTS_DIR, FIRST_REACH_DIRECTIONS, WANG_FIG1B_CONDITION_COLOURS
from drnn.data import load_event, load_kinematics_trials
from drnn.utils import finish_figure

SAVE_DIR = EXPERIMENTS_DIR / "fig1_schematics" / "hand_trajectories"
OUT_PATH = SAVE_DIR / "hand_trajectories_grouped_by_target_direction.svg"


def plot_hand_trajectories_grouped_by_target_direction(
    trajectories: np.ndarray,
    trial_conditions: np.ndarray,
    *,
    cond_to_trials_map: dict[int, list[int]] | None = None,
    skip_first_trial: bool = True,
    variant_colors: dict[int, str | tuple[float, float, float]] | None = None,
    dial_directions: tuple[int, ...] | None = None,
    dial_divider_angles: tuple[float, ...] | None = None,
    show_dial_spokes: bool = True,
    first_reach_spoke_only: bool = False,
    trajectory_alpha: float = 1.0,
    linewidth: float = 0.5,
    figsize: tuple[float, float] = (6.0, 6.0),
    grid_shape: tuple[int, int] = (3, 2),
    show_panel_titles: bool = True,
    suptitle: str | None = "Hand trajectories (−X vs Z, grouped by target direction)",
    save_path: Path | str | None = None,
    show: bool = False,
    bbox_inches: str | None = "tight",
    subplots_adjust: dict[str, float] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    traj = np.asarray(trajectories, dtype=np.float64)
    if traj.ndim != 3 or traj.shape[2] < 2:
        raise ValueError(f"trajectories must be (n_trials, n_time, >=2), got {traj.shape}")

    x_all, z_all = traj[:, :, 0], traj[:, :, 1]
    cond_map = cond_to_trials_map or cond_to_trials(trial_conditions)
    variant_colors = variant_colors or {}
    xlim, ylim, dial_radius = square_limits(x_all, z_all)

    nrows, ncols = grid_shape
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    for d in range(1, 7):
        ax = axes.flat[d - 1]
        if first_reach_spoke_only:
            draw_direction_dial(
                ax,
                dial_radius,
                directions=FIRST_REACH_DIRECTIONS,
                divider_angles=(),
                label_fontsize=8.0,
                label_color="black",
                label_directions=(FIRST_REACH_DIRECTIONS[d - 1],),
                show_spokes=True,
                show_concentric_rings=False,
                show_crosshair=False,
                show_sector_dividers=False,
                show_direction_labels=True,
            )
        else:
            draw_direction_dial(
                ax,
                dial_radius,
                directions=dial_directions,
                divider_angles=dial_divider_angles,
                label_fontsize=8.0,
                show_spokes=show_dial_spokes,
            )
        for i in range(3):
            cond = d + i * 6
            trial_ids = list(cond_map.get(cond, []))
            if skip_first_trial:
                trial_ids = trial_ids[1:]
            color = variant_colors.get(i, WANG_FIG1B_CONDITION_COLOURS.get(cond, (0.2, 0.2, 0.2)))
            for tid in trial_ids:
                ax.plot(x_all[tid], z_all[tid], color=color, linewidth=linewidth, alpha=trajectory_alpha, zorder=2)
        ax.set(xlim=xlim, ylim=ylim, aspect="equal", adjustable="box")
        ax.axis("off")
        if show_panel_titles:
            ax.set_title(f"d={d}")

    if suptitle is not None:
        fig.suptitle(suptitle, y=1.01)
    if subplots_adjust is not None:
        fig.subplots_adjust(**subplots_adjust)
    else:
        fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show, bbox_inches=bbox_inches)
    return fig, axes


def main() -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    kin, _time = load_kinematics_trials()
    trial_conditions = load_event()["condition"].to_numpy()
    cond_to_trials_map: dict[int, list[int]] = {}
    for i, c in enumerate(trial_conditions):
        cond_to_trials_map.setdefault(int(c), []).append(i)
    plot_hand_trajectories_grouped_by_target_direction(
        kin,
        trial_conditions,
        cond_to_trials_map=cond_to_trials_map,
        save_path=OUT_PATH,
        show=False,
    )


if __name__ == "__main__":
    main()
