#!/usr/bin/env python3
"""2×3 hand trajectories with SR black, CCW red, CW blue."""

from __future__ import annotations

import sys
from pathlib import Path

_SCHEMATICS_DIR = Path(__file__).resolve().parent
if str(_SCHEMATICS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCHEMATICS_DIR))

from plot_hand_trajectories_grouped_by_target_direction import (
    SAVE_DIR,
    plot_hand_trajectories_grouped_by_target_direction,
)
from drnn.data import load_event, load_kinematics_trials

FIG_WIDTH_PT = 160.0
FIG_WIDTH_IN = FIG_WIDTH_PT / 72.0
FIG_HEIGHT_IN = FIG_WIDTH_IN * 2.5 / 4.5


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
        variant_colors={0: "black", 2: "#d62728", 1: "#1f77b4"},
        trajectory_alpha=0.5,
        first_reach_spoke_only=True,
        grid_shape=(2, 3),
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        show_panel_titles=False,
        suptitle=None,
        bbox_inches=None,
        subplots_adjust={
            "left": 0.02,
            "right": 0.98,
            "bottom": 0.02,
            "top": 0.98,
            "wspace": 0.05,
            "hspace": 0.05,
        },
        save_path=SAVE_DIR / "hand_trajectories_grouped_by_target_direction_sr_black_ccw_red_cw_blue.svg",
        show=False,
    )


if __name__ == "__main__":
    main()
