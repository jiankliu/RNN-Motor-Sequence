#!/usr/bin/env python3
"""All trials on a compact direction dial (gray trajectories)."""

from __future__ import annotations

import sys
from pathlib import Path

_SCHEMATICS_DIR = Path(__file__).resolve().parent
if str(_SCHEMATICS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCHEMATICS_DIR))

from plot_kinematics_all_trials_direction_dial import SAVE_DIR, plot_kinematics_all_trials_direction_dial
from drnn.data import load_event, load_kinematics_trials


def main() -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    kin, _time = load_kinematics_trials()
    trial_conditions = load_event()["condition"].to_numpy()
    plot_kinematics_all_trials_direction_dial(
        kin,
        trial_conditions,
        trajectory_color="0.25",
        save_path=SAVE_DIR / "kinematics_all_trials_direction_dial_gray.svg",
        show=False,
    )


if __name__ == "__main__":
    main()
