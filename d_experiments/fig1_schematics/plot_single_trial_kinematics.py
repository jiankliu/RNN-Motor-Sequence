#!/usr/bin/env python3
"""Single-trial hand kinematics: ?X vs Z and 3D XYZ views."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from drnn.constants import EXPERIMENTS_DIR
from drnn.data import load_event, load_raw_kinematics_xyz
from drnn.utils import finish_figure


def plot_single_trial_kinematics(
    xyz_trials: np.ndarray,
    trial_conditions: np.ndarray,
    trial_idx: int = 0,
    *,
    show: bool = True,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Single trial −X vs Z and 3D XYZ views."""
    x, y, z = xyz_trials[trial_idx].T
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(-x, z, "b-")
    ax1.plot(-x[0], z[0], "go", label="start")
    ax1.plot(-x[-1], z[-1], "rs", label="end")
    ax1.set(
        title=f"Trial {trial_idx} — −X vs Z (cond {trial_conditions[trial_idx]})",
        xlabel="−X (mm)",
        ylabel="Z (mm)",
        aspect="equal",
    )
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot(x, y, z, "b-")
    ax2.set(title="3D view", xlabel="X", ylabel="Y", zlabel="Z")
    fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-idx", type=int, default=0)
    args = parser.parse_args()

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    xyz_trials, _ = load_raw_kinematics_xyz()
    trial_conditions = load_event()["condition"].to_numpy()

    plot_single_trial_kinematics(
        xyz_trials,
        trial_conditions,
        trial_idx=args.trial_idx,
        save_path=EXPERIMENTS_DIR / "fig1_schematics" / f"single_trial_kinematics_t{args.trial_idx}.svg",
        show=False,
    )


if __name__ == "__main__":
    main()
