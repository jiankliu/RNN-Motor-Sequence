#!/usr/bin/env python3
"""Per-condition trial-averaged MSE / Var(target) for PCA-EMG, kinematics, and torque RNNs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drnn.constants import EXPERIMENTS_DIR
from drnn.data.rates import Rates
from drnn.utils import FIGURE_DPI, figure_size, finish_figure

RNN_SERIES: tuple[tuple[str, str, str], ...] = (
    ("emg_rnn", "EMG RNN", "#d62728"),
    ("kinematics_rnn", "Kinematics RNN", "#1f77b4"),
    ("torque_rnn", "Torque RNN", "#2ca02c"),
)

FONTSIZE = 14
LINE_WIDTH = 3.2
VARIANT_LABELS = ("SR", "DR CCW", "DR CW")


def _trial_mse(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-trial MSE over time and output channels (matches training loss)."""
    sq = (predictions - targets) ** 2
    return sq.reshape(sq.shape[0], -1).mean(axis=1)


def _mse_by_condition(
    predictions: np.ndarray,
    targets: np.ndarray,
    conditions: np.ndarray,
    cond_ids: np.ndarray,
) -> np.ndarray:
    trial_mse = _trial_mse(predictions, targets)
    return np.array([trial_mse[conditions == cid].mean() for cid in cond_ids])


def plot_rnn_mse_by_condition(
    *,
    split: str = "all",
    save_path,
    show: bool = False,
) -> plt.Figure:
    """Plot mean trial MSE / Var(target) vs Wang condition for all PCA RNNs."""
    series: list[tuple[str, str, np.ndarray]] = []
    cond_ids: np.ndarray | None = None
    for tag, label, color in RNN_SERIES:
        data = Rates.from_rollout_npz(tag).rollout_dict(split=split)
        these_ids = np.array(sorted(np.unique(data["conditions"])))
        if cond_ids is None:
            cond_ids = these_ids
        elif not np.array_equal(cond_ids, these_ids):
            raise ValueError(f"{label} rollout has a different condition set")
        target_var = float(np.asarray(data["targets"], dtype=float).reshape(-1).var())
        if target_var <= 0:
            raise ValueError(f"{label}: target variance must be positive")
        mse = _mse_by_condition(
            data["predictions"],
            data["targets"],
            data["conditions"],
            cond_ids,
        )
        series.append((label, color, mse / target_var))
    assert cond_ids is not None

    fig, ax = plt.subplots(figsize=figure_size(4.5))
    lines = []
    for label, color, mse in series:
        (line,) = ax.plot(
            cond_ids,
            mse,
            color=color,
            lw=LINE_WIDTH,
            marker="o",
            markersize=9,
            label=label,
        )
        lines.append(line)

    group_centers = [3.5, 9.5, 15.5]
    ax.set_xticks(group_centers)
    ax.set_xticklabels(VARIANT_LABELS)
    for boundary in (6.5, 12.5):
        ax.axvline(boundary, color="0.75", lw=1.0, zorder=0)

    ax.set_xlim(0.5, 18.5)
    ax.set_xlabel("")
    ax.set_ylabel(r"MSE / Var(target)", fontsize=FONTSIZE)
    ax.tick_params(axis="x", labelsize=FONTSIZE)
    ax.tick_params(axis="y", labelsize=FONTSIZE)
    ax.grid(True, axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(lines, [s[0] for s in series], fontsize=FONTSIZE, frameon=False, loc="upper left")
    fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show)
    if not show:
        plt.close(fig)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        default="all",
        choices=("all", "train", "val", "test"),
        help="Rollout split",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXPERIMENTS_DIR / "fig1_schematics" / "RNN_trials",
        help="Output directory",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"rnn_mse_by_condition_{args.split}.svg"
    plot_rnn_mse_by_condition(split=args.split, save_path=out, show=False)
    # Keep legacy filename used in experiments.
    legacy = args.out_dir / "rnn_mse_by_condition_all.svg"
    if out.resolve() != legacy.resolve() and args.split == "all":
        import shutil

        shutil.copy2(out, legacy)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
