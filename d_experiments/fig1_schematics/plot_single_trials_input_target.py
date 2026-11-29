#!/usr/bin/env python3
"""Single-trial PCA input, EMG target, and kinematics target (1 row x 3 panels)."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drnn.constants import EXPERIMENTS_DIR, RNN_ANCHOR
from drnn.data import build_trial_dataset
from rnn_input_plots import (
    _plot_emg,
    _plot_input,
    _plot_kin,
    _rel_axis,
    _shared_legend,
    event_rel_times,
)
from drnn.utils import finish_figure

TICK_FONTSIZE = 18
LEGEND_FONTSIZE = 20
EVENT_MARKER_SIZE = 11
LINE_WIDTH = 3.2


def _trial_idx_for_condition(
    conditions: np.ndarray,
    condition_id: int,
    trial_pos: int,
) -> int:
    """Map (condition id, 0-based index within condition) to dataset trial index."""
    trial_indices = np.where(conditions == condition_id)[0]
    if trial_indices.size == 0:
        raise ValueError(f"No trials for condition {condition_id}")
    if not 0 <= trial_pos < trial_indices.size:
        raise ValueError(
            f"trial_pos must be in [0, {trial_indices.size - 1}] for condition {condition_id}, "
            f"got {trial_pos}"
        )
    return int(trial_indices[trial_pos])


def plot_single_trial_input_emg_kinematics(
    *,
    inputs: np.ndarray,
    emg: np.ndarray,
    kinematics: np.ndarray,
    conditions: np.ndarray,
    cue_off_rel: np.ndarray,
    go_rel: np.ndarray,
    mo_rel: np.ndarray,
    dt: float,
    window_pre: float,
    anchor: str,
    condition_id: int,
    trial_pos: int,
    trial_idx: int,
    save_path,
    show: bool = False,
) -> plt.Figure:
    """Plot one trial: PCA input | EMG target | kinematics target."""
    n_trials = inputs.shape[0]
    if not 0 <= trial_idx < n_trials:
        raise ValueError(f"trial_idx must be in [0, {n_trials - 1}], got {trial_idx}")

    cid = int(conditions[trial_idx])
    t = _rel_axis(inputs.shape[1], window_pre, dt)
    ev = dict(
        cue_on=0.0,
        cue_off=float(cue_off_rel[trial_idx]),
        go=float(go_rel[trial_idx]),
        mo=float(mo_rel[trial_idx]),
    )
    plot_kw = dict(
        event_style="dots",
        tick_labelsize=TICK_FONTSIZE,
        event_marker_size=EVENT_MARKER_SIZE,
        lw=LINE_WIDTH,
        **ev,
    )
    trial_label = f"cond {condition_id} trial {trial_pos + 1} (idx {trial_idx})"

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    _plot_input(
        axes[0],
        t,
        inputs[trial_idx],
        None,
        viridis=True,
        hold_label="Hold",
        **plot_kw,
    )
    _plot_emg(axes[1], t, emg[trial_idx], None, **plot_kw)
    _plot_kin(
        axes[2],
        t,
        kinematics[trial_idx],
        None,
        two_color=True,
        kin_labels=["X", "Z"],
        **plot_kw,
    )

    for ax in axes:
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    _shared_legend(
        fig,
        axes,
        fontsize=LEGEND_FONTSIZE,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        f"{trial_label} | anchor={anchor}",
        fontsize=16,
        y=1.08,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    finish_figure(fig, save_path=save_path, show=show)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", type=int, required=True, help="Wang condition ID (1-18)")
    parser.add_argument(
        "--trial-pos",
        type=int,
        default=0,
        help="0-based trial index within the condition (0 = 1st trial)",
    )
    args = parser.parse_args()

    SAVE_PATH = EXPERIMENTS_DIR / "fig1_schematics" / "RNN_trials"
    SAVE_PATH.mkdir(parents=True, exist_ok=True)
    emg_ds, stats = build_trial_dataset(input_mode="pca", target="emg")
    kin_ds, _ = build_trial_dataset(input_mode="pca", target="kinematics")
    anchor = str(stats.get("anchor", RNN_ANCHOR))
    cue_off_rel, go_rel, mo_rel = event_rel_times(anchor)
    conditions = np.asarray(emg_ds.conditions)

    trial_idx = _trial_idx_for_condition(conditions, args.condition, args.trial_pos)
    n_cond_trials = int(np.sum(conditions == args.condition))
    print(
        f"Plotting condition {args.condition}, trial {args.trial_pos + 1} of {n_cond_trials} "
        f"(dataset idx {trial_idx})"
    )

    out = SAVE_PATH / f"single_trials_input_target_c{args.condition:02d}_t{args.trial_pos}.svg"
    plot_single_trial_input_emg_kinematics(
        inputs=emg_ds.inputs.numpy(),
        emg=emg_ds.targets.numpy(),
        kinematics=kin_ds.targets.numpy(),
        conditions=conditions,
        cue_off_rel=cue_off_rel,
        go_rel=go_rel,
        mo_rel=mo_rel,
        dt=float(stats["dt"]),
        window_pre=float(stats["window_pre"]),
        anchor=anchor,
        condition_id=args.condition,
        trial_pos=args.trial_pos,
        trial_idx=trial_idx,
        save_path=out,
        show=False,
    )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
