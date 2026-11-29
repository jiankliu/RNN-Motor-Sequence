#!/usr/bin/env python3
"""Condition-averaged RNN inputs (PCA or cue), EMG, and velocity."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drnn.analysis.cca import mo_align_cue_on_rates
from drnn.constants import EXPERIMENTS_DIR, MO_POST_S, MO_PRE_S, RNN_ANCHOR
from drnn.data import build_trial_dataset
from drnn.data.generation import load_event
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
CUE_FEATURE_LABELS = [
    r"$\sin(\theta_1)$",
    r"$\cos(\theta_1)$",
    r"$\sin(\theta_2)$",
    r"$\cos(\theta_2)$",
]


def plot_pca_rnn_condition_averages(
    *,
    inputs: np.ndarray,
    emg: np.ndarray,
    velocity: np.ndarray,
    conditions: np.ndarray,
    cue_on_rel: np.ndarray,
    cue_off_rel: np.ndarray,
    go_rel: np.ndarray,
    mo_rel: np.ndarray,
    dt: float,
    window_pre: float,
    window_post: float,
    anchor: str,
    input_mode: str = "pca",
    save_path,
    show: bool = False,
) -> plt.Figure:
    """Plot condition means: RNN input | EMG target | velocity target."""
    feature_labels = CUE_FEATURE_LABELS if input_mode == "cue" else None
    input_title = "cue" if input_mode == "cue" else "PCA"
    cond_ids = np.array(sorted(np.unique(conditions)))
    avg_input, avg_emg, avg_vel = [], [], []
    std_emg, std_vel = [], []
    mean_go, mean_cue_off, mean_cue_on, mean_mo = [], [], [], []
    for cid in cond_ids:
        mask = conditions == cid
        avg_input.append(inputs[mask].mean(axis=0))
        avg_emg.append(np.nanmean(emg[mask], axis=0))
        avg_vel.append(np.nanmean(velocity[mask], axis=0))
        std_emg.append(np.nanstd(emg[mask], axis=0))
        std_vel.append(np.nanstd(velocity[mask], axis=0))
        mean_cue_on.append(float(np.nanmean(cue_on_rel[mask])))
        mean_go.append(float(np.nanmean(go_rel[mask])))
        mean_cue_off.append(float(np.nanmean(cue_off_rel[mask])))
        mean_mo.append(float(np.nanmean(mo_rel[mask])))

    avg_input = np.stack(avg_input)
    avg_emg = np.stack(avg_emg)
    avg_vel = np.stack(avg_vel)
    std_emg = np.stack(std_emg)
    std_vel = np.stack(std_vel)
    mean_cue_on = np.asarray(mean_cue_on)
    mean_go = np.asarray(mean_go)
    mean_cue_off = np.asarray(mean_cue_off)
    mean_mo = np.asarray(mean_mo)

    t = _rel_axis(avg_input.shape[1], window_pre, dt)
    fig, axes = plt.subplots(len(cond_ids), 3, figsize=(14, 2.2 * len(cond_ids)), sharex=True)
    axes = np.atleast_2d(axes)
    plot_kw = dict(
        event_style="dots",
        tick_labelsize=TICK_FONTSIZE,
        event_marker_size=EVENT_MARKER_SIZE,
        lw=LINE_WIDTH,
    )
    for row, cid in enumerate(cond_ids):
        ev = dict(
            cue_on=float(mean_cue_on[row]),
            cue_off=float(mean_cue_off[row]),
            go=float(mean_go[row]),
            mo=float(mean_mo[row]),
        )
        _plot_input(
            axes[row, 0],
            t,
            avg_input[row],
            None,
            viridis=True,
            feature_labels=feature_labels,
            hold_label="Hold",
            **plot_kw,
            **ev,
        )
        _plot_emg(axes[row, 1], t, avg_emg[row], None, std=std_emg[row], **plot_kw, **ev)
        _plot_kin(
            axes[row, 2],
            t,
            avg_vel[row],
            None,
            two_color=True,
            kin_labels=["vel X", "vel Z"],
            std=std_vel[row],
            **plot_kw,
            **ev,
        )
        axes[row, 0].set_ylabel(f"cond {int(cid)}", fontsize=TICK_FONTSIZE)

    for ax in axes.ravel():
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    _shared_legend(
        fig,
        axes[0],
        fontsize=LEGEND_FONTSIZE,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        f"Condition-averaged {input_title} input, EMG, velocity | anchor={anchor} "
        f"| window=[-{window_pre:g}, +{window_post:g}] s",
        fontsize=16,
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    finish_figure(fig, save_path=save_path, show=show)
    return fig


def _trial_event_times_rel(anchor: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    events = load_event()
    cue = events["cue_on"].to_numpy(dtype=np.float64)
    go = events["go"].to_numpy(dtype=np.float64)
    mo = events["move_onset"].to_numpy(dtype=np.float64)
    if anchor == "cue_on":
        cue_on_rel = np.zeros(len(events), dtype=np.float64)
        cue_off_rel, go_rel, mo_rel = event_rel_times(anchor)
        return cue_on_rel, cue_off_rel, go_rel, mo_rel
    if anchor == "move_onset":
        cue_off_rel, go_rel, mo_rel = event_rel_times(anchor)
        return cue - mo, cue_off_rel, go_rel, mo_rel
    raise ValueError(f"Unsupported anchor {anchor!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-mode",
        choices=("pca", "cue"),
        default="pca",
        help="RNN input type for the input column",
    )
    parser.add_argument(
        "--anchor",
        choices=("cue_on", "move_onset"),
        default=RNN_ANCHOR,
        help="Time axis anchor for plotting (default: training anchor cue_on)",
    )
    args = parser.parse_args()

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    script_dir = Path(__file__).resolve().parent
    save_subdir = "RNN_trials_cue" if args.input_mode == "cue" else "RNN_trials"
    SAVE_PATH = script_dir / save_subdir
    SAVE_PATH.mkdir(parents=True, exist_ok=True)
    emg_ds, stats = build_trial_dataset(input_mode=args.input_mode, target="emg")
    vel_ds, _ = build_trial_dataset(input_mode=args.input_mode, target="velocity")
    anchor = args.anchor
    dt = float(stats["dt"])
    go_indices = np.asarray(emg_ds.go_indices)
    inputs = emg_ds.inputs.numpy()
    emg = emg_ds.targets.numpy()
    velocity = vel_ds.targets.numpy()
    window_pre = float(stats["window_pre"])
    window_post = float(stats["window_post"])
    if anchor == "move_onset":
        events = load_event()
        inputs = mo_align_cue_on_rates(inputs, go_indices, events, dt=dt)
        emg = mo_align_cue_on_rates(emg[..., np.newaxis], go_indices, events, dt=dt)[..., 0]
        velocity = mo_align_cue_on_rates(velocity, go_indices, events, dt=dt)
        window_pre, window_post = MO_PRE_S, MO_POST_S

    cue_on_rel, cue_off_rel, go_rel, mo_rel = _trial_event_times_rel(anchor)

    stem = "cue_rnn_condition_averages" if args.input_mode == "cue" else "pca_rnn_condition_averages"
    if anchor != RNN_ANCHOR:
        stem = f"{stem}_anchor_{anchor}"
    out = SAVE_PATH / f"{stem}.svg"
    plot_pca_rnn_condition_averages(
        inputs=inputs,
        emg=emg,
        velocity=velocity,
        conditions=np.asarray(emg_ds.conditions),
        cue_on_rel=cue_on_rel,
        cue_off_rel=cue_off_rel,
        go_rel=go_rel,
        mo_rel=mo_rel,
        dt=dt,
        window_pre=window_pre,
        window_post=window_post,
        anchor=anchor,
        input_mode=args.input_mode,
        save_path=out,
        show=False,
    )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
