#!/usr/bin/env python3
"""Plot selected example neurons: rows = sources, columns = matched neurons."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from drnn.constants import EXPERIMENTS_DIR

# Hand-picked examples from DR PSTH k-means heatmap (k=6, seed=0).
NKT_CLUSTER_EXAMPLES: dict[int, int] = {
    1: 84,
    2: 19,
    3: 85,
    5: 80,
}

EMG_RNN_CLUSTER_EXAMPLES: dict[int, int] = {
    2: 79,
    3: 179,
    4: 141,
    5: 56,
}

VELOCITY_RNN_CLUSTER_EXAMPLES: dict[int, int] = {
    2: 188,
    3: 25,
    4: 49,
    5: 175,
}

from nkt_fr_plots import (
    _COND_CMAP,
    _condition_event_means,
    _rel_axis,
    load_nkt_plot_data,
    load_rnn_mo_plot_data,
)
from drnn.utils import GO_MARKER_SIZE, MO_LINEWIDTH, finish_figure

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

FONTSIZE = 9
FIG_WIDTH_IN = 7.06
FIG_HEIGHT_IN = 4.0
TIME_SCALE_S = 0.5
TIME_SCALE_LABEL = "500 ms"
OUT_PATH = EXPERIMENTS_DIR / "fig3_neuron_firing" / "selected_neurons_fr_grid.svg"

# Rows = sources; columns = hand-picked DR-cluster examples (k=6, seed=0).
SELECTED: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("nkt", "Recorded", tuple(NKT_CLUSTER_EXAMPLES[c] for c in (1, 2, 3, 5))),
    ("emg_rnn", "EMG RNN", tuple(EMG_RNN_CLUSTER_EXAMPLES[c] for c in (2, 3, 4, 5))),
    ("velocity_rnn", "Velocity RNN", tuple(VELOCITY_RNN_CLUSTER_EXAMPLES[c] for c in (2, 3, 4, 5))),
)


def _load(tag: str):
    if tag == "nkt":
        return load_nkt_plot_data()
    return load_rnn_mo_plot_data(tag)


def _zscore_neuron(rates: np.ndarray, neuron_idx: int) -> np.ndarray:
    """Z-score one neuron across all trials and time."""
    r = rates[:, :, neuron_idx]
    sd = float(r.std())
    if sd < 1e-12:
        return r - r.mean()
    return (r - r.mean()) / sd


def _plot_zscored_neuron(
    ax: plt.Axes,
    data,
    neuron_idx: int,
    *,
    cond_ids: list[int],
    t: np.ndarray,
    norm: plt.Normalize,
    go_mean: float,
) -> None:
    z = _zscore_neuron(data.rates, neuron_idx)
    for cid in cond_ids:
        trials = np.where(data.conditions == cid)[0]
        ax.plot(
            t,
            z[trials].mean(axis=0),
            color=_COND_CMAP(norm(cid)),
            lw=1.0,
            alpha=0.95,
        )
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot(
        go_mean,
        0.0,
        clip_on=False,
        transform=trans,
        marker="^",
        color="black",
        markerfacecolor="black",
        markersize=GO_MARKER_SIZE,
        linestyle="None",
        zorder=6,
    )
    ax.axvline(
        x=0.0,
        color="gray",
        linestyle="--",
        linewidth=MO_LINEWIDTH,
        alpha=0.85,
        zorder=2,
    )


def _add_time_scale(ax: plt.Axes, *, duration_s: float = TIME_SCALE_S) -> None:
    """Horizontal bar under the axes indicating ``duration_s`` of time."""
    xlim = ax.get_xlim()
    span = xlim[1] - xlim[0]
    x1 = xlim[1] - 0.04 * span
    x0 = x1 - duration_s
    if x0 < xlim[0]:
        x0 = xlim[0] + 0.04 * span
        x1 = x0 + duration_s
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    y = -0.08
    ax.plot(
        [x0, x1],
        [y, y],
        color="black",
        linewidth=2.0,
        solid_capstyle="butt",
        transform=trans,
        clip_on=False,
        zorder=6,
    )
    ax.text(
        0.5 * (x0 + x1),
        y - 0.05,
        TIME_SCALE_LABEL,
        transform=trans,
        ha="center",
        va="top",
        fontsize=FONTSIZE,
        color="black",
        clip_on=False,
        zorder=6,
    )


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    n_rows = len(SELECTED)
    n_cols = len(SELECTED[0][2])
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        sharex=True,
        squeeze=False,
    )

    for row, (tag, label, neuron_ids) in enumerate(SELECTED):
        data = _load(tag)
        n_units = data.rates.shape[-1]
        for nid in neuron_ids:
            if nid < 0 or nid >= n_units:
                raise ValueError(f"{label}: neuron {nid} out of range [0, {n_units})")

        cond_ids = sorted(int(c) for c in np.unique(data.conditions))
        go_mean, _, _ = _condition_event_means(data, cond_ids)
        t = _rel_axis(data.rates.shape[1], data.window_pre, data.dt)
        norm = plt.Normalize(vmin=min(cond_ids), vmax=max(cond_ids))

        for col, nid in enumerate(neuron_ids):
            ax = axes[row, col]
            _plot_zscored_neuron(
                ax,
                data,
                nid,
                cond_ids=cond_ids,
                t=t,
                norm=norm,
                go_mean=go_mean,
            )
            ax.tick_params(axis="y", labelsize=FONTSIZE, pad=2)
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False, length=0)
            ax.set_xticks([])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_visible(False)
            if col == 0:
                ax.set_ylabel(label, fontsize=FONTSIZE, labelpad=4)

    fig.tight_layout(rect=(0.03, 0.08, 1.0, 0.90))
    fig.supylabel("Firing Rate (z-score)", fontsize=FONTSIZE)
    _add_time_scale(axes[-1, 0])

    left = min(ax.get_position().x0 for ax in axes.ravel())
    right = max(ax.get_position().x1 for ax in axes.ravel())
    bottom = min(ax.get_position().y0 for ax in axes.ravel())
    fig.text(
        0.5 * (left + right),
        bottom - 0.05,
        "Time(s)",
        fontsize=FONTSIZE,
        va="top",
        ha="center",
    )

    top_left = axes[0, 0].get_position()
    top_right = axes[0, -1].get_position()
    cbar_w = (2.0 / 3.0) * top_left.width
    cbar_h = 0.02
    cx = 0.5 * (top_left.x0 + top_right.x1)
    cax = fig.add_axes([cx - 0.5 * cbar_w, 0.955, cbar_w, cbar_h])
    sm = plt.cm.ScalarMappable(cmap=_COND_CMAP, norm=plt.Normalize(vmin=1, vmax=18))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Condition", fontsize=FONTSIZE, labelpad=2)
    cbar.set_ticks([1, 18])
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=FONTSIZE)

    event_handles = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="black",
            markerfacecolor="black",
            linestyle="None",
            markersize=GO_MARKER_SIZE,
            label="Go Cue",
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="--",
            linewidth=MO_LINEWIDTH,
            label="MO",
        ),
    ]
    fig.legend(
        handles=event_handles,
        loc="upper right",
        bbox_to_anchor=(top_right.x1, 0.995),
        ncol=1,
        frameon=False,
        fontsize=FONTSIZE,
        handletextpad=0.3,
        borderaxespad=0.0,
    )

    finish_figure(fig, save_path=OUT_PATH, show=False)
    plt.close(fig)
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
