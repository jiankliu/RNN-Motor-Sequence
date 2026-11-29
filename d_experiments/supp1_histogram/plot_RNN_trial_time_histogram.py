#!/usr/bin/env python3
"""Histogram of trial timing intervals from event.csv."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drnn.constants import CUE_DUR, DR_CONDITION_IDS, EVENT_CSV_PATH, EXPERIMENTS_DIR, SR_CONDITION_IDS
from drnn.utils import save_figure

FONTSIZE = 8
FIG_WIDTH_IN = 7.06
FIG_HEIGHT_IN = 1.6
PANEL_TITLES = ("Trial duration", "Memory delay", "Reaction time", "Movement duration")
PANEL_COLORS = ("steelblue", "purple", "darkorange")
MOVE_SR_COLOR = "seagreen"
MOVE_DR_COLOR = "purple"


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FONTSIZE)


def main() -> None:
    save_dir = EXPERIMENTS_DIR / "supp1_histogram"
    save_dir.mkdir(parents=True, exist_ok=True)

    event_full = pd.read_csv(EVENT_CSV_PATH)
    is_dr = event_full["condition"].isin(DR_CONDITION_IDS)
    event_full["move_end"] = np.where(is_dr, event_full["reach2_end"], event_full["reach1_end"])

    df = event_full.copy()
    valid = (
        (df["cue_on"] > 0)
        & (df["go"] > 0)
        & (df["move_onset"] > 0)
        & (df["move_end"] > 0)
    )
    df = df[valid]
    move_dur = df["move_end"] - df["move_onset"]
    sr_mask = df["condition"].isin(SR_CONDITION_IDS)
    dr_mask = df["condition"].isin(DR_CONDITION_IDS)
    move_sr = move_dur[sr_mask].to_numpy(dtype=float)
    move_dr = move_dur[dr_mask].to_numpy(dtype=float)

    # Uses move_onset from event.csv (shifted -150 ms; original in move_onset_original).
    trial_dur = df["move_end"] - df["cue_on"]
    memory_delay = (df["go"] - df["cue_on"]) - CUE_DUR
    reaction_time = df["move_onset"] - df["go"]

    fig, axes = plt.subplots(1, 4, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), sharey=True)
    for ax, values, title, color in zip(
        axes[:3],
        (trial_dur, memory_delay, reaction_time),
        PANEL_TITLES[:3],
        PANEL_COLORS,
    ):
        ax.hist(values, bins=30, color=color, edgecolor="k")
        ax.set_title(title, fontsize=FONTSIZE, pad=6)
        _style_axes(ax)

    move_bins = np.histogram_bin_edges(np.concatenate([move_sr, move_dr]), bins=30)
    ax_move = axes[3]
    ax_move.hist(
        move_sr,
        bins=move_bins,
        color=MOVE_SR_COLOR,
        edgecolor="k",
        label="Single reach",
        alpha=0.65,
    )
    ax_move.hist(
        move_dr,
        bins=move_bins,
        color=MOVE_DR_COLOR,
        edgecolor="k",
        label="Double reach",
        alpha=0.65,
    )
    ax_move.set_title(PANEL_TITLES[3], fontsize=FONTSIZE, pad=6)
    for values, color in ((move_sr, MOVE_SR_COLOR), (move_dr, MOVE_DR_COLOR)):
        ax_move.axvline(float(np.mean(values)), color=color, linestyle="--", linewidth=1.0, zorder=3)
    ax_move.legend(fontsize=FONTSIZE - 1, frameon=False, loc="upper right")
    _style_axes(ax_move)

    rt = reaction_time.to_numpy(dtype=float)
    rt_mean = float(np.mean(rt))
    ax_rt = axes[2]
    ax_rt.axvline(rt_mean, color="black", linestyle="--", linewidth=1.2, zorder=3)
    ymax = ax_rt.get_ylim()[1]
    ax_rt.text(
        rt_mean + 0.02 * (ax_rt.get_xlim()[1] - ax_rt.get_xlim()[0]),
        0.88 * ymax,
        f"{rt_mean:.2f} s",
        ha="left",
        va="top",
        fontsize=FONTSIZE,
        color="black",
        clip_on=False,
    )

    fig.tight_layout(rect=(0.05, 0.06, 1.0, 1.0), pad=0.3, w_pad=0.6)
    fig.supxlabel("Time (s)", fontsize=FONTSIZE, y=0.01)
    fig.supylabel("Trial count", fontsize=FONTSIZE, x=0.01)
    out = save_figure(fig, save_dir / "memory_delay_histogram.svg", bbox_inches=None)
    plt.close(fig)
    print(f"Saved -> {out}")
    print(f"n={len(df)}")
    print(f"memory delay {memory_delay.mean():.3f} ± {memory_delay.std(ddof=1):.3f} s")
    print(f"RT {rt_mean:.3f} ± {float(np.std(rt, ddof=1)):.3f} s")
    print(f"SR execution {move_sr.mean():.3f} ± {move_sr.std(ddof=1):.3f} s  n={move_sr.size}")
    print(f"DR execution {move_dr.mean():.3f} ± {move_dr.std(ddof=1):.3f} s  n={move_dr.size}")


if __name__ == "__main__":
    main()
