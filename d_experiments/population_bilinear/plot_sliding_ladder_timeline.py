"""Plots for sliding ladder timeline aggregate.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from drnn.analysis.binding.population_joint_ladder import LADDER_BLOCKS

BLOCK_COLORS = {
    "reach1": "#1f77b4",
    "reach2": "#ff7f0e",
    "bending": "#2ca02c",
    "combination": "#d62728",
}
BLOCK_LABELS = {
    "reach1": "reach 1",
    "reach2": "reach 2",
    "bending": "bending",
    "combination": "combination",
}


def _plot_shares_panel(ax, agg: dict[str, Any], *, title: str) -> None:
    t = np.asarray(agg["shares_pct"]["bin_time"], dtype=float)
    noise = agg.get("noise_p95", {})
    for block in LADDER_BLOCKS:
        curve = agg["shares_pct"][block]
        y = np.asarray(curve["mean"], dtype=float)
        ci = curve.get("ci95")
        ax.plot(t, y, color=BLOCK_COLORS[block], label=BLOCK_LABELS[block], lw=1.5)
        if ci:
            lo, hi = np.asarray(ci[0]), np.asarray(ci[1])
            ax.fill_between(t, lo, hi, color=BLOCK_COLORS[block], alpha=0.15)
    if noise and "reach1" in noise:
        # Grey band: max noise p95 across blocks, scaled to % of sum at each t
        nmat = np.stack(
            [np.asarray(noise[b]["mean"], dtype=float) for b in LADDER_BLOCKS],
            axis=0,
        )
        nmax = np.nanmax(nmat, axis=0)
        ysum = np.nansum(
            np.stack([np.asarray(agg["shares_pct"][b]["mean"], dtype=float) for b in LADDER_BLOCKS]),
            axis=0,
        )
        # approximate noise share ceiling
        with np.errstate(divide="ignore", invalid="ignore"):
            noise_pct = np.where(ysum > 1e-6, 100.0 * nmax / (ysum + nmax + 1e-12), 0.0)
        ax.fill_between(t, 0, noise_pct, color="0.7", alpha=0.35, label="noise p95 (approx)")
    ax.set_ylabel("% variance share")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(t[0], t[-1])


def _plot_ss_panel(ax, agg: dict[str, Any], *, title: str) -> None:
    ss = agg["ss_cond"]
    t = np.asarray(ss["bin_time"], dtype=float)
    y = np.asarray(ss["mean"], dtype=float)
    ax.plot(t, y, color="0.2", lw=1.5)
    ci = ss.get("ci95")
    if ci:
        ax.fill_between(t, ci[0], ci[1], color="0.5", alpha=0.25)
    ax.set_ylabel("SS_cond")
    ax.set_xlabel("time (s)")
    ax.set_title(title)
    ax.set_xlim(t[0], t[-1])


def plot_aggregate(align_block: dict[str, Any], out_path: Path, *, title: str) -> None:
    """Two rows (shares, SS) x two cols (NKT, RNN)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col")
    cols = []
    if "nkt" in align_block:
        cols.append(("nkt", align_block["nkt"]))
    if "rnn" in align_block:
        cols.append(("rnn", align_block["rnn"]))
    for j, (name, agg) in enumerate(cols):
        _plot_shares_panel(axes[0, j], agg, title=f"{name.upper()} — shares")
        _plot_ss_panel(axes[1, j], agg, title=f"{name.upper()} — total")
    if len(cols) == 1:
        axes[0, 1].set_visible(False)
        axes[1, 1].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_path.with_suffix(f".{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
