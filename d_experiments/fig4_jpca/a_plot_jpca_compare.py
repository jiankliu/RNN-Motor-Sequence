#!/usr/bin/env python3
"""MO-aligned jPCA compare (NKT + four velocity RNNs) → ``jpca_compare.svg``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from drnn.analysis.jpca import JPCA_NUM_PCS, JPCA_WINDOW_MS, print_jpca_summary, run_jpca
from drnn.constants import (
    COMPARE_FOLDER_BY_TAG,
    COMPARE_RATES_PANELS,
    CONDITION_IDS,
    CONDITION_VARIANT_MARKERS,
    EXPERIMENTS_DIR,
    FIRST_REACH_DIRECTION_COLORS,
    OUTPUTS_DIR,
    RolloutCheckpoint,
    condition_style,
    seed_run_dir,
)
from drnn.data.data_utils import load_npz
from drnn.data.rates import Rates, RatesSourceTag
from drnn.utils import FIGURE_WIDTH_IN, figure_size, finish_figure

SCALE_LEN = 1.0
SCALE_MARGIN = 0.12
FONTSIZE = 8
PANEL_LETTER_SIZE = 10
ROW_HEIGHT_IN = 1.45
WSPACE = 0.62
NUM_JPCS = 6
PLANE_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5))
DEFAULT_SEED = 44
DEFAULT_CHECKPOINT: RolloutCheckpoint = "mse"
DEFAULT_OUT = EXPERIMENTS_DIR / "fig4_jpca" / "jpca_compare.svg"


def _cache_path(tag: RatesSourceTag, seed: int, checkpoint: RolloutCheckpoint) -> Path:
    if tag == "nkt":
        return OUTPUTS_DIR / "nkt" / "analysis" / "jpca_active.npz"
    long_tag = COMPARE_FOLDER_BY_TAG[tag]
    return seed_run_dir(long_tag, seed) / "analysis" / f"jpca_1_18_{checkpoint}_active.npz"


def _cache_ok(result: dict[str, Any]) -> bool:
    projected = np.asarray(result.get("projected"))
    window = result.get("window_ms")
    pca_var = result.get("pca_variance")
    n_conditions = result.get("n_conditions")
    if projected.ndim != 3 or window is None or pca_var is None or n_conditions is None:
        return False
    cached_window = tuple(int(x) for x in np.asarray(window).reshape(-1))
    return (
        projected.shape[0] == len(CONDITION_IDS)
        and projected.shape[-1] >= NUM_JPCS
        and cached_window == tuple(JPCA_WINDOW_MS)
        and len(np.asarray(pca_var).reshape(-1)) >= JPCA_NUM_PCS
        and int(np.asarray(n_conditions).item()) == len(CONDITION_IDS)
        and bool(np.asarray(result.get("subtract_cc_mean", True)).item())
        and not bool(np.asarray(result.get("align_window_start", False)).item())
    )


def _fit_jpca(
    tag: RatesSourceTag,
    *,
    seed: int,
    checkpoint: RolloutCheckpoint,
    npz_path: Path | None,
) -> dict[str, Any]:
    # run_jpca soft-normalizes. Load raw active units so that step runs once.
    rates = Rates(
        tag,
        None if tag == "nkt" else seed,
        align="mo",
        dr_range="7-18",
        checkpoint=checkpoint,
        softnorm=False,
        non_silent=True,
    )
    return run_jpca(
        np.asarray(rates.rates),
        np.asarray(rates.trial_conditions, dtype=int),
        window_ms=JPCA_WINDOW_MS,
        num_pcs=JPCA_NUM_PCS,
        num_jpcs=NUM_JPCS,
        condition_ids=CONDITION_IDS,
        npz_path=npz_path,
    )


def _jpca_for_column(
    tag: RatesSourceTag,
    *,
    seed: int,
    checkpoint: RolloutCheckpoint,
    mode: str,
) -> dict[str, Any]:
    path = _cache_path(tag, seed, checkpoint)
    if mode == "plot" and path.is_file():
        cached = load_npz(path)
        if _cache_ok(cached):
            return cached
        return _fit_jpca(tag, seed=seed, checkpoint=checkpoint, npz_path=None)
    return _fit_jpca(tag, seed=seed, checkpoint=checkpoint, npz_path=path)


def _trajectories(result: dict[str, Any]) -> list[np.ndarray]:
    projected = np.asarray(result["projected"], dtype=float)
    if projected.ndim == 3:
        return [projected[i] for i in range(projected.shape[0])]
    return list(projected)


def _panel_limits(
    result: dict[str, Any],
    pc_pair: tuple[int, int],
) -> tuple[tuple[float, float], tuple[float, float]]:
    i, j = pc_pair
    stacked = np.vstack([traj[:, [i, j]] for traj in _trajectories(result)])
    center = stacked.mean(axis=0)
    half = float(np.max(np.abs(stacked - center))) * 1.04
    half = max(half, 0.5 * (SCALE_LEN + 2.0 * SCALE_MARGIN))
    if half <= 0:
        half = 1.0
    return (center[0] - half, center[0] + half), (center[1] - half, center[1] + half)


def _add_corner_scale(ax: plt.Axes, *, xlabel: str, ylabel: str) -> None:
    x0 = ax.get_xlim()[0] + SCALE_MARGIN
    y0 = ax.get_ylim()[0] + SCALE_MARGIN
    ax.plot(
        [x0, x0 + SCALE_LEN, np.nan, x0, x0],
        [y0, y0, np.nan, y0, y0 + SCALE_LEN],
        color="k",
        lw=1.2,
        solid_capstyle="butt",
        zorder=5,
    )
    labels = (
        (x0, y0 - 0.08 * SCALE_LEN, "0", "center", "top", 0),
        (x0 + SCALE_LEN, y0 - 0.08 * SCALE_LEN, "1", "center", "top", 0),
        (x0 - 0.08 * SCALE_LEN, y0 + SCALE_LEN, "1", "right", "center", 0),
        (x0 + 0.5 * SCALE_LEN, y0 - 0.28 * SCALE_LEN, xlabel, "center", "top", 0),
        (x0 - 0.28 * SCALE_LEN, y0 + 0.5 * SCALE_LEN, ylabel, "right", "center", 90),
    )
    for x, y, text, ha, va, rotation in labels:
        ax.text(x, y, text, ha=ha, va=va, rotation=rotation, fontsize=FONTSIZE, zorder=5)


def _panel_stats(result: dict[str, Any], pc_pair: tuple[int, int], *, show_r2: bool) -> str:
    lines: list[str] = []
    if show_r2 and result.get("r2_skew") is not None:
        lines.append(rf"$R^2_{{\mathrm{{skew}}}}={float(np.asarray(result['r2_skew']).item()):.2f}$")
    freqs = result.get("top_freqs_hz")
    if freqs is not None:
        freqs = np.asarray(freqs, dtype=float)
        freq_idx = pc_pair[0]
        if freq_idx < freqs.size:
            lines.append(f"$f={abs(float(freqs[freq_idx])):.2f}$ Hz")
    return "\n".join(lines)


def _plot_panel(ax: plt.Axes, result: dict[str, Any], pc_pair: tuple[int, int], *, show_r2: bool) -> None:
    conditions = np.asarray(result["conditions"], dtype=int)
    i, j = pc_pair
    for traj, cid in zip(_trajectories(result), conditions):
        style = condition_style(int(cid))
        data = traj[:, [i, j]]
        ax.plot(data[:, 0], data[:, 1], color=style["color"], linewidth=1.0)
        ax.scatter(
            data[0, 0],
            data[0, 1],
            color=style["color"],
            marker=style["marker"],
            s=20,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
    xlim, ylim = _panel_limits(result, pc_pair)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    _add_corner_scale(ax, xlabel=f"jPC{i + 1}", ylabel=f"jPC{j + 1}")
    stats = _panel_stats(result, pc_pair, show_r2=show_r2)
    if stats:
        ax.text(
            0.98,
            0.02,
            stats,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=FONTSIZE,
            linespacing=1.35,
            zorder=5,
        )


def _legend_handles() -> list[Line2D]:
    size = 6
    directions = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=FIRST_REACH_DIRECTION_COLORS[d],
            markersize=size,
            linestyle="None",
            label=f"{d}\N{DEGREE SIGN}",
        )
        for d in sorted(FIRST_REACH_DIRECTION_COLORS)
    ]
    variants = [
        Line2D(
            [0],
            [0],
            color="0.35",
            marker=CONDITION_VARIANT_MARKERS[variant],
            markerfacecolor="0.35",
            markersize=size,
            linestyle="-",
            linewidth=1.0,
            label=label,
        )
        for variant, label in ((0, "SR"), (2, "DR CW"), (1, "DR CCW"))
    ]
    return directions + variants


def plot_jpca_compare(results_by_label: dict[str, dict[str, Any]], save_path: Path, *, show: bool = False) -> plt.Figure:
    labels = list(results_by_label)
    fig, axes = plt.subplots(
        len(PLANE_PAIRS),
        len(labels),
        figsize=figure_size(ROW_HEIGHT_IN * len(PLANE_PAIRS), width=FIGURE_WIDTH_IN),
        squeeze=False,
    )
    axes[0, 0].text(
        -0.02,
        1.08,
        "a",
        transform=axes[0, 0].transAxes,
        fontsize=PANEL_LETTER_SIZE,
        fontweight="bold",
        va="bottom",
        ha="right",
        clip_on=False,
    )
    for row, pc_pair in enumerate(PLANE_PAIRS):
        for col, label in enumerate(labels):
            ax = axes[row, col]
            _plot_panel(ax, results_by_label[label], pc_pair, show_r2=(row == 0))
            if row == 0:
                ax.set_title(label, fontsize=FONTSIZE, pad=3)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.82, bottom=0.03, wspace=WSPACE, hspace=0.0)
    fig.legend(
        handles=_legend_handles(),
        bbox_to_anchor=(0.5, 0.935),
        loc="lower center",
        ncol=len(FIRST_REACH_DIRECTION_COLORS) + 3,
        fontsize=FONTSIZE,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.3,
        columnspacing=0.45,
        borderaxespad=0.0,
        bbox_transform=fig.transFigure,
    )
    finish_figure(fig, save_path=save_path, show=show, bbox_inches=None)
    if not show:
        plt.close(fig)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plot", "rerun"), default="plot")
    parser.add_argument("--run-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint", choices=("mse", "cca"), default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    for tag, _folder, label in COMPARE_RATES_PANELS:
        results[label] = _jpca_for_column(
            cast(RatesSourceTag, tag),
            seed=args.run_seed,
            checkpoint=args.checkpoint,
            mode=args.mode,
        )
        print_jpca_summary(results[label], title=f"{label} jPCA summary")
    plot_jpca_compare(results, args.out, show=args.show)


if __name__ == "__main__":
    main()
