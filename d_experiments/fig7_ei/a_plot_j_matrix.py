#!/usr/bin/env python3
"""Cue and PCA recurrent J (seed 44, best MSE), mean |J|, and pathway ΔH2 boxes."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_FIG_DIR = Path(__file__).resolve().parent
if str(_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(_FIG_DIR))

from drnn.constants import seed_run_dir
from drnn.utils import save_figure
from h_plot_block_delta_h2 import (  # noqa: E402
    draw_pathway_box,
    pathway_box_legend_handles,
    pathway_box_series,
)

EXPERIMENT_DIR = Path(__file__).resolve().parent
FS = 8
SEED = 44
TAGS = (
    ("Cue", "velocity_cue_ei_short_until_go"),
    ("PCA", "velocity_pca_ei_short_until_go"),
)
SERIES_STYLE = {
    "Cue": {"color": "white", "hatch": "///", "edgecolor": "k"},
    "PCA": {"color": "white", "hatch": None, "edgecolor": "k"},
}
POP_SLICES = (
    ("E", slice(0, 120)),
    ("D", slice(120, 160)),
    ("S", slice(160, 200)),
)
BLOCK_ORDER = tuple(
    f"{pre}\u2192{post}" for pre, _ in POP_SLICES for post, _ in POP_SLICES
)
BAR_POPS = ("E", "S", "D")
BAR_ORDER = tuple(f"{pre}\u2192{post}" for pre in BAR_POPS for post in BAR_POPS)
BOUNDARIES = (120, 160)
J_VMIN = -0.5
J_VMAX = 0.5
PV_SLICE = POP_SLICES[1][1]


def _sorted_j(tag: str) -> np.ndarray:
    path = seed_run_dir(tag, SEED) / f"best_{tag}.pth"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    j = state["J"].detach().cpu().numpy()
    e = state["e_mask"].detach().cpu().numpy().astype(bool)
    pv = state["pv_mask"].detach().cpu().numpy().astype(bool)
    som = state["som_mask"].detach().cpu().numpy().astype(bool)
    order = np.concatenate([np.flatnonzero(e), np.flatnonzero(pv), np.flatnonzero(som)])
    if order.size != j.shape[0]:
        raise RuntimeError(f"{tag}: population masks do not cover hidden units")
    return j[np.ix_(order, order)]


def _block_mean_abs(j: np.ndarray) -> np.ndarray:
    values = []
    for _pre, pre_slice in POP_SLICES:
        for _post, post_slice in POP_SLICES:
            values.append(float(np.abs(j[post_slice, pre_slice]).mean()))
    return np.asarray(values, dtype=np.float64)


def _display_j(j: np.ndarray) -> np.ndarray:
    """Copy for the heatmap. Legacy positive PV columns are drawn negative."""
    shown = np.array(j, copy=True)
    if float(shown[:, PV_SLICE].mean()) > 0.0:
        shown[:, PV_SLICE] *= -1.0
    return shown


def _draw_j(
    ax: plt.Axes,
    j: np.ndarray,
    title: str,
    *,
    show_ylabel: bool,
) -> plt.cm.ScalarMappable:
    image = ax.imshow(
        _display_j(j),
        cmap="RdBu_r",
        vmin=J_VMIN,
        vmax=J_VMAX,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    for edge in BOUNDARIES:
        ax.axhline(edge - 0.5, color="k", lw=0.6)
        ax.axvline(edge - 0.5, color="k", lw=0.6)
    centers = [60, 140, 180]
    labels = [name for name, _slice in POP_SLICES]
    ax.set_xticks(centers, labels, fontsize=FS)
    ax.set_yticks(centers, labels if show_ylabel else [], fontsize=FS)
    ax.set_xlabel("presynaptic", fontsize=FS)
    if show_ylabel:
        ax.set_ylabel("postsynaptic", fontsize=FS)
    ax.set_title(title, fontsize=FS)
    ax.tick_params(length=0)
    return image


def _draw_bars(ax: plt.Axes, means: dict[str, np.ndarray]) -> None:
    y = np.arange(len(BAR_ORDER))
    order = [BLOCK_ORDER.index(label) for label in BAR_ORDER]
    height = 0.36
    for offset, (name, _tag) in zip((-height / 2, height / 2), TAGS):
        style = SERIES_STYLE[name]
        ax.barh(
            y + offset,
            means[name][order],
            height=height,
            color=style["color"],
            hatch=style["hatch"],
            edgecolor=style["edgecolor"],
            linewidth=0.6,
            label=name,
            zorder=2,
        )
    ax.set_yticks(y, BAR_ORDER, fontsize=FS)
    ax.invert_yaxis()
    ax.set_xlabel(r"mean $|J|$", fontsize=FS)
    ax.tick_params(axis="x", labelsize=FS)
    ax.legend(
        frameon=False,
        fontsize=FS,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, max(float(v.max()) for v in means.values()) * 1.25)


def _gray_svg_hatch(path: Path) -> None:
    """SVG hatch patterns ignore hatch.color. Keep the bar outline black."""
    text = path.read_text()
    old = (
        'style="fill: #000000; stroke: #000000; stroke-width: 1.0; '
        'stroke-linecap: butt; stroke-linejoin: miter"'
    )
    new = (
        'style="fill: none; stroke: #8c8c8c; stroke-width: 0.6; '
        'stroke-linecap: butt; stroke-linejoin: miter"'
    )
    count = text.count(old)
    if count == 0:
        raise RuntimeError(f"hatch stroke not found in {path}")
    path.write_text(text.replace(old, new))


def main() -> None:
    matrices = {name: _sorted_j(tag) for name, tag in TAGS}
    means = {name: _block_mean_abs(j) for name, j in matrices.items()}
    for name, values in means.items():
        text = " ".join(f"{label}={value:.4f}" for label, value in zip(BLOCK_ORDER, values))
        print(f"{name} {text}")

    side = 1.05
    bar_w = 1.15
    top = 0.30
    bottom = 0.55
    left = 0.62
    fig_h = bottom + side + top
    gap = 0.14
    cbar_w = 0.12
    bar_gap = 1.10
    bar_legend_w = 0.70
    box_label_w = 0.70
    box_w = 2.35
    box_legend_w = 0.88
    fig_w = (
        left
        + side
        + gap
        + side
        + 0.06
        + cbar_w
        + bar_gap
        + bar_w
        + bar_legend_w
        + box_label_w
        + box_w
        + box_legend_w
    )
    fig = plt.figure(figsize=(fig_w, fig_h))
    cue_ax = fig.add_axes((left / fig_w, bottom / fig_h, side / fig_w, side / fig_h))
    pca_left = left + side + gap
    pca_ax = fig.add_axes((pca_left / fig_w, bottom / fig_h, side / fig_w, side / fig_h))
    cbar_left = pca_left + side + 0.06
    cbar_ax = fig.add_axes((cbar_left / fig_w, bottom / fig_h, cbar_w / fig_w, side / fig_h))
    bar_left = cbar_left + cbar_w + bar_gap
    bar_ax = fig.add_axes((bar_left / fig_w, bottom / fig_h, bar_w / fig_w, side / fig_h))
    box_left = bar_left + bar_w + bar_legend_w + box_label_w
    box_ax = fig.add_axes((box_left / fig_w, bottom / fig_h, box_w / fig_w, side / fig_h))
    image = _draw_j(cue_ax, matrices["Cue"], "Cue", show_ylabel=True)
    _draw_j(pca_ax, matrices["PCA"], "PCA", show_ylabel=False)
    cbar = fig.colorbar(image, cax=cbar_ax)
    cbar.set_ticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    cbar_ax.set_title("J", fontsize=FS, pad=4)
    cbar_ax.tick_params(labelsize=FS)
    _draw_bars(bar_ax, means)
    box_series = pathway_box_series(run_seed=SEED, checkpoint="mse", magnitudes=None)
    draw_pathway_box(box_ax, box_series, fs=FS)
    box_ax.legend(
        handles=pathway_box_legend_handles(box_series),
        frameon=False,
        fontsize=FS,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    out = EXPERIMENT_DIR / "j_matrix.svg"
    with plt.rc_context({"hatch.color": "0.55", "hatch.linewidth": 0.6}):
        save_figure(fig, out, bbox_inches=None)
    _gray_svg_hatch(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
