#!/usr/bin/env python3
"""PCA of condition-mean RNN inputs: PC1 vs PC2 scatter.

Default: 18-condition EMG trial inputs (second PCA on flattened time series).
``--all-conditions``: fit PCA on NKT cue-window means for conditions 1–18,
project 1–36, scatter those input vectors in the 18-fit PC1–PC2 plane.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

from drnn.constants import (
    ALL_CONDITION_IDS,
    CONDITION_VARIANT_MARKERS,
    EXPERIMENTS_DIR,
    FIRST_REACH_DIRECTION_COLORS,
    PCA_RNN_SPEC_PATH,
    CONDITION_IDS,
    condition_style,
)
from drnn.data import build_trial_dataset
from drnn.data.dataloader import CONDITION_DF
from drnn.data.generation import project_pca_input_all_conditions
from drnn.utils import FIGURE_DPI, finish_figure

from nkt_window_pca import (
    fit_prep_window_pca_spec,
    save_prep_window_spec,
    verify_against_training_spec,
)

FONTSIZE = 14
SUPP2_OUT_DIR = Path(__file__).resolve().parent
MARKERSIZE = 160
FIG_WIDTH_IN = 5.0
FIG_HEIGHT_IN = 4.0

COMBINED_WIDTH_IN = 7.06
COMBINED_HEIGHT_IN = 3.2 * (2.0 / 3.0)
COMBINED_FONTSIZE = 8
COMBINED_MARKERSIZE = 58
COMBINED_LIM_PAD_PCA = (0.22, 0.22)
# PCA panel zoom relative to the shared range. 2 makes the 0–1 bar twice as long.
COMBINED_PCA_ZOOM = 2.0
# Extra PC1 margin so markers clear the frame and the 0–1 bar.
COMBINED_PCA_X_PAD = 0.18
# Shift the wider PCA panel left, in figure fraction.
COMBINED_PCA_SHIFT_LEFT = 0.03
COMBINED_LIM_PAD_CUE = (0.14, 0.32)
COMBINED_LEGEND_MARKERSIZE = 8

# offset_label in condition_map.csv (SR has empty label).
OFFSET_MARKERS: dict[str, str] = {
    "SR": "o",
    "120ccw": "s",
    "120cw": "^",
    "180": "D",
    "60ccw": "v",
    "60cw": "P",
}
OFFSET_LEGEND_ORDER: tuple[tuple[str, str], ...] = (
    ("SR", "SR"),
    ("120ccw", "DR 120 CCW"),
    ("120cw", "DR 120 CW"),
    ("180", "DR 180"),
    ("60ccw", "DR 60 CCW"),
    ("60cw", "DR 60 CW"),
)
# Wang 18-condition figures: all reach angles; DR markers for SR and 120° offsets only.
WANG_18_LEGEND_EXCLUDE_OFFSETS: frozenset[str] = frozenset(
    {"180", "60ccw", "60cw"}
)


def _condition_mean_inputs(
    inputs: np.ndarray,
    conditions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_conditions, n_time * n_channels) matrix and condition IDs."""
    cond_ids = np.array(sorted(np.unique(conditions)), dtype=int)
    rows = []
    for cid in cond_ids:
        mean_traj = inputs[conditions == cid].mean(axis=0)
        rows.append(mean_traj.reshape(-1))
    return np.stack(rows, axis=0), cond_ids


def _offset_key(cid: int) -> str:
    row = CONDITION_DF.loc[int(cid)]
    if not bool(row["dr"]):
        return "SR"
    label = row["offset_label"]
    if pd.isna(label):
        return "SR"
    return str(label)


def _all_condition_style(cid: int) -> dict[str, str]:
    theta1 = int(CONDITION_DF.loc[int(cid), "theta1"])
    return {
        "color": FIRST_REACH_DIRECTION_COLORS[theta1],
        "marker": OFFSET_MARKERS[_offset_key(cid)],
    }


def _legend_handles() -> list[Line2D]:
    direction_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=FIRST_REACH_DIRECTION_COLORS[d],
            markersize=12,
            linestyle="None",
            label=f"{d}\N{DEGREE SIGN}",
        )
        for d in sorted(FIRST_REACH_DIRECTION_COLORS)
    ]
    # Display order: SR, DR CW, DR CCW (markers o, ^, s).
    variant_order = (
        (0, "SR"),
        (2, "DR CW"),
        (1, "DR CCW"),
    )
    variant_handles = [
        Line2D(
            [0],
            [0],
            marker=CONDITION_VARIANT_MARKERS[v],
            color="w",
            markerfacecolor="0.45",
            markersize=12,
            linestyle="None",
            label=label,
        )
        for v, label in variant_order
    ]
    return direction_handles + variant_handles


def _all_condition_legend_handles(
    *,
    exclude_directions: frozenset[int] = frozenset(),
    exclude_offset_keys: frozenset[str] = frozenset(),
) -> list[Line2D]:
    direction_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=FIRST_REACH_DIRECTION_COLORS[d],
            markersize=12,
            linestyle="None",
            label=f"{d}\N{DEGREE SIGN}",
        )
        for d in sorted(FIRST_REACH_DIRECTION_COLORS)
        if d not in exclude_directions
    ]
    variant_handles = [
        Line2D(
            [0],
            [0],
            marker=OFFSET_MARKERS[key],
            color="w",
            markerfacecolor="0.45",
            markersize=12,
            linestyle="None",
            label=label,
        )
        for key, label in OFFSET_LEGEND_ORDER
        if key not in exclude_offset_keys
    ]
    return direction_handles + variant_handles


def _set_pc_limits_with_pad(
    ax: plt.Axes,
    scores_2d: np.ndarray,
    x_pad: float,
    y_pad: float,
) -> None:
    xs = np.asarray(scores_2d[:, 0], dtype=np.float64)
    ys = np.asarray(scores_2d[:, 1], dtype=np.float64)
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    xspan = xmax - xmin
    yspan = ymax - ymin
    if xspan < 1e-9:
        xspan = 1.0
        xmin -= 0.5
        xmax += 0.5
    if yspan < 1e-9:
        yspan = 1.0
        ymin -= 0.5
        ymax += 0.5
    ax.set_xlim(xmin - x_pad * xspan, xmax + x_pad * xspan)
    ax.set_ylim(ymin - y_pad * yspan, ymax + y_pad * yspan)


def _share_pc_limits(axes: list[plt.Axes] | tuple[plt.Axes, ...]) -> None:
    """Use one PC1 and PC2 range so a unit of 1 has the same length on every panel."""
    x0 = min(float(ax.get_xlim()[0]) for ax in axes)
    x1 = max(float(ax.get_xlim()[1]) for ax in axes)
    y0 = min(float(ax.get_ylim()[0]) for ax in axes)
    y1 = max(float(ax.get_ylim()[1]) for ax in axes)
    for ax in axes:
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)


def _place_wider_pca_panel(fig: plt.Figure, cue_ax: plt.Axes, pca_ax: plt.Axes) -> None:
    """Widen the PCA axes to its PC1 limits and shift it left of the cue panel."""
    fig.canvas.draw()
    cue = cue_ax.get_position()
    pca = pca_ax.get_position()
    x0, x1 = pca_ax.get_xlim()
    y0, y1 = pca_ax.get_ylim()
    xspan = float(x1 - x0)
    yspan = float(y1 - y0)
    fig_w, fig_h = fig.get_size_inches()
    new_w = pca.height * (fig_h / fig_w) * (xspan / yspan)
    new_x = pca.x1 - new_w - COMBINED_PCA_SHIFT_LEFT
    min_x = cue.x1 + 0.02
    if new_x < min_x:
        new_x = min_x
    pca_ax.set_position([new_x, pca.y0, new_w, pca.height], which="both")


def _zoom_limits_about_center(
    ax: plt.Axes,
    *,
    zoom: float,
    center: tuple[float, float],
    span: tuple[float, float],
) -> None:
    """Set limits to ``span / zoom``, centered on ``center``."""
    cx, cy = center
    hx = span[0] / (2.0 * zoom)
    hy = span[1] / (2.0 * zoom)
    ax.set_xlim(cx - hx, cx + hx)
    ax.set_ylim(cy - hy, cy + hy)


def _style_minimal_origin_axes(ax: plt.Axes, *, fontsize: float) -> None:
    """Hide spines and ticks. Draw an L-shaped 0–1 scale bar at the lower-left corner."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    xmin, ymin = float(ax.get_xlim()[0]), float(ax.get_ylim()[0])
    length = 1.0
    color = "0.15"
    lw = 1.0
    ax.plot(
        [xmin, xmin + length],
        [ymin, ymin],
        color=color,
        lw=lw,
        solid_capstyle="butt",
        clip_on=False,
        zorder=4,
    )
    ax.plot(
        [xmin, xmin],
        [ymin, ymin + length],
        color=color,
        lw=lw,
        solid_capstyle="butt",
        clip_on=False,
        zorder=4,
    )
    label_kw = dict(fontsize=fontsize, color=color, clip_on=False, zorder=4)
    ax.annotate(
        "0",
        (xmin, ymin),
        xytext=(-1, -2),
        textcoords="offset points",
        ha="right",
        va="top",
        **label_kw,
    )
    ax.annotate(
        "1",
        (xmin + length, ymin),
        xytext=(0, -2),
        textcoords="offset points",
        ha="center",
        va="top",
        **label_kw,
    )
    ax.annotate(
        "1",
        (xmin, ymin + length),
        xytext=(-2, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        **label_kw,
    )


def _draw_pc_scatter_on_ax(
    ax: plt.Axes,
    *,
    scores_2d: np.ndarray,
    cond_ids: np.ndarray,
    var: np.ndarray,
    style_fn,
    fontsize: float = FONTSIZE,
    markersize: float = MARKERSIZE,
    show_variance_in_labels: bool = True,
    lim_pad: tuple[float, float] | None = None,
    minimal_origin_axes: bool = False,
) -> None:
    for cid, (pc1, pc2) in zip(cond_ids, scores_2d):
        style = style_fn(int(cid))
        ax.scatter(
            pc1,
            pc2,
            s=markersize,
            color=style["color"],
            marker=style["marker"],
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

    if show_variance_in_labels:
        ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)", fontsize=fontsize)
        ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)", fontsize=fontsize)
    else:
        ax.set_xlabel("PC1", fontsize=fontsize)
        ax.set_ylabel("PC2", fontsize=fontsize)
    ax.tick_params(labelsize=fontsize)
    if lim_pad is not None:
        _set_pc_limits_with_pad(ax, scores_2d, lim_pad[0], lim_pad[1])
    ax.set_aspect("equal", adjustable="box")
    if minimal_origin_axes:
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
        ax.axvline(0.0, color="0.85", lw=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def _scatter_pc_plane(
    *,
    scores_2d: np.ndarray,
    cond_ids: np.ndarray,
    var: np.ndarray,
    style_fn,
    legend_handles: list[Line2D],
    save_path: Path | str | None = None,
    show: bool = False,
    show_legend: bool = True,
    fontsize: float = FONTSIZE,
    markersize: float = MARKERSIZE,
    legend_markersize: float = 12,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    _draw_pc_scatter_on_ax(
        ax,
        scores_2d=scores_2d,
        cond_ids=cond_ids,
        var=var,
        style_fn=style_fn,
        fontsize=fontsize,
        markersize=markersize,
    )

    if show_legend:
        ax.legend(
            handles=legend_handles,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=fontsize,
            frameon=False,
            handletextpad=0.4,
            labelspacing=0.4,
            borderaxespad=0.0,
            markerscale=legend_markersize / 12.0,
        )
    fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show)
    if not show:
        plt.close(fig)
    return fig


def plot_conditional_input_pca(
    *,
    inputs: np.ndarray,
    conditions: np.ndarray,
    save_path: Path | str | None = None,
    show: bool = False,
) -> plt.Figure:
    """Scatter 18 condition-mean inputs in their PC1-PC2 plane."""
    x, cond_ids = _condition_mean_inputs(inputs, conditions)
    pca = PCA(n_components=2)
    scores = pca.fit_transform(x)
    var = pca.explained_variance_ratio_ * 100.0
    return _scatter_pc_plane(
        scores_2d=scores,
        cond_ids=cond_ids,
        var=var,
        style_fn=condition_style,
        legend_handles=_legend_handles(),
        save_path=save_path,
        show=show,
    )


def _cue_direction_vector(cid: int) -> np.ndarray:
    """Sin/cos direction channels (4) for one condition; matches ``build_cue_inputs``."""
    row = CONDITION_DF.loc[int(cid)]
    r1 = np.radians(int(row["theta1"]))
    vec = np.array([np.sin(r1), np.cos(r1), 0.0, 0.0], dtype=np.float64)
    if bool(row["dr"]):
        if pd.isna(row["theta21"]):
            raise ValueError(f"condition {cid}: DR row missing theta21")
        r21 = np.radians(int(row["theta21"]))
        vec[2] = np.sin(r21)
        vec[3] = np.cos(r21)
    return vec


def load_cue_input_pca_scores(
    cond_ids: list[int] | tuple[int, ...],
    *,
    vector_fn=_cue_direction_vector,
) -> dict[str, np.ndarray]:
    """PCA of per-condition sin/cos vectors; return scores and variance for PC1–PC2 plot."""
    ids = np.asarray(cond_ids, dtype=np.int32)
    vectors = np.stack([vector_fn(int(cid)) for cid in ids], axis=0)
    n_comp = min(4, vectors.shape[0], vectors.shape[1])
    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(vectors)
    return {
        "cond_pc_vector": scores,
        "cond_ids": ids,
        "explained_variance_ratio": np.asarray(
            pca.explained_variance_ratio_, dtype=np.float64
        ),
    }


def load_training_pca_input_spec(
    path: Path = PCA_RNN_SPEC_PATH,
) -> dict[str, np.ndarray]:
    """Training PCA-input vectors (conditions 1–18) from ``nkt_pca_input_spec.npz``."""
    data = np.load(path)
    return {
        "cond_pc_vector": np.asarray(data["cond_pc_vector"], dtype=np.float64),
        "cond_ids": np.asarray(data["cond_ids"], dtype=np.int32),
        "explained_variance_ratio": np.asarray(
            data["explained_variance_ratio"], dtype=np.float64
        ),
    }


def plot_pca_and_cue_input_combined_18(
    *,
    save_path: Path | str | None = None,
    show: bool = False,
) -> plt.Figure:
    """One row, two columns: sin/cos cue-input, then NKT PCA-input (18 conditions)."""
    pca_spec = load_training_pca_input_spec()
    cue_spec = load_cue_input_pca_scores(list(CONDITION_IDS))
    legend_handles = _all_condition_legend_handles(
        exclude_offset_keys=WANG_18_LEGEND_EXCLUDE_OFFSETS,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(COMBINED_WIDTH_IN, COMBINED_HEIGHT_IN),
    )
    panel_specs = (
        (cue_spec, r"Cue (sin/cos of $\theta_1$ and $\theta_{21}$)", COMBINED_LIM_PAD_CUE),
        (pca_spec, "PCA", COMBINED_LIM_PAD_PCA),
    )
    for ax, (spec, title, lim_pad) in zip(axes, panel_specs, strict=True):
        scores_2d = np.asarray(spec["cond_pc_vector"])[:, :2]
        var = np.asarray(spec["explained_variance_ratio"][:2], dtype=np.float64) * 100.0
        _draw_pc_scatter_on_ax(
            ax,
            scores_2d=scores_2d,
            cond_ids=np.asarray(spec["cond_ids"]),
            var=var,
            style_fn=_all_condition_style,
            fontsize=COMBINED_FONTSIZE,
            markersize=COMBINED_MARKERSIZE,
            show_variance_in_labels=False,
            lim_pad=lim_pad,
            minimal_origin_axes=True,
        )
        ax.set_title(title, fontsize=COMBINED_FONTSIZE)

    pca_center = (
        0.5 * sum(axes[1].get_xlim()),
        0.5 * sum(axes[1].get_ylim()),
    )
    _share_pc_limits(axes)
    shared_span = (
        float(axes[0].get_xlim()[1] - axes[0].get_xlim()[0]),
        float(axes[0].get_ylim()[1] - axes[0].get_ylim()[0]),
    )
    _zoom_limits_about_center(
        axes[1],
        zoom=COMBINED_PCA_ZOOM,
        center=pca_center,
        span=shared_span,
    )
    pca_x = np.asarray(pca_spec["cond_pc_vector"])[:, 0]
    axes[1].set_xlim(
        float(pca_x.min()) - COMBINED_PCA_X_PAD,
        float(pca_x.max()) + COMBINED_PCA_X_PAD,
    )
    for ax in axes:
        _style_minimal_origin_axes(ax, fontsize=COMBINED_FONTSIZE)

    axes[1].legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=COMBINED_FONTSIZE,
        frameon=False,
        handletextpad=0.4,
        labelspacing=0.35,
        borderaxespad=0.0,
        markerscale=COMBINED_LEGEND_MARKERSIZE / 12.0,
    )
    fig.tight_layout()
    _place_wider_pca_panel(fig, axes[0], axes[1])
    finish_figure(fig, save_path=save_path, show=show, bbox_inches=None)
    if not show:
        plt.close(fig)
    return fig


def plot_projected_input_pca(
    *,
    scores: np.ndarray,
    cond_ids: np.ndarray,
    var_ratio: np.ndarray,
    save_path: Path | str | None = None,
    show: bool = False,
    show_legend: bool = True,
    legend_exclude_directions: frozenset[int] = frozenset(),
    legend_exclude_offset_keys: frozenset[str] = frozenset(),
) -> plt.Figure:
    """Scatter all-condition input vectors in the 18-fit PC1–PC2 plane."""
    var = np.asarray(var_ratio[:2], dtype=np.float64) * 100.0
    return _scatter_pc_plane(
        scores_2d=np.asarray(scores)[:, :2],
        cond_ids=np.asarray(cond_ids),
        var=var,
        style_fn=_all_condition_style,
        legend_handles=_all_condition_legend_handles(
            exclude_directions=legend_exclude_directions,
            exclude_offset_keys=legend_exclude_offset_keys,
        ),
        save_path=save_path,
        show=show,
        show_legend=show_legend,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument(
        "--all-conditions",
        action="store_true",
        help="Plot all 36 PCA-input vectors (refits cue-window PCA on NKT)",
    )
    parser.add_argument(
        "--pca-input-18",
        action="store_true",
        help="Plot 18 training PCA-input vectors from nkt_pca_input_spec.npz",
    )
    parser.add_argument(
        "--cue-input-18",
        action="store_true",
        help="Plot 18 sin/cos cue-input vectors (PCA on 4D direction channels)",
    )
    parser.add_argument(
        "--cue-input-18-theta21",
        action="store_true",
        help="Alias for --cue-input-18 (cue channels use MovDir2 / theta21)",
    )
    parser.add_argument(
        "--cue-input-36",
        action="store_true",
        help="Plot all 36 sin/cos cue-input vectors",
    )
    parser.add_argument(
        "--combined-18",
        action="store_true",
        help="One-row figure: PCA-input (left) and sin/cos cue-input (right)",
    )
    parser.add_argument(
        "--verify-cue-window",
        action="store_true",
        help="Recompute cue-window PCA and compare to nkt_pca_input_spec.npz",
    )
    parser.add_argument(
        "--prep-input-36",
        action="store_true",
        help=(
            "Prep window (seqcue_off → go): PCA on trial means, "
            "scatter 36 condition-mean PC scores"
        ),
    )
    args = parser.parse_args()

    if args.verify_cue_window:
        verify_against_training_spec()
        return

    if args.prep_input_36:
        spec = fit_prep_window_pca_spec()
        save_prep_window_spec(spec)
        out = SUPP2_OUT_DIR / "conditional_input_pca_prep_all36_pc1_pc2.svg"
        plot_projected_input_pca(
            scores=spec["cond_pc_vector"],
            cond_ids=spec["cond_ids"],
            var_ratio=spec["explained_variance_ratio"],
            save_path=out,
            show=args.show,
            legend_exclude_offset_keys=frozenset(),
        )
        print(f"Saved -> {out}")
        return

    if args.combined_18:
        out_dir = EXPERIMENTS_DIR / "supp2_pca_input"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "conditional_input_pca_cue_18_pc1_pc2.svg"
        plot_pca_and_cue_input_combined_18(save_path=out, show=args.show)
        print(f"Saved -> {out}")
        return

    if args.cue_input_18 or args.cue_input_36 or args.cue_input_18_theta21:
        if args.cue_input_18_theta21 and not args.cue_input_18:
            args.cue_input_18 = True
        out_dir = EXPERIMENTS_DIR / "supp2_pca_input"
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.cue_input_36:
            spec = load_cue_input_pca_scores(list(ALL_CONDITION_IDS))
            out = out_dir / "conditional_input_cue_all36_pc1_pc2.svg"
            legend_exclude_offsets = frozenset()
        else:
            spec = load_cue_input_pca_scores(list(CONDITION_IDS))
            out = out_dir / "conditional_input_cue_18_pc1_pc2.svg"
            legend_exclude_offsets = WANG_18_LEGEND_EXCLUDE_OFFSETS
        plot_projected_input_pca(
            scores=spec["cond_pc_vector"],
            cond_ids=spec["cond_ids"],
            var_ratio=spec["explained_variance_ratio"],
            save_path=out,
            show=args.show,
            legend_exclude_offset_keys=legend_exclude_offsets,
        )
        print(f"Saved -> {out}")
        return

    if args.pca_input_18 or args.all_conditions:
        out_dir = EXPERIMENTS_DIR / "supp2_pca_input"
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.all_conditions:
            spec = project_pca_input_all_conditions()
            out = out_dir / "conditional_input_pca_all36_pc1_pc2.svg"
            legend_exclude_offsets = frozenset()
        else:
            spec = load_training_pca_input_spec()
            out = out_dir / "conditional_input_pca_18_pc1_pc2.svg"
            legend_exclude_offsets = WANG_18_LEGEND_EXCLUDE_OFFSETS
        plot_projected_input_pca(
            scores=spec["cond_pc_vector"],
            cond_ids=spec["cond_ids"],
            var_ratio=spec["explained_variance_ratio"],
            save_path=out,
            show=args.show,
            legend_exclude_offset_keys=legend_exclude_offsets,
        )
        print(f"Saved -> {out}")
        return

    ds, _stats = build_trial_dataset(input_mode="pca", target="emg")
    inputs = ds.inputs.numpy()
    conditions = np.asarray(ds.conditions, dtype=int)

    out_dir = EXPERIMENTS_DIR / "fig1_schematics" / "RNN_trials"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "conditional_input_pca_pc1_pc2.svg"
    plot_conditional_input_pca(
        inputs=inputs,
        conditions=conditions,
        save_path=out,
        show=args.show,
    )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
