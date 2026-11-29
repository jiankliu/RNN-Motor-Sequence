#!/usr/bin/env python3
"""Redraw the two Fig6 pseudo-4 noise figures from saved scores.

RNN columns use the MSE rollout, seed 44.
NKT is recorded data. It has no MSE or CCA checkpoint.

    uv run python plot_fig6_pseudo4_nkt_noise.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

import pandas as pd
from scipy.stats import t as student_t

from drnn.constants import (
    COMPARE_LABEL_BY_FOLDER,
    COMPARE_MODELS,
    MO_PRE_S,
    NKT_EVENT_18CONDITIONS_PATH,
    NKT_MAT_MO_PRE_S,
    PREP_WINDOW_S,
)
from drnn.utils import FIGURE_WIDTH_IN, SOURCE_COLORS, save_figure

_HERE = Path(__file__).resolve().parent
DATA = _HERE / "data"
RUN_SEED = 44
N_REPEATS = 100
NOISE_SUBDIR = "pseudo4_nkt_noise"
RNN_SOURCES = tuple(source for source in COMPARE_MODELS if source != "nkt")
DYNAMICS = ("population", "h1", "h2")
NKT_SUMMARY = DATA / "nkt_pseudo4" / "sliding_h1_h2_summary.json"
NKT_DECODE = DATA / "nkt_pseudo4"
OUT_BINDING = _HERE / "h2_binding_traces_cue_dr718_pseudo4_nkt_noise.svg"
OUT_KAPPA = (
    _HERE
    / "h2_decode_dynamics_grid_by_readout_pop_h1_h2_dr718_pseudo4_nkt_noise_c0p425_kappa.svg"
)

CUE_VELOCITY_SOURCES = tuple(COMPARE_MODELS)
CUE_VELOCITY_LABELS = COMPARE_LABEL_BY_FOLDER
VELOCITY_COLORS = {k: SOURCE_COLORS[k] for k in CUE_VELOCITY_SOURCES if k in SOURCE_COLORS}

ADJ_R2_RED_KEY = "mean_adj_r2_red"
ADJ_R2_FULL_KEY = "mean_adj_r2_full"
THETA_N_CLASSES = 6
JOINT_N_CLASSES = 12

FONTSIZE = 8
TRACE_LW = 1.5
TRACE_PREP_SHADE_S = PREP_WINDOW_S
FDR_YLIM = (0.0, 100.0)
ADJ_R2_TRACE_YLIM = (0.0, 100.0)
ACC_YLIM = (0.0, 1.0)
SMOOTH_SIGMA_BINS = 3.0
YLABEL_DELTA = "Mean adj-R² (%)"
LEGEND_LABEL_JOINT_FULL = "H1 + H2"
LEGEND_LABEL_JOINT_REDUCED = "H1"
PREP_BAR_TITLE = "Prep"
H1_BAR_ALPHA = 0.45
BAR_WIDTH = 0.36
BAR_EDGE_LW = 0.6
BAR_LABEL_BOTTOM_IN = 0.85
FIGSIZE = (7.06, 5.5 * 7.06 / 13.5)
LAYOUT_TRACE_ROW_HEIGHT = (0.40, 0.40)
LAYOUT_HSPACE_TRACE_ROWS = 0.38
LAYOUT_BINDING_COL_WIDTH = (1.0, 1.0, 1.0, 1.0, 1.0)
LAYOUT_BINDING_COL_WSPACE = 0.12
TRACE_HEIGHT_SCALE = 1.5
_BINDING_HEIGHT_PER_WIDTH = FIGSIZE[1] / FIGSIZE[0]

JOINT_MARK_COLOR = "#2f4b7c"
JOINT_ABOVE_MARGINAL_ALPHA = 0.01
JOINT_ABOVE_MARGINAL_N_PERM = 10000
JOINT_ABOVE_MARGINAL_SEED = 0
READOUT_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("Full population", "population", "#333333", "-"),
    (r"H$_1$", "h1", "#ff7f0e", "-"),
    (r"H$_2$", "h2", "#9467bd", "-"),
)
_BAR_TICKS = ("Pop", r"H$_1$", r"H$_2$")
KAPPA_LINE_SPECS: tuple[tuple[str, str, int, str | None, str], ...] = (
    (r"$\theta_1$", "theta1_accuracy", THETA_N_CLASSES, None, "#b4b4b4"),
    (r"$\theta_{21}$", "theta21_accuracy", THETA_N_CLASSES, None, "#686868"),
    (
        r"Marginal: $(\theta_1)\times(\theta_{21})$",
        "marginals_accuracy",
        JOINT_N_CLASSES,
        "marginals",
        "#98c1d9",
    ),
    (
        r"Joint $(\theta_1,\theta_{21})$",
        "joint_accuracy",
        JOINT_N_CLASSES,
        None,
        JOINT_MARK_COLOR,
    ),
)
JOINT_KAPPA_GAP_SCALE = 1.0 / (1.0 - 1.0 / float(JOINT_N_CLASSES))
# NKT event labels use the source movement onset. Analysis uses the onset 150 ms earlier.
REACH_ONSET_SHIFT_S = NKT_MAT_MO_PRE_S - MO_PRE_S
SIG_BAR_ALPHA = 0.05
REACH1_COLOR = "0.70"
REACH2_COLOR = "0.86"


def _configure_binding_plot_font() -> None:
    """Arial and no math parsing so SVG text stays editable."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "Bitstream Vera Sans",
            ],
            "text.parse_math": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _smooth_trace(y: np.ndarray) -> np.ndarray:
    """Gaussian smooth along time. Sigma is in bins."""
    y = np.asarray(y, dtype=float)
    if y.size < 3 or SMOOTH_SIGMA_BINS < 0.5:
        return y
    return gaussian_filter1d(y, sigma=SMOOTH_SIGMA_BINS, mode="nearest")


def _bh_reject(p_value: np.ndarray, alpha: float) -> np.ndarray:
    p_value = np.asarray(p_value, dtype=float)
    n = int(p_value.size)
    reject = np.zeros(n, dtype=bool)
    if n == 0:
        return reject
    order = np.argsort(p_value)
    ranked = p_value[order]
    passed = ranked <= alpha * (np.arange(1, n + 1) / n)
    if not np.any(passed):
        return reject
    cutoff = ranked[int(np.max(np.where(passed)[0]))]
    finite = np.isfinite(p_value)
    reject[finite] = p_value[finite] <= cutoff
    return reject


def _h2_population_significant(joint: dict[str, Any]) -> np.ndarray:
    """Times where the FDR-significant H₂ fraction exceeds 5%.

    The test uses the mean and SD across pseudo-trial repeats. BH-FDR is
    applied across time bins.
    """
    timeline = joint["timeline"]
    mean = np.asarray(timeline["frac_significant_fdr"], dtype=float)
    sd = np.asarray(timeline["frac_significant_fdr_sd"], dtype=float)
    n_repeats = int(joint["n_repeats"])
    se = sd / np.sqrt(n_repeats)
    t_stat = np.full(mean.shape, np.nan)
    usable = np.isfinite(mean) & np.isfinite(se) & (se > 0)
    t_stat[usable] = (mean[usable] - SIG_BAR_ALPHA) / se[usable]
    p_value = np.ones(mean.shape, dtype=float)
    p_value[usable] = student_t.sf(t_stat[usable], df=n_repeats - 1)
    return _bh_reject(p_value, SIG_BAR_ALPHA)


def _mean_reach_times_s() -> tuple[float, float]:
    """Mean corrected onset of reach 1 and reach 2, relative to the go cue."""
    events = pd.read_csv(NKT_EVENT_18CONDITIONS_PATH)
    dr = events["condition"].between(7, 18)
    go = events.loc[dr, "go"].to_numpy(dtype=float)
    reach1 = events.loc[dr, "move_onset"].to_numpy(dtype=float) - go - REACH_ONSET_SHIFT_S
    reach2 = events.loc[dr, "move_onset_2"].to_numpy(dtype=float) - go - REACH_ONSET_SHIFT_S
    return float(np.mean(reach1)), float(np.mean(reach2))


def _mark_reach_times(ax: plt.Axes, reach1_s: float, reach2_s: float) -> None:
    ax.axvline(reach1_s, color=REACH1_COLOR, ls=":", lw=1.0, zorder=0)
    ax.axvline(reach2_s, color=REACH2_COLOR, ls=":", lw=1.0, zorder=0)


def _mark_significance_bar(
    ax: plt.Axes, t_s: np.ndarray, significant: np.ndarray, *, color: str
) -> None:
    """Thin line in the panel color, just inside the top of the axes."""
    y_mark = np.where(significant, 0.97, np.nan)
    ax.plot(
        t_s,
        y_mark,
        color=color,
        lw=1.0,
        solid_capstyle="butt",
        clip_on=True,
        transform=ax.get_xaxis_transform(),
        zorder=5,
    )


def _draw_trace(ax: plt.Axes, joint: dict[str, Any], *, metric: str, color: str) -> None:
    ax.axvspan(
        TRACE_PREP_SHADE_S[0],
        TRACE_PREP_SHADE_S[1],
        color="#f0f0f0",
        alpha=0.9,
        zorder=0,
    )
    t_s = np.asarray(joint["bin_time_s"], dtype=float)
    tl = joint["timeline"]
    if metric == "fdr":
        y = _smooth_trace(100.0 * np.asarray(tl["frac_significant_fdr"], dtype=float))
        ax.plot(t_s, y, lw=TRACE_LW, color=color, zorder=2)
        ax.set_ylim(FDR_YLIM)
    else:
        y_red = _smooth_trace(100.0 * np.asarray(tl[ADJ_R2_RED_KEY], dtype=float))
        y_full = _smooth_trace(100.0 * np.asarray(tl[ADJ_R2_FULL_KEY], dtype=float))
        ax.plot(t_s, y_red, lw=TRACE_LW, ls=(0, (5, 2.5)), color=color, alpha=0.92, zorder=2)
        ax.plot(t_s, y_full, lw=TRACE_LW, color=color, zorder=2)
    ax.axvline(0, color="gray", ls=":", lw=1, zorder=1)
    ax.tick_params(labelsize=FONTSIZE)


def _validate_joint_timelines(columns: tuple[dict[str, Any], ...]) -> None:
    required = (ADJ_R2_RED_KEY, ADJ_R2_FULL_KEY, "frac_significant_fdr")
    for joint in columns:
        tl = joint.get("timeline", {})
        missing = [k for k in required if k not in tl]
        if missing:
            source = joint.get("source_key", joint.get("source", "?"))
            raise KeyError(f"{source}: timeline missing {missing}")


def _plot_binding_traces(
    columns: tuple[dict[str, Any], ...],
    *,
    parent_fig: plt.Figure,
    parent_spec_fdr,
    parent_spec_adj,
    ylabel_fdr: str,
    colors: dict[str, str],
    legend_x: float,
    legend_y: float,
) -> None:
    _configure_binding_plot_font()
    _validate_joint_timelines(columns)
    n_models = len(CUE_VELOCITY_SOURCES)
    col_kw = {"width_ratios": LAYOUT_BINDING_COL_WIDTH}
    gs_fdr = parent_spec_fdr.subgridspec(
        1, n_models, wspace=LAYOUT_BINDING_COL_WSPACE, **col_kw
    )
    gs_adj = parent_spec_adj.subgridspec(
        1, n_models, wspace=LAYOUT_BINDING_COL_WSPACE, **col_kw
    )
    ax_adj_list: list[plt.Axes] = []
    ax_fdr_list: list[plt.Axes] = []
    reach1_s, reach2_s = _mean_reach_times_s()
    for col_idx, (source_key, joint) in enumerate(zip(CUE_VELOCITY_SOURCES, columns, strict=True)):
        color = colors[source_key]
        if col_idx == 0:
            ax_adj = parent_fig.add_subplot(gs_adj[0, col_idx])
            ax_fdr = parent_fig.add_subplot(gs_fdr[0, col_idx], sharex=ax_adj)
        else:
            ax_adj = parent_fig.add_subplot(
                gs_adj[0, col_idx], sharey=ax_adj_list[0], sharex=ax_adj_list[0]
            )
            ax_fdr = parent_fig.add_subplot(
                gs_fdr[0, col_idx],
                sharex=ax_adj_list[0],
                sharey=ax_fdr_list[0],
            )
        ax_adj_list.append(ax_adj)
        ax_fdr_list.append(ax_fdr)
        _draw_trace(ax_adj, joint, metric="adj_r2", color=color)
        _draw_trace(ax_fdr, joint, metric="fdr", color=color)
        _mark_reach_times(ax_adj, reach1_s, reach2_s)
        _mark_reach_times(ax_fdr, reach1_s, reach2_s)
        t_s = np.asarray(joint["bin_time_s"], dtype=float)
        _mark_significance_bar(
            ax_adj, t_s, _h2_population_significant(joint), color=color
        )
        ax_adj.set_title(CUE_VELOCITY_LABELS[source_key], fontsize=FONTSIZE, pad=3)
        if col_idx > 0:
            for ax in (ax_adj, ax_fdr):
                ax.tick_params(labelleft=False, left=False)
                ax.spines["left"].set_visible(False)
    for ax in ax_adj_list:
        ax.set_ylim(ADJ_R2_TRACE_YLIM)
    ax_adj_list[0].set_ylabel(YLABEL_DELTA, fontsize=FONTSIZE)
    ax_fdr_list[0].set_ylabel(ylabel_fdr, fontsize=FONTSIZE)
    for ax in ax_adj_list:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in ax_fdr_list:
        plt.setp(ax.get_xticklabels(), visible=True)
    for ax in (*ax_adj_list, *ax_fdr_list):
        _despine(ax)
    ax_fdr_list[0].set_xlabel("Time relative to go cue (s)", fontsize=FONTSIZE)
    legend_handles = [
        Line2D([0], [0], color="0.3", lw=TRACE_LW, ls="-", label=LEGEND_LABEL_JOINT_FULL),
        Line2D(
            [0],
            [0],
            color="0.3",
            lw=TRACE_LW,
            ls=(0, (5, 2.5)),
            label=LEGEND_LABEL_JOINT_REDUCED,
        ),
        Line2D([0], [0], color=REACH1_COLOR, lw=1.0, ls=":", label="First reach"),
        Line2D([0], [0], color=REACH2_COLOR, lw=1.0, ls=":", label="Second reach"),
    ]
    parent_fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(legend_x, legend_y),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=FONTSIZE,
        handlelength=2.0,
        handletextpad=0.5,
    )


def _plot_prep_bars(
    fig: plt.Figure,
    spec_adj,
    spec_fdr,
    metrics: dict[str, dict[str, float]],
    *,
    colors: dict[str, str],
    ylabel_adj_r2: str,
    ylabel_fdr: str,
) -> None:
    ax_adj = fig.add_subplot(spec_adj)
    ax_fdr = fig.add_subplot(spec_fdr, sharex=ax_adj)
    x = np.arange(len(CUE_VELOCITY_SOURCES))
    for i, source in enumerate(CUE_VELOCITY_SOURCES):
        color = colors[source]
        row = metrics[source]
        ax_adj.bar(
            x[i] - BAR_WIDTH / 2,
            row["adj_r2_h1"],
            width=BAR_WIDTH,
            facecolor=to_rgba(color, H1_BAR_ALPHA),
            edgecolor="black",
            linewidth=BAR_EDGE_LW,
            zorder=2,
        )
        ax_adj.bar(
            x[i] + BAR_WIDTH / 2,
            row["adj_r2_full"],
            width=BAR_WIDTH,
            color=color,
            edgecolor="black",
            linewidth=BAR_EDGE_LW,
            zorder=2,
        )
        ax_fdr.bar(
            x[i],
            row["frac_fdr"],
            width=BAR_WIDTH * 1.7,
            color=color,
            edgecolor="black",
            linewidth=BAR_EDGE_LW,
            zorder=2,
        )
    ax_adj.set_ylim(ADJ_R2_TRACE_YLIM)
    ax_adj.set_ylabel(ylabel_adj_r2, fontsize=FONTSIZE)
    ax_adj.set_title(PREP_BAR_TITLE, fontsize=FONTSIZE)
    ax_fdr.set_ylabel(ylabel_fdr, fontsize=FONTSIZE)
    ax_fdr.set_ylim(FDR_YLIM)
    ax_fdr.set_xticks(x)
    ax_fdr.set_xticklabels(
        [CUE_VELOCITY_LABELS[source] for source in CUE_VELOCITY_SOURCES],
        rotation=30,
        ha="right",
        rotation_mode="anchor",
        fontsize=FONTSIZE,
    )
    ax_fdr.set_xlim(-0.6, len(CUE_VELOCITY_SOURCES) - 0.4)
    plt.setp(ax_adj.get_xticklabels(), visible=False)
    ax_adj.tick_params(labelsize=FONTSIZE)
    ax_fdr.tick_params(labelsize=FONTSIZE)
    for ax in (ax_adj, ax_fdr):
        _despine(ax)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(True)


def _trace_block_height_in() -> float:
    trace_h = FIGURE_WIDTH_IN * _BINDING_HEIGHT_PER_WIDTH * (sum(LAYOUT_TRACE_ROW_HEIGHT) / 2.0)
    return trace_h * TRACE_HEIGHT_SCALE + 0.16


def _figure_geometry() -> dict[str, float]:
    base_h = _trace_block_height_in()
    top_in = 0.22 * base_h
    axes_h = base_h * (0.90 - 0.14)
    height = axes_h + BAR_LABEL_BOTTOM_IN + top_in
    width = FIGURE_WIDTH_IN
    left_in = 0.14 * FIGURE_WIDTH_IN
    right_in = 0.84
    inner = width - left_in - right_in
    bar_in = 1.20
    gap = 0.08
    trace_in = inner - gap - bar_in
    return {
        "width": width,
        "height": height,
        "left": left_in / width,
        "right": 1.0 - right_in / width,
        "top": 1.0 - top_in / height,
        "bottom": BAR_LABEL_BOTTOM_IN / height,
        "trace_in": trace_in,
        "gap_in": gap,
        "bar_in": bar_in,
        "legend_x": (left_in + trace_in / 2.0) / width,
        "legend_y": 1.0 - (0.01 * base_h) / height,
    }


def _binding_summary_path(source: str) -> Path:
    if source == "nkt":
        return NKT_SUMMARY
    return DATA / source / f"seed_{RUN_SEED:04d}" / NOISE_SUBDIR / "sliding_h1_h2_summary.json"


def _load_summary(path: Path, source: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing pseudo-4 summary for {source}: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["source_key"] = source
    return summary


def _prep_metrics_from_timeline(summary: dict) -> dict[str, float]:
    """Mean of the pseudo-4 trace inside the prep window. Values are percents."""
    time_s = np.asarray(summary["bin_time_s"], dtype=float)
    lo, hi = PREP_WINDOW_S
    chosen = (time_s >= lo) & (time_s <= hi)
    if not np.any(chosen):
        raise RuntimeError(f"No bins in the prep window for {summary.get('source_key')}")
    timeline = summary["timeline"]
    return {
        "frac_fdr": float(np.nanmean(np.asarray(timeline["frac_significant_fdr"])[chosen]) * 100.0),
        "adj_r2_h1": float(np.nanmean(np.asarray(timeline[ADJ_R2_RED_KEY])[chosen]) * 100.0),
        "adj_r2_full": float(np.nanmean(np.asarray(timeline[ADJ_R2_FULL_KEY])[chosen]) * 100.0),
    }


def plot_binding() -> Path:
    """Cue binding traces and prep bars from the noise pseudo-4 summaries."""
    saved_rc = {
        key: plt.rcParams[key]
        for key in (
            "font.family",
            "font.sans-serif",
            "text.parse_math",
            "svg.fonttype",
            "pdf.fonttype",
        )
    }
    if len(LAYOUT_BINDING_COL_WIDTH) != len(CUE_VELOCITY_SOURCES):
        raise ValueError("LAYOUT_BINDING_COL_WIDTH must have one weight per source")
    columns = []
    metrics = {}
    for source in CUE_VELOCITY_SOURCES:
        summary = _load_summary(_binding_summary_path(source), source)
        columns.append(summary)
        metrics[source] = _prep_metrics_from_timeline(summary)
    colors = {key: VELOCITY_COLORS.get(key, SOURCE_COLORS[key]) for key in CUE_VELOCITY_SOURCES}
    geo = _figure_geometry()
    fig = plt.figure(figsize=(geo["width"], geo["height"]))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=LAYOUT_TRACE_ROW_HEIGHT,
        width_ratios=(geo["trace_in"], geo["gap_in"], geo["bar_in"]),
        hspace=LAYOUT_HSPACE_TRACE_ROWS,
        wspace=0.0,
        top=geo["top"],
        bottom=geo["bottom"],
        left=geo["left"],
        right=geo["right"],
    )
    _plot_binding_traces(
        tuple(columns),
        parent_fig=fig,
        parent_spec_fdr=grid[1, 0],
        parent_spec_adj=grid[0, 0],
        ylabel_fdr="Significant H₂\nneurons (%)",
        colors=colors,
        legend_x=geo["legend_x"],
        legend_y=geo["legend_y"],
    )
    _plot_prep_bars(
        fig,
        grid[0, 2],
        grid[1, 2],
        metrics,
        colors=colors,
        ylabel_adj_r2="Adj. R² (%)\nprep window",
        ylabel_fdr="Significant H₂\nprep window (%)",
    )
    saved = save_figure(fig, OUT_BINDING, bbox_inches=None)
    plt.close(fig)
    plt.rcParams.update(saved_rc)
    return saved


def _kappa_from_balanced_accuracy(accuracy: np.ndarray, *, n_classes: int) -> np.ndarray:
    chance = 1.0 / float(n_classes)
    acc = np.asarray(accuracy, dtype=np.float64)
    return (acc - chance) / (1.0 - chance)


def _smooth_timeline(y: np.ndarray, window: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if window <= 1 or y.size < 3:
        return y
    w = int(window)
    if w % 2 == 0:
        w += 1
    kernel = np.full(w, 1.0 / w, dtype=np.float64)
    if np.all(np.isfinite(y)):
        return np.convolve(y, kernel, mode="same")
    mask = np.isfinite(y).astype(np.float64)
    num = np.convolve(np.nan_to_num(y, nan=0.0), kernel, mode="same")
    den = np.convolve(mask, kernel, mode="same")
    return np.where(den > 0, num / den, np.nan)


def _smooth_rows(y: np.ndarray, window: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        return _smooth_timeline(y, window)
    if window <= 1 or y.shape[1] < 3:
        return y
    if not np.all(np.isfinite(y)):
        return np.vstack([_smooth_timeline(row, window) for row in y])
    w = int(window)
    if w % 2 == 0:
        w += 1
    pad = w // 2
    padded = np.pad(y, ((0, 0), (pad, pad)))
    cumulative = np.cumsum(padded, axis=1)
    cumulative = np.pad(cumulative, ((0, 0), (1, 0)))
    return (cumulative[:, w:] - cumulative[:, :-w]) / w


def _plot_timeline_y(
    summary: dict[str, Any],
    *,
    acc_key: str,
    n_classes: int,
    special: str | None,
    smooth_bins: int,
) -> np.ndarray:
    tl = summary["timeline"]
    if special == "marginals" and acc_key not in tl:
        y = np.asarray(tl["theta1_accuracy"], dtype=float) * np.asarray(tl["theta21_accuracy"], dtype=float)
    else:
        y = np.asarray(tl[acc_key], dtype=float)
    return _smooth_timeline(y, smooth_bins)


def _joint_above_marginal_mask(path: Path, smooth_bins: int) -> np.ndarray | None:
    with np.load(path, allow_pickle=False) as data:
        if "joint_accuracy" not in data.files or "marginals_accuracy" not in data.files:
            return None
        joint = np.asarray(data["joint_accuracy"], dtype=np.float64)
        marg = np.asarray(data["marginals_accuracy"], dtype=np.float64)
    if joint.ndim != 2 or joint.shape != marg.shape or joint.shape[0] < 5:
        return None
    diff = joint - marg
    keep = np.any(np.isfinite(diff), axis=1)
    diff = diff[keep]
    if diff.shape[0] < 5:
        return None
    observed = _smooth_timeline(np.nanmean(diff, axis=0), smooth_bins)
    rng = np.random.default_rng(JOINT_ABOVE_MARGINAL_SEED)
    signs = rng.choice(
        np.array([-1.0, 1.0]),
        size=(JOINT_ABOVE_MARGINAL_N_PERM, diff.shape[0]),
    )
    null_mean = np.nanmean(signs[:, :, None] * diff[None, :, :], axis=1)
    null_smooth = _smooth_rows(null_mean, smooth_bins)
    n_ge = np.sum(null_smooth >= observed[None, :], axis=0)
    p_value = (1.0 + n_ge) / (JOINT_ABOVE_MARGINAL_N_PERM + 1.0)
    return p_value < JOINT_ABOVE_MARGINAL_ALPHA


def _mark_joint_above_marginal(ax: plt.Axes, t_s: np.ndarray, significant: np.ndarray) -> None:
    y_mark = np.where(significant, 1.025, np.nan)
    ax.plot(
        t_s,
        y_mark,
        color=JOINT_MARK_COLOR,
        lw=2.2,
        solid_capstyle="butt",
        clip_on=False,
        transform=ax.get_xaxis_transform(),
        zorder=6,
        label="_nolegend_",
    )


def _style_timeline_axis(ax: plt.Axes, *, show_ylabel: bool, row_label: str) -> None:
    ax.axvspan(TRACE_PREP_SHADE_S[0], TRACE_PREP_SHADE_S[1], color="#f0f0f0", alpha=0.9, zorder=0)
    ax.axvline(0, color="gray", ls=":", lw=1, zorder=1)
    ax.set_ylim(ACC_YLIM)
    ax.tick_params(labelsize=FONTSIZE, length=2, width=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_ylabel:
        ax.set_ylabel(row_label, fontsize=FONTSIZE)


def _summary_from_decode_path(path: Path) -> dict[str, Any]:
    keys = (
        "theta1_accuracy",
        "theta21_accuracy",
        "delta_accuracy",
        "joint_accuracy",
        "marginals_accuracy",
        "sequential_theta1_accuracy",
    )
    with np.load(path, allow_pickle=False) as data:
        timeline = {
            key: np.nanmean(np.asarray(data[key], dtype=np.float64), axis=0)
            for key in keys
            if key in data.files
        }
        bin_time_s = np.asarray(data["bin_time_s"], dtype=np.float64)
    return {"timeline": timeline, "bin_time_s": bin_time_s}


def _prep_gap_mean_sem(path: Path) -> tuple[float, float] | None:
    with np.load(path, allow_pickle=False) as data:
        if "joint_accuracy" not in data.files or "marginals_accuracy" not in data.files:
            return None
        if "bin_time_s" not in data.files:
            return None
        joint = np.asarray(data["joint_accuracy"], dtype=np.float64)
        marg = np.asarray(data["marginals_accuracy"], dtype=np.float64)
        bin_time_s = np.asarray(data["bin_time_s"], dtype=np.float64)
    if joint.ndim != 2 or joint.shape != marg.shape or bin_time_s.shape != (joint.shape[1],):
        return None
    lo, hi = TRACE_PREP_SHADE_S
    prep = (bin_time_s >= lo) & (bin_time_s <= hi)
    if not np.any(prep):
        return None
    per_repeat = np.nanmean(joint[:, prep] - marg[:, prep], axis=1)
    per_repeat = per_repeat[np.isfinite(per_repeat)]
    if per_repeat.size < 1:
        return None
    mean = float(np.mean(per_repeat))
    if per_repeat.size < 2:
        return mean, 0.0
    sem = float(np.std(per_repeat, ddof=1) / np.sqrt(per_repeat.size))
    return mean, sem


def _decode_path(source: str, dynamics: str) -> Path:
    if source == "nkt":
        return NKT_DECODE / f"sliding_decode_{dynamics}.npz"
    return (
        DATA
        / source
        / f"seed_{RUN_SEED:04d}"
        / NOISE_SUBDIR
        / f"sliding_decode_{dynamics}.npz"
    )


def _score_map() -> dict[tuple[str, str], Path]:
    paths: dict[tuple[str, str], Path] = {}
    for dynamics in DYNAMICS:
        nkt = _decode_path("nkt", dynamics)
        if not nkt.is_file():
            raise FileNotFoundError(f"Missing clean NKT pseudo-4 scores: {nkt}")
        with np.load(nkt, allow_pickle=False) as data:
            shape = np.asarray(data["joint_accuracy"]).shape
        if shape[0] != N_REPEATS:
            raise ValueError(f"{nkt} has {shape[0]} repeats, expected {N_REPEATS}")
        paths[("nkt", dynamics)] = nkt
        for source in RNN_SOURCES:
            path = _decode_path(source, dynamics)
            if not path.is_file():
                raise FileNotFoundError(f"Missing RNN scores: {path}")
            with np.load(path, allow_pickle=False) as data:
                rnn_shape = np.asarray(data["joint_accuracy"]).shape
            if rnn_shape != shape:
                raise ValueError(f"{path} has shape {rnn_shape}, expected {shape}")
            paths[(source, dynamics)] = path
    return paths


def _plot_bars(
    ax: plt.Axes,
    source: str,
    paths: dict[tuple[str, str], Path],
    *,
    show_ylabel: bool,
    show_yticklabels: bool,
) -> None:
    means: list[float] = []
    sems: list[float] = []
    colors: list[str] = []
    for _row_label, dynamics, color, _ls in READOUT_ROWS:
        stats = _prep_gap_mean_sem(paths[(source, dynamics)])
        if stats is None:
            means.append(np.nan)
            sems.append(0.0)
        else:
            means.append(stats[0] * JOINT_KAPPA_GAP_SCALE)
            sems.append(stats[1] * JOINT_KAPPA_GAP_SCALE)
        colors.append(color)
    x = np.arange(len(READOUT_ROWS))
    ax.bar(
        x,
        means,
        yerr=sems,
        color=colors,
        width=0.72,
        edgecolor="black",
        linewidth=0.6,
        error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "black"},
        zorder=2,
    )
    ax.axhline(0.0, color="0.5", lw=0.6, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(list(_BAR_TICKS))
    ax.tick_params(labelsize=FONTSIZE, length=2, width=0.5)
    ax.spines["top"].set_visible(False)
    if not show_yticklabels:
        ax.tick_params(labelleft=False)
    ax.spines["right"].set_visible(False)
    if show_ylabel:
        ax.set_ylabel("Joint − marginal\nprep window", fontsize=FONTSIZE)


def plot_kappa(paths: dict[tuple[str, str], Path]) -> Path:
    """Chance-corrected κ grid from the saved pseudo-4 noise scores."""
    models = list(CUE_VELOCITY_SOURCES)
    readout_rows = list(READOUT_ROWS)
    n_rows = len(readout_rows)
    n_cols = len(models)
    fig_h = (1.0 * n_rows + 0.62) * (2.0 / 3.0) + 0.85
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, fig_h))
    grid = fig.add_gridspec(
        n_rows + 1,
        n_cols,
        height_ratios=[1.0] * n_rows + [0.62],
        wspace=0.50,
        hspace=0.80,
    )
    axes = np.empty((n_rows, n_cols), dtype=object)
    for ri in range(n_rows):
        for ci in range(n_cols):
            sharex = axes[0, ci] if ri > 0 else (axes[0, 0] if ci > 0 else None)
            sharey = axes[ri, 0] if ci > 0 else None
            axes[ri, ci] = fig.add_subplot(grid[ri, ci], sharex=sharex, sharey=sharey)
    bar_axes = np.empty(n_cols, dtype=object)
    for ci in range(n_cols):
        sharey = bar_axes[1] if ci > 1 else None
        bar_axes[ci] = fig.add_subplot(grid[n_rows, ci], sharey=sharey)
    legend_handles = [
        Line2D([0], [0], color=color, lw=TRACE_LW, label=line_label)
        for line_label, _acc, _n, _sp, color in KAPPA_LINE_SPECS
    ]
    for ri, (row_label, dynamics, _color, _ls) in enumerate(readout_rows):
        for ci, source in enumerate(models):
            ax = axes[ri, ci]
            path = paths[(source, dynamics)]
            summary = _summary_from_decode_path(path)
            t_s = np.asarray(summary["bin_time_s"], dtype=float)
            for z, (_line_label, acc_key, n_classes, special, color) in enumerate(KAPPA_LINE_SPECS):
                y = _plot_timeline_y(
                    summary,
                    acc_key=acc_key,
                    n_classes=n_classes,
                    special=special,
                    smooth_bins=5,
                )
                y = _kappa_from_balanced_accuracy(y, n_classes=n_classes)
                ax.plot(t_s, y, lw=TRACE_LW, color=color, zorder=2 + z, label="_nolegend_")
            significant = _joint_above_marginal_mask(path, 5)
            _style_timeline_axis(
                ax,
                show_ylabel=(ci == 0),
                row_label=row_label if ci == 0 else "",
            )
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.set_yticklabels(["0", "0.5", "1"], fontsize=FONTSIZE)
            if significant is not None:
                _mark_joint_above_marginal(ax, t_s, significant)
            if ri == 0:
                ax.set_title(CUE_VELOCITY_LABELS.get(source, source), fontsize=FONTSIZE, pad=3)
            if ci > 0:
                ax.tick_params(labelleft=False)
    for ci, source in enumerate(models):
        _plot_bars(
            bar_axes[ci],
            source,
            paths,
            show_ylabel=(ci == 0),
            show_yticklabels=(ci <= 1),
        )
    axes[-1, n_cols // 2].set_xlabel("Time rel. go (s)", fontsize=FONTSIZE)
    for ax in axes[:-1, :].flat:
        ax.tick_params(labelbottom=False)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=max(1, len(legend_handles)),
        frameon=False,
        fontsize=FONTSIZE,
    )
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.12, top=0.86, hspace=0.80, wspace=0.50)
    for text in fig.findobj(plt.Text):
        text.set_fontsize(FONTSIZE)
    fig.supylabel("Chance-corrected κ", fontsize=FONTSIZE, x=0.02)
    saved = save_figure(fig, OUT_KAPPA, bbox_inches=None)
    plt.close(fig)
    return saved


def main() -> None:
    if len(RNN_SOURCES) != 4:
        raise RuntimeError(f"Expected 4 RNN columns, got {RNN_SOURCES}")
    binding = plot_binding()
    kappa = plot_kappa(_score_map())
    print(f"Saved {binding}")
    print(f"Saved {kappa}")


if __name__ == "__main__":
    main()
