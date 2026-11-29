#!/usr/bin/env python3
"""Fig 10: H2 load, H2 variance, and significant neurons by cell class.

``uv run python d_experiments/fig10_h2_by_population/b_plot_fig10.py``

Run ``a_summarize_h2_by_pop.py`` first.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

from drnn.constants import COMPARE_LABEL_BY_FOLDER
from drnn.utils import FIGURE_WIDTH_IN, save_figure
from drnn.utils.figure_colors import E_FAMILY, I_COOL

_FIG10 = Path(__file__).resolve().parent
DATA_DIR = _FIG10 / "data"
OUT_SVG = _FIG10 / "fig10_h2_by_population.svg"
OUT_NORM_SVG = _FIG10 / "fig10_h2_load_normalized.svg"

SOURCES: tuple[str, ...] = (
    "velocity_cue_ei_short_until_go",
    "velocity_pca_ei_short_until_go",
)
SEED = 44
# Plan: shade the prep window used for this figure.
PREP_SHADE_S = (-0.4, 0.0)
# 1 SD = 3 bins. Bin step is 10 ms, so 1 SD is 30 ms. Same as Fig 6.
SMOOTH_SIGMA_BINS = 3.0
FONTSIZE = 8
TRACE_LW = 1.5

POPULATIONS: tuple[tuple[str, str, str], ...] = (
    ("e", "E", E_FAMILY["main"]),
    ("divisive", "Divisive (PV)", I_COOL["pv_divisive"]),
    ("subtractive", "Subtractive (SOM)", I_COOL["som"]),
)
ROWS: tuple[tuple[str, str, bool], ...] = (
    ("mean_h2_load_norm", "Mean normalized\nH2 load", False),
    ("mean_delta_adj_r2", "Mean delta adj. R2 (%)", True),
    ("frac_significant_fdr", "% neurons with H2 (FDR)", True),
)
NOTE = (
    "Top row: H2 load / (baseline rate + 0.001). Baseline is -0.4 s to 0 s.\n"
    "Neurons with baseline rate below 0.02 are excluded."
)
NOTE_NORM = (
    "Normalized H2 load = H2 load / (baseline rate + 0.001).\n"
    "Baseline is the mean rate from -0.4 s to 0 s. "
    "Neurons with baseline rate below 0.02 are excluded."
)


def configure_plot_font() -> None:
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


def _summary_path(source: str) -> Path:
    path = DATA_DIR / f"{source}_seed{SEED:04d}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run a_summarize_h2_by_pop.py first."
        )
    return path


def _smooth_trace(y: np.ndarray) -> np.ndarray:
    """Gaussian smooth along time. Sigma is in bins."""
    y = np.asarray(y, dtype=np.float64)
    if y.size < 3 or SMOOTH_SIGMA_BINS < 0.5:
        return y
    return gaussian_filter1d(y, sigma=SMOOTH_SIGMA_BINS, mode="nearest")


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load(source: str) -> dict[str, np.ndarray]:
    with np.load(_summary_path(source), allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _pop_index(stored: dict[str, np.ndarray]) -> dict[str, int]:
    names = [str(name) for name in stored["populations"]]
    return {name: i for i, name in enumerate(names)}


def _series(stored: dict[str, np.ndarray], key: str, pop: str, *, as_percent: bool) -> np.ndarray:
    idx = _pop_index(stored)[pop]
    y = np.asarray(stored[key][:, idx], dtype=np.float64)
    if as_percent:
        y = 100.0 * y
    return _smooth_trace(y)


def _ylim(rows: list[np.ndarray]) -> tuple[float, float]:
    stacked = np.concatenate([np.asarray(y, dtype=np.float64).ravel() for y in rows])
    finite = stacked[np.isfinite(stacked)]
    if finite.size == 0:
        return (0.0, 1.0)
    lo = float(min(0.0, np.min(finite)))
    hi = float(np.max(finite))
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.08 * (hi - lo)
    return (lo, hi + pad)


def _prep_annotation(stored: dict[str, np.ndarray]) -> str:
    """Prep-window significant count / active count, one line."""
    idx = _pop_index(stored)
    short = {"e": "E", "divisive": "Divisive", "subtractive": "Subtractive"}
    parts: list[str] = []
    for key, _label, _color in POPULATIONS:
        j = idx[key]
        n_sig = int(stored["prep_n_significant"][j])
        n_act = int(stored["prep_n_active"][j])
        parts.append(f"{short[key]} {n_sig}/{n_act}")
    return "Prep FDR: " + ", ".join(parts)


def plot_fig10(out_path: Path | None = None) -> Path:
    """3 rows (load, variance, percent significant) by 2 EI models."""
    configure_plot_font()
    out_path = out_path or OUT_SVG
    stored = {source: _load(source) for source in SOURCES}

    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 5.6))
    grid = fig.add_gridspec(
        3,
        2,
        hspace=0.28,
        wspace=0.16,
        left=0.14,
        right=0.98,
        top=0.88,
        bottom=0.20,
    )
    axes: list[list[plt.Axes]] = []
    for row, (_key, ylabel, _percent) in enumerate(ROWS):
        row_axes: list[plt.Axes] = []
        for col in range(len(SOURCES)):
            share_y = row_axes[0] if col else None
            share_x = axes[0][col] if row else None
            ax = fig.add_subplot(grid[row, col], sharey=share_y, sharex=share_x)
            row_axes.append(ax)
        axes.append(row_axes)

    for row, (key, ylabel, as_percent) in enumerate(ROWS):
        series = [
            _series(stored[source], key, pop, as_percent=as_percent)
            for source in SOURCES
            for pop, _label, _color in POPULATIONS
        ]
        y_lo, y_hi = _ylim(series)
        for col, source in enumerate(SOURCES):
            ax = axes[row][col]
            t_s = np.asarray(stored[source]["bin_time_s"], dtype=np.float64)
            ax.axvspan(
                PREP_SHADE_S[0],
                PREP_SHADE_S[1],
                color="#f0f0f0",
                alpha=0.9,
                zorder=0,
            )
            ax.axvline(0.0, color="gray", ls=":", lw=1, zorder=1)
            for pop, _label, color in POPULATIONS:
                y = _series(stored[source], key, pop, as_percent=as_percent)
                ax.plot(t_s, y, color=color, lw=TRACE_LW, zorder=2)
            ax.set_ylim(y_lo, y_hi)
            ax.tick_params(labelsize=FONTSIZE)
            _despine(ax)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=FONTSIZE)
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(COMPARE_LABEL_BY_FOLDER[source], fontsize=FONTSIZE)
            if row < len(ROWS) - 1:
                plt.setp(ax.get_xticklabels(), visible=False)
            else:
                ax.set_xlabel("Time relative to go cue (s)", fontsize=FONTSIZE)

    handles = [
        Line2D([0], [0], color=color, lw=TRACE_LW, label=label)
        for _key, label, color in POPULATIONS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.98),
        ncol=3,
        frameon=False,
        fontsize=FONTSIZE,
        handlelength=2.0,
        handletextpad=0.4,
    )
    fig.canvas.draw()
    for col, source in enumerate(SOURCES):
        bbox = axes[-1][col].get_position()
        fig.text(
            (bbox.x0 + bbox.x1) / 2.0,
            0.075,
            _prep_annotation(stored[source]),
            ha="center",
            va="bottom",
            fontsize=6,
            color="0.25",
        )
    fig.text(0.56, 0.012, NOTE, ha="center", va="bottom", fontsize=7)
    return save_figure(fig, out_path, bbox_inches=None)


def _norm_annotation(stored: dict[str, np.ndarray]) -> str:
    idx = _pop_index(stored)
    short = {"e": "E", "divisive": "Divisive", "subtractive": "Subtractive"}
    parts: list[str] = []
    for key, _label, _color in POPULATIONS:
        j = idx[key]
        n_used = int(stored["norm_n_used"][j])
        n_act = int(stored["n_active"][j])
        parts.append(f"{short[key]} {n_used}/{n_act}")
    return "included " + ", ".join(parts)


def plot_normalized(out_path: Path | None = None) -> Path:
    """Baseline-normalized H2 load for E, divisive PV, and subtractive SOM."""
    configure_plot_font()
    out_path = out_path or OUT_NORM_SVG
    stored = {source: _load(source) for source in SOURCES}
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 2.8))
    grid = fig.add_gridspec(
        1,
        2,
        wspace=0.16,
        left=0.12,
        right=0.98,
        top=0.78,
        bottom=0.28,
    )
    series = [
        _series(stored[source], "mean_h2_load_norm", pop, as_percent=False)
        for source in SOURCES
        for pop, _label, _color in POPULATIONS
    ]
    y_lo, y_hi = _ylim(series)
    axes: list[plt.Axes] = []
    for col, source in enumerate(SOURCES):
        share_y = axes[0] if col else None
        ax = fig.add_subplot(grid[0, col], sharey=share_y)
        axes.append(ax)
        t_s = np.asarray(stored[source]["bin_time_s"], dtype=np.float64)
        ax.axvspan(PREP_SHADE_S[0], PREP_SHADE_S[1], color="#f0f0f0", alpha=0.9, zorder=0)
        ax.axvline(0.0, color="gray", ls=":", lw=1, zorder=1)
        for pop, _label, color in POPULATIONS:
            y = _series(stored[source], "mean_h2_load_norm", pop, as_percent=False)
            ax.plot(t_s, y, color=color, lw=TRACE_LW, zorder=2)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(COMPARE_LABEL_BY_FOLDER[source], fontsize=FONTSIZE)
        ax.set_xlabel("Time relative to go cue (s)", fontsize=FONTSIZE)
        ax.tick_params(labelsize=FONTSIZE)
        _despine(ax)
        if col == 0:
            ax.set_ylabel("Mean normalized H2 load", fontsize=FONTSIZE)
        else:
            ax.tick_params(labelleft=False)
    handles = [
        Line2D([0], [0], color=color, lw=TRACE_LW, label=label)
        for _key, label, color in POPULATIONS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.98),
        ncol=3,
        frameon=False,
        fontsize=FONTSIZE,
        handlelength=2.0,
        handletextpad=0.4,
    )
    fig.canvas.draw()
    for col, source in enumerate(SOURCES):
        bbox = axes[col].get_position()
        fig.text(
            (bbox.x0 + bbox.x1) / 2.0,
            0.105,
            _norm_annotation(stored[source]),
            ha="center",
            va="bottom",
            fontsize=6,
            color="0.25",
        )
    fig.text(0.55, 0.02, NOTE_NORM, ha="center", va="bottom", fontsize=7)
    return save_figure(fig, out_path, bbox_inches=None)


if __name__ == "__main__":
    plot_fig10()
    plot_normalized()
