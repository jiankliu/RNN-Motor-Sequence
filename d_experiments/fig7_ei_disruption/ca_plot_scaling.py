"""Plot block-wise scaling summaries — ``uv run python ca_plot_scaling.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from c_run_scaling import (  # noqa: E402
    BLOCK_NAMES,
    SCALING_ALPHAS,
    iter_scaling_summaries,
)
from common import DEFAULT_CHECKPOINT, RNN_SEEDS, TAGS, figure_svg_path  # noqa: E402
from drnn.utils import FIGURE_FONTSIZE, FIGURE_WIDTH_IN, figure_size, save_figure  # noqa: E402

# ---------------------------------------------------------------------------
# Settings (edit here after c_run_scaling.py)
# ---------------------------------------------------------------------------
MODEL = TAGS[0]
RNN_CHECKPOINT = DEFAULT_CHECKPOINT
SEEDS = RNN_SEEDS
LINE_WIDTH = 1.8
MARKER_SIZE = 4.0

BLOCK_LABELS: dict[str, str] = {
    "e_to_e": "E→E",
    "e_to_pv": "E→PV",
    "e_to_som": "E→SOM",
    "pv_to_e": "PV→E",
    "pv_to_pv": "PV→PV",
    "pv_to_som": "PV→SOM",
    "som_to_e": "SOM→E",
    "som_to_pv": "SOM→PV",
}

BLOCK_COLORS: dict[str, str] = {
    "e_to_e": "#1f77b4",
    "e_to_pv": "#ff7f0e",
    "e_to_som": "#2ca02c",
    "pv_to_e": "#d62728",
    "pv_to_pv": "#9467bd",
    "pv_to_som": "#8c564b",
    "som_to_e": "#e377c2",
    "som_to_pv": "#7f7f7f",
}

SCALING_RESPONSE_METRICS = (
    ("delta_task_mse", "Δ task MSE"),
    ("delta_prep_mean_delta_adj_r2", "Δ mean ΔadjR² (H2)"),
    ("delta_prep_mean_h2_load", "Δ mean H2 load"),
)

SCALING_RESPONSE_YLIMS: tuple[tuple[float, float], ...] = (
    (-0.20, 0.70),
    (-0.006, 0.0165),
    (-0.004, 0.011),
)

FIG_TOP = 0.92
FIG_BOTTOM = 0.22
FIG_HEIGHT = 3.2


def _alpha_value(rows: list[dict], block: str, alpha: float, metric: str) -> float:
    for row in rows:
        if row.get("block") != block:
            continue
        if abs(float(row.get("alpha", np.nan)) - alpha) > 1e-9:
            continue
        val = row.get(metric)
        if val is None:
            return float("nan")
        return float(val)
    return float("nan")


def _block_curves(
    summaries: list[dict],
    block: str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    alphas = np.asarray(SCALING_ALPHAS, dtype=np.float64)
    stacked = []
    for summary in summaries:
        rows = list(summary.get("conditions", []))
        stacked.append([_alpha_value(rows, block, float(a), metric) for a in alphas])
    arr = np.asarray(stacked, dtype=np.float64)
    mean = np.nanmean(arr, axis=0)
    return alphas, mean


def _draw_response_panels(axes: list[plt.Axes], summaries: list[dict]) -> None:
    for ax, (metric, ylabel) in zip(axes, SCALING_RESPONSE_METRICS, strict=True):
        for block in BLOCK_NAMES:
            xs, mean = _block_curves(summaries, block, metric)
            if not np.any(np.isfinite(mean)):
                continue
            color = BLOCK_COLORS[block]
            label = BLOCK_LABELS.get(block, block)
            ax.plot(
                xs,
                mean,
                "o-",
                color=color,
                linewidth=LINE_WIDTH,
                markersize=MARKER_SIZE,
                markerfacecolor=color,
                markeredgecolor="black",
                markeredgewidth=0.6,
                label=label,
            )
        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax.axvline(1.0, color="0.5", ls="--", lw=1.0)
        ax.set_xticks(list(SCALING_ALPHAS))
        ax.set_ylabel(ylabel, fontsize=FIGURE_FONTSIZE)
        ax.set_title(ylabel, fontsize=FIGURE_FONTSIZE)
        ax.tick_params(labelsize=FIGURE_FONTSIZE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax, (ymin, ymax) in zip(axes, SCALING_RESPONSE_YLIMS, strict=True):
        ax.set_ylim(ymin, ymax)
    axes[-1].set_xlabel("Block scale α", fontsize=FIGURE_FONTSIZE)


def plot_scaling(
    tag: str = MODEL,
    *,
    seeds: tuple[int, ...] = SEEDS,
    checkpoint: str = RNN_CHECKPOINT,
    save_path: Path | None = None,
) -> Path:
    loaded = iter_scaling_summaries(tag, seeds=seeds, checkpoint=checkpoint)
    if not loaded:
        raise FileNotFoundError(f"No scaling summaries for {tag} {checkpoint}")
    summaries = [item[1] for item in loaded]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figure_size(FIG_HEIGHT, width=FIGURE_WIDTH_IN),
        sharex=True,
    )
    _draw_response_panels(list(axes), summaries)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.08, right=0.995, top=FIG_TOP, bottom=FIG_BOTTOM, wspace=0.32)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        fontsize=FIGURE_FONTSIZE - 1,
    )
    return save_figure(fig, save_path or figure_svg_path(tag, "scaling"), bbox_inches=None)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tag",
        choices=list(TAGS),
        default=None,
        help=f"Plot one tag (default: all {list(TAGS)})",
    )
    args = parser.parse_args()
    tags = [args.tag] if args.tag else list(TAGS)
    for tag in tags:
        path = plot_scaling(tag, seeds=SEEDS, checkpoint=RNN_CHECKPOINT)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
