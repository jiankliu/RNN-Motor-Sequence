"""Plot i_scale figures — ``uv run python plot_scale.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from decode_analysis import (  # noqa: E402
    DECODE_METRICS,
    compute_decode_kappas,
    decode_condition_fields,
    prep_features,
)
from common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    I_SCALE_ALPHAS,
    I_SCALE_ALPHAS_PERTURB,
    RNN_SEEDS,
    ScaleCondition,
    TAGS,
    RunRef,
    _baseline_rollout_path,
    analysis_spec,
    coerce_run,
    figure_svg_path,
    i_scale_rollout_path,
    iter_decode_summaries,
    iter_i_scale_summaries,
    row_scale_path,
    scale_class_conditions,
    scale_decode_summary_path,
)
from drnn.utils import (  # noqa: E402
    FIGURE_FONTSIZE,
    FIGURE_WIDTH_IN,
    SCALE_SERIES_COLORS,
    figure_size,
    save_figure,
)

# ---------------------------------------------------------------------------
# Settings (edit here after run_scale.py)
# ---------------------------------------------------------------------------
MODEL = TAGS[0]
RNN_CHECKPOINT = DEFAULT_CHECKPOINT
SEEDS = RNN_SEEDS
SCALE_OUT = EXPERIMENT_DIR / "scale.svg"
SCALE_MARKER_SIZE = 4.0
SCALE_LINE_WIDTH = 2.0
# Fixed in-panel y limits (ymin, ymax); edit after re-running summaries.
DECODE_ALPHA_PANEL_TITLES: tuple[str, ...] = (
    r"$\theta_1$",
    r"$\theta_{21}$",
    r"$\theta_1 - \theta_{21}$",
    r"Marginals: $\theta_1\times\theta_{21}$",
    r"Sequential: $\theta_1\rightarrow\theta_{21}$",
    r"Joint: $(\theta_1,\theta_{21})$",
)
DECODE_ALPHA_YLABEL = "Chance-normalized accuracy κ"
DECODE_ALPHA_XLABEL = "Output scale α"
DECODE_ALPHA_X_TICK_LABELS: dict[float, str] = {0.9: "0.9", 1.0: "1", 1.1: "1.1"}

SCALE_RESPONSE_YLIMS: tuple[tuple[float, float], ...] = (
    (-0.20, 0.70),  # Δ task MSE (left)
    (-0.006, 0.0165),  # Δ mean ΔadjR² (H2)
    (-0.004, 0.011),  # Δ mean H2 load (right)
)
SCALE_FIG_TOP = 0.94
SCALE_FIG_BOTTOM = 0.14
# Three equal panel rows (~2.5 in each; matches former 2-row decode block height).
SCALE_FIG_HEIGHT = 5

SERIES = (
    ("pv", "p", "PV divisive", SCALE_SERIES_COLORS[("pv", "p")]),
    ("som", "j", "SOM subtractive", SCALE_SERIES_COLORS[("som", "j")]),
    ("e", "j", "Excitatory", SCALE_SERIES_COLORS[("e", "j")]),
)
# Same panels as ``plot_dose.py`` dose_response.
SCALE_RESPONSE_METRICS = (
    ("delta_task_mse", "Δ task MSE"),
    ("delta_prep_mean_delta_adj_r2", "Δ mean ΔadjR² (H2)"),
    ("delta_prep_mean_h2_load", "Δ mean H2 load"),
)


def _class_wide_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        if int(row.get("k", 0) or 0) != 0:
            continue
        strategy = row.get("strategy") or "all_class"
        if strategy not in ("all_class", "", "baseline"):
            continue
        out.append(row)
    return out


def _alpha_value(rows: list[dict], cell: str, path: str, alpha: float, metric: str) -> float:
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row_scale_path(row) != path:
            continue
        if abs(float(row.get("alpha", np.nan)) - alpha) > 1e-9:
            continue
        val = row.get(metric)
        if val is None:
            return float("nan")
        return float(val)
    return float("nan")


def _seed_curves(
    summaries: list[dict],
    cell: str,
    path: str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alphas = np.asarray(I_SCALE_ALPHAS, dtype=np.float64)
    stacked = []
    for summary in summaries:
        rows = _class_wide_rows(list(summary.get("conditions", [])))
        stacked.append([_alpha_value(rows, cell, path, float(a), metric) for a in alphas])
    arr = np.asarray(stacked, dtype=np.float64)
    mean = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    return alphas, mean, sd


def _draw_response_row(axes: list[plt.Axes], summaries: list[dict]) -> None:
    for ax, (metric, ylabel) in zip(axes, SCALE_RESPONSE_METRICS, strict=True):
        for cell, path, _label, color in SERIES:
            xs, mean, _sd = _seed_curves(summaries, cell, path, metric)
            if not np.any(np.isfinite(mean)):
                continue
            ax.plot(
                xs,
                mean,
                "o-",
                color=color,
                linewidth=SCALE_LINE_WIDTH,
                markersize=SCALE_MARKER_SIZE,
                markerfacecolor=color,
                markeredgecolor="black",
                markeredgewidth=0.7,
                alpha=1.0,
                label=_label,
            )
        ax.axhline(0.0, color="gray", ls=":", lw=1.0, alpha=1.0)
        ax.axvline(1.0, color="0.5", ls="--", lw=1.0, alpha=1.0)
        ax.set_xticks(list(I_SCALE_ALPHAS))
        ax.tick_params(labelbottom=False)
        ax.set_ylabel(ylabel, fontsize=FIGURE_FONTSIZE)
        ax.set_title(ylabel, fontsize=FIGURE_FONTSIZE)
        ax.tick_params(labelsize=FIGURE_FONTSIZE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax, (ymin, ymax) in zip(axes, SCALE_RESPONSE_YLIMS, strict=True):
        ax.set_ylim(ymin, ymax)


def _draw_decode_panels(axes: list[plt.Axes], summaries: list[dict]) -> None:
    decode_panel_metrics = (
        DECODE_METRICS[3],
        DECODE_METRICS[4],
        DECODE_METRICS[5],
        DECODE_METRICS[0],
        DECODE_METRICS[1],
        DECODE_METRICS[2],
    )
    for ax, (_, delta_key, _ylabel), panel_title in zip(
        axes, decode_panel_metrics, DECODE_ALPHA_PANEL_TITLES, strict=True
    ):
        for cell, path, label, color in SERIES:
            xs, mean = _decode_alpha_plot_curve(summaries, cell, path, delta_key)
            if not np.any(np.isfinite(mean)):
                continue
            ax.plot(
                xs,
                mean,
                "o-",
                color=color,
                linewidth=1.8,
                markersize=SCALE_MARKER_SIZE,
                markerfacecolor=color,
                markeredgecolor="black",
                markeredgewidth=0.7,
                alpha=1.0,
                label=label,
            )
        ax.axhline(0.0, color="gray", ls=":", lw=1.0, alpha=1.0)
        ax.axvline(1.0, color="0.5", ls="--", lw=1.0, alpha=1.0)
        ax.set_xticks(list(I_SCALE_ALPHAS))
        ax.set_xticklabels(_decode_alpha_xticklabels())
        ax.set_title(panel_title, fontsize=FIGURE_FONTSIZE)
        ax.tick_params(labelsize=FIGURE_FONTSIZE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, color="0.82", alpha=1.0)


def plot_scale(
    tag: str = MODEL,
    *,
    seeds: tuple[int, ...] = SEEDS,
    checkpoint: str = RNN_CHECKPOINT,
    save_path: Path | None = None,
) -> Path:
    loaded_response = iter_i_scale_summaries(tag, seeds=seeds, checkpoint=checkpoint)
    if not loaded_response:
        raise FileNotFoundError(f"No i_scale summaries for {tag} {checkpoint}")
    response_summaries = [item[1] for item in loaded_response]

    loaded_decode = iter_decode_summaries(tag, seeds=seeds, checkpoint=checkpoint, source="scale")
    if not loaded_decode:
        raise FileNotFoundError(f"No scale decode summaries for {tag} {checkpoint}")
    decode_summaries = [item[1] for item in loaded_decode]

    fig, axes = plt.subplots(
        3,
        3,
        figsize=figure_size(SCALE_FIG_HEIGHT, width=FIGURE_WIDTH_IN),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.0]},
    )
    response_axes = [axes[0, col] for col in range(3)]
    decode_axes = [
        axes[1, 0],
        axes[1, 1],
        axes[1, 2],
        axes[2, 0],
        axes[2, 1],
        axes[2, 2],
    ]
    decode_yref = axes[1, 0]
    for row in (1, 2):
        for col in range(3):
            if row == 1 and col == 0:
                continue
            axes[row, col].sharey(decode_yref)

    _draw_response_row(response_axes, response_summaries)
    _draw_decode_panels(decode_axes, decode_summaries)

    for col in range(3):
        axes[0, col].tick_params(labelbottom=False)
    for row in (1,):
        for col in range(3):
            axes[row, col].tick_params(labelbottom=False)
    for row in (1, 2):
        for col in range(1, 3):
            axes[row, col].tick_params(labelleft=False)

    handles, labels = response_axes[0].get_legend_handles_labels()
    fig.subplots_adjust(
        left=0.10,
        right=0.995,
        top=SCALE_FIG_TOP,
        bottom=SCALE_FIG_BOTTOM,
        wspace=0.35,
        hspace=0.28,
    )
    fig.supylabel(DECODE_ALPHA_YLABEL, fontsize=FIGURE_FONTSIZE, x=0.02)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        frameon=False,
        fontsize=FIGURE_FONTSIZE,
    )
    fig.supxlabel(DECODE_ALPHA_XLABEL, fontsize=FIGURE_FONTSIZE, y=0.06)
    return save_figure(fig, save_path or figure_svg_path(tag, "scale"), bbox_inches=None)


def compute_scale_decode_summary(
    tag: str | RunRef,
    *,
    seed: int = 0,
    alphas: tuple[float, ...] = I_SCALE_ALPHAS_PERTURB,
) -> dict[str, Any]:
    run = coerce_run(tag)
    spec = analysis_spec(run)
    baseline_path = _baseline_rollout_path(run)
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Missing baseline rollout: {baseline_path}")

    base_feat, base_cond = prep_features(baseline_path, spec.dataset_tag)
    baseline = compute_decode_kappas(base_feat, base_cond, seed=seed)

    rows: list[dict[str, Any]] = []
    for condition in scale_class_conditions():
        if condition.alpha not in alphas and not any(
            abs(condition.alpha - float(a)) < 1e-9 for a in alphas
        ):
            continue
        rollout_path = i_scale_rollout_path(run, condition)
        if not rollout_path.is_file():
            continue
        feat, cond = prep_features(rollout_path, spec.dataset_tag)
        scores = compute_decode_kappas(feat, cond, seed=seed)
        rows.append(
            {
                "tag": run.tag,
                "seed": run.seed,
                "rnn_checkpoint": run.checkpoint,
                "source": "scale",
                "cell": condition.cell,
                "path": condition.path,
                "alpha": condition.alpha,
                "k": condition.k,
                "strategy": condition.strategy or "all_class",
                "rollout_path": str(rollout_path),
                **decode_condition_fields(scores, baseline),
            }
        )

    return {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "source": "scale",
        "prep_window": [-0.4, 0.0],
        "decode_subspace": "h2",
        "decode_metrics": [key for key, _, _ in DECODE_METRICS],
        "alphas": list(I_SCALE_ALPHAS),
        "baseline_rollout": str(baseline_path),
        "baseline_kappa": baseline,
        "conditions": rows,
        "perturbation": "class_wide_scale",
    }


def write_scale_decode_summary(tag: str | RunRef, payload: dict[str, Any]) -> Path:
    run = coerce_run(tag)
    path = scale_decode_summary_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _decode_alpha_value(
    rows: list[dict],
    cell: str,
    path: str,
    alpha: float,
    delta_key: str,
) -> float:
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row_scale_path(row) != path:
            continue
        if abs(float(row.get("alpha", np.nan)) - alpha) > 1e-9:
            continue
        val = row.get(delta_key)
        return float("nan") if val is None else float(val)
    return float("nan")


def _decode_alpha_curves(
    summaries: list[dict],
    cell: str,
    path: str,
    delta_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    alphas = np.asarray(I_SCALE_ALPHAS_PERTURB, dtype=np.float64)
    stacked = []
    for summary in summaries:
        rows = list(summary.get("conditions", []))
        stacked.append(
            [_decode_alpha_value(rows, cell, path, float(a), delta_key) for a in alphas]
        )
    arr = np.asarray(stacked, dtype=np.float64)
    mean = np.nanmean(arr, axis=0)
    return alphas, mean


def _decode_alpha_plot_curve(
    summaries: list[dict],
    cell: str,
    path: str,
    delta_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Perturbation means plus baseline (α=1, Δκ=0), sorted by α."""
    xs, mean = _decode_alpha_curves(summaries, cell, path, delta_key)
    xs_plot = np.concatenate([xs, np.asarray([1.0], dtype=np.float64)])
    mean_plot = np.concatenate([mean, np.asarray([0.0], dtype=np.float64)])
    order = np.argsort(xs_plot)
    return xs_plot[order], mean_plot[order]


def _decode_alpha_xticklabels() -> list[str]:
    labels: list[str] = []
    for a in I_SCALE_ALPHAS:
        text = ""
        for val, lab in DECODE_ALPHA_X_TICK_LABELS.items():
            if abs(float(a) - val) < 1e-9:
                text = lab
                break
        labels.append(text)
    return labels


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
        path = plot_scale(tag, seeds=SEEDS, checkpoint=RNN_CHECKPOINT)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
