"""Plot dose and decode figures — ``uv run python plot_dose.py``."""


from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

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
    DECODE_K_VALUES,
    DECODE_RANDOM_REPEATS,
    DEFAULT_CHECKPOINT,
    FAMILY_STYLE,
    K_VALUES,
    RANKED_FAMILIES,
    SILENCE_FAMILIES,
    add_seed_cli,
    DoseCondition,
    RunRef,
    SilenceFamily,
    TAGS,
    analysis_spec,
    coerce_run,
    dose_dir,
    figure_svg_path,
    iter_decode_summaries,
    iter_dose_summaries,
    resolve_dose_rollout_path,
    _baseline_rollout_path,
    _resolve_selection_strategy,
)
from dose_random_repeats import load_random_repeats_summary  # noqa: E402
from drnn.utils import FIGURE_FONTSIZE, FIGURE_WIDTH_IN, figure_size, save_figure  # noqa: E402

# ---------------------------------------------------------------------------
# Settings (edit here after run_dose.py)
# ---------------------------------------------------------------------------
MODEL = TAGS[0]
RNN_CHECKPOINT = DEFAULT_CHECKPOINT
SEEDS: tuple[int, ...] = (44,)
DOSE_OUT = EXPERIMENT_DIR / "dose.svg"
DOSE_RESPONSE_OUT = EXPERIMENT_DIR / "dose_response.svg"
DECODE_OUT = EXPERIMENT_DIR / "dose_decode.svg"
DECODE_BOX_OUT = EXPERIMENT_DIR / "dose_decode_box.svg"
PLOT_K_MAX = 5
DOSE_FIG_TOP = 0.94
DOSE_FIG_BOTTOM = 0.14
DOSE_FIG_HEIGHT = 4.5
# Data columns 0–2 vs empty column 3 (``dose.svg`` alignment).
DOSE_CONTENT_COL_SCALE = 0.98
DOSE_GRID_WIDTH_RATIOS: tuple[float, ...] = (
    DOSE_CONTENT_COL_SCALE,
    DOSE_CONTENT_COL_SCALE,
    DOSE_CONTENT_COL_SCALE,
    1.0 + 3.0 * (1.0 - DOSE_CONTENT_COL_SCALE),
)
DOSE_DECODE_YLABEL = "Chance-normalized accuracy κ"
DOSE_XLABEL = "k (units silenced)"
# Match ``plot_scale.py`` decode panel order and titles.
DOSE_DECODE_PANEL_TITLES: tuple[str, ...] = (
    r"$\theta_1$",
    r"$\theta_{21}$",
    r"$\theta_1 - \theta_{21}$",
    r"Marginals: $\theta_1\times\theta_{21}$",
    r"Sequential: $\theta_1\rightarrow\theta_{21}$",
    r"Joint: $(\theta_1,\theta_{21})$",
)
DECODE_HIDE_FAMILIES: tuple[str, ...] = ("high_h2",)
BOX_CLUSTER_WIDTH = 0.72
BOX_POINT_SIZE = 10
BOX_POINT_ALPHA = 0.45
BOX_RNG_SEED = 0
MARKER_FACE_ALPHA = 0.7
# Legend text for dose figures (``dose.svg`` and standalone dose plots).
DOSE_LEGEND_LABELS: dict[str, str] = {
    "random": "Random Inhibitory",
    "high_h2": "Top H2 Inhibitory",
    "e": "Excitatory",
    "pv_divisive": "PV divisive",
    "som": "SOM subtractive",
}


def _dose_plot_label(family: SilenceFamily) -> str:
    return DOSE_LEGEND_LABELS.get(family.name, family.label)


DOSE_METRICS = (
    ("delta_prep_mean_h2_load", "Δ mean H2 load"),
    ("delta_prep_mean_delta_adj_r2", "Δ mean ΔadjR² (H2)"),
    ("delta_task_mse", "Δ task MSE"),
)
# Top row of ``dose.svg`` — same order as ``scale.svg`` response row.
DOSE_COMBINED_RESPONSE_METRICS = (
    ("delta_task_mse", "Δ task MSE"),
    ("delta_prep_mean_delta_adj_r2", "Δ mean ΔadjR² (H2)"),
    ("delta_prep_mean_h2_load", "Δ mean H2 load"),
)


def _summary_path(tag) -> Path:
    return dose_dir(tag) / "decode_vs_k_dose.json"


def _rollout_path(tag: str | RunRef, k: int, strategy: str) -> Path | None:
    run = coerce_run(tag)
    condition = DoseCondition(k=k, strategy=strategy)
    primary = resolve_dose_rollout_path(run, condition)
    return primary if primary.is_file() else None


def compute_decode_summary(
    tag: str | RunRef,
    *,
    seed: int = 0,
    k_values: tuple[int, ...] = DECODE_K_VALUES,
) -> dict[str, Any]:
    run = coerce_run(tag)
    spec = analysis_spec(run)
    baseline_path = _baseline_rollout_path(run)
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Missing baseline rollout: {baseline_path}")

    base_feat, base_cond = prep_features(baseline_path, spec.dataset_tag)
    baseline = compute_decode_kappas(base_feat, base_cond, seed=seed)

    rows: list[dict[str, Any]] = []
    for k in k_values:
        for family in RANKED_FAMILIES:
            rollout_path = _rollout_path(run, k, family.name)
            if rollout_path is None:
                continue
            feat, cond = prep_features(rollout_path, spec.dataset_tag)
            scores = compute_decode_kappas(feat, cond, seed=seed)
            rows.append(
                {
                    "tag": run.tag,
                    "seed": run.seed,
                    "rnn_checkpoint": run.checkpoint,
                    "source": "dose",
                    "k": k,
                    "strategy": family.name,
                    "repeat": None,
                    "rollout_path": str(rollout_path),
                    **decode_condition_fields(scores, baseline),
                }
            )

    repeat_summary = load_random_repeats_summary(run)
    if repeat_summary is not None:
        allowed = set(k_values)
        for row in repeat_summary.get("conditions", []):
            if int(row.get("k", -1)) in allowed:
                rows.append(row)

    return {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "source": "dose",
        "prep_window": [-0.4, 0.0],
        "decode_subspace": "h2",
        "decode_metrics": [key for key, _, _ in DECODE_METRICS],
        "k_values": list(k_values),
        "random_repeats": repeat_summary.get("n_repeats") if repeat_summary else 0,
        "baseline_rollout": str(baseline_path),
        "baseline_kappa": baseline,
        "conditions": rows,
        "perturbation": "class_pathway",
    }


def write_decode_summary(tag, payload: dict[str, Any]) -> Path:
    path = _summary_path(tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _row_family(row: dict) -> str | None:
    raw = row.get("strategy")
    if not raw or raw == "baseline":
        return None
    try:
        return _resolve_selection_strategy(str(raw))
    except ValueError:
        return None


def _dose_k_axis(summaries: list[dict], k_values: tuple[int, ...] = K_VALUES) -> list[int]:
    present: set[int] = set()
    for summary in summaries:
        for row in summary.get("conditions", []):
            k = row.get("k")
            if k is not None and int(k) > 0:
                present.add(int(k))
    axis = [k for k in k_values if k in present]
    extra = sorted(k for k in present if k not in k_values)
    return axis + extra


def _merge_dose_and_repeats(run: RunRef, summary: dict[str, Any]) -> dict[str, Any]:
    rows = list(summary.get("conditions", []))
    repeats = load_random_repeats_summary(run)
    n_random = 0
    if repeats is not None:
        rows.extend(repeats.get("conditions", []))
        n_random = int(repeats.get("n_repeats") or 0)
    merged = dict(summary)
    merged["conditions"] = rows
    merged["random_repeats"] = n_random
    return merged


def _dose_seed_curves(
    summaries: list[dict],
    family: SilenceFamily,
    metric: str,
    *,
    k_values: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.asarray(k_values, dtype=np.float64)
    stacked = []
    for summary in summaries:
        rows = list(summary.get("conditions", []))
        stacked.append([_family_value(rows, family, int(k), metric) for k in k_values])
    arr = np.asarray(stacked, dtype=np.float64)
    mean = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    return xs, mean, sd


def plot_dose_response_seed_mean(
    tag: str = MODEL,
    *,
    seeds: tuple[int, ...] = SEEDS,
    checkpoint: str = RNN_CHECKPOINT,
    save_path: Path | None = None,
) -> Path:
    loaded = iter_dose_summaries(tag, seeds=seeds, checkpoint=checkpoint)
    if not loaded:
        raise FileNotFoundError(f"No dose summaries for {tag} {checkpoint}")
    summaries = [_merge_dose_and_repeats(run, summary) for run, summary in loaded]
    n_seed = len(summaries)
    n_random = max(int(s.get("random_repeats") or 0) for s in summaries)
    k_axis = [k for k in (_dose_k_axis(summaries) or list(K_VALUES)) if k <= PLOT_K_MAX]

    out_path = save_path or figure_svg_path(tag, "dose_response")
    fig, axes = plt.subplots(
        1,
        len(DOSE_METRICS),
        figsize=figure_size(2.3),
        sharex=True,
    )
    if len(DOSE_METRICS) == 1:
        axes = [axes]

    for ax, (metric, ylabel) in zip(axes, DOSE_METRICS, strict=True):
        _plot_family_curves_on_ax(ax, summaries, metric, k_axis, n_random=n_random)
        ax.set_xlabel("k (units silenced)", fontsize=FIGURE_FONTSIZE)
        ax.set_ylabel(ylabel, fontsize=FIGURE_FONTSIZE)
        ax.set_title(ylabel, fontsize=FIGURE_FONTSIZE)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.07, right=0.995, top=0.86, bottom=0.38, wspace=0.38)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        frameon=False,
        fontsize=FIGURE_FONTSIZE,
    )
    return save_figure(fig, out_path, bbox_inches=None)


def _plot_family_curves_on_ax(
    ax,
    summaries: list[dict],
    metric: str,
    k_axis: list[int],
    *,
    n_random: int,
) -> None:
    for family in SILENCE_FAMILIES:
        xs, mean, _sd = _dose_seed_curves(summaries, family, metric, k_values=k_axis)
        if not np.any(np.isfinite(mean)):
            continue
        style = FAMILY_STYLE[family.name]
        label = _dose_plot_label(family)
        ax.plot(
            xs,
            mean,
            linestyle=style["ls"],
            marker="o",
            color=style["color"],
            linewidth=1.8,
            markersize=5,
            markerfacecolor=to_rgba(style["color"], MARKER_FACE_ALPHA),
            markeredgecolor="black",
            markeredgewidth=0.7,
            label=label,
        )
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xticks(k_axis)
    ax.tick_params(labelsize=FIGURE_FONTSIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_dose_response_row(
    axes: list,
    summaries: list[dict],
    k_axis: list[int],
    *,
    n_random: int,
    metrics: tuple[tuple[str, str], ...] = DOSE_COMBINED_RESPONSE_METRICS,
) -> None:
    for ax, (metric, ylabel) in zip(axes, metrics, strict=True):
        _plot_family_curves_on_ax(ax, summaries, metric, k_axis, n_random=n_random)
        ax.tick_params(labelbottom=False)
        ax.set_ylabel(ylabel, fontsize=FIGURE_FONTSIZE)
        ax.set_title(ylabel, fontsize=FIGURE_FONTSIZE)


def _draw_dose_decode_panels(
    axes: list,
    summaries: list[dict],
    k_axis: tuple[int, ...],
    *,
    n_random: int,
) -> None:
    decode_panel_metrics = (
        DECODE_METRICS[3],
        DECODE_METRICS[4],
        DECODE_METRICS[5],
        DECODE_METRICS[0],
        DECODE_METRICS[1],
        DECODE_METRICS[2],
    )
    for ax, (_, delta_key, _ylabel), panel_title in zip(
        axes, decode_panel_metrics, DOSE_DECODE_PANEL_TITLES, strict=True
    ):
        _plot_decode_ax(
            ax,
            delta_key,
            _ylabel,
            n_random=n_random,
            summaries=summaries,
            k_values=k_axis,
            title=panel_title,
            show_xlabel=False,
            show_ylabel=False,
            grid=True,
        )


def plot_dose_combined(
    tag: str = MODEL,
    *,
    seeds: tuple[int, ...] = SEEDS,
    checkpoint: str = RNN_CHECKPOINT,
    save_path: Path | None = None,
) -> Path:
    loaded_dose = iter_dose_summaries(tag, seeds=seeds, checkpoint=checkpoint)
    if not loaded_dose:
        raise FileNotFoundError(f"No dose summaries for {tag} {checkpoint}")
    dose_summaries = [_merge_dose_and_repeats(run, summary) for run, summary in loaded_dose]

    loaded_decode = iter_decode_summaries(tag, seeds=seeds, checkpoint=checkpoint)
    if not loaded_decode:
        raise FileNotFoundError(f"No decode summaries for {tag} {checkpoint}")
    decode_summaries = [item[1] for item in loaded_decode]

    n_random = max(int(s.get("random_repeats") or 0) for s in dose_summaries)
    k_response = [k for k in (_dose_k_axis(dose_summaries) or list(K_VALUES)) if k <= PLOT_K_MAX]
    k_decode = tuple(_decode_k_axis(decode_summaries))

    fig, axes = plt.subplots(
        3,
        4,
        figsize=figure_size(DOSE_FIG_HEIGHT, width=FIGURE_WIDTH_IN),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.0], "width_ratios": list(DOSE_GRID_WIDTH_RATIOS)},
    )
    for row in range(3):
        axes[row, 3].set_visible(False)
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

    _draw_dose_response_row(response_axes, dose_summaries, k_response, n_random=n_random)
    _draw_dose_decode_panels(decode_axes, decode_summaries, k_decode, n_random=n_random)

    for col in range(3):
        axes[0, col].tick_params(labelbottom=False)
    for row in (1,):
        for col in range(3):
            axes[row, col].tick_params(labelbottom=False)
    for row in (1, 2):
        for col in range(1, 3):
            axes[row, col].tick_params(labelleft=False)
    for ax in axes[2, :3]:
        ax.set_xticks(list(k_decode))
        ax.set_xlabel("")

    handles, labels = response_axes[0].get_legend_handles_labels()
    fig.subplots_adjust(
        left=0.10,
        right=0.995,
        top=DOSE_FIG_TOP,
        bottom=DOSE_FIG_BOTTOM,
        wspace=0.35,
        hspace=0.28,
    )
    fig.supylabel(DOSE_DECODE_YLABEL, fontsize=FIGURE_FONTSIZE, x=0.02)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        frameon=False,
        fontsize=FIGURE_FONTSIZE,
    )
    fig.supxlabel(DOSE_XLABEL, fontsize=FIGURE_FONTSIZE, y=0.06)
    return save_figure(fig, save_path or figure_svg_path(tag, "dose"), bbox_inches=None)


def _family_value(rows: list[dict], family: SilenceFamily, k: int, delta_key: str) -> float:
    if family.ranked:
        match = [
            r
            for r in rows
            if r.get("k") == k and _row_family(r) == family.name and r.get("repeat") is None
        ]
        if not match:
            return float("nan")
        val = match[0].get(delta_key)
        return float("nan") if val is None else float(val)
    reps = [
        r
        for r in rows
        if r.get("k") == k and _row_family(r) == family.name and r.get("repeat") is not None
    ]
    if reps:
        vals = [float(r[delta_key]) for r in reps if delta_key in r and np.isfinite(r[delta_key])]
        return float(np.mean(vals)) if vals else float("nan")
    single = [
        r
        for r in rows
        if r.get("k") == k and _row_family(r) == family.name and r.get("repeat") is None
    ]
    if len(single) != 1:
        return float("nan")
    val = single[0].get(delta_key)
    return float("nan") if val is None else float(val)


def _decode_k_axis(summaries: list[dict]) -> tuple[int, ...]:
    k_values = tuple(int(k) for k in summaries[0].get("k_values", DECODE_K_VALUES))
    present: set[int] = set()
    for summary in summaries:
        present.update(int(r["k"]) for r in summary.get("conditions", []) if r.get("k"))
    clipped = tuple(k for k in k_values if k in present and k <= PLOT_K_MAX)
    return clipped or tuple(k for k in k_values if k <= PLOT_K_MAX)


def _decode_seed_matrix(
    summaries: list[dict],
    family: SilenceFamily,
    delta_key: str,
    *,
    k_values: tuple[int, ...],
) -> np.ndarray:
    stacked = []
    for summary in summaries:
        rows = list(summary.get("conditions", []))
        stacked.append([_family_value(rows, family, int(k), delta_key) for k in k_values])
    return np.asarray(stacked, dtype=np.float64)


def _decode_seed_curves(
    summaries: list[dict],
    family: SilenceFamily,
    delta_key: str,
    *,
    k_values: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.asarray(k_values, dtype=np.float64)
    arr = _decode_seed_matrix(summaries, family, delta_key, k_values=k_values)
    mean = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    return xs, mean, sd


def _family_box_offsets(n_families: int) -> tuple[float, np.ndarray]:
    width = BOX_CLUSTER_WIDTH / max(n_families, 1)
    offsets = (np.arange(n_families, dtype=np.float64) - (n_families - 1) / 2.0) * width
    return width, offsets



def _plot_decode_ax(
    ax,
    delta_key: str,
    ylabel: str,
    *,
    n_random: int,
    summaries: list[dict],
    k_values: tuple[int, ...],
    title: str | None = None,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    grid: bool = False,
) -> None:
    for family in SILENCE_FAMILIES:
        if family.name in DECODE_HIDE_FAMILIES:
            continue
        style = FAMILY_STYLE[family.name]
        label = _dose_plot_label(family)
        xs, mean, sd = _decode_seed_curves(summaries, family, delta_key, k_values=k_values)
        if not np.any(np.isfinite(mean)):
            continue
        ax.plot(
            xs,
            mean,
            linestyle=style["ls"],
            marker="o",
            color=style["color"],
            linewidth=1.8,
            markersize=5,
            markerfacecolor=to_rgba(style["color"], MARKER_FACE_ALPHA),
            markeredgecolor="black",
            markeredgewidth=0.7,
            label=label,
        )
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xticks(list(k_values))
    if show_xlabel:
        ax.set_xlabel("k (units silenced)", fontsize=FIGURE_FONTSIZE)
    if show_ylabel:
        ax.set_ylabel(ylabel, fontsize=FIGURE_FONTSIZE)
    ax.set_title(title if title is not None else ylabel, fontsize=FIGURE_FONTSIZE)
    ax.tick_params(labelsize=FIGURE_FONTSIZE)
    if grid:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, color="0.82", alpha=1.0)
    if len(k_values) > 8:
        ax.tick_params(axis="x", rotation=45)


def plot_decode_vs_k_seed_mean(
    tag: str = MODEL,
    *,
    seeds: tuple[int, ...] = SEEDS,
    checkpoint: str = RNN_CHECKPOINT,
    save_path: Path | None = None,
) -> Path:
    loaded = iter_decode_summaries(tag, seeds=seeds, checkpoint=checkpoint)
    if not loaded:
        raise FileNotFoundError(f"No decode summaries for {tag} {checkpoint}")
    summaries = [item[1] for item in loaded]
    n_seed = len(summaries)
    k_axis = _decode_k_axis(summaries)

    out_path = save_path or figure_svg_path(tag, "dose_decode")
    n_random = summaries[0].get("random_repeats") or DECODE_RANDOM_REPEATS
    n_metrics = len(DECODE_METRICS)
    fig, axes = plt.subplots(2, 3, figsize=figure_size(5.0), sharex=True)
    axes[0, 1].sharey(axes[0, 0])
    axes[0, 2].sharey(axes[0, 0])
    axes[1, 1].sharey(axes[1, 0])
    axes[1, 2].sharey(axes[1, 0])
    flat = list(np.ravel(axes))[:n_metrics]
    for ax, (_, delta_key, ylabel) in zip(flat, DECODE_METRICS, strict=True):
        _plot_decode_ax(
            ax,
            delta_key,
            ylabel,
            n_random=n_random,
            summaries=summaries,
            k_values=k_axis,
        )
    for row in axes:
        for ax in row[1:]:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
    for ax in axes[0]:
        ax.set_xlabel("")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.08, right=0.995, top=0.94, bottom=0.16, wspace=0.28, hspace=0.42)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        frameon=False,
        fontsize=FIGURE_FONTSIZE,
    )
    return save_figure(fig, out_path, bbox_inches=None)


def _plot_decode_box_ax(
    ax,
    delta_key: str,
    ylabel: str,
    *,
    n_random: int,
    summaries: list[dict],
    k_values: tuple[int, ...],
) -> None:
    n_fam = len(SILENCE_FAMILIES)
    width, offsets = _family_box_offsets(n_fam)
    k_arr = np.asarray(k_values, dtype=np.float64)
    for k in k_values:
        ax.axvline(float(k), color="0.90", lw=0.8, zorder=0)
    ax.axhline(0.0, color="gray", ls=":", lw=1.0, zorder=1)

    for j, family in enumerate(SILENCE_FAMILIES):
        style = FAMILY_STYLE[family.name]
        arr = _decode_seed_matrix(summaries, family, delta_key, k_values=k_values)
        if not np.any(np.isfinite(arr)):
            continue
        data: list[np.ndarray] = []
        plot_pos: list[float] = []
        for i, k in enumerate(k_values):
            vals = arr[:, i]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            data.append(vals)
            plot_pos.append(float(k_arr[i] + offsets[j]))
        if not data:
            continue
        bp = ax.boxplot(
            data,
            positions=plot_pos,
            widths=width * 0.85,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.0},
            whiskerprops={"color": "black", "linewidth": 0.8},
            capprops={"color": "black", "linewidth": 0.8},
            boxprops={"linewidth": 0.6},
            zorder=2,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(style["color"])
            patch.set_edgecolor("black")
            patch.set_alpha(0.55)
        rng = np.random.default_rng(BOX_RNG_SEED + j)
        jitter = width * 0.18
        for vals, pos in zip(data, plot_pos):
            xx = np.full(vals.size, pos, dtype=np.float64) + rng.uniform(
                -jitter, jitter, size=vals.size
            )
            ax.scatter(
                xx,
                vals,
                s=BOX_POINT_SIZE,
                c=style["color"],
                alpha=BOX_POINT_ALPHA,
                zorder=3,
                edgecolors="none",
                rasterized=True,
            )
        label = _dose_plot_label(family)
        ax.plot(
            plot_pos,
            [float(np.median(v)) for v in data],
            linestyle=style["ls"],
            marker=style["marker"],
            color=style["color"],
            linewidth=1.6,
            markersize=5,
            markerfacecolor=to_rgba(style["color"], MARKER_FACE_ALPHA),
            markeredgecolor="black",
            markeredgewidth=0.6,
            zorder=4,
            label=label,
        )

    ax.set_xticks(list(k_values))
    ax.set_xlim(float(k_values[0]) - 0.55, float(k_values[-1]) + 0.55)
    ax.set_xlabel("k (units silenced)", fontsize=FIGURE_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=FIGURE_FONTSIZE)
    ax.set_title(ylabel, fontsize=FIGURE_FONTSIZE)


def plot_decode_vs_k_boxes(
    tag: str = MODEL,
    *,
    seeds: tuple[int, ...] = SEEDS,
    checkpoint: str = RNN_CHECKPOINT,
    save_path: Path | None = None,
) -> Path:
    loaded = iter_decode_summaries(tag, seeds=seeds, checkpoint=checkpoint)
    if not loaded:
        raise FileNotFoundError(f"No decode summaries for {tag} {checkpoint}")
    summaries = [item[1] for item in loaded]
    n_seed = len(summaries)
    k_axis = _decode_k_axis(summaries)
    if not k_axis:
        raise ValueError("No k values to plot")

    out_path = save_path or figure_svg_path(tag, "dose_decode_box")
    n_random = summaries[0].get("random_repeats") or DECODE_RANDOM_REPEATS
    n_metrics = len(DECODE_METRICS)
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.2), sharex=True)
    axes = list(np.ravel(axes))[:n_metrics]
    for ax, (_, delta_key, ylabel) in zip(axes, DECODE_METRICS, strict=True):
        _plot_decode_box_ax(
            ax,
            delta_key,
            ylabel,
            n_random=n_random,
            summaries=summaries,
            k_values=k_axis,
        )

    axes[0].legend(frameon=False, fontsize=FIGURE_FONTSIZE - 3)
    extra = f" | n={n_seed} seeds" if n_seed > 1 else ""
    title = (
        f"{tag} {checkpoint} | class-pathway silencing — decode boxes{extra}"
        f" | box=seed, line=median"
    )
    if n_random:
        title += f" | random={n_random}/seed"
    fig.suptitle(title, fontsize=FIGURE_FONTSIZE + 1)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tag",
        choices=list(TAGS),
        default=None,
        help=f"Plot one tag (default: all {list(TAGS)})",
    )
    add_seed_cli(parser)
    args = parser.parse_args()
    tags = [args.tag] if args.tag else list(TAGS)
    seeds = tuple(int(s) for s in args.seeds) if args.seeds is not None else SEEDS
    checkpoint = args.checkpoint
    for tag in tags:
        combined_path = plot_dose_combined(tag, seeds=seeds, checkpoint=checkpoint)
        print(f"Wrote {combined_path}")
        dose_path = plot_dose_response_seed_mean(tag, seeds=seeds, checkpoint=checkpoint)
        print(f"Wrote {dose_path}")
        decode_path = plot_decode_vs_k_seed_mean(tag, seeds=seeds, checkpoint=checkpoint)
        print(f"Wrote {decode_path}")
        decode_box_path = plot_decode_vs_k_boxes(tag, seeds=seeds, checkpoint=checkpoint)
        print(f"Wrote {decode_box_path}")


if __name__ == "__main__":
    main()
