#!/usr/bin/env python3
"""Bar chart of block-wise ΔJ effects on prep H₂ from JSON under ``fig7_ei/data/``."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from drnn.constants import DT, PREP_WINDOW_S, seed_run_dir
from drnn.models.velocity_runs import GRID_CELLS, build_grid_dataset
from drnn.utils import CELLTYPE_COLORS, FIGURE_FONTSIZE, FIGURE_WIDTH_IN, save_figure

EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
MSE_MAX_RATIO = 2.0
# E / PV / SOM codes in ``EIRNN.unit_population``.
POP_E = 1.0
POP_PV = -1.0
POP_SOM = -2.0

BLOCK_NAMES: tuple[str, ...] = (
    "e_to_e",
    "e_to_pv",
    "e_to_som",
    "pv_to_e",
    "pv_to_pv",
    "pv_to_som",
    "som_to_e",
    "som_to_pv",
)

PASS_COLOR = "#2166ac"
FAIL_COLOR = "0.75"
POP_RATE_ORDER: tuple[tuple[str, str], ...] = (
    ("e", "E"),
    ("pv", "PV"),
    ("som", "SOM"),
)
POP_RATE_COLORS = {
    "e": CELLTYPE_COLORS["exc"],
    "pv": CELLTYPE_COLORS["pv"],
    "som": CELLTYPE_COLORS["som"],
}

BLOCK_LABELS: dict[str, str] = {
    "e_to_e": "E→E",
    "e_to_pv": "E→PV",
    "e_to_som": "E→SOM",
    "pv_to_e": "PV→E",
    "pv_to_pv": "PV→PV",
    "pv_to_som": "PV→SOM",
    "som_to_e": "SOM→E",
    "som_to_pv": "SOM→PV",
    "som_to_som": "SOM→SOM",
}
# Top-to-bottom order on the ±ΔJ grids. barh puts index 0 at the bottom.
GRID_ROW_ORDER: tuple[str, ...] = (
    "e_to_e",
    "e_to_som",
    "e_to_pv",
    "som_to_e",
    "som_to_pv",
    "pv_to_e",
    "pv_to_som",
    "pv_to_pv",
)


@dataclass(frozen=True)
class RunRef:
    tag: str
    seed: int
    checkpoint: str = "mse"


def _delta_slug(delta: float) -> str:
    return f"{delta:.3g}".replace(".", "p").replace("-", "m")


def block_delta_dir(run: RunRef) -> Path:
    return DATA_DIR / run.tag / f"seed_{run.seed:04d}" / "block_delta_h2"


def block_delta_summary_path(run: RunRef) -> Path:
    return block_delta_dir(run) / "summary.json"


def block_delta_rollout_path(run: RunRef, block: str, delta: float) -> Path:
    return block_delta_dir(run) / f"rollout_{block}_d{_delta_slug(delta)}.npz"


def block_delta_h2_path(run: RunRef, block: str, delta: float) -> Path:
    return block_delta_dir(run) / f"h2_{block}_d{_delta_slug(delta)}.npz"


def block_scale_summary_path(run: RunRef) -> Path:
    name = "block_scale_h2" if run.checkpoint == "mse" else f"block_scale_h2_{run.checkpoint}"
    return DATA_DIR / run.tag / f"seed_{run.seed:04d}" / name / "summary.json"


def block_delta_h2_plot_path(run: RunRef, delta: float) -> Path:
    return EXPERIMENT_DIR / f"block_delta_h2_{run.tag}_seed{run.seed:04d}_d{_delta_slug(delta)}.svg"


def _population_masks(pop: np.ndarray) -> dict[str, np.ndarray]:
    pop = np.asarray(pop, dtype=np.float64)
    return {
        "e": pop == POP_E,
        "pv": pop == POP_PV,
        "som": pop == POP_SOM,
    }


def _checkpoint_population(run: RunRef) -> np.ndarray:
    import torch

    path = seed_run_dir(run.tag, run.seed) / f"best_{run.tag}.pth"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    return np.asarray(state["unit_population"], dtype=np.float64)


def _dataset_for(run: RunRef):
    cell = next(c for c in GRID_CELLS if c.output_tag == run.tag)
    dataset, _ = build_grid_dataset(cell)
    return dataset


def _h2_row(h2_path: Path, rollout_path: Path, targets: np.ndarray, baseline: dict) -> dict:
    data = np.load(h2_path)
    h2_load = np.asarray(data["h2_load"], dtype=np.float64)
    delta_adj = np.asarray(data["delta_adj_r2"], dtype=np.float64)
    amp2 = np.asarray(data["amp2"], dtype=np.float64)
    use = np.isfinite(h2_load) & np.isfinite(delta_adj) & np.isfinite(amp2)
    if "active_mask" in data.files:
        use &= np.asarray(data["active_mask"], dtype=bool)
    rollout = np.load(rollout_path)
    preds = np.asarray(rollout["predictions"], dtype=np.float64)
    rates = np.asarray(rollout["rates"], dtype=np.float64)
    stats = {
        "prep_mean_h2_load": float(np.nanmean(h2_load[use])),
        "prep_mean_delta_adj_r2": float(np.nanmean(delta_adj[use])),
        "prep_mean_amp2": float(np.nanmean(amp2[use])),
        "mean_rate": float(rates.mean()),
        "task_mse": float(np.mean((preds - targets) ** 2)),
    }
    row = dict(stats)
    for key, base in baseline.items():
        if key in stats:
            row[f"delta_{key}"] = stats[key] - float(base)
    row["rollout_path"] = str(rollout_path)
    row["passes_mse_gate"] = stats["task_mse"] <= MSE_MAX_RATIO * float(baseline["task_mse"])
    return row


def _prep_population_mean_rate(
    rates: np.ndarray,
    go_indices: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    dt: float,
    window: tuple[float, float],
) -> dict[str, float]:
    """Mean rate in the prep window, one value per population."""
    rates = np.asarray(rates, dtype=np.float64)
    n_trials, n_time, _n_units = rates.shape
    buckets: dict[str, list[float]] = {name: [] for name in masks}
    time = np.arange(n_time, dtype=np.float64)
    for trial in range(n_trials):
        rel = (time - float(go_indices[trial])) * dt
        sel = (rel >= window[0]) & (rel <= window[1])
        if not np.any(sel):
            continue
        chunk = rates[trial, sel]
        for name, mask in masks.items():
            buckets[name].append(float(chunk[:, mask].mean()))
    return {name: float(np.mean(vals)) for name, vals in buckets.items() if vals}


def _rows_for_delta(run: RunRef, delta: float, payload: dict) -> dict[str, dict]:
    by_block: dict[str, dict] = {}
    for row in payload.get("conditions", []):
        if abs(float(row.get("delta_j", delta)) - delta) > 1e-9:
            continue
        by_block[str(row["block"])] = row
    if by_block:
        return by_block

    baseline = payload.get("baseline")
    if not baseline or "task_mse" not in baseline:
        raise SystemExit(f"No summary rows for ΔJ={delta:g} and no baseline in summary.json")
    targets = np.asarray(_dataset_for(run).targets.numpy(), dtype=np.float64)
    for block in BLOCK_NAMES:
        h2_path = block_delta_h2_path(run, block, delta)
        rollout_path = block_delta_rollout_path(run, block, delta)
        if not h2_path.is_file() or not rollout_path.is_file():
            continue
        row = _h2_row(h2_path, rollout_path, targets, baseline)
        row["block"] = block
        row["delta_j"] = delta
        by_block[block] = row
    return by_block


def _population_rate_deltas(
    run: RunRef,
    blocks: list[str],
    by_block: dict[str, dict],
    delta: float,
) -> dict[str, list[float]]:
    dataset = _dataset_for(run)
    masks = _population_masks(_checkpoint_population(run))
    go = np.asarray(dataset.go_indices, dtype=np.int32)
    window = (float(PREP_WINDOW_S[0]), float(PREP_WINDOW_S[1]))
    rollout_name = (
        f"{run.tag}_rollout.npz"
        if run.checkpoint == "mse"
        else f"{run.tag}_rollout_{run.checkpoint}.npz"
    )
    baseline_path = seed_run_dir(run.tag, run.seed) / rollout_name
    with np.load(baseline_path) as base:
        base_rates = _prep_population_mean_rate(
            np.asarray(base["rates"]), go, masks, dt=DT, window=window
        )

    series: dict[str, list[float]] = {name: [] for name, _label in POP_RATE_ORDER}
    for block in blocks:
        row = by_block[block]
        path = Path(row["rollout_path"]) if row.get("rollout_path") else block_delta_rollout_path(run, block, delta)
        with np.load(path) as rollout:
            rates = _prep_population_mean_rate(
                np.asarray(rollout["rates"]), go, masks, dt=DT, window=window
            )
        for name, _label in POP_RATE_ORDER:
            series[name].append(float(rates[name] - base_rates[name]))
    return series


def _grid_rows(delta: float) -> tuple[tuple[str, float, str], ...]:
    mag = abs(float(delta))
    text = f"{mag:g}"
    return (
        ("velocity_cue_ei_short_until_go", mag, f"Cue +{text}"),
        ("velocity_cue_ei_short_until_go", -mag, f"Cue −{text}"),
        ("velocity_pca_ei_short_until_go", mag, f"PCA +{text}"),
        ("velocity_pca_ei_short_until_go", -mag, f"PCA −{text}"),
    )


def _finite_limits(groups: list[list[float]]) -> tuple[float, float]:
    vals = [v for group in groups for v in group if np.isfinite(v)]
    if not vals:
        return (-1.0, 1.0)
    lo = min(0.0, min(vals))
    hi = max(0.0, max(vals))
    pad = 0.08 * max(hi - lo, 1e-6)
    return lo - pad, hi + pad


SIGN_GROUPS: tuple[tuple[str, float, str], ...] = (
    ("velocity_cue_ei_short_until_go", 1.0, "Cue +"),
    ("velocity_cue_ei_short_until_go", -1.0, "Cue −"),
    ("velocity_pca_ei_short_until_go", 1.0, "PCA +"),
    ("velocity_pca_ei_short_until_go", -1.0, "PCA −"),
)


def _grid_magnitudes(args: argparse.Namespace) -> list[float]:
    raw = getattr(args, "grid_deltas", None)
    if raw:
        return [abs(float(d)) for d in raw]
    return [abs(float(getattr(args, "grid_delta", 0.005)))]


def _draw_sign_grid(
    args: argparse.Namespace,
    collected: list[dict],
    magnitudes: list[float],
    fs: float,
    fig_w: float,
    *,
    write_png: bool = True,
    suptitle: str | None = None,
) -> None:
    """2×2 grid. One plot holds every magnitude for one signed condition."""
    n_mag = len(magnitudes)
    if args.figwidth is None:
        fig_w = 9.2
    fig_h = 1.65 * n_mag * 2 + 1.15
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = fig.add_gridspec(
        2,
        2,
        left=0.07,
        right=0.88,
        top=0.93,
        bottom=0.05,
        hspace=0.38,
        wspace=0.38,
    )
    xlabels = (
        r"$\Delta$ mean $\Delta$adj$R^2$ (H2)",
        r"$\Delta$ prep mean rate",
    )
    adj_lim = _finite_limits([row["adj"] for row in collected])
    rate_vals = [
        v
        for row in collected
        for name, _lab in POP_RATE_ORDER
        for v in row["rates"][name]
    ]
    rate_lim = _finite_limits([rate_vals])
    limits = (adj_lim, rate_lim)
    y = np.arange(len(collected[0]["blocks"]))
    n_pop = len(POP_RATE_ORDER)
    height = 0.72 / n_pop
    offsets = (np.arange(n_pop) - (n_pop - 1) / 2.0) * height
    positions = ((0, 0), (0, 1), (1, 0), (1, 1))
    legend_ax = None
    for group_i, (gr, gc) in enumerate(positions):
        rows = collected[group_i * n_mag : (group_i + 1) * n_mag]
        inner = outer[gr, gc].subgridspec(n_mag, 2, hspace=0.12, wspace=0.12)
        for i, row in enumerate(rows):
            order = sorted(
                range(len(row["blocks"])),
                key=lambda k: (
                    np.isfinite(row["adj"][k]),
                    row["adj"][k] if np.isfinite(row["adj"][k]) else 0.0,
                ),
            )
            row = {
                **row,
                "blocks": [row["blocks"][k] for k in order],
                "load": [row["load"][k] for k in order],
                "adj": [row["adj"][k] for k in order],
                "passed": [row["passed"][k] for k in order],
                "rates": {
                    name: [row["rates"][name][k] for k in order] for name in row["rates"]
                },
            }
            panels = (row["adj"], None)
            for j in range(2):
                ax = fig.add_subplot(inner[i, j])
                if j == 0:
                    colors = [PASS_COLOR if ok else FAIL_COLOR for ok in row["passed"]]
                    ax.barh(y, panels[j], color=colors, height=0.65, edgecolor="none")
                else:
                    for offset, (name, label) in zip(offsets, POP_RATE_ORDER):
                        rate_colors = [
                            POP_RATE_COLORS[name] if ok else FAIL_COLOR for ok in row["passed"]
                        ]
                        ax.barh(
                            y + offset,
                            row["rates"][name],
                            height=height * 0.92,
                            color=rate_colors,
                            edgecolor="none",
                            label=label if legend_ax is None else None,
                        )
                    legend_ax = ax
                ax.axvline(0.0, color="0.35", lw=0.6)
                ax.set_xlim(*limits[j])
                ax.tick_params(axis="x", labelsize=fs)
                if i < n_mag - 1:
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel(xlabels[j], fontsize=fs)
                if j == 0:
                    labels = [BLOCK_LABELS.get(b, b) for b in row["blocks"]]
                    ax.set_yticks(y)
                    ax.set_yticklabels(labels, fontsize=fs)
                    ax.set_ylabel(row["label"], fontsize=fs)
                else:
                    ax.tick_params(labelleft=False)
                if i == 0 and j == 0:
                    ax.set_title(row["group"], fontsize=fs)
    handles, legend_labels = legend_ax.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        fontsize=fs,
        loc="center left",
        bbox_to_anchor=(0.91, 0.5),
    )
    mag_text = ", ".join(f"±{mag:g}" for mag in magnitudes)
    fig.suptitle(
        suptitle
        if suptitle is not None
        else f"seed {int(args.run_seed)}  ΔJ={mag_text} on one block  (gray=MSE fail)",
        fontsize=fs,
    )
    slug = "_".join(f"{mag:.3g}".replace(".", "p") for mag in magnitudes)
    out = (
        args.out
        if args.out is not None
        else EXPERIMENT_DIR / f"block_delta_h2_cue_pca_seed{int(args.run_seed):04d}_pm{slug}_grid.svg"
    )
    save_figure(fig, out, bbox_inches=None)
    if write_png:
        png = out.with_suffix(".png")
        fig.savefig(png, dpi=120)
        print(f"Wrote {png}")
    print(f"figsize={fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in, fontsize={fs:g}")


def _plot_pm005_grid(args: argparse.Namespace) -> None:
    fs = float(FIGURE_FONTSIZE if args.fontsize is None else args.fontsize)
    fig_w = float(args.figwidth) if args.figwidth is not None else 7.06
    collected: list[dict] = []
    scales = getattr(args, "grid_scales", None)
    use_scale = bool(scales)
    if use_scale:
        magnitudes: list[float] = []
        for raw in scales:
            mag = abs(float(raw))
            if not any(abs(mag - prev) < 1e-12 for prev in magnitudes):
                magnitudes.append(mag)
    else:
        magnitudes = _grid_magnitudes(args)
    if len(magnitudes) > 1:
        row_specs = [
            (tag, sign * mag, (f"{mag * 100:g}%" if use_scale else f"{mag:g}"), title)
            for tag, sign, title in SIGN_GROUPS
            for mag in magnitudes
        ]
    else:
        row_specs = [
            (tag, delta, row_label, "")
            for tag, delta, row_label in _grid_rows(magnitudes[0])
        ]
    for tag, delta, row_label, group_title in row_specs:
        run = RunRef(tag=tag, seed=int(args.run_seed), checkpoint=args.checkpoint)
        summary_path = block_scale_summary_path(run) if use_scale else block_delta_summary_path(run)
        if not summary_path.is_file():
            raise SystemExit(f"Missing {summary_path}")
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if use_scale:
            by_block = {
                str(row["block"]): row
                for row in payload.get("conditions", [])
                if abs(float(row.get("scale", 999.0)) - delta) <= 1e-9
            }
        else:
            by_block = _rows_for_delta(run, delta, payload)
        blocks = [b for b in reversed(GRID_ROW_ORDER) if b in by_block]
        if len(blocks) != len(GRID_ROW_ORDER):
            missing = [b for b in GRID_ROW_ORDER if b not in by_block]
            raise SystemExit(f"{tag} value={delta:g} missing blocks: {missing}")

        def values(metric: str, by_block: dict = by_block, blocks: list[str] = blocks) -> list[float]:
            return [float(by_block[b].get(metric, float("nan"))) for b in blocks]

        collected.append(
            {
                "label": row_label,
                "group": group_title,
                "blocks": blocks,
                "passed": [bool(by_block[b].get("passes_mse_gate", True)) for b in blocks],
                "load": values("delta_prep_mean_h2_load"),
                "adj": values("delta_prep_mean_delta_adj_r2"),
                "rates": _population_rate_deltas(run, blocks, by_block, delta),
            }
        )

    if use_scale:
        if args.out is None:
            if args.checkpoint == "mse":
                args.out = (
                    EXPERIMENT_DIR
                    / f"block_delta_h2_cue_pca_seed{int(args.run_seed):04d}_pm0p0025_0p005_0p0075_grid.svg"
                )
            else:
                args.out = (
                    EXPERIMENT_DIR
                    / f"block_scale_h2_cue_pca_seed{int(args.run_seed):04d}_{args.checkpoint}_pm1_3_5_grid.svg"
                )
        pct = ", ".join(f"±{mag * 100:g}%" for mag in magnitudes)
        ckpt = "" if args.checkpoint == "mse" else f"  {args.checkpoint} checkpoint"
        _draw_sign_grid(
            args,
            collected,
            magnitudes,
            fs,
            fig_w,
            write_png=False,
            suptitle=f"seed {int(args.run_seed)}  {pct} of block J{ckpt}  (gray=MSE fail)",
        )
        return

    if len(magnitudes) > 1:
        _draw_sign_grid(args, collected, magnitudes, fs, fig_w)
        return

    n_rows = len(collected)
    fig_h = 1.85 * n_rows + 0.55
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(fig_w, fig_h),
        sharey="row",
        sharex="col",
        squeeze=False,
    )
    xlabels = (
        r"$\Delta$ mean H2 load",
        r"$\Delta$ mean $\Delta$adj$R^2$ (H2)",
        r"$\Delta$ prep mean rate",
    )
    load_lim = _finite_limits([row["load"] for row in collected])
    adj_lim = _finite_limits([row["adj"] for row in collected])
    rate_vals = [
        v
        for row in collected
        for name, _lab in POP_RATE_ORDER
        for v in row["rates"][name]
    ]
    rate_lim = _finite_limits([rate_vals])
    y = np.arange(len(collected[0]["blocks"]))
    n_pop = len(POP_RATE_ORDER)
    height = 0.72 / n_pop
    offsets = (np.arange(n_pop) - (n_pop - 1) / 2.0) * height
    for i, row in enumerate(collected):
        panels = (row["load"], row["adj"])
        limits = (load_lim, adj_lim)
        increased = [np.isfinite(v) and v > 0.0 for v in row["adj"]]
        for j, (vals, xlim) in enumerate(zip(panels, limits)):
            ax = axes[i, j]
            colors = [PASS_COLOR if up else FAIL_COLOR for up in increased]
            ax.barh(y, vals, color=colors, height=0.65, edgecolor="none")
            ax.axvline(0.0, color="0.35", lw=0.6)
            ax.set_xlim(*xlim)
            ax.tick_params(axis="x", labelsize=fs)
            if i == n_rows - 1:
                ax.set_xlabel(xlabels[j], fontsize=fs)
        ax = axes[i, 2]
        for offset, (name, label) in zip(offsets, POP_RATE_ORDER):
            rate_colors = [
                POP_RATE_COLORS[name] if up else FAIL_COLOR for up in increased
            ]
            ax.barh(
                y + offset,
                row["rates"][name],
                height=height * 0.92,
                color=rate_colors,
                edgecolor="none",
                label=label if i == 0 else None,
            )
        ax.axvline(0.0, color="0.35", lw=0.6)
        ax.set_xlim(*rate_lim)
        ax.tick_params(axis="x", labelsize=fs)
        if i == n_rows - 1:
            ax.set_xlabel(xlabels[2], fontsize=fs)
        labels = [BLOCK_LABELS.get(b, b) for b in row["blocks"]]
        axes[i, 0].set_yticks(y)
        axes[i, 0].set_yticklabels(labels, fontsize=fs)
        axes[i, 0].set_ylabel(row["label"], fontsize=fs)

    handles, legend_labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        fontsize=fs,
        loc="center left",
        bbox_to_anchor=(0.90, 0.5),
    )
    mag_text = ", ".join(f"±{mag:g}" for mag in magnitudes)
    fig.suptitle(
        f"seed {int(args.run_seed)}  ΔJ={mag_text} on one block  (blue=Δadj R² increased)",
        fontsize=fs,
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.90, 0.96))
    slug = "_".join(f"{mag:.3g}".replace(".", "p") for mag in magnitudes)
    out = (
        args.out
        if args.out is not None
        else EXPERIMENT_DIR / f"block_delta_h2_cue_pca_seed{int(args.run_seed):04d}_pm{slug}_grid.svg"
    )
    save_figure(fig, out, bbox_inches=None)
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=160)
    print(f"Wrote {png}")
    print(f"figsize={fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in, fontsize={fs:g}")


DOSE_DELTAS: tuple[float, ...] = (
    -0.01,
    -0.0075,
    -0.005,
    -0.0025,
    0.0,
    0.0025,
    0.005,
    0.0075,
    0.01,
)
BLOCK_LINE_COLORS: dict[str, str] = {
    "e_to_e": "#b2182b",
    "e_to_pv": "#ef8a62",
    "e_to_som": "#fddbc7",
    "pv_to_e": "#67a9cf",
    "pv_to_pv": "#2166ac",
    "pv_to_som": "#4d9221",
    "som_to_e": "#7f3b08",
    "som_to_pv": "#542788",
}
DOSE_PANELS: tuple[tuple[str, str], ...] = (
    ("velocity_cue_ei_short_until_go", "Cue"),
    ("velocity_pca_ei_short_until_go", "PCA"),
)


def _dose_tick_label(delta: float) -> str:
    if abs(delta) < 1e-12:
        return "0"
    text = f"{abs(delta):.4f}".rstrip("0").rstrip(".")
    sign = "−" if delta < 0 else "+"
    return f"{sign}{text}"


def _plot_adjr2_dose(args: argparse.Namespace) -> None:
    """Mean prep ΔadjR² versus ΔJ. One line per Dale block. x includes 0."""
    fs = float(FIGURE_FONTSIZE if args.fontsize is None else args.fontsize)
    fig_w = float(args.figwidth) if args.figwidth is not None else 7.06
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, 3.8), sharey=True, squeeze=False)
    handles = []
    labels: list[str] = []
    for ax, (tag, title) in zip(axes[0], DOSE_PANELS):
        run = RunRef(tag=tag, seed=int(args.run_seed), checkpoint=args.checkpoint)
        payload = json.loads(block_delta_summary_path(run).read_text(encoding="utf-8"))
        baseline = float(payload["baseline"]["prep_mean_delta_adj_r2"])
        by_delta: dict[float, dict[str, dict]] = {}
        for row in payload["conditions"]:
            key = float(row["delta_j"])
            if not any(abs(key - d) < 1e-9 for d in DOSE_DELTAS):
                continue
            by_delta.setdefault(key, {})[str(row["block"])] = row
        for block in BLOCK_NAMES:
            ys: list[float] = []
            fail_x: list[float] = []
            fail_y: list[float] = []
            for delta in DOSE_DELTAS:
                if abs(delta) < 1e-12:
                    ys.append(baseline)
                    continue
                row = by_delta.get(delta, {}).get(block)
                if row is None:
                    ys.append(float("nan"))
                    continue
                value = float(row["prep_mean_delta_adj_r2"])
                ys.append(value)
                if not bool(row.get("passes_mse_gate", True)):
                    fail_x.append(delta)
                    fail_y.append(value)
            color = BLOCK_LINE_COLORS[block]
            (line,) = ax.plot(
                DOSE_DELTAS,
                ys,
                color=color,
                marker="o",
                ms=3.5,
                lw=1.1,
                label=BLOCK_LABELS[block],
            )
            if fail_x:
                ax.plot(
                    fail_x,
                    fail_y,
                    linestyle="none",
                    marker="o",
                    ms=3.5,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=1.0,
                    zorder=3,
                )
            if ax is axes[0, 0]:
                handles.append(line)
                labels.append(BLOCK_LABELS[block])
        ax.axvline(0.0, color="0.75", lw=0.6, zorder=0)
        ax.set_xticks(list(DOSE_DELTAS))
        ax.set_xticklabels([_dose_tick_label(d) for d in DOSE_DELTAS], fontsize=fs, rotation=40, ha="right")
        ax.tick_params(axis="y", labelsize=fs)
        ax.set_xlabel(r"$\Delta J$", fontsize=fs)
        ax.set_title(title, fontsize=fs)
    axes[0, 0].set_ylabel(r"mean $\Delta$adj$R^2$ (H2)", fontsize=fs)
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=fs,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle(f"seed {int(args.run_seed)}", fontsize=fs)
    fig.tight_layout(rect=(0.0, 0.18, 1.0, 0.94))
    out = (
        args.out
        if args.out is not None
        else EXPERIMENT_DIR / f"block_delta_h2_cue_pca_seed{int(args.run_seed):04d}_adjr2_vs_dj.svg"
    )
    save_figure(fig, out, bbox_inches=None)
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=160)
    print(f"Wrote {png}")
    print(f"figsize={fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in, fontsize={fs:g}")


MODEL_COLORS: dict[str, str] = {
    "Cue": "#542788",
    "PCA": "#b35806",
}
FR_PCA_TAGS: tuple[tuple[str, str], ...] = (
    ("velocity_cue_ei_short_until_go", "Cue"),
    ("velocity_pca_ei_short_until_go", "PCA"),
)


def _model_label(tag: str) -> str:
    for full, label in FR_PCA_TAGS:
        if tag == full:
            return label
    return tag


def _collect_fr_points(run: RunRef) -> list[dict]:
    """One row per block and ΔJ: prep Δ rate (E, PV, SOM) and Δ mean ΔadjR²."""
    summary_path = block_delta_summary_path(run)
    if not summary_path.is_file():
        raise SystemExit(f"Missing {summary_path}")
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    dataset = _dataset_for(run)
    masks = _population_masks(_checkpoint_population(run))
    go = np.asarray(dataset.go_indices, dtype=np.int32)
    window = (float(PREP_WINDOW_S[0]), float(PREP_WINDOW_S[1]))
    rollout_name = (
        f"{run.tag}_rollout.npz"
        if run.checkpoint == "mse"
        else f"{run.tag}_rollout_{run.checkpoint}.npz"
    )
    baseline_path = seed_run_dir(run.tag, run.seed) / rollout_name
    with np.load(baseline_path) as base:
        base_rates = _prep_population_mean_rate(
            np.asarray(base["rates"]), go, masks, dt=DT, window=window
        )
    points: list[dict] = []
    for row in payload.get("conditions", []):
        path = Path(str(row.get("rollout_path", "")))
        if not path.is_file():
            path = block_delta_rollout_path(run, str(row["block"]), float(row["delta_j"]))
        if not path.is_file():
            continue
        with np.load(path) as rollout:
            rates = _prep_population_mean_rate(
                np.asarray(rollout["rates"]), go, masks, dt=DT, window=window
            )
        adj = float(row.get("delta_prep_mean_delta_adj_r2", float("nan")))
        vec = [float(rates[name] - base_rates[name]) for name, _label in POP_RATE_ORDER]
        if not np.isfinite(adj) or not np.all(np.isfinite(vec)):
            continue
        points.append(
            {
                "model": _model_label(run.tag),
                "block": str(row["block"]),
                "delta_j": float(row["delta_j"]),
                "adj": adj,
                "rates": vec,
                "passed": bool(row.get("passes_mse_gate", True)),
            }
        )
    return points


def _plot_fr_pca(args: argparse.Namespace) -> None:
    """PC1 of (Δr_E, Δr_PV, Δr_SOM) versus Δ mean ΔadjR². All blocks and ΔJ."""
    fs = float(FIGURE_FONTSIZE if args.fontsize is None else args.fontsize)
    points: list[dict] = []
    for tag, _label in FR_PCA_TAGS:
        run = RunRef(tag=tag, seed=int(args.run_seed), checkpoint=args.checkpoint)
        points.extend(_collect_fr_points(run))
    if len(points) < 3:
        raise SystemExit(f"Need at least 3 points for PCA, got {len(points)}")

    x = np.asarray([p["rates"] for p in points], dtype=np.float64)
    y = np.asarray([p["adj"] for p in points], dtype=np.float64)
    centered = x - x.mean(axis=0)
    _u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    scores = centered @ vt[0]
    loadings = vt[0].copy()
    if float(np.corrcoef(scores, y)[0, 1]) < 0.0:
        scores = -scores
        loadings = -loadings
    var_exp = float(singular[0] ** 2 / np.sum(singular ** 2))
    corr = float(np.corrcoef(scores, y)[0, 1])
    passed = np.asarray([p["passed"] for p in points], dtype=bool)
    corr_pass = float("nan")
    if int(passed.sum()) >= 3 and np.std(scores[passed]) > 0.0 and np.std(y[passed]) > 0.0:
        corr_pass = float(np.corrcoef(scores[passed], y[passed])[0, 1])

    fig_w = float(args.figwidth) if args.figwidth is not None else 7.06
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, 3.3), gridspec_kw={"width_ratios": [1.45, 0.7]})
    ax = axes[0]
    for model in ("Cue", "PCA"):
        sel = np.asarray([p["model"] == model for p in points])
        ok = sel & passed
        bad = sel & ~passed
        ax.scatter(
            scores[ok],
            y[ok],
            s=28,
            color=MODEL_COLORS[model],
            edgecolors="none",
            label=model,
            zorder=3,
        )
        ax.scatter(
            scores[bad],
            y[bad],
            s=28,
            facecolors="none",
            edgecolors=MODEL_COLORS[model],
            linewidths=0.9,
            zorder=2,
        )
    ax.axhline(0.0, color="0.75", lw=0.6, zorder=0)
    ax.axvline(0.0, color="0.75", lw=0.6, zorder=0)
    ax.set_xlabel(rf"PC1 of $\Delta$ prep rate  ({100 * var_exp:.0f}% variance)", fontsize=fs)
    ax.set_ylabel(r"$\Delta$ mean $\Delta$adj$R^2$ (H2)", fontsize=fs)
    ax.tick_params(labelsize=fs)
    ax.legend(frameon=False, fontsize=fs, loc="best")

    ax = axes[1]
    labels = [label for _name, label in POP_RATE_ORDER]
    ypos = np.arange(len(labels))
    colors = [POP_RATE_COLORS[name] for name, _label in POP_RATE_ORDER]
    ax.barh(ypos, loadings, color=colors, height=0.65, edgecolor="none")
    ax.axvline(0.0, color="0.35", lw=0.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel("PC1 loading", fontsize=fs)
    ax.tick_params(axis="x", labelsize=fs)
    fig.suptitle(
        f"seed {int(args.run_seed)}  all blocks, all ΔJ  "
        f"(filled=MSE pass, open=fail)  r={corr:+.2f}",
        fontsize=fs,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out = (
        args.out
        if args.out is not None
        else EXPERIMENT_DIR / f"block_delta_h2_cue_pca_seed{int(args.run_seed):04d}_fr_pca_vs_adjr2.svg"
    )
    save_figure(fig, out, bbox_inches=None)
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=160)
    print(f"Wrote {png}")
    print(f"n={len(points)}  MSE pass={int(passed.sum())}  fail={int((~passed).sum())}")
    print(f"PC1 variance={var_exp:.3f}  r(PC1, ΔadjR²)={corr:+.3f}  r on MSE pass={corr_pass:+.3f}")
    print(
        "PC1 loadings  "
        + "  ".join(
            f"{label} {weight:+.3f}" for (_name, label), weight in zip(POP_RATE_ORDER, loadings)
        )
    )
    deltas = sorted({float(p["delta_j"]) for p in points})
    print("ΔJ values: " + ", ".join(f"{d:+g}" for d in deltas))
    print(f"figsize={fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in, fontsize={fs:g}")


def pathway_box_series(
    *,
    run_seed: int,
    checkpoint: str,
    magnitudes: list[float] | None,
) -> dict:
    """Δ mean H2 load (%) for each Dale pathway, sign, and network."""
    if magnitudes is None:
        magnitudes = [0.01, 0.02, 0.03, 0.04, 0.05]
    tags: list[str] = []
    for tag, _sign, _title in SIGN_GROUPS:
        if tag not in tags:
            tags.append(tag)
    pathway_order = list(GRID_ROW_ORDER)
    pathway_order.insert(pathway_order.index("som_to_pv") + 1, "som_to_som")

    metric_key = "delta_prep_mean_h2_load"
    sign_order = (-1.0, 1.0)
    sign_colors = {-1.0: "#2166ac", 1.0: "#b2182b"}
    net_order = ("cue", "pca")
    sign_offset = {-1.0: -0.22, 1.0: 0.22}
    net_shift = {"cue": -0.09, "pca": 0.09}
    by_load: dict[str, dict[float, list[list[float]]]] = {
        net: {sign: [[] for _ in pathway_order] for sign in sign_order} for net in net_order
    }
    baselines: dict[str, float] = {}
    for tag in tags:
        run = RunRef(tag=tag, seed=int(run_seed), checkpoint=checkpoint)
        summary_path = block_scale_summary_path(run)
        if not summary_path.is_file():
            raise SystemExit(f"Missing {summary_path}")
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        net = "cue" if "_cue_" in tag else "pca"
        baseline = float(payload["baseline"]["prep_mean_h2_load"])
        if baseline == 0.0:
            raise SystemExit(f"Baseline mean H2 load is 0 for {tag}")
        baselines[net] = baseline
        for row in payload.get("conditions", []):
            signed = float(row.get("scale", 999.0))
            scale = abs(signed)
            if signed == 0.0 or not any(abs(scale - mag) <= 1e-9 for mag in magnitudes):
                continue
            block = str(row.get("block", ""))
            if block not in pathway_order:
                continue
            index = pathway_order.index(block)
            sign = -1.0 if signed < 0.0 else 1.0
            delta = float(row.get(metric_key, float("nan")))
            by_load[net][sign][index].append(100.0 * delta / baselines[net])

    for net in net_order:
        for sign in sign_order:
            for block, vals in zip(pathway_order, by_load[net][sign]):
                finite = [v for v in vals if np.isfinite(v)]
                if not finite:
                    raise SystemExit(f"No finite {metric_key} rows for {net} {block} sign={sign:g}")

    pop_letter = {"e": "E", "som": "S", "pv": "D"}
    labels = [
        f"{pop_letter[src]}→{pop_letter[tgt]}"
        for src, tgt in (block.split("_to_") for block in pathway_order)
    ]
    return {
        "pathway_order": pathway_order,
        "labels": labels,
        "by_load": by_load,
        "sign_order": sign_order,
        "sign_colors": sign_colors,
        "net_order": net_order,
        "sign_offset": sign_offset,
        "net_shift": net_shift,
    }


def pathway_box_legend_handles(series: dict) -> list[Patch]:
    sign_colors = series["sign_colors"]
    return [
        Patch(facecolor=sign_colors[-1.0], edgecolor="0.15", alpha=0.85, label="−"),
        Patch(facecolor=sign_colors[1.0], edgecolor="0.15", alpha=0.85, label="+"),
        Patch(facecolor="0.75", edgecolor="0.15", alpha=0.85, hatch="///", label="Cue"),
        Patch(facecolor="none", edgecolor="0.35", label="PCA"),
    ]


def draw_pathway_box(ax: plt.Axes, series: dict, *, fs: float) -> None:
    """Draw the pathway box plot on ``ax``. The caller places the legend."""
    pathway_order = series["pathway_order"]
    by_load = series["by_load"]
    rng = np.random.default_rng(0)
    positions = np.arange(len(pathway_order), dtype=np.float64)
    for sign in series["sign_order"]:
        color = series["sign_colors"][sign]
        for net in series["net_order"]:
            drawn_series = [[v for v in vals if np.isfinite(v)] for vals in by_load[net][sign]]
            is_cue = net == "cue"
            pos = positions + series["sign_offset"][sign] + series["net_shift"][net]
            drawn = ax.boxplot(
                drawn_series,
                positions=pos,
                widths=0.15,
                showfliers=False,
                patch_artist=True,
                medianprops={"color": "0.15", "linewidth": 1.0},
                boxprops={
                    "facecolor": color if is_cue else "none",
                    "edgecolor": "0.15" if is_cue else color,
                    "linewidth": 0.6,
                    "alpha": 0.85 if is_cue else 1.0,
                },
                whiskerprops={"color": "0.15" if is_cue else color, "linewidth": 0.6},
                capprops={"color": "0.15" if is_cue else color, "linewidth": 0.6},
            )
            if is_cue:
                for patch in drawn["boxes"]:
                    patch.set_hatch("///")
            for x, vals in zip(pos, drawn_series):
                jitter = rng.uniform(-0.03, 0.03, size=len(vals))
                ax.scatter(
                    x + jitter,
                    vals,
                    s=8,
                    color=color,
                    linewidths=0,
                    zorder=3,
                    alpha=0.75,
                )
    ax.axhline(0.0, color="0.35", lw=0.6)
    ax.set_yticks([-40.0, -20.0, 0.0, 20.0])
    ax.set_yticklabels(["−40", "−20", "0", "20"])
    ax.set_xticks(positions)
    ax.set_xticklabels(series["labels"], rotation=40, ha="right")
    ax.tick_params(labelsize=fs)
    ax.set_ylabel(r"$\Delta$ mean H2 load (%)", fontsize=fs)


def _plot_pathway_box(args: argparse.Namespace) -> None:
    """One Δ mean H2 load box plot. Cue is hatched. PCA is hollow. Sign is color."""
    fs = float(8.0 if args.fontsize is None else args.fontsize)
    scales = getattr(args, "grid_scales", None)
    magnitudes: list[float] | None
    if scales:
        magnitudes = []
        for raw in scales:
            mag = abs(float(raw))
            if not any(abs(mag - prev) < 1e-12 for prev in magnitudes):
                magnitudes.append(mag)
    else:
        magnitudes = None
    series = pathway_box_series(
        run_seed=int(args.run_seed),
        checkpoint=args.checkpoint,
        magnitudes=magnitudes,
    )
    fig_w = float(args.figwidth) if args.figwidth is not None else 200.0 / 72.0
    fig, ax = plt.subplots(figsize=(fig_w, 125.0 / 72.0))
    draw_pathway_box(ax, series, fs=fs)
    fig.legend(
        handles=pathway_box_legend_handles(series),
        frameon=False,
        fontsize=fs,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=1,
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 1.0))
    if args.out is None:
        if args.checkpoint == "mse":
            args.out = (
                EXPERIMENT_DIR
                / "pathway_box.svg"
            )
        else:
            args.out = (
                EXPERIMENT_DIR
                / f"block_scale_h2_cue_pca_seed{int(args.run_seed):04d}_{args.checkpoint}_pm1_3_5_pathway_box.svg"
            )
    save_figure(fig, args.out, bbox_inches=None)
    print(f"figsize={fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in, fontsize={fs:g}")
    by_load = series["by_load"]
    for net in series["net_order"]:
        for block_i, block in enumerate(series["pathway_order"]):
            counts = [
                sum(np.isfinite(by_load[net][sign][block_i])) for sign in series["sign_order"]
            ]
            print(f"  {net:>3}  {block:>12}  n−={counts[0]}  n+={counts[1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--run-seed", type=int, default=44)
    parser.add_argument(
        "--grid-pm005",
        action="store_true",
        help="4 rows: cue and PCA EI at ±ΔJ. Magnitude is --grid-delta (default 0.005).",
    )
    parser.add_argument("--grid-delta", type=float, default=0.005, help="|ΔJ| for --grid-pm005")
    parser.add_argument(
        "--grid-deltas",
        type=float,
        nargs="+",
        default=None,
        help="Several |ΔJ| values. Each value adds cue and PCA rows at both signs.",
    )
    parser.add_argument(
        "--grid-scales",
        type=float,
        nargs="+",
        default=None,
        help="Signed fractions of block J, plotted as a 2×2 percent grid. SVG only.",
    )
    parser.add_argument(
        "--pathway-box",
        action="store_true",
        help="One Δ mean H2 load box plot. Cue is hatched. PCA is hollow. Sign is color.",
    )
    parser.add_argument(
        "--adjr2-dose",
        action="store_true",
        help="Lines of mean ΔadjR² versus ΔJ from -0.01 to +0.01 in steps of 0.0025.",
    )
    parser.add_argument(
        "--fr-pca",
        action="store_true",
        help="PC1 of prep Δ rate (E, PV, SOM) versus Δ mean ΔadjR². Pools cue and PCA, all blocks, all ΔJ.",
    )
    parser.add_argument("--checkpoint", default="mse")
    parser.add_argument("--delta", type=float, default=None, help="Use summary delta_j if omitted")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--include-failed-gate", action="store_true")
    parser.add_argument(
        "--color-by",
        choices=("sign", "gate"),
        default="sign",
        help="Bar color: sign of the value, or MSE gate (blue=pass, gray=fail).",
    )
    parser.add_argument(
        "--fr",
        action="store_true",
        help="Add a panel of prep-window Δ mean rate for E, PV, and SOM.",
    )
    parser.add_argument("--figwidth", type=float, default=None, help="Figure width in inches")
    parser.add_argument("--fontsize", type=float, default=None, help="Font size in points")
    parser.add_argument(
        "--metric",
        choices=("both", "load", "adj_r2"),
        default="both",
        help="Plot prep ΔH2 load, Δ mean ΔadjR² (H2), or both (default).",
    )
    args = parser.parse_args()
    if args.pathway_box:
        _plot_pathway_box(args)
        return
    if args.grid_scales:
        _plot_pm005_grid(args)
        return
    if args.grid_pm005:
        _plot_pm005_grid(args)
        return
    if args.adjr2_dose:
        _plot_adjr2_dose(args)
        return
    if args.fr_pca:
        _plot_fr_pca(args)
        return
    if args.tag is None:
        raise SystemExit("--tag is required unless --grid-pm005, --adjr2-dose, or --fr-pca is set")

    run = RunRef(tag=args.tag, seed=args.run_seed, checkpoint=args.checkpoint)
    summary_path = block_delta_summary_path(run)
    payload: dict = {}
    if summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    delta = float(args.delta if args.delta is not None else payload.get("delta_j", 0.01))
    by_block = _rows_for_delta(run, delta, payload)

    blocks = [b for b in BLOCK_NAMES if b in by_block]
    if not blocks:
        raise SystemExit(f"No conditions in {summary_path}")

    def values(metric: str) -> list[float]:
        out: list[float] = []
        for b in blocks:
            row = by_block[b]
            if not args.include_failed_gate and not row.get("passes_mse_gate", True):
                out.append(float("nan"))
            else:
                out.append(float(row.get(metric, float("nan"))))
        return out

    metric_specs: list[tuple[str, str, list[float]]] = []
    if args.metric in ("both", "load"):
        metric_specs.append(
            ("delta_prep_mean_h2_load", r"$\Delta$ mean H2 load", values("delta_prep_mean_h2_load"))
        )
    if args.metric in ("both", "adj_r2"):
        metric_specs.append(
            (
                "delta_prep_mean_delta_adj_r2",
                r"$\Delta$ mean $\Delta$adj$R^2$ (H2)",
                values("delta_prep_mean_delta_adj_r2"),
            )
        )

    labels = [BLOCK_LABELS.get(b, b) for b in blocks]
    y = np.arange(len(blocks))
    passed = [bool(by_block[b].get("passes_mse_gate", True)) for b in blocks]
    if args.fr:
        metric_specs.append(("delta_prep_pop_rate", r"$\Delta$ prep mean rate", []))
    ncols = len(metric_specs)
    fs = float(FIGURE_FONTSIZE if args.fontsize is None else args.fontsize)
    fig_w = float(args.figwidth) if args.figwidth is not None else (5.2 * ncols if ncols > 1 else 6.0)
    fig_h = max(2.4, 0.28 * len(blocks) + 0.9) if args.figwidth is not None else max(3.5, 0.42 * len(blocks) + 1.6)
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(fig_w, fig_h),
        sharey=True,
        squeeze=False,
    )
    axes_flat = list(axes.ravel())
    h2_axes = axes_flat[:-1] if args.fr else axes_flat
    for ax, (_key, title, vals) in zip(h2_axes, metric_specs):
        if args.color_by == "gate":
            colors = [PASS_COLOR if ok else FAIL_COLOR for ok in passed]
        else:
            colors = [PASS_COLOR if np.isfinite(v) and v >= 0 else "#b2182b" for v in vals]
        ax.barh(y, vals, color=colors, height=0.65, edgecolor="none")
        ax.axvline(0.0, color="0.35", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=fs)
        ax.set_xlabel(title, fontsize=fs)
        ax.tick_params(axis="x", labelsize=fs)

    if args.fr:
        ax = axes_flat[-1]
        series = _population_rate_deltas(run, blocks, by_block, delta)
        n_pop = len(POP_RATE_ORDER)
        height = 0.72 / n_pop
        offsets = (np.arange(n_pop) - (n_pop - 1) / 2.0) * height
        for offset, (name, label) in zip(offsets, POP_RATE_ORDER):
            vals = series[name]
            if not args.include_failed_gate:
                vals = [v if ok else float("nan") for v, ok in zip(vals, passed)]
            ax.barh(
                y + offset,
                vals,
                height=height * 0.92,
                color=POP_RATE_COLORS[name],
                edgecolor="none",
                label=label,
            )
        ax.axvline(0.0, color="0.35", lw=0.8)
        ax.set_xlabel(r"$\Delta$ prep mean rate", fontsize=fs)
        ax.tick_params(axis="x", labelsize=fs)
        ax.legend(
            frameon=False,
            fontsize=fs,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
        )
        print("Δ prep mean rate (E, PV, SOM):")
        for block, *vals in zip(blocks, *(series[name] for name, _ in POP_RATE_ORDER)):
            e, pv, som = vals
            gate = "pass" if by_block[block].get("passes_mse_gate") else "fail"
            print(f"  {block:>12}  E {e:+.5f}  PV {pv:+.5f}  SOM {som:+.5f}  {gate}")

    if args.color_by == "gate":
        gate_note = "blue=pass MSE gate, gray=fail"
    else:
        gate_note = "MSE-gated" if not args.include_failed_gate else "all rows"
    sign = "+" if delta > 0 else ""
    fig.suptitle(
        f"{run.tag} seed {run.seed}  ΔJ={sign}{delta:g} on one block  ({gate_note})",
        fontsize=fs,
    )
    if args.figwidth is not None and args.fr:
        fig.tight_layout(rect=(0.0, 0.0, 0.90, 0.94))
    else:
        fig.tight_layout()

    if args.out is not None:
        out = args.out
    elif args.metric == "adj_r2":
        base = block_delta_h2_plot_path(run, delta)
        out = base.with_name(base.stem + "_adjr2" + base.suffix)
    elif args.metric == "load":
        base = block_delta_h2_plot_path(run, delta)
        out = base.with_name(base.stem + "_load" + base.suffix)
    else:
        out = block_delta_h2_plot_path(run, delta)
    save_kw = {"bbox_inches": None} if args.figwidth is not None else {}
    save_figure(fig, out, **save_kw)
    if args.fr:
        png = out.with_suffix(".png")
        preview = EXPERIMENT_DIR / "block_delta_h2_preview.png"
        png_kw = {"dpi": 160}
        if args.figwidth is None:
            png_kw["bbox_inches"] = "tight"
        fig.savefig(png, **png_kw)
        fig.savefig(preview, **png_kw)
        print(f"Wrote {png}")
        print(f"Wrote {preview}")
    print(f"Wrote {out}")
    print(f"figsize={fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in, fontsize={fs:g}")


if __name__ == "__main__":
    main()
