#!/usr/bin/env python3
"""Prep-rate scatter for every Dale block: r_mod against r_base, with y = x.

One SVG for the additive |ΔJ| = 0.0075 grid (MSE checkpoint).
One SVG for the CCA ±5% block scale.
Rows are pathways. Columns are Cue +, Cue −, PCA +, PCA −.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator
import numpy as np
import torch

FIG_DIR = Path(__file__).resolve().parent
TUNING_DIR = FIG_DIR.parent / "fig8_dynamics_regime" / "tuning_modulation"
_FIG6_ARCHIVE = FIG_DIR.parent / "fig6_h2_exists" / "archive_scripts"
for _p in (_FIG6_ARCHIVE, TUNING_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
EXPERIMENT_DIR = TUNING_DIR

from common import (  # noqa: E402
    RunRef,
    block_delta_rollout_path,
    block_delta_summary_path,
    block_scale_rollout_path,
    block_scale_summary_path,
)
from drnn.constants import (  # noqa: E402
    DR_CONDITION_IDS,
    DT,
    GO_COMPARE_PRE_S,
    PREP_WINDOW_S,
    seed_run_dir,
)
from drnn.data.data_utils import relative_time_axis  # noqa: E402
from drnn.data.rates import Rates  # noqa: E402
from drnn.data.rnn_dataset import build_trial_dataset_for_tag  # noqa: E402
from drnn.utils import CELLTYPE_COLORS, save_figure  # noqa: E402
from drnn.utils.figure_colors import E_FAMILY, I_COOL  # noqa: E402
from h_plot_block_delta_h2 import (  # noqa: E402
    BLOCK_LABELS,
    FAIL_COLOR,
    GRID_ROW_ORDER,
    _prep_population_mean_rate,
)
from regression import classify_modulation, pooled_ols  # noqa: E402

_GO_CACHE: dict[str, np.ndarray] = {}


def _go_indices(tag: str) -> np.ndarray:
    cached = _GO_CACHE.get(tag)
    if cached is None:
        dataset, _split = build_trial_dataset_for_tag(tag)
        cached = np.asarray(dataset.go_indices, dtype=np.int32)
        _GO_CACHE[tag] = cached
    return cached


def _prep_rates_view(tag: str, rollout_path: Path, window: tuple[float, float]):
    """Go-aligned prep-window rates. Same window as the H2 block fits."""
    with np.load(rollout_path) as rollout:
        cue_rates = np.asarray(rollout["rates"], dtype=np.float64)
        conditions = np.asarray(rollout["conditions"], dtype=int)
    aligner = Rates.__new__(Rates)
    aligner.align = "go"
    aligned, _go = aligner._align_cue_on(cue_rates, _go_indices(tag))
    time_axis = relative_time_axis(aligned.shape[1], window_pre_s=GO_COMPARE_PRE_S, dt_s=DT)
    t_mask = (time_axis >= window[0]) & (time_axis <= window[1])
    if not np.any(t_mask):
        raise ValueError(f"No samples in prep window {window}")
    trial_mean = aligned[:, t_mask, :].mean(axis=1)
    view = type("PrepRates", (), {})()
    view.binned_trials = trial_mean.T[:, :, None]
    view.trial_conditions = conditions
    return view

TAGS = (
    ("Cue", "velocity_cue_ei_short_until_go"),
    ("PCA", "velocity_pca_ei_short_until_go"),
)
POSTSYNAPTIC = {
    "e_to_e": "e",
    "pv_to_e": "e",
    "som_to_e": "e",
    "e_to_pv": "pv",
    "pv_to_pv": "pv",
    "som_to_pv": "pv",
    "e_to_som": "som",
    "pv_to_som": "som",
}
POP_CODE = {"e": 1, "pv": -1, "som": -2}
POP_COLOR = {
    "e": CELLTYPE_COLORS["exc"],
    "pv": CELLTYPE_COLORS["pv"],
    "som": CELLTYPE_COLORS["som"],
}
CLASS_SHORT = {
    "divisive": "divisive",
    "multiplicative": "multiplicative",
    "subtractive": "subtractive",
    "additive": "additive",
    "divisive_subtractive": "divisive+subtractive",
    "mixed_other": "mixed",
}


def _population(tag: str) -> np.ndarray:
    path = seed_run_dir(tag, 44) / f"best_{tag}.pth"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Cannot read unit_population from {path}")
    for key, value in state.items():
        if key.endswith("unit_population"):
            return np.asarray(value, dtype=np.int32).reshape(-1)
    raise KeyError(f"unit_population missing in {path}")


def _condition_rates(tag: str, rollout_path: Path, cache: dict[Path, np.ndarray]) -> np.ndarray:
    cached = cache.get(rollout_path)
    if cached is not None:
        return cached
    view = _prep_rates_view(tag, rollout_path, PREP_WINDOW_S)
    rates = np.asarray(view.binned_trials[:, :, 0], dtype=np.float64)
    conditions = np.asarray(view.trial_conditions)
    rows = []
    for cid in DR_CONDITION_IDS:
        chosen = conditions == int(cid)
        if not np.any(chosen):
            raise ValueError(f"No trials for condition {cid} in {rollout_path}")
        rows.append(rates[:, chosen].mean(axis=1))
    out = np.stack(rows, axis=0)
    cache[rollout_path] = out
    return out


def _gate(summary_path: Path, block: str, field: str, value: float) -> bool:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    for row in payload["conditions"]:
        if row["block"] == block and abs(float(row[field]) - value) < 1e-9:
            return bool(row["passes_mse_gate"])
    raise KeyError(f"{block} {field}={value} missing in {summary_path}")


def _baseline_path(tag: str, checkpoint: str) -> Path:
    folder = seed_run_dir(tag, 44)
    if checkpoint == "mse":
        return folder / f"{tag}_rollout.npz"
    return folder / f"{tag}_rollout_{checkpoint}.npz"


def _draw(spec: dict) -> None:
    cache: dict[Path, np.ndarray] = {}
    populations = {tag: _population(tag) for _label, tag in TAGS}
    blocks = list(GRID_ROW_ORDER)
    columns: list[tuple[str, str, float]] = []
    for net_label, tag in TAGS:
        for sign in (1.0, -1.0):
            columns.append((net_label, tag, sign * spec["magnitude"]))

    fig, axes = plt.subplots(
        len(blocks),
        len(columns),
        figsize=(11.2, 16.8),
        sharex=False,
        sharey=False,
        squeeze=False,
    )
    records: list[str] = []
    for col, (net_label, tag, dose) in enumerate(columns):
        run = RunRef(tag=tag, seed=44, checkpoint=spec["checkpoint"])
        base = _condition_rates(tag, _baseline_path(tag, spec["checkpoint"]), cache)
        pop = populations[tag]
        for row, block in enumerate(blocks):
            ax = axes[row, col]
            path = spec["rollout"](run, block, dose)
            mod = _condition_rates(tag, path, cache)
            x = base.reshape(-1)
            y = mod.reshape(-1)
            for name, code in POP_CODE.items():
                mask = np.tile(pop == code, base.shape[0])
                ax.scatter(
                    x[mask],
                    y[mask],
                    s=4,
                    alpha=0.28,
                    c=POP_COLOR[name],
                    edgecolors="none",
                    rasterized=True,
                )
            ols = pooled_ols(base, mod)
            kind = classify_modulation(ols["slope"], ols["intercept"])
            post_name = POSTSYNAPTIC[block]
            post = pop == POP_CODE[post_name]
            post_ols = pooled_ols(base[:, post], mod[:, post])
            post_kind = classify_modulation(post_ols["slope"], post_ols["intercept"])
            finite = np.isfinite(x) & np.isfinite(y)
            lim = float(max(x[finite].max(), y[finite].max()) * 1.05)
            ax.plot([0, lim], [0, lim], "k--", lw=0.6, alpha=0.45)
            if np.isfinite(ols["slope"]) and np.isfinite(ols["intercept"]):
                xx = np.linspace(0, lim, 40)
                ax.plot(xx, ols["slope"] * xx + ols["intercept"], "r-", lw=0.9)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_aspect("equal", adjustable="box")
            passed = _gate(spec["summary"](run), block, spec["field"], dose)
            gate = "" if passed else "  MSE fail"
            ax.set_title(
                f"{CLASS_SHORT[kind]}  s={ols['slope']:.2f}  b={ols['intercept']:+.3f}\n"
                f"post {CLASS_SHORT[post_kind]}{gate}",
                fontsize=6.5,
                color="0.25" if passed else "0.55",
            )
            if row == len(blocks) - 1:
                ax.set_xlabel(r"$r^{\mathrm{base}}$", fontsize=7)
            if col == 0:
                ax.set_ylabel(f"{BLOCK_LABELS[block]}\n" + r"$r^{\mathrm{mod}}$", fontsize=7)
            ax.tick_params(labelsize=6)
            sign = "+" if dose > 0 else "−"
            records.append(
                f"{spec['name']:8} {net_label:3} {sign}{abs(dose):g} {BLOCK_LABELS[block]:8} "
                f"all={CLASS_SHORT[kind]:22} s={ols['slope']:.3f} b={ols['intercept']:+.4f}  "
                f"post({post_name})={CLASS_SHORT[post_kind]:22} s={post_ols['slope']:.3f} "
                f"b={post_ols['intercept']:+.4f}  gate={'pass' if passed else 'fail'}"
            )
        axes[0, col].annotate(
            f"{net_label} {'+' if dose > 0 else '−'}",
            xy=(0.5, 1.38),
            xycoords="axes fraction",
            ha="center",
            fontsize=9,
        )

    fig.suptitle(spec["title"], fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save_figure(fig, spec["out"])
    plt.close(fig)
    print("\n".join(records))


# Doses shared by the firing-rate and delta-H2 panels. Matches the ±1–5% H2 boxes.
PAIR_SCALES: tuple[float, ...] = (-0.05, -0.04, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03, 0.04, 0.05)
# Extra doses drawn only on the rate-line panel.
RATE_LINE_EXTRA: tuple[float, ...] = (0.08, 0.10, 0.12, 0.15, 0.18, 0.20)
RATE_LINE_SCALES: tuple[float, ...] = tuple(
    sorted({*PAIR_SCALES, *(-s for s in RATE_LINE_EXTRA), *RATE_LINE_EXTRA})
)


CCA_SCALES: tuple[float, ...] = (
    -0.20,
    -0.15,
    -0.10,
    -0.08,
    -0.05,
    -0.03,
    -0.01,
    0.01,
    0.03,
    0.05,
    0.08,
    0.10,
    0.15,
    0.20,
)


def _scale_color(scale: float) -> str:
    negative = {
        -0.01: "#9ecae1",
        -0.02: "#85bcdc",
        -0.03: "#6baed6",
        -0.04: "#579fce",
        -0.05: "#4292c6",
        -0.08: "#2171b5",
        -0.10: "#08519c",
        -0.12: "#084488",
        -0.15: "#08306b",
        -0.18: "#062249",
        -0.20: "#041833",
    }
    positive = {
        0.01: "#fcbba1",
        0.02: "#fca789",
        0.03: "#fc9272",
        0.04: "#fc7e5e",
        0.05: "#fb6a4a",
        0.08: "#ef3b2c",
        0.10: "#cb181d",
        0.12: "#bc141a",
        0.15: "#a50f15",
        0.18: "#800610",
        0.20: "#67000d",
    }
    table = negative if scale < 0 else positive
    return table[min(table, key=lambda key: abs(key - scale))]


def _scale_label(scale: float) -> str:
    sign = "−" if scale < 0 else "+"
    return f"{sign}{abs(scale) * 100:g}%"


def _rate_line_colorbar_sm() -> ScalarMappable:
    """Blue-to-red scale for every rate-line dose, from −20% to +20%."""
    scales = list(RATE_LINE_SCALES)
    colors = [_scale_color(s) for s in scales]
    edges = [scales[0] - 0.5 * (scales[1] - scales[0])]
    for left, right in zip(scales[:-1], scales[1:]):
        edges.append(0.5 * (left + right))
    edges.append(scales[-1] + 0.5 * (scales[-1] - scales[-2]))
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(edges, cmap.N)
    return ScalarMappable(cmap=cmap, norm=norm)


def _cca_scale_colorbar_sm() -> ScalarMappable:
    """Discrete colors at each CCA scale; colorbar spans ±20% block J."""
    scales = list(CCA_SCALES)
    colors = [_scale_color(s) for s in scales]
    edges = [-0.225]
    for left, right in zip(scales[:-1], scales[1:]):
        edges.append(0.5 * (left + right))
    edges.append(0.225)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(edges, cmap.N)
    return ScalarMappable(cmap=cmap, norm=norm)


def _draw_cca_scale_lines() -> None:
    """Two rows (Cue, PCA). Columns are Dale blocks. OLS lines for each scale."""
    cache: dict[Path, np.ndarray] = {}
    blocks = list(GRID_ROW_ORDER)
    spec_rollout = block_scale_rollout_path
    spec_summary = block_scale_summary_path
    n_rows = len(TAGS)
    n_cols = len(blocks)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(7.06, 5.2),
        squeeze=False,
        sharex="row",
        sharey="row",
        gridspec_kw={"wspace": 0.02, "hspace": 0.06},
    )
    for row, (net_label, tag) in enumerate(TAGS):
        run = RunRef(tag=tag, seed=44, checkpoint="cca")
        base = _condition_rates(tag, _baseline_path(tag, "cca"), cache)
        x = base.reshape(-1)
        finite_x = x[np.isfinite(x)]
        lim = float(finite_x.max() * 1.05)
        xx = np.linspace(0, lim, 40)
        summary = spec_summary(run)
        for col, block in enumerate(blocks):
            ax = axes[row, col]
            ax.plot([0, lim], [0, lim], color="0.35", lw=0.5, alpha=0.7, zorder=0)
            for scale in CCA_SCALES:
                mod = _condition_rates(tag, spec_rollout(run, block, scale), cache)
                ols = pooled_ols(base, mod)
                if not np.isfinite(ols["slope"]) or not np.isfinite(ols["intercept"]):
                    continue
                passed = _gate(summary, block, "scale", scale)
                color = _scale_color(scale)
                ax.plot(
                    xx,
                    ols["slope"] * xx + ols["intercept"],
                    color=color,
                    lw=1.0,
                    solid_capstyle="round",
                    zorder=1,
                )
                print(
                    f"CCA {net_label:3} {BLOCK_LABELS[block]:8} {_scale_label(scale):4} "
                    f"s={ols['slope']:.3f} b={ols['intercept']:+.4f} "
                    f"{'pass' if passed else 'fail'}"
                )
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=8)
            if row == 0:
                ax.set_title(BLOCK_LABELS[block], fontsize=8)
            if row == n_rows - 1:
                ax.set_xlabel(r"$r^{\mathrm{base}}$", fontsize=8)
            else:
                ax.tick_params(labelbottom=False)
            if col > 0:
                ax.tick_params(labelleft=False)
    fig.tight_layout(rect=(0.06, 0.02, 0.90, 0.98))
    for row, (net_label, _tag) in enumerate(TAGS):
        pos = axes[row, 0].get_position()
        y = 0.5 * (pos.y0 + pos.y1)
        fig.text(
            pos.x0 - 0.02,
            y,
            net_label,
            ha="right",
            va="center",
            rotation=90,
            fontsize=8,
        )
    grid_bottom = min(axes[r, 0].get_position().y0 for r in range(n_rows))
    grid_top = max(axes[r, 0].get_position().y1 for r in range(n_rows))
    grid_right = max(axes[r, n_cols - 1].get_position().x1 for r in range(n_rows))
    cbar_h = 0.32 * (grid_top - grid_bottom)
    cbar_y = grid_bottom + 0.5 * (grid_top - grid_bottom - cbar_h)
    cbar_ax = fig.add_axes([grid_right + 0.010, cbar_y, 0.008, cbar_h])
    sm = _cca_scale_colorbar_sm()
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.ax.yaxis.set_major_locator(FixedLocator([-0.20, 0.0, 0.20]))
    cbar.ax.set_yticklabels(["−20%", "0", "+20%"], fontsize=7)
    cbar.set_label(r"$\Delta J / J$", fontsize=8, labelpad=1)
    cbar.ax.tick_params(length=1.5, width=0.5, labelsize=7)
    cbar.outline.set_linewidth(0.5)
    save_figure(
        fig,
        EXPERIMENT_DIR / "block_rate_scatter_cue_pca_seed0044_cca_s0p05.svg",
        bbox_inches=None,
    )
    plt.close(fig)


def _summary_row(payload: dict, block: str, scale: float) -> dict:
    for row in payload["conditions"]:
        if row["block"] == block and abs(float(row["scale"]) - scale) < 1e-9:
            return row
    raise KeyError(f"{block} scale={scale} missing in summary")


def _pair_scale_colorbar_sm() -> ScalarMappable:
    """Colors for ±1%, ±3%, ±5% only. Same palette as the full CCA scale lines."""
    scales = list(PAIR_SCALES)
    colors = [_scale_color(s) for s in scales]
    edges = [-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(edges, cmap.N)
    return ScalarMappable(cmap=cmap, norm=norm)


def _frac_box(fig_w: float, fig_h: float, x_in: float, y_in: float, w_in: float, h_in: float):
    return [x_in / fig_w, y_in / fig_h, w_in / fig_w, h_in / fig_h]


def _draw_cca_rate_and_h2() -> None:
    """Cue/PCA rate lines over the same pathway's Δ adj R². Doses are ±1/3/5%."""
    cache: dict[Path, np.ndarray] = {}
    blocks = list(GRID_ROW_ORDER)
    n_rows = len(TAGS)
    n_cols = len(blocks)
    fig_w = 7.06
    fig_h = 4.55
    left_in = 0.62
    right_in = 0.52
    gap_in = 0.045
    box = (fig_w - left_in - right_in - (n_cols - 1) * gap_in) / n_cols
    h2_h = 0.72
    h2_gap = 0.08
    h2_pca_y = 0.46
    h2_cue_y = h2_pca_y + h2_h + h2_gap
    pca_rate_y = h2_cue_y + h2_h + 0.38
    cue_rate_y = pca_rate_y + box + 0.12
    rate_y = (cue_rate_y, pca_rate_y)
    h2_y = (h2_cue_y, h2_pca_y)
    fig = plt.figure(figsize=(fig_w, fig_h))
    axes = np.empty((n_rows, n_cols), dtype=object)
    h2 = np.empty((n_rows, n_cols), dtype=object)
    for col in range(n_cols):
        x_in = left_in + col * (box + gap_in)
        for row in range(n_rows):
            axes[row, col] = fig.add_axes(_frac_box(fig_w, fig_h, x_in, rate_y[row], box, box))
            h2[row, col] = fig.add_axes(_frac_box(fig_w, fig_h, x_in, h2_y[row], box, h2_h))

    payloads: dict[str, dict] = {}
    for row, (net_label, tag) in enumerate(TAGS):
        run = RunRef(tag=tag, seed=44, checkpoint="cca")
        base = _condition_rates(tag, _baseline_path(tag, "cca"), cache)
        x = base.reshape(-1)
        finite_x = x[np.isfinite(x)]
        lim = float(finite_x.max() * 1.05)
        xx = np.linspace(0, lim, 40)
        payloads[tag] = json.loads(block_scale_summary_path(run).read_text(encoding="utf-8"))
        for col, block in enumerate(blocks):
            ax = axes[row, col]
            ax.plot([0, lim], [0, lim], color="0.35", lw=0.5, alpha=0.7, zorder=0)
            for scale in PAIR_SCALES:
                mod = _condition_rates(tag, block_scale_rollout_path(run, block, scale), cache)
                ols = pooled_ols(base, mod)
                if not np.isfinite(ols["slope"]) or not np.isfinite(ols["intercept"]):
                    continue
                passed = bool(_summary_row(payloads[tag], block, scale)["passes_mse_gate"])
                ax.plot(
                    xx,
                    ols["slope"] * xx + ols["intercept"],
                    color=_scale_color(scale) if passed else FAIL_COLOR,
                    lw=1.0,
                    solid_capstyle="round",
                    zorder=2 if passed else 1,
                )
                print(
                    f"pair {net_label:3} {BLOCK_LABELS[block]:8} {_scale_label(scale):4} "
                    f"s={ols['slope']:.3f} b={ols['intercept']:+.4f} "
                    f"{'pass' if passed else 'fail'}"
                )
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.tick_params(labelsize=7, length=2.5, width=0.5)
            if row == 0:
                ax.set_title(BLOCK_LABELS[block], fontsize=8, pad=2)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r"$r^{\mathrm{base}}$", fontsize=7, labelpad=1)
            if col > 0:
                ax.tick_params(labelleft=False)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)

    finite: list[float] = []
    for _net_label, tag in TAGS:
        for block in blocks:
            for scale in PAIR_SCALES:
                adj = float(_summary_row(payloads[tag], block, scale)["delta_prep_mean_delta_adj_r2"])
                if np.isfinite(adj):
                    finite.append(adj)
    span = max(finite) - min(finite) if finite else 1.0
    pad = 0.08 * max(span, 1e-6)
    y_lo = min(0.0, min(finite) if finite else -1.0) - pad
    y_hi = max(0.0, max(finite) if finite else 1.0) + pad
    for row, (net_label, tag) in enumerate(TAGS):
        for col, block in enumerate(blocks):
            ax = h2[row, col]
            ax.axhline(0.0, color="0.35", lw=0.5, zorder=0)
            xs: list[float] = []
            ys: list[float] = []
            colors: list[str] = []
            for scale in PAIR_SCALES:
                record = _summary_row(payloads[tag], block, scale)
                adj = float(record["delta_prep_mean_delta_adj_r2"])
                passed = bool(record["passes_mse_gate"])
                xs.append(scale)
                ys.append(adj)
                colors.append(_scale_color(scale) if passed else FAIL_COLOR)
                print(
                    f"h2   {net_label:3} {BLOCK_LABELS[block]:8} {_scale_label(scale):4} "
                    f"adj={adj:+.5f} {'pass' if passed else 'fail'}"
                )
            ax.scatter(xs, ys, s=14, c=colors, edgecolors="none", zorder=2)
            ax.set_xlim(-0.065, 0.065)
            ax.set_ylim(y_lo, y_hi)
            ax.set_xticks([-0.05, 0.0, 0.05])
            ax.tick_params(labelsize=7, length=2.5, width=0.5)
            ax.tick_params(labelbottom=False)
            if col > 0:
                ax.tick_params(labelleft=False)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
    h2[-1, 0].set_xticklabels(["−5%", "0", "+5%"])
    h2[-1, 0].tick_params(labelbottom=True)
    for row, (net_label, _tag) in enumerate(TAGS):
        for ax_row in (axes, h2):
            pos = ax_row[row, 0].get_position()
            fig.text(
                pos.x0 - 0.012,
                0.5 * (pos.y0 + pos.y1),
                net_label,
                ha="right",
                va="center",
                rotation=90,
                fontsize=8,
            )
    h2_bottom = h2[-1, 0].get_position().y0
    h2_top = h2[0, 0].get_position().y1
    fig.text(
        0.01,
        0.5 * (h2_bottom + h2_top),
        r"$\Delta$ mean $\Delta$adj$R^2$",
        ha="left",
        va="center",
        rotation=90,
        fontsize=8,
    )
    x_left = h2[0, 0].get_position().x0
    x_right = h2[0, -1].get_position().x1
    fig.text(
        0.5 * (x_left + x_right),
        h2_bottom - 0.055,
        r"$\Delta J / J$",
        ha="center",
        va="top",
        fontsize=8,
    )
    rate_bottom = axes[-1, 0].get_position().y0
    rate_top = axes[0, 0].get_position().y1
    cbar_h = 0.42 * (rate_top - rate_bottom)
    cbar_y = rate_bottom + 0.5 * (rate_top - rate_bottom - cbar_h)
    cbar_ax = fig.add_axes([x_right + 0.012, cbar_y, 0.008, cbar_h])
    sm = _pair_scale_colorbar_sm()
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.ax.yaxis.set_major_locator(FixedLocator([-0.05, 0.0, 0.05]))
    cbar.ax.set_yticklabels(["−5%", "0", "+5%"], fontsize=7)
    cbar.set_label(r"$\Delta J / J$", fontsize=8, labelpad=1)
    cbar.ax.tick_params(length=1.5, width=0.5, labelsize=7)
    cbar.outline.set_linewidth(0.5)
    save_figure(
        fig,
        EXPERIMENT_DIR / "block_rate_and_h2_cue_pca_seed0044_cca_pm1_3_5.svg",
        bbox_inches=None,
    )
    plt.close(fig)


_POP_LINES: tuple[tuple[str, str, str], ...] = (
    ("e", "E", E_FAMILY["main"]),
    ("pv", "PV", I_COOL["high_h2"]),
    ("som", "SOM", I_COOL["som"]),
)


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _one_ytick(lim: tuple[float, float]) -> float:
    """One in-range tick with 1 significant figure. The scale is shared."""
    lo, hi = lim
    target = lo if abs(lo) >= abs(hi) else hi
    if target == 0.0:
        return 0.0
    mag = 10.0 ** np.floor(np.log10(abs(target)))
    tick = float(np.sign(target) * mag)
    if tick < lo or tick > hi:
        tick = float(target)
    return tick


def _pop_masks(tag: str) -> dict[str, np.ndarray]:
    pop = _population(tag)
    return {name: pop == code for name, code in POP_CODE.items()}


def _prep_fr(tag: str, rollout_path: Path, masks: dict[str, np.ndarray], cache: dict) -> dict[str, float]:
    cached = cache.get(rollout_path)
    if cached is not None:
        return cached
    with np.load(rollout_path) as rollout:
        rates = np.asarray(rollout["rates"])
    out = _prep_population_mean_rate(
        rates,
        _go_indices(tag),
        masks,
        dt=DT,
        window=(float(PREP_WINDOW_S[0]), float(PREP_WINDOW_S[1])),
    )
    cache[rollout_path] = out
    return out


def _gray_svg_hatch(path: Path) -> None:
    """SVG hatch patterns ignore hatch.color. Keep the box outline black."""
    text = path.read_text()
    old = (
        'style="fill: #000000; stroke: #000000; stroke-width: 1.0; '
        'stroke-linecap: butt; stroke-linejoin: miter"'
    )
    new = (
        'style="fill: none; stroke: #8c8c8c; stroke-width: 0.6; '
        'stroke-linecap: butt; stroke-linejoin: miter"'
    )
    if old not in text:
        raise RuntimeError(f"hatch stroke not found in {path}")
    path.write_text(text.replace(old, new))


def _draw_pathway_rate_fr_h2() -> None:
    """3 by 3 pathways. Rows and columns are E, S, D. Each cell has Cue and PCA squares plus a Δ rate box."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Bitstream Vera Sans"],
            "svg.fonttype": "none",
        }
    )
    pop_order = ("e", "som", "pv")
    blocks = [f"{src}_to_{tgt}" for src in pop_order for tgt in pop_order]
    cell_label = {
        "e": "E",
        "som": "S",
        "pv": "D",
    }
    doses = [0.0, *RATE_LINE_SCALES]
    doses.sort()
    fig_w = 7.06
    n_rows = 3
    n_cols = 3
    side = 0.63
    box_w = side
    box_h = side
    left = 0.28
    right = 0.06
    sq_gap = 0.08
    box_gap = 0.16
    group_w = 3.0 * side + sq_gap + box_gap
    col_gap = (fig_w - left - right - n_cols * group_w) / (n_cols - 1)
    row_h = box_h
    row_gap = 0.32
    bottom = 0.55
    top = 0.42
    fig_h = bottom + n_rows * row_h + (n_rows - 1) * row_gap + top

    cache: dict[Path, np.ndarray] = {}
    fr_cache: dict[Path, dict[str, float]] = {}
    payloads: dict[str, dict] = {}
    masks = {tag: _pop_masks(tag) for _label, tag in TAGS}
    limits: dict[str, float] = {}
    ols: dict[tuple[str, str, float], tuple[float, float, bool]] = {}
    fr: dict[tuple[str, str], dict[str, list[float]]] = {}
    h2: dict[tuple[str, str], tuple[list[float], list[bool]]] = {}
    fr_vals: list[float] = []
    h2_vals: list[float] = []

    for net_label, tag in TAGS:
        run = RunRef(tag=tag, seed=44, checkpoint="mse")
        base_path = _baseline_path(tag, "mse")
        base = _condition_rates(tag, base_path, cache)
        finite_x = base.reshape(-1)
        finite_x = finite_x[np.isfinite(finite_x)]
        limits[tag] = float(finite_x.max() * 1.05)
        payloads[tag] = json.loads(block_scale_summary_path(run).read_text(encoding="utf-8"))
        base_fr = _prep_fr(tag, base_path, masks[tag], fr_cache)
        for block in blocks:
            fr_series = {name: [] for name, _lab, _color in _POP_LINES}
            h2_y: list[float] = []
            h2_ok: list[bool] = []
            for scale in doses:
                if abs(scale) < 1e-12:
                    for name, _lab, _color in _POP_LINES:
                        fr_series[name].append(0.0)
                    h2_y.append(0.0)
                    h2_ok.append(True)
                    continue
                path = block_scale_rollout_path(run, block, scale)
                mod = _condition_rates(tag, path, cache)
                fit = pooled_ols(base, mod)
                on_pair = any(abs(scale - dose) < 1e-12 for dose in PAIR_SCALES)
                if on_pair:
                    record = _summary_row(payloads[tag], block, scale)
                    passed = bool(record["passes_mse_gate"])
                else:
                    record = None
                    passed = True
                ols[(tag, block, scale)] = (float(fit["slope"]), float(fit["intercept"]), passed)
                if not on_pair:
                    continue
                rates = _prep_fr(tag, path, masks[tag], fr_cache)
                for name, _lab, _color in _POP_LINES:
                    fr_series[name].append(float(rates[name]) - float(base_fr[name]))
                h2_y.append(float(record["delta_prep_mean_delta_adj_r2"]))
                h2_ok.append(passed)
            fr[(tag, block)] = fr_series
            h2[(tag, block)] = (h2_y, h2_ok)
            for name in fr_series:
                fr_vals.extend(fr_series[name])
            h2_vals.extend(h2_y)

    fig = plt.figure(figsize=(fig_w, fig_h))
    rate_axes = np.empty((len(blocks), len(TAGS)), dtype=object)
    box_axes = np.empty(len(blocks), dtype=object)
    for i, block in enumerate(blocks):
        row = i // n_cols
        col = i % n_cols
        y_box = fig_h - top - row * (row_h + row_gap) - box_h
        y_sq = y_box + box_h - side
        origin = left + col * (group_w + col_gap)
        cue_x = origin
        pca_x = cue_x + side + sq_gap
        box_x = pca_x + side + box_gap
        rate_axes[i, 0] = fig.add_axes(_frac_box(fig_w, fig_h, cue_x, y_sq, side, side))
        rate_axes[i, 1] = fig.add_axes(_frac_box(fig_w, fig_h, pca_x, y_sq, side, side))
        box_axes[i] = fig.add_axes(_frac_box(fig_w, fig_h, box_x, y_box, box_w, box_h))

    fr_doses = [
        scale
        for scale in doses
        if abs(scale) < 1e-12 or any(abs(scale - dose) < 1e-12 for dose in PAIR_SCALES)
    ]
    box_pops = (
        ("e", "E", E_FAMILY["main"]),
        ("som", "S", I_COOL["som"]),
        ("pv", "D", I_COOL["high_h2"]),
    )
    box_abs: list[float] = []
    for block in blocks:
        for name, _label, _color in box_pops:
            for _net_label, tag in TAGS:
                for dose, value in zip(fr_doses, fr[(tag, block)][name], strict=True):
                    if abs(dose) >= 1e-12 and np.isfinite(value):
                        box_abs.append(abs(float(value)))
    box_lim = float(max(box_abs) * 1.12) if box_abs else 0.05
    group_y = np.array([0.0, 1.05])
    pop_offsets = np.array([0.30, 0.0, -0.30])
    net_shift = {"Cue": 0.075, "PCA": -0.075}
    sign_order = (-1.0, 1.0)
    rng = np.random.default_rng(0)
    xx_cache: dict[str, np.ndarray] = {
        tag: np.linspace(0.0, limits[tag], 40) for _label, tag in TAGS
    }
    for i, block in enumerate(blocks):
        row = i // n_cols
        col = i % n_cols
        for j, (net_label, tag) in enumerate(TAGS):
            ax = rate_axes[i, j]
            lim = limits[tag]
            xx = xx_cache[tag]
            ax.plot([0, lim], [0, lim], color="0.35", lw=0.5, alpha=0.7, zorder=0)
            for scale in RATE_LINE_SCALES:
                slope, intercept, _passed = ols[(tag, block, scale)]
                if not np.isfinite(slope) or not np.isfinite(intercept):
                    continue
                ax.plot(
                    xx,
                    slope * xx + intercept,
                    color=_scale_color(scale),
                    lw=0.9,
                    solid_capstyle="round",
                    zorder=2,
                )
            ax.set_xlim(0, max(lim, 1.0))
            ax.set_ylim(0, max(lim, 1.0))
            ax.xaxis.set_major_locator(FixedLocator([0.0, 1.0]))
            ax.yaxis.set_major_locator(FixedLocator([0.0, 1.0]))
            ax.tick_params(labelsize=8, length=2, width=0.5)
            _despine(ax)
            if row == 0:
                ax.set_title(net_label, fontsize=8, pad=2)
            if row < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r"$r^{\mathrm{base}}$", fontsize=8, labelpad=1)
            if j == 1 or col != 0:
                ax.tick_params(labelleft=False)
        cue_pos = rate_axes[i, 0].get_position()
        box_pos = box_axes[i].get_position()
        lift = 0.18 if row == 0 else 0.03
        src, tgt = block.split("_to_")
        fig.text(
            0.5 * (cue_pos.x0 + box_pos.x1),
            cue_pos.y1 + lift / fig_h,
            f"{cell_label[src]}→{cell_label[tgt]}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

        ax = box_axes[i]
        ax.axvline(0.0, color="0.35", lw=0.6, zorder=0)
        for pop_i, (name, _pop_label, color) in enumerate(box_pops):
            for net_label, tag in TAGS:
                series: list[list[float]] = []
                paired = list(zip(fr_doses, fr[(tag, block)][name], strict=True))
                for sign in sign_order:
                    vals = [
                        float(value)
                        for dose, value in paired
                        if abs(dose) >= 1e-12 and np.sign(dose) == sign and np.isfinite(value)
                    ]
                    if not vals:
                        raise SystemExit(f"No finite Δ rate for {block} {name} {net_label} sign={sign:g}")
                    series.append(vals)
                pos = group_y + pop_offsets[pop_i] + net_shift[net_label]
                is_cue = net_label == "Cue"
                drawn = ax.boxplot(
                    series,
                    positions=pos,
                    widths=0.11,
                    orientation="horizontal",
                    showfliers=False,
                    patch_artist=True,
                    medianprops={"color": "0.15", "linewidth": 0.5},
                    boxprops={
                        "facecolor": "white",
                        "edgecolor": "k",
                        "linewidth": 0.5,
                        "alpha": 1.0,
                    },
                    whiskerprops={"color": "k", "linewidth": 0.5},
                    capprops={"color": "k", "linewidth": 0.5},
                )
                if is_cue:
                    for patch in drawn["boxes"]:
                        patch.set_hatch("///")
                for y, vals in zip(pos, series):
                    jitter = rng.uniform(-0.012, 0.012, size=len(vals))
                    ax.scatter(vals, y + jitter, s=4, color=color, linewidths=0, zorder=3, alpha=0.75)
        ax.set_xlim(-max(box_lim, 0.025), max(box_lim, 0.025))
        ax.set_ylim(-0.50, 1.55)
        ax.set_xticks([-0.02, 0.02])
        ax.set_xticklabels(["−0.02", "+0.02"], fontsize=8)
        ax.set_yticks(group_y)
        ax.set_yticklabels(["−", "+"], fontsize=8)
        ax.tick_params(axis="x", labelsize=8, length=2, width=0.5)
        _despine(ax)
        if row < n_rows - 1:
            ax.tick_params(labelbottom=False)
        elif col == 1:
            ax.set_xlabel(r"$\Delta$ prep mean rate", fontsize=8)

    rate_axes[0, 0].set_ylabel(r"$r^{\mathrm{mod}}$", fontsize=8)
    handles = [
        Patch(facecolor=color, edgecolor="0.15", alpha=0.85, label=label)
        for _name, label, color in box_pops
    ]
    handles.append(Patch(facecolor="white", edgecolor="k", hatch="///", label="Cue"))
    handles.append(Patch(facecolor="white", edgecolor="k", label="PCA"))
    content_left = rate_axes[0, 0].get_position().x0
    content_right = box_axes[n_cols - 1].get_position().x1
    fig.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        loc="lower left",
        ncol=5,
        bbox_to_anchor=(content_left, 0.004),
    )
    cbar_ax = fig.add_axes([content_right - 0.22, 0.018, 0.20, 0.012])
    sm = _rate_line_colorbar_sm()
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.ax.xaxis.set_major_locator(FixedLocator([-0.20, 0.0, 0.20]))
    cbar.ax.set_xticklabels(["−20%", "0", "+20%"], fontsize=8)
    cbar.set_label(r"$\Delta J / J$", fontsize=8, labelpad=1)
    cbar.ax.tick_params(length=1.5, width=0.5, labelsize=8)
    cbar.outline.set_linewidth(0.5)
    out = FIG_DIR / "pathway_rate.svg"
    with plt.rc_context({"hatch.color": "0.55", "hatch.linewidth": 0.6}):
        save_figure(fig, out, bbox_inches=None)
    _gray_svg_hatch(out)
    plt.close(fig)


def main() -> None:
    _draw(
        {
            "name": "additive",
            "checkpoint": "mse",
            "magnitude": 0.0075,
            "field": "delta_j",
            "rollout": block_delta_rollout_path,
            "summary": block_delta_summary_path,
            "title": "seed 44  additive ΔJ = ±0.0075  MSE checkpoint  prep rate  (red=OLS, dashed=y=x)",
            "out": EXPERIMENT_DIR / "block_rate_scatter_cue_pca_seed0044_additive_d0p0075.svg",
        }
    )
    _draw_cca_scale_lines()
    _draw_cca_rate_and_h2()
    _draw_pathway_rate_fr_h2()


if __name__ == "__main__":
    main()
