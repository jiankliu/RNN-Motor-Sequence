#!/usr/bin/env python3
"""Fig 2: MSE, CCA, and prep direction tuning (PCA/Cue × RNN/EI, short_until_go)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np

from drnn.analysis.cca import (
    CCA_POST_MS,
    CCA_PRE_MS,
    FULL_WINDOW_MS,
    N_CCA,
    _run_cca,
    softnorm_nkt_condition_averages,
)
from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    COMPARE_RATES_PANELS,
    COMPARE_TAG_BY_FOLDER,
    EXPERIMENTS_DIR,
    FIRST_REACH_DIRECTIONS,
    NKT_PATH,
    SR_CONDITION_IDS,
    VAR_FR_THRESH,
    seed_run_dir,
)
from drnn.data import CONDITION_DF
from drnn.data.rates import Rates, RatesSourceTag
from drnn.data.data_utils import load_npz, save_npz
from drnn.utils import (
    FIGURE_WIDTH_IN,
    SOURCE_COLORS,
    normalize_figure_path,
    save_figure,
    source_tuning_style,
)

FIG_SEED = 44
CHECKPOINT = "mse"
MODEL_SERIES = tuple(
    (folder, label) for tag, folder, label in COMPARE_RATES_PANELS if tag != "nkt"
)
TUNING_SOURCES = tuple((folder, label) for _tag, folder, label in COMPARE_RATES_PANELS)

FONTSIZE = 8
FIG_WIDTH = FIGURE_WIDTH_IN
VARIANT_LABELS = ("SR", "DR CCW", "DR CW")

MODEL_R2_LABELS = frozenset(label for _tag, label in MODEL_SERIES)
# Longer dashes than default "--" so Cue series read in small legends.
MSE_LINESTYLE_SOLID = "-"
MSE_LINESTYLE_CUE = (0, (2.2, 1.8))
TOP_ROW_WIDTH_RATIOS = (0.9, 0.5, 0.6)
TOP_ROW_WSPACE = 0.08
TOP_ROW_LEGEND_KW = {
    "fontsize": FONTSIZE,
    "frameon": False,
    "loc": "center left",
    "ncol": 1,
    "handlelength": 2.4,
    "handletextpad": 0.45,
    "borderaxespad": 0.0,
}
MSE_GROUP_X_TICKS = (3.5, 9.5, 15.5)
DEFAULT_OUT_TOP = EXPERIMENTS_DIR / "fig2_basic_tuning" / "mse_tuning_top.svg"
DEFAULT_OUT_BOTTOM = EXPERIMENTS_DIR / "fig2_basic_tuning" / "mse_tuning_bottom.svg"
# Shallow data panels (box_aspect); total height still 7.06 in wide.
TOP_FIG_HEIGHT = 1.5 * (FIGURE_WIDTH_IN / 10.0)
BOTTOM_FIG_HEIGHT = 5.0 * (FIGURE_WIDTH_IN / 10.0)
# Row 0 = R² histograms, row 1 = polar preferred direction.
BOTTOM_HIST_HEIGHT_RATIO = 0.45

_CCA_SPECTRUM_KEY = {"tight": "cc_tight", "full": "cc_full"}
_POLAR_RADIAL_RECORDED = (8.0, [2.0, 4.0, 6.0, 8.0])
_POLAR_RADIAL_MODEL = (16.0, [8.0, 12.0, 16.0])
_POLAR_RADIAL_DEFAULT = (1.0, [1.0])


def _top_row_linestyle(label: str) -> tuple[str | tuple[float, ...], float]:
    if label.startswith("Cue"):
        return MSE_LINESTYLE_CUE, 1.55
    return MSE_LINESTYLE_SOLID, 1.35


def _tuning_style_for_tag(tag: str) -> dict[str, str | float]:
    if tag == "nkt":
        return source_tuning_style("recorded")
    if "ei" in tag:
        return source_tuning_style("ei_rnn")
    return source_tuning_style("rnn")


TUNING_STYLES = {
    label: _tuning_style_for_tag(tag) for tag, label in TUNING_SOURCES
}

PREP_WIN_S = (-0.3, 0.0)
R2_THRESH = 0.2


def _cosine_design(angles_rad: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(angles_rad)), np.cos(angles_rad), np.sin(angles_rad)])


def _direction_condition_means(
    trial_features: np.ndarray,
    conditions: np.ndarray,
) -> np.ndarray:
    """Mean prep rate per first-reach direction, shape ``(n_directions, n_neurons)``."""
    n_neurons = trial_features.shape[1]
    t1_per_trial = np.array(
        [int(CONDITION_DF.at[int(c), "theta1"]) for c in conditions], dtype=int
    )
    sr_fr = np.zeros((len(FIRST_REACH_DIRECTIONS), n_neurons))
    for i, t1 in enumerate(FIRST_REACH_DIRECTIONS):
        idx = np.where(t1_per_trial == t1)[0]
        if idx.size == 0:
            raise ValueError(f"No valid trials for first-reach direction {t1} deg")
        sr_fr[i] = trial_features[idx].mean(axis=0)
    return sr_fr


def fit_prep_direction_tuning_sr(
    trial_features: np.ndarray,
    conditions: np.ndarray,
    *,
    condition_ids: tuple[int, ...] | None = None,
    raw_trial_features: np.ndarray | None = None,
) -> dict[str, Any]:
    """Cosine direction tuning from per-trial prep-window population means.

    ``trial_features`` are the rates used for the cosine fit (soft-normalized).
    Silent units are already removed from the raw rate. ``raw_trial_features``
    supplies that raw rate so the flat-unit cut is not applied after soft-normalization.
    """
    trial_features = np.asarray(trial_features, dtype=float)
    conditions = np.asarray(conditions, dtype=int)
    if raw_trial_features is not None:
        raw_trial_features = np.asarray(raw_trial_features, dtype=float)
        if raw_trial_features.shape != trial_features.shape:
            raise ValueError(
                "raw_trial_features shape "
                f"{raw_trial_features.shape} != trial_features {trial_features.shape}"
            )
    if condition_ids is not None:
        keep = np.isin(conditions, np.asarray(condition_ids, dtype=int))
        if not np.any(keep):
            raise ValueError(f"No trials match condition_ids={condition_ids}")
        trial_features = trial_features[keep]
        conditions = conditions[keep]
        if raw_trial_features is not None:
            raw_trial_features = raw_trial_features[keep]

    n_trials, n_neurons = trial_features.shape
    t1_per_trial = np.array(
        [int(CONDITION_DF.at[int(c), "theta1"]) for c in conditions], dtype=int
    )
    t1_trial_counts = [int(np.sum(t1_per_trial == t1)) for t1 in FIRST_REACH_DIRECTIONS]
    angles_rad = np.radians(np.array(FIRST_REACH_DIRECTIONS, dtype=float))
    sr_fr = _direction_condition_means(trial_features, conditions)

    design = _cosine_design(angles_rad)
    coef, _, _, _ = np.linalg.lstsq(design, sr_fr, rcond=None)
    _, b1, b2 = coef
    pred = design @ coef
    ss_res = np.sum((sr_fr - pred) ** 2, axis=0)
    ss_tot = np.sum((sr_fr - sr_fr.mean(axis=0)) ** 2, axis=0)
    r2 = np.where(ss_tot > 1e-15, 1.0 - ss_res / ss_tot, 0.0)

    # Silent units are dropped on the raw rate before this fit. The flat-unit
    # cut uses the raw prep rate. Do not apply either cut to soft-normalized rates.
    rate_for_cuts = sr_fr if raw_trial_features is None else _direction_condition_means(
        raw_trial_features, conditions
    )
    if raw_trial_features is None:
        bad = (rate_for_cuts.mean(axis=0) < ACTIVE_MEAN_RATE_MIN) | (
            rate_for_cuts.var(axis=0) < VAR_FR_THRESH
        )
    else:
        bad = rate_for_cuts.var(axis=0) < VAR_FR_THRESH
    r2[bad] = 0.0

    theta_pd_rad = np.arctan2(b2, b1) % (2 * np.pi)
    theta_pd_rad[bad] = np.nan

    tuned = r2 > R2_THRESH
    return {
        "r2": r2,
        "theta_pd_rad": theta_pd_rad,
        "n_neurons": n_neurons,
        "n_tuned": int(tuned.sum()),
        "n_trials": n_trials,
        "t1_trial_counts": t1_trial_counts,
        "prep_win_s": PREP_WIN_S,
    }


def _rates_short_tag(long_tag: str) -> RatesSourceTag:
    if long_tag == "nkt":
        return "nkt"
    return cast(RatesSourceTag, COMPARE_TAG_BY_FOLDER[long_tag])


def _rates_for_model(long_tag: str, seed: int, *, align: Literal["go", "mo"]) -> Rates:
    short = _rates_short_tag(long_tag)
    if short == "nkt":
        return Rates("nkt", align=align, dr_range="7-18")
    return Rates(short, seed=seed, align=align, checkpoint=CHECKPOINT)


def _rates_for_tuning(long_tag: str, seed: int) -> Rates:
    """Go-aligned rates. Silent units come from the stored MO raw-rate mask."""
    short = _rates_short_tag(long_tag)
    if short == "nkt":
        return Rates("nkt", align="go", dr_range="7-18", softnorm=False, non_silent=True)
    return Rates(
        short,
        seed=seed,
        align="go",
        checkpoint=CHECKPOINT,
        dr_range="7-18",
        softnorm=False,
        non_silent=True,
    )


def load_validation_readout(
    long_tag: str, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validation rollout predictions, targets, and condition ids (one model)."""
    short = _rates_short_tag(long_tag)
    if short == "nkt":
        raise ValueError("validation readout is only defined for RNN models")
    return Rates(short, seed=seed, checkpoint=CHECKPOINT).validation_readout()


def trial_mse(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-trial MSE over time and output channels."""
    sq = (np.asarray(predictions, dtype=np.float64) - np.asarray(targets, dtype=np.float64)) ** 2
    return sq.reshape(sq.shape[0], -1).mean(axis=1)


def _prep_features_single_reach(rates: Rates) -> tuple[np.ndarray, np.ndarray]:
    sr_rates = rates.reach_trials("single")
    cond = np.asarray(rates.trial_conditions, dtype=int)
    conditions = cond[np.isin(cond, SR_CONDITION_IDS)]
    t_mask = (rates.time_axis >= PREP_WIN_S[0]) & (rates.time_axis <= PREP_WIN_S[1])
    if not np.any(t_mask):
        raise ValueError(f"No samples in prep window {PREP_WIN_S}")
    features = sr_rates[:, t_mask, :].mean(axis=1)
    return features, conditions


def _style_polar(ax: plt.Axes) -> None:
    ax.set_xticks(np.linspace(0, 2 * np.pi, 8, endpoint=False))
    ax.set_xticklabels([])
    ax.grid(alpha=0.45, linewidth=0.9, color="0.38", zorder=0)
    ax.spines["polar"].set_visible(False)


def _cca_cache_path(tag: str, seed: int, *, checkpoint: Literal["mse", "cca"]) -> Path:
    return (
        seed_run_dir(tag, seed) / "analysis" / f"cca_from_{checkpoint}_rollout_active.npz"
    )


def _cca_cache_uses_softnorm_nkt(path: Path) -> bool:
    if not path.is_file():
        return False
    with np.load(path) as cached:
        if "nkt_softnorm" not in cached.files:
            return False
        return bool(np.asarray(cached["nkt_softnorm"]).item())


def _ensure_cca_npz(tag: str, *, seed: int, checkpoint: Literal["mse", "cca"]) -> Path:
    out_path = _cca_cache_path(tag, seed, checkpoint=checkpoint)
    if _cca_cache_uses_softnorm_nkt(out_path):
        return out_path
    mo = _rates_for_model(tag, seed, align="mo")
    n_keep = int(mo.rates.shape[2])
    results = _run_cca(
        mo.rates,
        mo.trial_conditions,
        nkt_path=NKT_PATH,
        nkt_avg=softnorm_nkt_condition_averages(NKT_PATH),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tight, full = results["tight"], results["full"]
    save_npz(
        out_path,
        shared_conditions=np.asarray(results["shared_conditions"], dtype=np.int32),
        cc_tight=tight["canonical_correlations"],
        cc_full=full["canonical_correlations"],
        window_tight_pre_ms=np.asarray(CCA_PRE_MS, dtype=np.int32),
        window_tight_post_ms=np.asarray(CCA_POST_MS, dtype=np.int32),
        window_full_ms=np.asarray(FULL_WINDOW_MS, dtype=np.int32),
        seed=np.int64(seed),
        checkpoint=np.asarray(checkpoint),
        min_rate=np.asarray(ACTIVE_MEAN_RATE_MIN, dtype=np.float64),
        n_active=np.int64(n_keep),
        nkt_softnorm=np.True_,
    )
    print(f"Wrote CCA cache: {out_path}")
    return out_path


def _load_rnn_mse(seed: int) -> dict[str, Any]:
    mse_by_label: dict[str, np.ndarray] = {}
    cond_ids: np.ndarray | None = None
    for long_tag, label in MODEL_SERIES:
        short = _rates_short_tag(long_tag)
        these_ids, mse = Rates(short, seed=seed, checkpoint=CHECKPOINT).mse_by_condition()
        if cond_ids is None:
            cond_ids = these_ids
        elif not np.array_equal(cond_ids, these_ids):
            raise ValueError(f"{label} seed_{seed:04d} has a different condition set")
        mse_by_label[label] = mse
    assert cond_ids is not None
    return {"cond_ids": cond_ids, "mse_by_label": mse_by_label}


def _load_cca_spectra(*, seed: int, window: str = "tight") -> dict[str, Any]:
    key = _CCA_SPECTRUM_KEY[window]
    mean_by_label: dict[str, np.ndarray] = {}
    for tag, label in MODEL_SERIES:
        npz_path = _ensure_cca_npz(tag, seed=seed, checkpoint=CHECKPOINT)
        mean_by_label[label] = np.asarray(load_npz(npz_path)[key], dtype=float)
    return {"mean_by_label": mean_by_label}


def _draw_mse_panel(ax: plt.Axes, perf: dict[str, Any]) -> None:
    xs = perf["cond_ids"]
    for tag, label in MODEL_SERIES:
        color = SOURCE_COLORS[tag]
        mse = perf["mse_by_label"][label]
        ls, lw = _top_row_linestyle(label)
        ax.plot(
            xs,
            mse,
            color=color,
            ls=ls,
            lw=lw,
            marker="o",
            markersize=3.2,
            alpha=0.85,
            label=label,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([str(int(c)) for c in xs])
    ax.set_xlabel("Condition", fontsize=FONTSIZE, labelpad=10)
    group_trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for xpos, group_label in zip(MSE_GROUP_X_TICKS, VARIANT_LABELS, strict=True):
        ax.text(
            xpos,
            -0.26,
            group_label,
            transform=group_trans,
            ha="center",
            va="top",
            fontsize=FONTSIZE,
            clip_on=False,
        )
    for boundary in (6.5, 12.5):
        ax.axvline(boundary, color="0.75", lw=1.0, zorder=0)
    ax.set_xlim(0.5, 18.5)
    ax.set_ylabel("MSE", fontsize=FONTSIZE, labelpad=4)
    ax.tick_params(axis="both", labelsize=FONTSIZE)
    ax.tick_params(axis="x", pad=4)
    ax.grid(True, axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_cca_panel(ax: plt.Axes, spectra: dict[str, Any]) -> None:
    x = np.arange(1, N_CCA + 1)
    for tag, label in MODEL_SERIES:
        color = SOURCE_COLORS[tag]
        cc = spectra["mean_by_label"][label]
        ls, lw = _top_row_linestyle(label)
        ax.plot(
            x,
            cc,
            color=color,
            ls=ls,
            lw=lw,
            marker="o",
            markersize=4.0,
            markerfacecolor=color,
            markeredgecolor="none",
            label=label,
        )
    ax.set(xlim=(0.5, N_CCA + 0.5), xticks=x, ylim=(0, 1.05))
    ax.set_xlabel("CCA axis", fontsize=FONTSIZE, labelpad=4)
    ax.set_ylabel("CC", fontsize=FONTSIZE, labelpad=4)
    ax.tick_params(labelsize=FONTSIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25)


def _add_top_row_axes(
    fig: plt.Figure,
    gs: gridspec.GridSpecBase,
) -> tuple[plt.Axes, plt.Axes, plt.Axes]:
    """MSE panel, legend gutter, narrower CCA panel."""
    ax_mse = fig.add_subplot(gs[0])
    ax_legend = fig.add_subplot(gs[1])
    ax_legend.axis("off")
    ax_cca = fig.add_subplot(gs[2])
    return ax_mse, ax_legend, ax_cca


def _place_top_legend(ax_legend: plt.Axes, ax_mse: plt.Axes) -> None:
    handles, labels = ax_mse.get_legend_handles_labels()
    if not handles:
        return
    ax_legend.legend(handles, labels, **TOP_ROW_LEGEND_KW)


def _polar_radial_settings(label: str) -> tuple[float, list[float]]:
    if label == "Recorded":
        return _POLAR_RADIAL_RECORDED
    if label in MODEL_R2_LABELS:
        return _POLAR_RADIAL_MODEL
    return _POLAR_RADIAL_DEFAULT


def _save_figure(fig: plt.Figure, save_path: Path, *, show: bool) -> None:
    save_figure(fig, normalize_figure_path(save_path), bbox_inches=None)
    if show:
        plt.show()
    else:
        plt.close(fig)


def _render_top_row(
    fig: plt.Figure,
    gs: gridspec.GridSpecBase,
    perf: dict[str, Any],
    cca_payload: dict[str, Any],
) -> None:
    ax_mse, ax_legend, ax_cca = _add_top_row_axes(fig, gs)
    _draw_mse_panel(ax_mse, perf)
    _draw_cca_panel(ax_cca, cca_payload)
    _panel_label(ax_mse, "a")
    _panel_label(ax_cca, "b")
    _place_top_legend(ax_legend, ax_mse)


def _panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.06,
        1.04,
        letter,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="right",
        clip_on=False,
    )


def _draw_tuning_panels(
    fig: plt.Figure,
    gs: gridspec.GridSpecBase,
    results_by_label: dict[str, dict[str, Any]],
    *,
    r2_thresh: float,
) -> plt.Axes:
    labels = list(results_by_label.keys())
    r2_bins = np.linspace(0, 1, 41)
    r2_ymax_models = 0
    for label in labels:
        if label not in MODEL_R2_LABELS:
            continue
        counts, _ = np.histogram(results_by_label[label]["r2"], bins=r2_bins)
        r2_ymax_models = max(r2_ymax_models, int(counts.max()))
    if r2_ymax_models > 0:
        r2_ymax_models = int(np.ceil(r2_ymax_models * 1.05))

    ax_r2_first: plt.Axes | None = None
    for col, label in enumerate(labels):
        res = results_by_label[label]
        r2, theta_pd_rad = res["r2"], res["theta_pd_rad"]
        pds = theta_pd_rad[(r2 > r2_thresh) & np.isfinite(theta_pd_rad)]
        style = TUNING_STYLES[label]

        ax_r2 = fig.add_subplot(gs[0, col])
        if ax_r2_first is None:
            ax_r2_first = ax_r2
        ax_r2.hist(r2, bins=r2_bins, color=style["color"], edgecolor="none", alpha=style["hist_alpha"])
        ax_r2.axvline(r2_thresh, color="black", ls="--", lw=1.2, label=f"cutoff\n$R^2$={r2_thresh:g}")
        ax_r2.set_title(
            f"{label}\n{res['n_tuned']}/{res['n_neurons']} Tuned / Active",
            fontsize=FONTSIZE,
            pad=4,
        )
        if label in MODEL_R2_LABELS and r2_ymax_models > 0:
            ax_r2.set_ylim(0, r2_ymax_models)
        ax_r2.tick_params(labelsize=FONTSIZE)
        ax_r2.spines["top"].set_visible(False)
        ax_r2.spines["right"].set_visible(False)
        if col == 0:
            ax_r2.set_ylabel("Neuron count", fontsize=FONTSIZE, labelpad=4)
            ax_r2.legend(
                frameon=False, fontsize=FONTSIZE, loc="upper right", handlelength=1.6, labelspacing=0.2
            )
        if col == len(labels) // 2:
            ax_r2.set_xlabel(r"Cosine tuning $R^2$", fontsize=FONTSIZE, labelpad=4)

        ax_pd = fig.add_subplot(gs[1, col], projection="polar")
        _style_polar(ax_pd)
        rmax, ticks = _polar_radial_settings(label)
        if pds.size:
            ax_pd.hist(
                pds,
                bins=20,
                range=(0.0, 2.0 * np.pi),
                color=style["color"],
                alpha=style["polar_alpha"],
                edgecolor=style["edge"],
                linewidth=1.2,
                rwidth=0.92,
                zorder=3,
            )
        ax_pd.set_ylim(0, rmax)
        ax_pd.set_yticks(ticks)
        ax_pd.tick_params(labelsize=FONTSIZE, colors="k")
        if col == len(labels) // 2:
            ax_pd.text(
                0.5,
                -0.08,
                "Preferred direction",
                transform=ax_pd.transAxes,
                ha="center",
                va="top",
                fontsize=FONTSIZE,
                color="k",
            )
    assert ax_r2_first is not None
    return ax_r2_first


def _load_mse_tuning_payload(
    *,
    r2_thresh: float,
    cca_window: str,
    tuning_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    print(f"Figure seed: seed_{tuning_seed:04d} (MSE, CCA, model tuning)")
    perf = _load_rnn_mse(seed=tuning_seed)
    cca_payload = _load_cca_spectra(seed=tuning_seed, window=cca_window)
    for label, cc in cca_payload["mean_by_label"].items():
        print(f"CCA {label}: CC1={cc[0]:.3f}, mean={cc.mean():.3f}")

    results_by_label: dict[str, dict[str, Any]] = {}
    for long_tag, label in TUNING_SOURCES:
        rates = _rates_for_tuning(long_tag, tuning_seed)
        raw_features, conditions = _prep_features_single_reach(rates)
        rates.rates = rates.softnorm(rates.rates)
        rates.soft_normed = True
        features, soft_conditions = _prep_features_single_reach(rates)
        if not np.array_equal(conditions, soft_conditions):
            raise ValueError(f"{label}: raw and soft-normalized trial sets differ")
        results = fit_prep_direction_tuning_sr(
            features,
            conditions,
            condition_ids=SR_CONDITION_IDS,
            raw_trial_features=raw_features,
        )
        results_by_label[label] = results
        seed_note = f" [seed_{tuning_seed:04d}]" if long_tag != "nkt" else ""
        print(
            f"{label}{seed_note}: {results['n_tuned']}/{results['n_neurons']} "
            f"active neurons with R2 > {r2_thresh:g}"
        )
    return perf, cca_payload, results_by_label


def plot_mse_tuning_top(
    perf: dict[str, Any],
    cca_payload: dict[str, Any],
    *,
    save_path: Path,
    show: bool = False,
) -> plt.Figure:
    fig = plt.figure(figsize=(FIG_WIDTH, TOP_FIG_HEIGHT))
    gs_top = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=list(TOP_ROW_WIDTH_RATIOS),
        wspace=TOP_ROW_WSPACE,
        left=0.11,
        right=0.98,
        top=0.96,
        bottom=0.22,
    )
    _render_top_row(fig, gs_top, perf, cca_payload)
    _save_figure(fig, save_path, show=show)
    return fig


def plot_mse_tuning_bottom(
    results_by_label: dict[str, dict[str, Any]],
    *,
    r2_thresh: float,
    save_path: Path,
    show: bool = False,
) -> plt.Figure:
    n_tuning = len(results_by_label)
    fig = plt.figure(figsize=(FIG_WIDTH, BOTTOM_FIG_HEIGHT))
    gs_bottom = gridspec.GridSpec(
        2,
        n_tuning,
        figure=fig,
        height_ratios=[BOTTOM_HIST_HEIGHT_RATIO, 1.0],
        hspace=0.58,
        wspace=0.42,
        left=0.11,
        right=0.98,
        top=0.92,
        bottom=0.10,
    )
    ax_hist0 = _draw_tuning_panels(fig, gs_bottom, results_by_label, r2_thresh=r2_thresh)
    _panel_label(ax_hist0, "c")
    _save_figure(fig, save_path, show=show)
    return fig


def plot_mse_tuning(
    *,
    r2_thresh: float = R2_THRESH,
    cca_window: str = "tight",
    tuning_seed: int = FIG_SEED,
    save_path_top: Path = DEFAULT_OUT_TOP,
    save_path_bottom: Path = DEFAULT_OUT_BOTTOM,
    show: bool = False,
) -> None:
    perf, cca_payload, results_by_label = _load_mse_tuning_payload(
        r2_thresh=r2_thresh,
        cca_window=cca_window,
        tuning_seed=tuning_seed,
    )
    plot_mse_tuning_top(perf, cca_payload, save_path=save_path_top, show=show)
    plot_mse_tuning_bottom(
        results_by_label,
        r2_thresh=r2_thresh,
        save_path=save_path_bottom,
        show=show,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r2-thresh", type=float, default=R2_THRESH)
    parser.add_argument(
        "--cca-window",
        choices=tuple(_CCA_SPECTRUM_KEY),
        default="tight",
    )
    parser.add_argument("--tuning-seed", type=int, default=FIG_SEED)
    parser.add_argument("--show", action="store_true", help="Show figure(s) interactively.")
    parser.add_argument("--out-top", type=Path, default=DEFAULT_OUT_TOP)
    parser.add_argument("--out-bottom", type=Path, default=DEFAULT_OUT_BOTTOM)
    args = parser.parse_args()

    for path in (args.out_top, args.out_bottom):
        path.parent.mkdir(parents=True, exist_ok=True)

    plot_mse_tuning(
        r2_thresh=args.r2_thresh,
        cca_window=args.cca_window,
        tuning_seed=args.tuning_seed,
        save_path_top=args.out_top,
        save_path_bottom=args.out_bottom,
        show=args.show,
    )


if __name__ == "__main__":
    main()
