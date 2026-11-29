#!/usr/bin/env python3
"""Multi-panel DR PSTH k-means heatmap (NKT + four velocity RNNs) → ``dr_psth_kmeans_heatmap_compare.svg``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.transforms import blended_transform_factory
from sklearn.cluster import KMeans

from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    COMPARE_RATES_PANELS,
    DR_CONDITION_IDS,
    SR_CONDITION_IDS,
    EXPERIMENTS_DIR,
    RolloutCheckpoint,
)
from drnn.data.rates import Rates, RatesSourceTag
from drnn.utils import FIGURE_WIDTH_IN, GO_MARKER_SIZE, MO_LINEWIDTH, finish_figure

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from nkt_fr_plots import mo_go_cue_rel_mo

OUT_DIR = EXPERIMENTS_DIR / "fig3_neuron_firing"
DEFAULT_OUT = OUT_DIR / "dr_psth_kmeans_heatmap_compare.svg"
DEFAULT_RUN_SEED = 44

COMPARE_FONTSIZE = 8
COMPARE_FIG_HEIGHT_IN = 7.2 * (FIGURE_WIDTH_IN / (2.1 * len(COMPARE_RATES_PANELS)))
COMPARE_CBAR_AX = (0.935, 0.5 - 0.16, 0.012, 0.32)

_CLUSTER_COLORS = ("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C")


def mean_dr_go_rel_mo(prep: Rates, dr_ids: tuple[int, ...] = DR_CONDITION_IDS) -> float:
    """Mean go time (s rel. MO) pooled over DR trials."""
    cached = getattr(prep, "dr_go_rel_mo", None)
    if cached is not None:
        return float(np.mean(cached))
    go_rel, _ = mo_go_cue_rel_mo(prep.trial_conditions)
    dr_mask = np.isin(prep.trial_conditions, dr_ids)
    return float(go_rel[dr_mask].mean())


def _dr_mean_psth(prep: Rates, dr_ids: tuple[int, ...]) -> np.ndarray:
    """Mean firing rate per unit, averaged across all double-reach trials."""
    trials = np.asarray(prep.rates, dtype=np.float64)
    mask = np.isin(prep.trial_conditions, dr_ids)
    if not mask.any():
        raise ValueError(f"No trials found for DR conditions {dr_ids}")
    return trials[mask].mean(axis=0).T  # (n_units, n_time)


def _zscore_rows(psth: np.ndarray) -> np.ndarray:
    mu = psth.mean(axis=1, keepdims=True)
    sd = psth.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (psth - mu) / sd


def _cluster_order(
    psth_z: np.ndarray, *, n_clusters: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K-means on z-scored PSTH rows; return labels, neuron sort order, centroids."""
    model = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(psth_z)
    labels = model.labels_
    centroids = model.cluster_centers_
    cluster_peak_bin = centroids.argmax(axis=1)
    cluster_rank = np.argsort(cluster_peak_bin, kind="stable")

    order: list[int] = []
    for cluster_id in cluster_rank:
        idx = np.where(labels == cluster_id)[0]
        if idx.size == 0:
            continue
        peak_times = psth_z[idx].argmax(axis=1)
        order.extend(idx[np.argsort(peak_times)].tolist())
    return labels, np.asarray(order, dtype=int), centroids


def dr_kmeans_clustering(
    prep: Rates,
    *,
    n_clusters: int = 6,
    seed: int = 0,
    dr_ids: tuple[int, ...] = DR_CONDITION_IDS,
    min_rate: float = ACTIVE_MEAN_RATE_MIN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(labels, order, psth_z, centroids)`` for DR mean PSTHs.

    The silent-unit cut is the raw-rate cut already applied by :class:`Rates`.
    Do not apply ``min_rate`` again to soft-normalized rates.
    """
    trials = np.asarray(prep.rates, dtype=np.float64)
    if prep.silent_dropped:
        active = np.ones(trials.shape[-1], dtype=bool)
    else:
        active = trials.mean(axis=(0, 1)) > float(min_rate)
    n_active, n_total = int(active.sum()), int(active.size)
    if n_active == 0:
        raise ValueError(f"No units with mean rate > {min_rate:g}")
    if n_active < n_total:
        print(f"  DR PSTH k-means: {n_active}/{n_total} units with mean rate > {min_rate:g}")
    psth = _dr_mean_psth(prep, dr_ids)[active]
    psth_z = _zscore_rows(psth)
    labels, order, centroids = _cluster_order(psth_z, n_clusters=n_clusters, seed=seed)
    return labels, order, psth_z, centroids


def _load_plot_data(
    tag: RatesSourceTag,
    *,
    seed: int,
    checkpoint: RolloutCheckpoint,
    dr_trials_only: bool = False,
    dr_ids: tuple[int, ...] = DR_CONDITION_IDS,
) -> Rates:
    kwargs = dict(align="mo", dr_range="7-18", checkpoint=checkpoint)
    if dr_trials_only:
        kwargs["softnorm"] = False
        kwargs["non_silent"] = False
    if tag == "nkt":
        prep = Rates("nkt", **kwargs)
    else:
        prep = Rates(tag, seed=seed, **kwargs)
    if not dr_trials_only:
        return prep
    conditions = np.asarray(prep.trial_conditions)
    keep = np.isin(conditions, dr_ids)
    if not np.any(keep):
        raise ValueError(f"{tag}: no trials in conditions {dr_ids}")
    go_rel, _cue_rel = mo_go_cue_rel_mo(conditions)
    prep.dr_go_rel_mo = go_rel[keep]
    prep.rates = np.asarray(prep.rates, dtype=np.float64)[keep]
    prep.trial_conditions = conditions[keep]
    prep._rates_are_full = False
    prep.silent_dropped = False
    prep.rates = prep.non_silent(prep.rates)
    prep.rates = prep.softnorm(prep.rates)
    prep.soft_normed = True
    return prep


def _active_unit_mask(prep: Rates, min_rate: float = ACTIVE_MEAN_RATE_MIN) -> np.ndarray:
    """Units kept for the heatmap. A raw-rate silent cut is not repeated after softnorm."""
    trials = np.asarray(prep.rates, dtype=np.float64)
    if prep.silent_dropped:
        return np.ones(trials.shape[-1], dtype=bool)
    return trials.mean(axis=(0, 1)) > float(min_rate)


def _clustered_condition_psth(
    prep: Rates,
    *,
    n_clusters: int = 6,
    seed: int = 0,
    display_ids: tuple[int, ...] = DR_CONDITION_IDS,
    cluster_ids: tuple[int, ...] = DR_CONDITION_IDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """DR-cluster order, display PSTH, row labels, time, go time, DR z-score matrix.

    Neuron membership and row order come from the DR mean PSTH.
    ``display_ids`` selects the trials in the heatmap.
    The last array is the DR z-scored PSTH in that same order, for a shared color scale.
    """
    labels, order, psth_dr_z, _centroids = dr_kmeans_clustering(
        prep, n_clusters=n_clusters, seed=seed, dr_ids=cluster_ids
    )
    active = _active_unit_mask(prep)
    if display_ids == cluster_ids:
        psth_z = psth_dr_z
    else:
        psth_z = _zscore_rows(_dr_mean_psth(prep, display_ids)[active])
    ordered = psth_z[order]
    ordered_labels = labels[order]
    t = np.asarray(prep.time_axis, dtype=np.float64)
    go_mean = mean_dr_go_rel_mo(prep, display_ids)
    return ordered, ordered_labels, t, go_mean, psth_dr_z[order]


def _symmetric_heatmap_vmax(matrices: list[np.ndarray]) -> float:
    flat = np.concatenate([m.ravel() for m in matrices], axis=0)
    return float(np.percentile(np.abs(flat), 99))


def _mark_mo_go_on_heatmap(
    ax: plt.Axes,
    go_mean: float,
    *,
    label_events: bool = False,
    fontsize: float = 6,
) -> None:
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=MO_LINEWIDTH, alpha=0.85, zorder=2)
    if np.isfinite(go_mean):
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        ax.plot(
            go_mean,
            0.0,
            marker="^",
            color="black",
            markerfacecolor="black",
            markersize=GO_MARKER_SIZE,
            linestyle="None",
            transform=trans,
            clip_on=False,
            zorder=6,
        )
        ax.axvline(go_mean, color="#d62728", ls="--", lw=1.2, alpha=0.75, zorder=2)
    if not label_events:
        return
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(
        0.0,
        -0.04,
        "MO",
        transform=trans,
        rotation=90,
        ha="center",
        va="top",
        fontsize=fontsize,
        color="#404040",
        clip_on=False,
        zorder=7,
    )
    if np.isfinite(go_mean):
        ax.text(
            go_mean,
            -0.04,
            "Go cue",
            transform=trans,
            rotation=90,
            ha="center",
            va="top",
            fontsize=fontsize,
            color="#d62728",
            clip_on=False,
            zorder=7,
        )


def _draw_dr_psth_heatmap_panel(
    ax_strip: plt.Axes,
    ax: plt.Axes,
    ordered: np.ndarray,
    ordered_labels: np.ndarray,
    t: np.ndarray,
    go_mean: float,
    *,
    vmin: float,
    vmax: float,
    n_clusters: int,
    title: str,
    show_strip_ylabel: bool = True,
    show_heatmap_ylabel: bool = True,
    show_xlabel: bool = True,
    heatmap_ylabel: str = "unit (cluster sorted)",
    strip_ylabel: str = "unit (cluster sorted)",
    fontsize: float = 12,
    label_events: bool = False,
) -> plt.AxesImage:
    im = ax.imshow(
        ordered,
        aspect="auto",
        origin="upper",
        extent=(t[0], t[-1], ordered.shape[0], 0),
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    cluster_cmap = ListedColormap(_CLUSTER_COLORS[:n_clusters])
    ax_strip.imshow(
        ordered_labels.reshape(-1, 1),
        aspect="auto",
        origin="upper",
        extent=(0, 1, ordered.shape[0], 0),
        cmap=cluster_cmap,
        vmin=0,
        vmax=n_clusters - 1,
        interpolation="nearest",
    )
    ax_strip.set_xticks([])
    if show_strip_ylabel:
        ax_strip.set_ylabel(strip_ylabel, fontsize=fontsize)
    ax_strip.tick_params(labelleft=False)

    _mark_mo_go_on_heatmap(
        ax, go_mean, label_events=label_events, fontsize=max(fontsize - 2, 6)
    )

    for y in np.where(np.diff(ordered_labels) != 0)[0] + 1:
        ax.axhline(y, color="white", lw=0.8, alpha=0.9)
        ax_strip.axhline(y, color="white", lw=0.8, alpha=0.9)

    if show_xlabel:
        ax.set_xlabel("time rel. MO (s)", fontsize=fontsize)
    if show_heatmap_ylabel:
        ax.set_ylabel(heatmap_ylabel, fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize)
    ax.tick_params(labelsize=fontsize)
    return im


def plot_dr_psth_kmeans_heatmap_compare(
    *,
    run_seed: int = DEFAULT_RUN_SEED,
    checkpoint: RolloutCheckpoint = "mse",
    n_clusters: int = 6,
    kmeans_seed: int = 0,
    dr_ids: tuple[int, ...] = DR_CONDITION_IDS,
    dr_trials_only: bool = False,
    save_path: Path = DEFAULT_OUT,
    show: bool = False,
) -> plt.Figure:
    _ = dr_trials_only
    panels: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, str]] = []
    scale_matrices: list[np.ndarray] = []
    for tag, _folder, label in COMPARE_RATES_PANELS:
        data = _load_plot_data(
            cast(RatesSourceTag, tag),
            seed=run_seed,
            checkpoint=checkpoint,
        )
        ordered, ordered_labels, t, go_mean, dr_scale = _clustered_condition_psth(
            data,
            n_clusters=n_clusters,
            seed=kmeans_seed,
            display_ids=dr_ids,
        )
        panels.append((ordered, ordered_labels, t, go_mean, label))
        scale_matrices.append(dr_scale)

    vmax = _symmetric_heatmap_vmax(scale_matrices)
    n_cols = len(COMPARE_RATES_PANELS)
    xlabel_col = n_cols // 2
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, COMPARE_FIG_HEIGHT_IN))
    outer = gridspec.GridSpec(1, n_cols, figure=fig, wspace=0.22)

    heatmap_axes: list[plt.Axes] = []
    last_im = None
    for col, (ordered, ordered_labels, t, go_mean, label) in enumerate(panels):
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[col], width_ratios=[0.04, 1.0], wspace=0.02
        )
        ax_strip = fig.add_subplot(inner[0])
        ax = fig.add_subplot(inner[1])
        if heatmap_axes:
            ax.sharex(heatmap_axes[0])
        heatmap_axes.append(ax)

        last_im = _draw_dr_psth_heatmap_panel(
            ax_strip,
            ax,
            ordered,
            ordered_labels,
            t,
            go_mean,
            vmin=-vmax,
            vmax=vmax,
            n_clusters=n_clusters,
            title=f"{label}\nn={ordered.shape[0]}",
            show_strip_ylabel=False,
            show_heatmap_ylabel=(col == 0),
            show_xlabel=(col == xlabel_col),
            heatmap_ylabel="Neuron",
            fontsize=COMPARE_FONTSIZE,
            label_events=(col == 0),
        )
        if col > 0 and col != 1:
            ax.tick_params(axis="y", left=False, labelleft=False)
        if col > 0:
            ax_strip.tick_params(axis="y", left=False, labelleft=False)
        if col != xlabel_col:
            ax.tick_params(axis="x", labelbottom=False)

    assert last_im is not None
    fig.subplots_adjust(top=0.92, bottom=0.16, left=0.08, right=0.90)
    cbar = fig.colorbar(last_im, cax=fig.add_axes(list(COMPARE_CBAR_AX)), orientation="vertical")
    cbar.set_label("z-scored firing rate", fontsize=COMPARE_FONTSIZE, labelpad=4)
    cbar.ax.tick_params(labelsize=COMPARE_FONTSIZE)
    finish_figure(fig, save_path=save_path, show=show, bbox_inches=None)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=6, help="k-means clusters (default: 6)")
    parser.add_argument("--kmeans-seed", type=int, default=0)
    parser.add_argument("--run-seed", type=int, default=DEFAULT_RUN_SEED)
    parser.add_argument("--checkpoint", choices=("mse", "cca"), default="mse")
    parser.add_argument(
        "--reach",
        choices=("dr", "sr"),
        default=None,
        help="Use only double-reach (7-18) or single-reach (1-6) trials",
    )
    parser.add_argument(
        "--dr-trials-only",
        action="store_true",
        help="Same as --reach dr",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    reach = args.reach
    if args.dr_trials_only:
        if reach not in (None, "dr"):
            parser.error("use only one of --reach sr and --dr-trials-only")
        reach = "dr"
    condition_ids = SR_CONDITION_IDS if reach == "sr" else DR_CONDITION_IDS

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out
    if out is None and reach == "dr":
        out = OUT_DIR / "psth_dr.svg"
    elif out is None and reach == "sr":
        out = OUT_DIR / "psth_sr.svg"
    elif out is None:
        out = DEFAULT_OUT
    plot_dr_psth_kmeans_heatmap_compare(
        run_seed=args.run_seed,
        checkpoint=args.checkpoint,
        n_clusters=args.k,
        kmeans_seed=args.kmeans_seed,
        dr_ids=condition_ids,
        dr_trials_only=reach is not None,
        save_path=out,
        show=False,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
