"""
LDA / PCALDA diagnostics (Wang et al. Fig. 6a,b).

Matches ``tests/Double_Reach/tools/PCALDA_NC.m``:
  Phase 1  go-aligned 600 ms prep ending at go → 300 ms bins → z-score
  Phase 2  SR-only PCA (CV PC count) + LDA + QR → project all trials
  Phase 3  save_lda_result / load_lda_result
  Phase 4  plot_lda / plot_lda_compare

Public drivers
  - analyze_lda_nkt / analyze_lda  (source-specific load → do_lda → save/plot)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

from drnn.constants import (
    CONDITION_VARIANT_MARKERS,
    DT,
    EXPERIMENTS_DIR,
    FIRST_REACH_DIRECTION_COLORS,
    FIRST_REACH_DIRECTIONS,
    MO_PRE_S,
    NKT_PATH,
    OUTPUTS_DIR,
    condition_style,
    run_figures_dir,
)
from drnn.data.dataloader import CONDITION_DF, load_nkt_trial_rates
from drnn.data.rates import Rates
from drnn.data.data_utils import anchor_bin_index_from_pre, load_npz, ms_to_samples, save_npz
from drnn.utils import (
    FIGURE_DPI,
    figure_size,
    finish_figure,
    save_figure,
    FIGURE_FONTSIZE,
    FIGURE_WIDTH_IN,
)

RolloutSignal = Literal["rates", "x"]

# Wang PCALDA_NC.m: DATA = data(41:end,:,:)  (1-based → Python slice 40:)
WANG_NKT_NEURON_START = 40
WANG_PREP_WINDOW_MS = 600
WANG_BIN_WIDTH_MS = 300
WANG_BIN_STEP_MS = 300

__all__ = [
    "LdaConfig",
    "LdaResult",
    "PcaldaConfig",
    "PcaldaResult",
    "WithinTheta1LdaResult",
    "WANG_NKT_NEURON_START",
    "analyze_lda",
    "analyze_lda_nkt",
    "bin_wang_go_prep_activity",
    "do_lda",
    "do_lda_within_theta1",
    "lda_npz_paths",
    "load_lda_result",
    "plot_lda",
    "plot_lda_compare",
    "plot_lda_within_theta1_compare",
    "print_lda_summary",
    "save_lda_result",
]



# =============================================================================
# Config / result dataclasses
# =============================================================================


@dataclass(frozen=True)
class LdaConfig:
    """Parameters for preparatory binning and SR PCA-LDA fit (Wang PCALDA_NC defaults)."""

    prep_window_ms: int = WANG_PREP_WINDOW_MS
    bin_width_ms: int = WANG_BIN_WIDTH_MS
    bin_step_ms: int = WANG_BIN_STEP_MS
    cv_folds: int = 10
    min_pcs: int = 2
    neuron_start: int | None = None
    sr_condition_max: int = 6
    # Wang: search CV only up to PCs that explain this fraction of SR variance.
    var_explained_cap: float = 0.90


# Back-compat alias
PcaldaConfig = LdaConfig


@dataclass
class LdaResult:
    """Output of ``do_lda`` (or a lightweight load from NPZ)."""

    scores_2d: np.ndarray
    labels: np.ndarray
    trial_info: list[dict[str, Any]]
    cv_accuracy: float
    conditions: np.ndarray
    n_pcs: int
    pca: PCA | None = None
    lda: LinearDiscriminantAnalysis | None = None
    q: np.ndarray | None = None
    sr_mask: np.ndarray | None = None
    trial_features: np.ndarray | None = None
    pca_var_pct: float | None = None

    @property
    def cv_error(self) -> float:
        return 1.0 - float(self.cv_accuracy)


# Back-compat alias used by verify helpers / notebooks
PcaldaResult = LdaResult


@dataclass
class WithinTheta1LdaResult:
    """Wang within-θ1 PCALDA: separate condition types for one first-reach direction."""

    theta1: int
    scores_2d: np.ndarray
    conditions: np.ndarray
    trial_info: list[dict[str, Any]]
    cv_accuracy: float
    n_pcs: int


# =============================================================================
# Internal helpers — binning / z-score / labels
# =============================================================================


def _first_reach_labels(conditions: np.ndarray, condition_df: pd.DataFrame) -> np.ndarray:
    return np.array([int(condition_df.at[int(cid), "theta1"]) for cid in conditions], dtype=np.int32)


def _trial_info(conditions: np.ndarray, condition_df: pd.DataFrame) -> list[dict[str, Any]]:
    info = []
    for cid in conditions:
        cid = int(cid)
        t1 = int(condition_df.at[cid, "theta1"])
        dr = bool(condition_df.at[cid, "dr"])
        theta2 = condition_df.at[cid, "theta2"]
        t2 = int(theta2) if dr and pd.notna(theta2) else None
        rel = None if t2 is None else (t2 - t1) % 360
        if not dr:
            dr_type = "SR"
        elif rel in (120, 60, 90, 30, 150):
            dr_type = "CCW"
        elif rel in (240, 300, 270, 330, 210):
            dr_type = "CW"
        elif rel == 180:
            dr_type = "180"
        else:
            dr_type = "UNK"
        info.append({"cond_id": int(cid), "t1": t1, "t2": t2, "is_dr": dr, "dr_type": dr_type})
    return info



# =============================================================================
# Phase 1 — Prep (NKT / rollout → trial feature matrix)
# =============================================================================


def _bin_mo_prep_activity(
    activity: np.ndarray,
    conditions: np.ndarray,
    *,
    dt: float,
    mo_pre_s: float = MO_PRE_S,
    config: LdaConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice prep window ending at MO, mean-bin, z-score flatten (legacy)."""

    # step1. take 600ms prep window ending at MO
    # mo_pre_s is seconds of pre-MO time on an MO-aligned grid (e.g. 1.15 → index 115 @ 100 Hz)
    prep = ms_to_samples(config.prep_window_ms, dt)
    bin_w = ms_to_samples(config.bin_width_ms, dt)
    bin_step = ms_to_samples(config.bin_step_ms, dt)
    mo_index = anchor_bin_index_from_pre(mo_pre_s, dt_s=dt)
    start = mo_index - prep
    if start < 0 or mo_index > activity.shape[1]:
        raise ValueError(
            f"Prep window [{start}, {mo_index}) out of range for T={activity.shape[1]}"
        )
    units = slice(config.neuron_start or 0, None)
    prep_act = activity[:, start:mo_index, units]

    # step 2. bin the activity over the prep window
    n_bins = (prep_act.shape[1] - bin_w) // bin_step + 1
    if n_bins <= 0:
        raise ValueError(
            f"Prep length {prep_act.shape[1]} too short for bin_width={bin_w}, bin_step={bin_step}"
        )
    binned = np.stack(
        [
            prep_act[:, s : s + bin_w].mean(axis=1)
            for s in (bin_step * b for b in range(n_bins))
        ],
        axis=1,
    )

    # step 3.take the mean of the activity over the prep window and z-score the activity
    """Per-unit z-score across trial-by-bin columns, then trials x (units * bins)."""
    n_trials, n_bins, n_units = binned.shape
    stacked = np.transpose(binned, (2, 0, 1)).reshape(n_units, n_trials * n_bins)
    mu = stacked.mean(axis=1, keepdims=True)
    sigma = stacked.std(axis=1, keepdims=True) + 1e-12
    stacked = (stacked - mu) / sigma
    stacked = stacked.reshape(n_units, n_trials, n_bins)
    stacked = np.transpose(stacked, (1, 0, 2)).reshape(n_trials, n_units * n_bins)
    conditions = np.asarray(conditions, dtype=int)
    return stacked, conditions


def bin_wang_go_prep_activity(
    activity: np.ndarray,
    conditions: np.ndarray,
    *,
    dt: float,
    go_pre_s: float,
    config: LdaConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Wang ``PCALDA_NC.m`` prep: 600 ms ending at go, 300 ms sum-bins, per-unit z-score.

    ``activity`` must be go-aligned ``(n_trials, n_time, n_units)`` with go at
    ``anchor_bin_index_from_pre(go_pre_s, dt)``.
    """
    config = config or LdaConfig()
    prep = ms_to_samples(config.prep_window_ms, dt)
    bin_w = ms_to_samples(config.bin_width_ms, dt)
    bin_step = ms_to_samples(config.bin_step_ms, dt)
    go_index = anchor_bin_index_from_pre(go_pre_s, dt_s=dt)
    start = go_index - prep
    if start < 0 or go_index > activity.shape[1]:
        raise ValueError(
            f"Wang prep window [{start}, {go_index}) out of range for T={activity.shape[1]} "
            f"(go_pre_s={go_pre_s}, dt={dt})"
        )
    units = slice(config.neuron_start or 0, None)
    # Wang: sum spike counts in each bin (scale drops out after z-score).
    prep_act = np.asarray(activity[:, start:go_index, units], dtype=np.float64)
    n_bins = (prep_act.shape[1] - bin_w) // bin_step + 1
    if n_bins <= 0:
        raise ValueError(
            f"Prep length {prep_act.shape[1]} too short for bin_width={bin_w}, bin_step={bin_step}"
        )
    binned = np.stack(
        [
            prep_act[:, s : s + bin_w].sum(axis=1)
            for s in (bin_step * b for b in range(n_bins))
        ],
        axis=1,
    )
    n_trials, n_bins, n_units = binned.shape
    stacked = np.transpose(binned, (2, 0, 1)).reshape(n_units, n_trials * n_bins)
    mu = stacked.mean(axis=1, keepdims=True)
    sigma = stacked.std(axis=1, keepdims=True) + 1e-12
    stacked = (stacked - mu) / sigma
    stacked = stacked.reshape(n_units, n_trials, n_bins)
    stacked = np.transpose(stacked, (1, 0, 2)).reshape(n_trials, n_units * n_bins)
    return stacked, np.asarray(conditions, dtype=int)


# =============================================================================
# Phase 2 — Core fit
# =============================================================================

def _cv_lda_error(scores: np.ndarray, labels: np.ndarray, n_pcs: int, n_folds: int) -> float:
    cv = StratifiedKFold(n_splits=n_folds, shuffle=False)
    errs: list[float] = []
    for train, test in cv.split(scores[:, :n_pcs], labels):
        lda = LinearDiscriminantAnalysis()
        lda.fit(scores[train, :n_pcs], labels[train])
        pred = lda.predict(scores[test, :n_pcs])
        errs.append(1.0 - float((pred == labels[test]).mean()))
    return float(np.mean(errs))



def do_lda(
    features: np.ndarray,
    conditions: np.ndarray,
    *,
    config: LdaConfig | None = None,
    condition_df: pd.DataFrame | None = None,
) -> LdaResult:
    """
    Shared PCA + LDA core for NKT and RNN rates (Wang PCALDA_NC).

    SR trials only: PCA, CV over PCs up to ``var_explained_cap``, sklearn LDA,
    QR orthonormalization, then project all trials into the first two axes.
    """
    config = config or LdaConfig()
    condition_df = condition_df if condition_df is not None else CONDITION_DF
    conditions = conditions.astype(int)
    sr_mask = conditions <= config.sr_condition_max

    sr_data = features[sr_mask]
    sr_labels = conditions[sr_mask]
    if len(sr_data) < 3 or len(np.unique(sr_labels)) < 2:
        raise ValueError("Need >=3 SR trials and >=2 SR condition classes for PCALDA")

    pca_full = PCA()
    score_sr = pca_full.fit_transform(sr_data)
    explained = np.asarray(pca_full.explained_variance_ratio_, dtype=np.float64)
    cum = np.cumsum(explained)
    n_var_cap = int(np.searchsorted(cum, config.var_explained_cap) + 1)
    n_pcs_max = int(min(score_sr.shape[1], max(n_var_cap, config.min_pcs)))

    # step 4. perform 10-fold CV for PC count (Wang: among PCs covering ≥90% var)
    cv_errors = [
        _cv_lda_error(score_sr, sr_labels, k, config.cv_folds)
        for k in range(1, n_pcs_max + 1)
    ]
    # step 5. select the PC count with the lowest CV error
    n_pcs = max(int(np.argmin(cv_errors)) + 1, config.min_pcs)

    # step 6. perform PCA on the SR data
    pca = PCA(n_components=n_pcs)
    score_sr = pca.fit_transform(sr_data)

    # step 7. perform LDA on the PCA-transformed SR data
    lda = LinearDiscriminantAnalysis()
    lda.fit(score_sr, sr_labels)
    q, _ = np.linalg.qr(lda.scalings_)

    # step 8. project all trials into the first two orthonormal axes
    score_all = pca.transform(features)
    scores_2d = score_all[:, :n_pcs] @ q[:, :2]
    if scores_2d.shape[1] == 1:
        scores_2d = np.column_stack([scores_2d[:, 0], np.zeros(scores_2d.shape[0])])

    # step 9. calculate the CV accuracy for the selected PC count
    cv_accuracy = 1.0 - cv_errors[n_pcs - 1]

    return LdaResult(
        scores_2d=scores_2d,
        labels=_first_reach_labels(conditions, condition_df),
        trial_info=_trial_info(conditions, condition_df),
        cv_accuracy=cv_accuracy,
        conditions=conditions,
        n_pcs=n_pcs,
        pca=pca,
        lda=lda,
        q=q,
        sr_mask=sr_mask,
        trial_features=features,
        pca_var_pct=float(pca.explained_variance_ratio_.sum() * 100.0),
    )


def do_lda_within_theta1(
    features: np.ndarray,
    conditions: np.ndarray,
    *,
    config: LdaConfig | None = None,
    condition_df: pd.DataFrame | None = None,
) -> dict[int, WithinTheta1LdaResult]:
    """Wang within-θ1 panels: for each first-reach direction, LDA on condition IDs.

    Matches ``PCALDA_NC.m`` lines 106–170 (without MATLAB ``fscmrmr``; we use the
    same 90%-variance + CV PC selection as the global fit).
    """
    config = config or LdaConfig()
    condition_df = condition_df if condition_df is not None else CONDITION_DF
    features = np.asarray(features, dtype=np.float64)
    conditions = np.asarray(conditions, dtype=int)
    theta1_all = _first_reach_labels(conditions, condition_df)
    out: dict[int, WithinTheta1LdaResult] = {}

    for t1 in FIRST_REACH_DIRECTIONS:
        mask = theta1_all == int(t1)
        if int(mask.sum()) < 6:
            continue
        feats = features[mask]
        conds = conditions[mask]
        classes = np.unique(conds)
        if classes.size < 2:
            continue

        pca_full = PCA()
        score = pca_full.fit_transform(feats)
        explained = np.asarray(pca_full.explained_variance_ratio_, dtype=np.float64)
        cum = np.cumsum(explained)
        n_var_cap = int(np.searchsorted(cum, config.var_explained_cap) + 1)
        n_pcs_max = int(min(score.shape[1], max(n_var_cap, config.min_pcs)))
        # Stratified CV needs ≥ cv_folds trials per class; fall back if needed.
        n_per_class = min(int((conds == c).sum()) for c in classes)
        n_folds = min(config.cv_folds, n_per_class)
        if n_folds < 2:
            n_pcs = config.min_pcs
            cv_accuracy = float("nan")
        else:
            cv_errors = [
                _cv_lda_error(score, conds, k, n_folds) for k in range(1, n_pcs_max + 1)
            ]
            n_pcs = max(int(np.argmin(cv_errors)) + 1, config.min_pcs)
            cv_accuracy = 1.0 - cv_errors[n_pcs - 1]

        n_pcs = min(n_pcs, feats.shape[0] - 1, feats.shape[1])
        n_pcs = max(n_pcs, 1)
        pca = PCA(n_components=n_pcs)
        score = pca.fit_transform(feats)
        lda = LinearDiscriminantAnalysis()
        lda.fit(score, conds)
        q, _ = np.linalg.qr(lda.scalings_)
        n_ax = min(2, q.shape[1])
        scores_2d = score @ q[:, :n_ax]
        if scores_2d.shape[1] == 1:
            scores_2d = np.column_stack([scores_2d[:, 0], np.zeros(scores_2d.shape[0])])

        out[int(t1)] = WithinTheta1LdaResult(
            theta1=int(t1),
            scores_2d=scores_2d,
            conditions=conds,
            trial_info=_trial_info(conds, condition_df),
            cv_accuracy=float(cv_accuracy),
            n_pcs=int(n_pcs),
        )
    return out


# =============================================================================
# Phase 3 — I/O
# =============================================================================


def lda_npz_paths(tag: str) -> dict[str, Path]:
    """Return ``{npz, figure}`` paths under ``c_outputs/{tag}/`` and ``d_experiments/{tag}/``."""
    return {
        "npz": OUTPUTS_DIR / tag / "analysis" / "lda.npz",
        "figure": run_figures_dir(tag) / "lda.svg",
    }


def save_lda_result(result: LdaResult, npz_path: Path | str) -> Path:
    """Save LDA projection scores and metadata to NPZ."""
    return save_npz(
        npz_path,
        lda_scores=result.scores_2d,
        lda_labels=result.labels,
        lda_conditions=result.conditions,
        lda_cv_accuracy=np.asarray(result.cv_accuracy),
        lda_n_pcs=np.asarray(result.n_pcs),
        lda_pca_var_pct=np.asarray(
            result.pca_var_pct
            if result.pca_var_pct is not None
            else (result.pca.explained_variance_ratio_.sum() * 100.0 if result.pca is not None else np.nan)
        ),
    )


def load_lda_result(
    npz_path: Path | str,
    *,
    condition_df: pd.DataFrame | None = None,
) -> LdaResult:
    """Load saved LDA NPZ into an ``LdaResult`` (sklearn objects are None)."""
    condition_df = condition_df if condition_df is not None else CONDITION_DF
    data = load_npz(npz_path)
    conditions = np.asarray(data["lda_conditions"], dtype=int)
    cv = float(np.asarray(data["lda_cv_accuracy"]).item())
    n_pcs = int(np.asarray(data["lda_n_pcs"]).item()) if "lda_n_pcs" in data else 0
    pca_var = None
    if "lda_pca_var_pct" in data:
        pca_var = float(np.asarray(data["lda_pca_var_pct"]).item())
    return LdaResult(
        scores_2d=np.asarray(data["lda_scores"], dtype=float),
        labels=np.asarray(data["lda_labels"], dtype=int),
        trial_info=_trial_info(conditions, condition_df),
        cv_accuracy=cv,
        conditions=conditions,
        n_pcs=n_pcs,
        pca_var_pct=pca_var,
    )


# =============================================================================
# Phase 4 — Plotting
# =============================================================================


def draw_ellipse_95(ax, pts, color, alpha: float = 0.18) -> None:
    """Draw a 95% confidence ellipse for 2-D scatter points."""
    if len(pts) < 3:
        return
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))
    w, h = 2.0 * np.sqrt(np.maximum(eigvals, 0) * 5.991)
    ell = Ellipse(
        xy=pts.mean(axis=0),
        width=w,
        height=h,
        angle=angle,
        facecolor=color,
        alpha=alpha,
        edgecolor=color,
        linewidth=1.5,
    )
    ax.add_patch(ell)


def _lda_legend_handles() -> tuple[list[Line2D], list[Line2D]]:
    legend_markersize = 10
    direction_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=FIRST_REACH_DIRECTION_COLORS[d],
            markersize=legend_markersize,
            label=f"{d}\N{DEGREE SIGN}",
        )
        for d in sorted(FIRST_REACH_DIRECTION_COLORS)
    ]
    # Markers: o=SR, s=DR CCW (i+6), ^=DR CW (i+12). Display order: SR, DR CW, DR CCW.
    marker_by_variant = {
        v: Line2D(
            [0],
            [0],
            marker=m,
            color="w",
            markerfacecolor="0.45",
            markersize=legend_markersize,
            label=label,
        )
        for v, (m, label) in enumerate(
            zip(CONDITION_VARIANT_MARKERS, ("SR", "DR CCW", "DR CW"))
        )
    }
    marker_handles = [marker_by_variant[0], marker_by_variant[2], marker_by_variant[1]]
    return direction_handles, marker_handles


def plot_lda(
    result: LdaResult,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    save_path: Path | None = None,
    show: bool = False,
    legend: bool = True,
    show_grid: bool = True,
    show_axes: bool = True,
    show_ellipses: bool = True,
) -> plt.Figure:
    """Scatter trials in SR-fit LDA space; optional 95% ellipses per direction."""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figure_size(4, width=FIGURE_WIDTH_IN))
    else:
        fig = ax.figure

    scores = result.scores_2d
    for i, info in enumerate(result.trial_info):
        style = condition_style(int(info["cond_id"]))
        ax.scatter(
            scores[i, 0],
            scores[i, 1],
            color=style["color"],
            marker=style["marker"],
            alpha=0.7,
            s=35,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )

    if show_ellipses:
        for t1 in sorted(FIRST_REACH_DIRECTION_COLORS):
            idx = [i for i, info in enumerate(result.trial_info) if info["t1"] == t1]
            if len(idx) < 3:
                continue
            draw_ellipse_95(ax, scores[idx, :2], FIRST_REACH_DIRECTION_COLORS[t1])

    direction_handles, marker_handles = _lda_legend_handles()
    if show_axes:
        ax.set_xlabel("Orth-LDA dim 1")
        ax.set_ylabel("Orth-LDA dim 2")
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    plot_title = title if title is not None else (
        "Preparatory activity in SR-fit PCALDA space (all trials projected) | "
        f"SR CV acc={result.cv_accuracy:.2f}"
    )
    if plot_title:
        ax.set_title(plot_title)
    if show_grid:
        ax.grid(True, alpha=0.2)
    if legend and own_fig:
        ax.legend(handles=direction_handles + marker_handles, fontsize=FIGURE_FONTSIZE, ncol=2)
    if own_fig:
        fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path)
        if show:
            plt.show()
    return fig


def _style_bl_axes(
    ax: plt.Axes,
    *,
    show_xlabel: bool,
    show_ylabel: bool,
    tick_labelsize: int,
    label_fontsize: int,
) -> None:
    """Show only bottom and left spines with ticks; optional axis labels."""
    ax.set_xlabel("Orth-LDA dim 1" if show_xlabel else "", fontsize=FIGURE_FONTSIZE)
    ax.set_ylabel("Orth-LDA dim 2" if show_ylabel else "", fontsize=FIGURE_FONTSIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["left"].set_visible(True)
    if not show_ylabel:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=tick_labelsize, bottom=True, left=True)


def plot_lda_compare(
    results_by_label: dict[str, LdaResult],
    *,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """1xN grid of preparatory PCALDA scatters (NKT + RNN models)."""
    labels = list(results_by_label.keys())
    n_cols = len(labels)
    marg_left, marg_right, marg_bottom, marg_top = 0.06, 0.28, 0.05, 0.12
    wspace = 0.15
    plot_w_in = FIGURE_WIDTH_IN * (1.0 - marg_left - marg_right)
    panel_side_in = plot_w_in / (n_cols + wspace * max(n_cols - 1, 0))
    compare_height_in = panel_side_in / (1.0 - marg_bottom - marg_top)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=figure_size(compare_height_in, width=FIGURE_WIDTH_IN),
        squeeze=False,
    )
    for ax, _label in zip(axes[0], labels):
        result = results_by_label[_label]
        plot_lda(
            result,
            ax=ax,
            title="",
            legend=False,
            show_grid=False,
            show_axes=False,
            show_ellipses=False,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    direction_handles, marker_handles = _lda_legend_handles()
    legend_kw = dict(
        bbox_transform=fig.transFigure,
        fontsize=FIGURE_FONTSIZE,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.6,
        columnspacing=1.2,
        borderaxespad=0.0,
        ncol=1,
    )
    fig.subplots_adjust(
        left=marg_left,
        right=1.0 - marg_right,
        bottom=marg_bottom,
        top=1.0 - marg_top,
        wspace=wspace,
    )
    for col, col_title in enumerate(labels):
        col_x = 0.5 * (
            axes[0, col].get_position().x0 + axes[0, col].get_position().x1
        )
        title_y = axes[0, col].get_position().y1 + 0.02
        fig.text(
            col_x,
            title_y,
            col_title,
            fontsize=FIGURE_FONTSIZE,
            ha="center",
            va="bottom",
        )
    legend_x = axes[0, -1].get_position().x1 + 0.02
    panel_top = axes[0, 0].get_position().y1
    panel_mid = 0.5 * (
        axes[0, 0].get_position().y0 + axes[0, 0].get_position().y1
    )
    fig.legend(
        handles=marker_handles,
        loc="upper left",
        bbox_to_anchor=(legend_x, panel_top),
        **legend_kw,
    )
    fig.legend(
        handles=direction_handles,
        loc="center left",
        bbox_to_anchor=(legend_x, panel_mid),
        **legend_kw,
    )
    if save_path is not None:
        save_figure(fig, save_path, bbox_inches=None)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_lda_within_theta1_compare(
    within_by_label: dict[str, dict[int, WithinTheta1LdaResult]],
    *,
    save_path: Path | None = None,
    show: bool = False,
    show_ellipses: bool = False,
) -> plt.Figure:
    """Rows = sources, columns = first-reach θ1 (Wang within-θ1 PCALDA panels)."""
    labels = list(within_by_label.keys())
    theta1_list = list(FIRST_REACH_DIRECTIONS)
    n_rows = len(labels)
    n_cols = len(theta1_list)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figure_size(1.6 * n_rows, width=min(FIGURE_WIDTH_IN, 1.35 * n_cols + 1.0)),
        squeeze=False,
    )
    for row, label in enumerate(labels):
        panels = within_by_label[label]
        for col, t1 in enumerate(theta1_list):
            ax = axes[row, col]
            panel = panels.get(int(t1))
            if panel is None:
                ax.set_axis_off()
                continue
            scores = panel.scores_2d
            for i, info in enumerate(panel.trial_info):
                style = condition_style(int(info["cond_id"]))
                ax.scatter(
                    scores[i, 0],
                    scores[i, 1],
                    color=style["color"],
                    marker=style["marker"],
                    alpha=0.75,
                    s=28,
                    edgecolors="white",
                    linewidths=0.3,
                    zorder=3,
                )
            if show_ellipses:
                by_cond: dict[int, list[int]] = {}
                for i, cid in enumerate(panel.conditions):
                    by_cond.setdefault(int(cid), []).append(i)
                for cid, idxs in by_cond.items():
                    if len(idxs) < 3:
                        continue
                    draw_ellipse_95(
                        ax,
                        scores[idxs, :2],
                        condition_style(cid)["color"],
                        alpha=0.12,
                    )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f"{t1}\N{DEGREE SIGN}", fontsize=FIGURE_FONTSIZE, pad=2)
            if col == 0:
                ax.set_ylabel(label, fontsize=FIGURE_FONTSIZE)
            ax.set_aspect("equal", adjustable="datalim")

    direction_handles, marker_handles = _lda_legend_handles()
    legend_kw = dict(
        fontsize=FIGURE_FONTSIZE,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.0,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=(0.02, 0.08, 1, 0.92))
    variant_legend = fig.legend(
        handles=marker_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(marker_handles),
        **legend_kw,
    )
    fig.add_artist(variant_legend)
    fig.legend(
        handles=direction_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=len(direction_handles),
        **legend_kw,
    )
    finish_figure(fig, save_path=save_path, show=show)
    if not show:
        plt.close(fig)
    return fig


def print_lda_summary(
    result: LdaResult,
    *,
    title: str = "LDA PCALDA_NC summary",
    verification: dict[str, Any] | None = None,
) -> None:
    """Print LDA statistics; optional verification dict (e.g. NKT reference checks)."""
    print(title)
    print(f"  n_pcs: {int(result.n_pcs)}")
    if result.pca_var_pct is not None:
        print(f"  pca_var_pct: {result.pca_var_pct:.1f}")
    elif result.pca is not None:
        print(f"  pca_var_pct: {result.pca.explained_variance_ratio_.sum() * 100:.1f}")
    print(f"  cv_accuracy: {result.cv_accuracy:.3f}")
    print(f"  n_trials: {len(result.scores_2d)}")
    if verification is not None:
        print("  verification:")
        for key, value in verification.items():
            print(f"    {key}: {value}")


# =============================================================================
# Convenience wrappers (load → do_lda → save + plot)
# =============================================================================


def analyze_lda(
    tag: str,
    *,
    rates: Rates | None = None,
    split: str = "all",
    condition_df: pd.DataFrame | None = None,
    signal: RolloutSignal = "rates",
    config: LdaConfig | None = None,
    show: bool = False,
) -> dict[str, Any]:
    """Load rollout → go-align → Wang prep → ``do_lda`` → save ``lda.npz`` + ``lda.svg``."""
    condition_df = condition_df if condition_df is not None else CONDITION_DF
    config = config or LdaConfig(neuron_start=None)
    rates = rates or Rates.from_rollout_npz(tag)

    aligned = rates.aligned_rollout_export(alignment="go")
    idx = rates.rollout_dict(split=split)["idx"]
    if signal not in aligned:
        raise ValueError(f"Unknown rollout signal {signal!r}")
    activity = np.asarray(aligned[signal])[idx]
    conditions = np.asarray(aligned["conditions"])[idx]
    features, conditions = bin_wang_go_prep_activity(
        activity,
        conditions,
        dt=float(aligned["dt"]),
        go_pre_s=float(aligned["window_pre"]),
        config=config,
    )

    result = do_lda(features, conditions, config=config, condition_df=condition_df)
    paths = lda_npz_paths(tag)
    save_lda_result(result, paths["npz"])
    plot_lda(result, save_path=paths["figure"], show=show)
    return {"results": result, "figure": paths["figure"], "results_path": paths["npz"]}


def analyze_lda_nkt(
    *,
    nkt_path: Path = NKT_PATH,
    valid_conditions: list[int] | None = None,
    condition_df: pd.DataFrame | None = None,
    config: LdaConfig | None = None,
    show: bool = False,
    tag: str = "nkt",
) -> dict[str, Any]:
    """Load go-aligned NKT (M1) → Wang prep → ``do_lda`` → save ``lda.npz`` + ``lda.svg``."""
    from drnn.constants import GO_COMPARE_PRE_S

    condition_df = condition_df if condition_df is not None else CONDITION_DF
    config = config or LdaConfig(neuron_start=WANG_NKT_NEURON_START)
    rates, conditions = load_nkt_trial_rates(
        nkt_path, valid_conditions=valid_conditions, align="go",
    )
    features, conditions = bin_wang_go_prep_activity(
        rates,
        conditions,
        dt=DT,
        go_pre_s=GO_COMPARE_PRE_S,
        config=config,
    )
    result = do_lda(features, conditions, config=config, condition_df=condition_df)
    paths = lda_npz_paths(tag)
    save_lda_result(result, paths["npz"])
    plot_lda(result, save_path=paths["figure"], show=show)
    return {"results": result, "figure": paths["figure"], "results_path": paths["npz"]}


# Re-export for compare scripts that need the default population figure path
LDA_COMPARE_FIGURE = EXPERIMENTS_DIR / "fig6_lda" / "lda_compare.svg"
LDA_WITHIN_THETA1_FIGURE = EXPERIMENTS_DIR / "fig6_lda" / "lda_within_theta1_compare.svg"
