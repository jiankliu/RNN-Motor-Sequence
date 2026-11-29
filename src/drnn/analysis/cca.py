"""Canonical correlation analysis between RNN rollout rates and NKT."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA

from drnn.constants import GO_COMPARE_PRE_S
from drnn.constants import DT, MO_POST_S, MO_PRE_S, NKT_PATH, OUTPUTS_DIR, run_figures_dir
from drnn.data.data_utils import samples_to_ms, save_npz
from drnn.data.data_utils import anchor_bin_index_from_pre, mo_bin_index, mo_relative_bin_slice
from drnn.utils import save_figure
from drnn.data.dataloader import (
    condition_averages_dict,
    load_nkt_condition_averages,
)

N_PCA = 10
N_CCA = 10
CCA_PRE_MS = 400
CCA_POST_MS = 800
FULL_WINDOW_MS = 1000  # secondary symmetric comparison window


CcaAlign = Literal["mo", "go"]


def _window_pre_s_for_align(align: CcaAlign) -> float:
    if align == "mo":
        return MO_PRE_S
    if align == "go":
        return GO_COMPARE_PRE_S
    raise ValueError(f"Unknown align {align!r}")


def _fit_cca_window(
    rnn_avg: dict[int, np.ndarray],
    nkt_avg: dict[int, np.ndarray],
    conditions: list[int],
    pre_ms: int,
    post_ms: int,
    *,
    align: CcaAlign = "mo",
) -> dict[str, Any]:
    """PCA + CCA on an anchor-aligned window (MO or go cue; ``DT`` timestep)."""
    window_pre_s = _window_pre_s_for_align(align)
    t0, t1 = mo_relative_bin_slice(
        -pre_ms / 1000.0,
        post_ms / 1000.0,
        dt_s=DT,
        window_pre_s=window_pre_s,
    )
    n_bins = next(iter(rnn_avg.values())).shape[0]
    anchor_idx = anchor_bin_index_from_pre(window_pre_s, DT)
    t0 = max(0, t0)
    t1 = min(n_bins, t1)
    n_time = t1 - t0
    bin_ms = samples_to_ms(1, DT)

    rnn_stack = np.concatenate([rnn_avg[cid][t0:t1] for cid in conditions], axis=0)
    nkt_stack = np.concatenate([nkt_avg[cid][t0:t1] for cid in conditions], axis=0)
    rnn_stack -= rnn_stack.mean(axis=0, keepdims=True)
    nkt_stack -= nkt_stack.mean(axis=0, keepdims=True)

    pca_rnn = PCA(n_components=N_PCA).fit_transform(rnn_stack)
    pca_nkt = PCA(n_components=N_PCA).fit_transform(nkt_stack)
    rnn_c, nkt_c = CCA(n_components=N_CCA, max_iter=1000).fit_transform(pca_rnn, pca_nkt)
    cc = np.array([np.corrcoef(rnn_c[:, i], nkt_c[:, i])[0, 1] for i in range(N_CCA)])

    return {
        "window_pre_ms": pre_ms,
        "window_post_ms": post_ms,
        "align": align,
        "canonical_correlations": cc,
        "rnn_cca": rnn_c,
        "nkt_cca": nkt_c,
        "n_time": n_time,
        "time_axis_ms": (np.arange(t0, t1) - anchor_idx) * bin_ms,
        "n_conditions": len(conditions),
    }


def mo_align_cue_on_rates(
    rates: np.ndarray,
    go_indices: np.ndarray,
    events,
    *,
    dt: float = DT,
) -> np.ndarray:
    """Slice cue_on-trained rates to MO-aligned windows (matches grid CCA scoring)."""
    n_pre = int(round(MO_PRE_S / dt))
    n_post = int(round(MO_POST_S / dt))
    n_out = n_pre + n_post
    rt = events["move_onset"].to_numpy(dtype=np.float64) - events["go"].to_numpy(dtype=np.float64)
    centers = np.asarray(go_indices, dtype=int) + np.round(rt / dt).astype(int)
    starts = centers - n_pre
    n_trials, train_len = rates.shape[0], rates.shape[1]
    out = np.empty((n_trials, n_out) + rates.shape[2:], dtype=rates.dtype)
    for i in range(n_trials):
        first = rates[i, 0]
        last = rates[i, train_len - 1]
        start = int(starts[i])
        for j in range(n_out):
            ti = start + j
            if ti < 0:
                out[i, j] = first
            elif ti >= train_len:
                out[i, j] = last
            else:
                out[i, j] = rates[i, ti]
    return out


def score_mo_aligned_cca(
    rates_mo: np.ndarray,
    conditions: np.ndarray,
    *,
    nkt_path: Path = NKT_PATH,
    excitatory_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """CCA summary metrics for MO-aligned RNN rates vs NKT condition averages."""
    conditions = np.asarray(conditions, dtype=int)
    if excitatory_mask is not None:
        from drnn.analysis.excitatory_subset import subset_rates_excitatory

        rates_mo = subset_rates_excitatory(rates_mo, excitatory_mask)
    if not np.isfinite(rates_mo).all():
        return {
            "cc_tight_mean": float("nan"),
            "cc1_tight": float("nan"),
            "cc_full_mean": float("nan"),
            "cc1_full": float("nan"),
        }
    rnn_avg = condition_averages_dict(rates_mo, conditions)
    nkt_avg = load_nkt_condition_averages(nkt_path)
    shared = sorted(set(int(c) for c in np.unique(conditions)) & set(nkt_avg))
    if len(shared) < 2:
        raise ValueError("Need at least 2 shared conditions for CCA")

    try:
        tight = _fit_cca_window(rnn_avg, nkt_avg, shared, CCA_PRE_MS, CCA_POST_MS)
        full = _fit_cca_window(rnn_avg, nkt_avg, shared, FULL_WINDOW_MS, FULL_WINDOW_MS)
    except ValueError:
        return {
            "cc_tight_mean": float("nan"),
            "cc1_tight": float("nan"),
            "cc_full_mean": float("nan"),
            "cc1_full": float("nan"),
        }
    cc_tight = np.asarray(tight["canonical_correlations"], dtype=float)
    cc_full = np.asarray(full["canonical_correlations"], dtype=float)
    return {
        "cc_tight_mean": float(cc_tight.mean()),
        "cc1_tight": float(cc_tight[0]),
        "cc_full_mean": float(cc_full.mean()),
        "cc1_full": float(cc_full[0]),
    }


def softnorm_nkt_condition_averages(
    nkt_path: Path = NKT_PATH,
) -> dict[int, np.ndarray]:
    """Movement-onset condition means after spikes/s soft-normalization.

    Each recorded unit is scaled by its range over all trials and time, in
    spikes/s, before the trials are averaged within condition.
    """
    from drnn.data.data_utils import softnorm
    from drnn.data.dataloader import load_nkt_trial_rates

    rates, conditions = load_nkt_trial_rates(nkt_path, align="mo")
    neurons_first = np.transpose(rates, (2, 0, 1))
    normed = np.transpose(softnorm(neurons_first), (1, 2, 0))
    return condition_averages_dict(normed, conditions)


def _run_cca(
    rnn_rates: np.ndarray,
    rnn_conditions: np.ndarray,
    *,
    nkt_path: Path = NKT_PATH,
    excitatory_mask: np.ndarray | None = None,
    nkt_avg: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    if excitatory_mask is not None:
        from drnn.analysis.excitatory_subset import subset_rates_excitatory

        rnn_rates = subset_rates_excitatory(rnn_rates, excitatory_mask)
    rnn_avg = condition_averages_dict(rnn_rates, rnn_conditions)
    if nkt_avg is None:
        nkt_avg = load_nkt_condition_averages(nkt_path)
    shared = sorted(set(rnn_avg) & set(nkt_avg))
    if len(shared) < 2:
        raise ValueError("Need at least two shared conditions for CCA")

    tight = _fit_cca_window(rnn_avg, nkt_avg, shared, CCA_PRE_MS, CCA_POST_MS)
    full = _fit_cca_window(rnn_avg, nkt_avg, shared, FULL_WINDOW_MS, FULL_WINDOW_MS)
    return {
        "shared_conditions": shared,
        "n_conditions": len(shared),
        "tight": tight,
        "full": full,
    }

def plot_cca(
    results: dict[str, Any],
    *,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """CC spectrum (top) and tight-window dimension time courses (bottom)."""
    tight = results["tight"]
    full = results["full"]
    n_conds = int(results["n_conditions"])

    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
    x_pos = np.arange(1, N_CCA + 1)
    width = 0.35

    ax = fig.add_subplot(gs[0, 0])
    ax.bar(
        x_pos - width / 2,
        tight["canonical_correlations"],
        width,
        color="#2563EB",
        label=f"[{-CCA_PRE_MS}, +{CCA_POST_MS}] ms (mean={tight['canonical_correlations'].mean():.3f})",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.bar(
        x_pos + width / 2,
        full["canonical_correlations"],
        width,
        color="#DC2626",
        label=f"±{FULL_WINDOW_MS} ms (mean={full['canonical_correlations'].mean():.3f})",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set(xlabel="CCA dimension", ylabel="Canonical correlation", ylim=(0, 1.05), xticks=x_pos)
    ax.set_title("CC spectrum")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.15)

    for col, win, color, title in (
        (1, tight, "#2563EB", f"Primary [{-CCA_PRE_MS}, +{CCA_POST_MS}] ms — dim 1"),
        (2, full, "#DC2626", f"Full ±{FULL_WINDOW_MS} ms — dim 1"),
    ):
        ax = fig.add_subplot(gs[0, col])
        n_time = win["n_time"]
        t = win["time_axis_ms"]
        ax.plot(t, win["rnn_cca"][:, 0].reshape(n_conds, n_time).mean(axis=0), color=color, linewidth=2, label="RNN")
        ax.plot(
            t,
            win["nkt_cca"][:, 0].reshape(n_conds, n_time).mean(axis=0),
            color=color,
            linewidth=2,
            linestyle="--",
            label="NKT",
        )
        ax.axvline(0, color="black", linestyle="--", alpha=0.4)
        ax.set(title=title, xlabel="Time rel. MO (ms)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.15)

    ax_dim = fig.add_subplot(gs[1, :])
    n_plot = min(6, N_CCA)
    colors = plt.cm.tab10(np.linspace(0, 1, n_plot))
    t = tight["time_axis_ms"]
    n_time = tight["n_time"]
    for i in range(n_plot):
        ax_dim.plot(
            t,
            tight["rnn_cca"][:, i].reshape(n_conds, n_time).mean(axis=0),
            color=colors[i],
            linewidth=1.5,
            label=f"RNN {i + 1}",
        )
        ax_dim.plot(
            t,
            tight["nkt_cca"][:, i].reshape(n_conds, n_time).mean(axis=0),
            color=colors[i],
            linewidth=1.5,
            linestyle="--",
            alpha=0.7,
        )
    ax_dim.axvline(0, color="black", linestyle="--", alpha=0.4)
    ax_dim.set(
        xlabel="Time rel. MO (ms)",
        ylabel="CCA component",
        title="Primary window — dimension time courses (solid=RNN, dashed=NKT)",
    )
    ax_dim.grid(True, alpha=0.15)

    fig.suptitle(
        f"CCA — RNN vs NKT ({n_conds} conditions, {N_PCA} PCA dims, {N_CCA} CCA comps)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    if show:
        plt.show()
    return fig

def analyze_cca(
    tag: str,
    *,
    split: str = "all",
    nkt_path: Path = NKT_PATH,
    show: bool = False,
) -> dict[str, Any]:
    """Compare RNN rollout rates to NKT via CCA; save NPZ + SVG and return outputs."""
    raise NotImplementedError(
        "analyze_cca is removed; load Rates(short_tag, seed=...) and call _run_cca on .rates"
    )
