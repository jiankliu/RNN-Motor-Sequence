"""
jPCA pipeline (Churchland / Sussillo et al. 2015 style).

NKT and RNN rollouts both use 100 Hz movement-onset-aligned condition means,
Churchland softnorm + optional subtract cross-condition mean (default on),
a configurable MO-relative window, PCA, derivative / dt, and constrained
skew-symmetric least squares.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from drnn.constants import (
    CONDITION_IDS,
    DT,
    MO_PRE_S,
    NKT_PATH,
    OUTPUTS_DIR,
    condition_style,
    run_figures_dir,
)
from drnn.data.data_utils import load_npz, save_npz, softnorm
from drnn.jpca import JPCA
from drnn.jpca.regression import skew_sym_regress
from drnn.utils import save_figure

JPCA_WINDOW_MS = (-300, 250)
JPCA_NUM_PCS = 12
JPCA_NUM_JPCS = 6


def jpca_window_slug(window_ms: tuple[int, int]) -> str:
    """Filesystem-safe label for an MO-relative window, e.g. (-200, 300) -> m200_p300."""
    t0, t1 = int(window_ms[0]), int(window_ms[1])
    return f"m{abs(t0)}_p{t1}"


def jpca_artifact_dirs(
    analysis_base: Path,
    figures_base: Path,
    *,
    subtract_cc_mean: bool = True,
) -> tuple[Path, Path]:
    """Return analysis and figure dirs for jPCA (no window-slug subfolder)."""
    if subtract_cc_mean:
        return analysis_base, figures_base
    sub = "jpca_nominsub"
    return analysis_base / sub, figures_base / sub


# =============================================================================
# jPCA functions
# =============================================================================

def skew_fit_r2(
    m_skew: np.ndarray,
    x_state_flat: np.ndarray,
    x_dot_flat: np.ndarray,
) -> float:
    x_dot_pred = (m_skew @ x_state_flat.T).T
    ss_res = np.sum((x_dot_flat - x_dot_pred) ** 2)
    ss_tot = np.sum((x_dot_flat - x_dot_flat.mean(axis=0)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def _top_skew_freqs_hz(m_skew: np.ndarray, *, n: int = 6) -> list[float]:
    eig_vals = np.linalg.eigvals(m_skew)
    idx = np.argsort(-np.abs(eig_vals.imag))
    return [
        float(ev.imag / (2 * np.pi))
        for ev in eig_vals[idx]
        if abs(ev.imag) > 1e-10
    ][:n]



def print_jpca_summary(
    result_or_path: dict[str, Any] | Path | str,
    *,
    title: str = "jPCA summary",
) -> dict[str, Any]:
    """Print jPCA statistics from an in-memory result or a saved NPZ."""
    result = load_npz(result_or_path) if isinstance(result_or_path, (str, Path)) else result_or_path

    def _get(key: str, default: Any = None) -> Any:
        if key in result:
            return result[key]
        return default

    conditions = _get("conditions", [])
    stats: dict[str, Any] = {
        "n_conditions": int(_get("n_conditions", len(conditions))),
    }
    if _get("window_ms") is not None:
        stats["window_ms"] = list(np.asarray(result["window_ms"]).tolist())
    if _get("mo_idx") is not None:
        stats["mo_idx"] = int(np.asarray(result["mo_idx"]).item())
    if _get("dt_s") is not None:
        stats["dt_s"] = float(np.asarray(result["dt_s"]).item())
    if _get("pca_var_pct") is not None:
        stats["pca_var_pct"] = float(np.asarray(result["pca_var_pct"]).item())
    jpca_var = _get("jpca_var_captured", _get("jpca_variance"))
    if jpca_var is not None:
        stats["jpca_var_captured"] = np.asarray(jpca_var, dtype=float).tolist()
    if _get("top_freqs_hz") is not None:
        freqs = np.asarray(result["top_freqs_hz"], dtype=float)
        stats["top_freqs_hz"] = freqs[freqs != 0].tolist() if freqs.size else []
    if _get("r2_skew") is not None:
        stats["r2_skew"] = float(np.asarray(result["r2_skew"]).item())
    if _get("subtract_cc_mean") is not None:
        stats["subtract_cc_mean"] = bool(np.asarray(result["subtract_cc_mean"]).item())

    print(title)
    for key, value in stats.items():
        if key == "top_freqs_hz":
            print(f"  {key}: {[f'{f:.2f}' for f in value[:3]]}")
        elif key == "jpca_var_captured":
            print(f"  {key}: {np.round(value, 4).tolist()}")
        else:
            print(f"  {key}: {value}")
    return stats

# =============================================================================
# Plot
# =============================================================================


def plot_jpca(
    result_or_path: dict[str, Any] | Path | str,
    *,
    save_path: Path | str | None = None,
    show: bool = False,
    title: str | None = None,
) -> plt.Figure:
    """Plot jPCA trajectories from an in-memory result dict or NPZ path."""
    result = load_npz(result_or_path) if isinstance(result_or_path, (str, Path)) else result_or_path
    projected = result.get("projected", result.get("jpca_projected"))
    conditions = result.get("conditions", result.get("jpca_conditions"))
    if projected is None or conditions is None:
        raise KeyError("result must contain projected/conditions (or jpca_projected/jpca_conditions)")

    fig, ax = plt.subplots(figsize=(7, 6))
    for traj, cid in zip(projected, conditions):
        style = condition_style(int(cid))
        data = traj[:, [0, 1]]
        ax.plot(
            data[:, 0],
            data[:, 1],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.6,
        )
        ax.scatter(
            data[0, 0],
            data[0, 1],
            color=style["color"],
            marker=style["marker"],
            s=28,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
    win = result.get("window_ms")
    if title is None:
        if win is not None:
            win = tuple(int(x) for x in np.asarray(win).tolist())
            title = f"jPCA [{win[0]}, {win[1]}] ms rel. MO"
        else:
            title = "jPCA of condition-mean activity"
    ax.set_title(title)
    ax.set_xlabel("jPC1")
    ax.set_ylabel("jPC2")
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    if show:
        plt.show()
    return fig

# =============================================================================
# MAIN JPCA FUNCTION
# =============================================================================

def run_jpca(
    rates: np.ndarray,
    conditions: np.ndarray,
    layout: str = "trials_first",
    *,
    dt_s: float = DT,
    window_ms: tuple[int, int] = JPCA_WINDOW_MS,  # define the pre and post go window
    num_pcs: int = JPCA_NUM_PCS,  # define the number of PCs to use
    num_jpcs: int = JPCA_NUM_JPCS,  # define the number of JPCs to use
    window_pre_s: float = MO_PRE_S,
    subtract_cc_mean: bool = True,
    align_window_start: bool = False,
    condition_ids: Sequence[int] | None = None,
    show: bool = False,
    save_path: Path | str | None = None,
    npz_path: Path | str | None = None,
) -> dict[str, Any]:
    """Fit jPCA on preprocessed condition-mean trajectories.

    Parameters
    ----------
    window_pre_s :
        Seconds before movement onset in ``rates`` (``MO_PRE_S`` for MO-aligned grids).
    subtract_cc_mean :
        If True (default), subtract the cross-condition mean at each time bin
        (Churchland-style). Set False to match Sussillo et al. analyses that
        keep shared across-condition structure.
    align_window_start :
        If True, subtract each condition's window-start state from its full
        trajectory (after ``subtract_cc_mean``). Forces all prep onsets to zero
        before PCA / jPCA.
    save_path :
        Optional path for the jPCA figure.
    npz_path :
        Optional path for saving array results via ``save_npz``.
    """

    ### ---------------------- PREPROCESSING ---------------------- ###

    # step1. convert rates to the correct layout
    rates = np.asarray(rates, dtype=float).copy()
    conditions = np.asarray(conditions, dtype=int)
    if layout == "trials_first":
        rates = np.transpose(rates, (2, 0, 1))

    # step2. softnorm on trial-level binned rates (all kept trials × bins per neuron)
    normed_rates = softnorm(rates)

    # step2. condition average (fixed SR+DR order; SR included in softnorm pool)
    cond_ids = np.asarray(
        [
            cid
            for cid in (condition_ids if condition_ids is not None else CONDITION_IDS)
            if np.any(conditions == cid)
        ],
        dtype=int,
    )
    conditional_normed = np.stack(
        [normed_rates[:, conditions == cid, :].mean(axis=1) for cid in cond_ids],
        axis=1,
    )

    # step3. optional subtract cross-condition mean
    if subtract_cc_mean:
        conditional_normed -= np.mean(conditional_normed, axis=1, keepdims=True)

    # step 4. get the anchor index (movement onset at window_pre_s on the rates grid)
    start_idx = int(round((window_pre_s + window_ms[0] / 1000.0) / dt_s))
    end_idx = int(round((window_pre_s + window_ms[1] / 1000.0) / dt_s))
    X = conditional_normed[:, :, start_idx:end_idx]
    if align_window_start:
        X = X - X[:, :, 0:1]
    n_neurons, n_conds, n_time = X.shape

    ### ---------------------- FIT jPCA ---------------------- ###

    # step 4. do PCA
    x_flat = X.transpose(1, 2, 0).reshape(-1, n_neurons)  # (n_conds * n_time, n_neurons)
    full_data_var = float(np.sum(np.var(x_flat, axis=0)))
    pca = PCA(n_components=min(num_pcs, n_neurons, x_flat.shape[0]))
    x_pca = pca.fit_transform(x_flat)
    n_pcs_fit = pca.n_components_
    processed = list(x_pca.reshape(n_conds, n_time, -1))  # list of (n_time, n_pcs)

    # step 5. compute the state and dot product
    x_state = np.stack([traj[:-1] for traj in processed], axis=0)
    x_dot = np.diff(np.stack(processed, axis=0), axis=1) / dt_s
    x_state_flat = x_state.reshape(-1, n_pcs_fit)
    x_dot_flat = x_dot.reshape(-1, n_pcs_fit)

    # step 6. fit the jPCA model
    jpca = JPCA(num_jpcs=num_jpcs)
    m_skew = skew_sym_regress(x_state_flat, x_dot_flat)
    jpca.M_skew = m_skew
    jpca.full_data_var = full_data_var
    jpca.jpcs = jpca._calculate_jpcs(m_skew)
    jpca.align_jpcs(processed)
    projected, jpca_var = jpca.project(processed)
    r2_skew = skew_fit_r2(m_skew, x_state_flat, x_dot_flat)

    # summarize the results (saved fields are enough for print_jpca_summary)
    pca_var = np.asarray(pca.explained_variance_, dtype=float)
    pca_var_pct = (
        float(np.sum(pca_var) / full_data_var * 100.0) if full_data_var > 0 else float("nan")
    )
    mo_idx = int(round(window_pre_s / dt_s))
    top_freqs_hz = _top_skew_freqs_hz(m_skew)
    jpca_var_captured = np.asarray(jpca_var, dtype=float).tolist()
    summary = {
        "model": jpca,
        "projected": projected,
        "conditions": cond_ids,
        "n_conditions": int(len(cond_ids)),
        "full_variance": full_data_var,
        "pca_variance": pca_var,
        "pca_var_pct": pca_var_pct,
        "jpca_variance": jpca_var,
        "jpca_var_captured": jpca_var_captured,
        "window_ms": window_ms,
        "mo_idx": mo_idx,
        "dt_s": dt_s,
        "r2_skew": r2_skew,
        "top_freqs_hz": top_freqs_hz,
        "subtract_cc_mean": bool(subtract_cc_mean),
        "align_window_start": bool(align_window_start),
    }

    if npz_path is not None:
        save_npz(
            npz_path,
            projected=np.stack(projected, axis=0),
            conditions=cond_ids,
            n_conditions=summary["n_conditions"],
            full_variance=full_data_var,
            pca_variance=pca_var,
            pca_var_pct=pca_var_pct,
            jpca_variance=jpca_var,
            jpca_var_captured=jpca_var_captured,
            window_ms=window_ms,
            mo_idx=mo_idx,
            dt_s=dt_s,
            r2_skew=r2_skew,
            top_freqs_hz=top_freqs_hz,
            subtract_cc_mean=bool(subtract_cc_mean),
            align_window_start=bool(align_window_start),
        )

    if save_path is not None or show:
        plot_jpca(summary, save_path=save_path, show=show)
    return summary


def run_jpca_from_nkt(
    *,
    nkt_path: Path = NKT_PATH,
    tag: str = "nkt",
    window_ms: tuple[int, int] = JPCA_WINDOW_MS,
    num_pcs: int = 12,
    num_jpcs: int = JPCA_NUM_JPCS,
    show: bool = False,
) -> dict[str, Any]:
    """Load MO-aligned NKT trial rates → fit jPCA → save ``jpca.npz``."""
    from drnn.data.dataloader import load_nkt_trial_rates

    rates, conditions = load_nkt_trial_rates(nkt_path, align="mo")
    npz_path = OUTPUTS_DIR / tag / "analysis" / "jpca.npz"
    return run_jpca(
        rates,
        conditions,
        layout="trials_first",
        window_ms=window_ms,
        window_pre_s=MO_PRE_S,
        num_pcs=num_pcs,
        num_jpcs=num_jpcs,
        show=show,
        npz_path=npz_path,
    )


def plot_jpca_from_nkt(
    *,
    tag: str = "nkt",
    show: bool = False,
) -> dict[str, Path]:
    """Load saved NKT jPCA NPZ and write the figure."""
    npz_path = OUTPUTS_DIR / tag / "analysis" / "jpca.npz"
    fig_path = run_figures_dir(tag) / "jpca.svg"
    plot_jpca(npz_path, save_path=fig_path, show=show)
    return {"figure": fig_path, "results": npz_path}

