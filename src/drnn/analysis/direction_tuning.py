"""Static SR direction tuning analysis during preparatory or execution periods."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    DT,
    FIRST_REACH_DIRECTIONS,
    MO_PRE_S,
    OUTPUTS_DIR,
    SR_CONDITION_IDS,
    VAR_FR_THRESH,
    run_figures_dir,
)
from drnn.data.dataloader import CONDITION_DF
from drnn.data.data_utils import save_npz

from drnn.data.data_utils import TuningPeriod, tuning_window_for_period
from drnn.utils import save_figure

def _window_for_period(period: TuningPeriod) -> tuple[int, int, tuple[float, float]]:
    start, end = tuning_window_for_period(period)
    window_s = (
        float(start * DT - MO_PRE_S),
        float(end * DT - MO_PRE_S),
    )
    return start, end, window_s

def _cosine_design(angles_rad: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(angles_rad)), np.cos(angles_rad), np.sin(angles_rad)])

def _mean_fr_by_t1(
    rates_all: np.ndarray,
    conditions: np.ndarray,
    condition_df: pd.DataFrame,
    *,
    win_start: int,
    win_end: int,
) -> tuple[np.ndarray, np.ndarray, list[int], int, int]:
    """Return (sr_fr, angles_rad, t1_trial_counts, n_trials, n_neurons).

    Uses single-reach trials only (conditions 1–6).
    """
    conditions = conditions.astype(int)
    sr_mask = np.isin(conditions, SR_CONDITION_IDS)
    if not np.any(sr_mask):
        raise ValueError("No single-reach trials (conditions 1–6)")
    rates_all = rates_all[sr_mask]
    conditions = conditions[sr_mask]
    n_trials, _, n_neurons = rates_all.shape
    t1_per_trial = np.array([int(condition_df.at[int(c), "theta1"]) for c in conditions], dtype=int)
    window_fr_trials = rates_all[:, win_start:win_end, :].mean(axis=1)
    angles_rad = np.radians(np.array(FIRST_REACH_DIRECTIONS, dtype=float))

    sr_fr = np.zeros((len(FIRST_REACH_DIRECTIONS), n_neurons))
    t1_trial_counts: list[int] = []
    for i, t1 in enumerate(FIRST_REACH_DIRECTIONS):
        mask = t1_per_trial == t1
        count = int(mask.sum())
        t1_trial_counts.append(count)
        if count == 0:
            raise ValueError(f"No trials for first-reach direction {t1} deg")
        sr_fr[i] = window_fr_trials[mask].mean(axis=0)

    return sr_fr, angles_rad, t1_trial_counts, n_trials, n_neurons

def _fit_direction_tuning(
    rates: np.ndarray,
    conditions: np.ndarray,
    condition_df: pd.DataFrame,
    *,
    period: TuningPeriod,
) -> dict[str, Any]:
    win_start, win_end, window_s = _window_for_period(period)
    sr_fr, angles_rad, t1_trial_counts, n_trials, n_neurons = _mean_fr_by_t1(
        rates,
        conditions,
        condition_df,
        win_start=win_start,
        win_end=win_end,
    )

    design = _cosine_design(angles_rad)
    coef, _, _, _ = np.linalg.lstsq(design, sr_fr, rcond=None)
    _, b1, b2 = coef

    pred = design @ coef
    ss_res = np.sum((sr_fr - pred) ** 2, axis=0)
    ss_tot = np.sum((sr_fr - sr_fr.mean(axis=0)) ** 2, axis=0)
    r2 = np.where(ss_tot > 1e-15, 1.0 - ss_res / ss_tot, 0.0)

    mean_fr = sr_fr.mean(axis=0)
    bad = (mean_fr < ACTIVE_MEAN_RATE_MIN) | (sr_fr.var(axis=0) < VAR_FR_THRESH)
    r2[bad] = 0.0

    theta_pd_rad = np.arctan2(b2, b1) % (2 * np.pi)
    theta_pd_rad[bad] = np.nan

    return {
        "r2": r2,
        "theta_pd_rad": theta_pd_rad,
        "theta_pd_deg": np.degrees(theta_pd_rad),
        "n_neurons": n_neurons,
        "n_valid": int(np.isfinite(theta_pd_rad).sum()),
        "n_trials": n_trials,
        "t1_trial_counts": t1_trial_counts,
        "period": period,
        "window_s": window_s,
    }

def _direction_tuning_output_paths(tag: str, *, period: TuningPeriod) -> dict[str, Path]:
    stem = "direction_tuning" if period == "prep" else f"direction_tuning_{period}"
    return {
        "figure_svg": run_figures_dir(tag) / f"{stem}.svg",
        "results": OUTPUTS_DIR / tag / "analysis" / f"{stem}.npz",
    }

def plot_direction_tuning(
    results: dict[str, Any],
    *,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """R2 histogram (left) and PD polar histogram (right)."""
    r2 = results["r2"]
    theta_pd_rad = results["theta_pd_rad"]
    pds = theta_pd_rad[np.isfinite(theta_pd_rad)]
    window_s = results["window_s"]
    period_label = "preparatory" if results["period"] == "prep" else "execution"
    title = f"{window_s[0]:.2f} to {window_s[1]:.2f} s rel MO ({period_label})"

    fig = plt.figure(figsize=(11, 4.5))
    ax_r2 = fig.add_subplot(1, 2, 1)
    ax_r2.hist(r2, bins=np.linspace(0, 1, 41), color="steelblue", edgecolor="white", alpha=0.85)
    ax_r2.set(xlabel="Cosine tuning R2", ylabel="Number of neurons", title=f"R2 (n={len(r2)})")

    ax_polar = fig.add_subplot(1, 2, 2, projection="polar")
    if pds.size:
        ax_polar.hist(pds, bins=36, color="steelblue", alpha=0.75)
    ax_polar.set_title(f"PD polar histogram (n={pds.size})", y=1.08)

    fig.suptitle(f"Direction tuning ({title})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    if show:
        plt.show()
    return fig

def analyze_direction_tuning(
    rates: np.ndarray,
    conditions: np.ndarray,
    *,
    condition_df: pd.DataFrame | None = None,
    tag: str,
    period: TuningPeriod = "prep",
    show: bool = False,
) -> dict[str, Any]:
    """Fit direction tuning, save NPZ + SVG, and return results with figure."""
    condition_df = condition_df if condition_df is not None else CONDITION_DF

    # Step 1: fit direction tuning
    results = _fit_direction_tuning(
        rates,
        conditions,
        condition_df,
        period=period,
    )

    paths = _direction_tuning_output_paths(tag, period=period)

    # Step 2: save tuning
    save_npz(
        paths["results"],
        r2=results["r2"],
        theta_pd_rad=results["theta_pd_rad"],
        theta_pd_deg=results["theta_pd_deg"],
        period=np.asarray(results["period"]),
        window_s=np.asarray(results["window_s"]),
        n_neurons=np.asarray(results["n_neurons"]),
        n_trials=np.asarray(results["n_trials"]),
        t1_trial_counts=np.asarray(results["t1_trial_counts"]),
    )

    # Step 3: save figure
    fig = plot_direction_tuning(results, save_path=paths["figure_svg"], show=show)

    print(f"Direction tuning ({period}): {results['n_valid']}/{results['n_neurons']} neurons with fitted PD")
    return {"results": results, "fig": fig, **paths}
