"""
Regression Analysis — Wang et al. Fig 5 Replication
====================================================

Fits four directional tuning models to each unit's soft-normalized,
condition-averaged firing rate in 200 ms sliding windows across DR trials.

Forward pipeline
----------------
  Phase 1  prep_softn          bin trials → softnorm → condition average
  Phase 2  _fit_tuning_model    four cosine models, one (unit, bin)
  Phase 3  run_regression_onfr  observed + permutation fits
  Phase 4  plot_regression (+ from_nkt / from_rollout entry points)

Public API
  - plot_regression_from_nkt / plot_regression_from_rollout  (load NPZ + plot)
  - run_regression_onfr  (core fitting on ``RegressionPrep``)
  - load_regression_results / compute_regression_stats / plot_regression
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from scipy.optimize import least_squares
import warnings

warnings.filterwarnings("ignore")

from drnn.constants import (
    CANONICAL_SEED,
    CONDITION_IDS,
    DR_CONDITION_IDS,
    DT,
    EXPERIMENTS_DIR,
    MO_POST_S,
    MO_PRE_S,
    NKT_PATH,
    OUTPUTS_DIR,
    RolloutCheckpoint,
    run_figures_dir,
    rnn_rollout_checkpoint_path,
)
from drnn.data.dataloader import CONDITION_DF
from drnn.data.rates import Rates
from drnn.data.data_utils import ms_to_samples, save_npz
from drnn.data.generation import load_event
from drnn.utils import (
    FIGURE_DPI,
    FIGURE_FONTSIZE,
    FIGURE_WIDTH_IN,
    GO_MARKER_SIZE,
    MO_LINEWIDTH,
    figure_size,
    save_figure,
)
from drnn.utils.permute import permutest

# ---------------------------------------------------------------------------
# Constants and types
# ---------------------------------------------------------------------------
REG_BIN_WIDTH_MS = 200.0
REG_BIN_STEP_MS = 20.0
REG_QUICK_BIN_STEP_MS = 50.0
REG_QUICK_N_NEURONS = 100
REG_SAMPLE_FS = 1.0 / DT  # 100 Hz — NKT cached NPZ and RNN rollouts
SOFTNORM_EPS = 5.0
N_PERMS = 1000
REG_NEURON_PROGRESS_STEP = 20
NUM_WORKERS = 16
RatesLayout = Literal["neurons_first", "trials_first"]
TuningModelName = Literal["single", "additive", "multiplicative", "full"]

_MODEL_NPARAMS: dict[TuningModelName, int] = {
    "single": 3,
    "additive": 4,
    "multiplicative": 4,
    "full": 5,
}
_R2_KEYS = ("r2_single", "r2_add", "r2_mul", "r2_full")
_LEGACY_EMBEDDED_KEYS = frozenset(
    {
        "chance_a1",
        "chance_a2",
        "chance_b",
        "chance_a1_se",
        "chance_a2_se",
        "chance_b_se",
        "n_perms",
        "perm_coeff_a1",
        "perm_coeff_a2",
        "perm_coeff_b",
        *(f"perm_{key}" for key in _R2_KEYS),
    }
)
_PLOT_SMOOTH_WINDOW = 5
_PERMUTEST_KWARGS = {
    "dependent_samples": True,
    "p_threshold": 0.01,
    "num_permutations": 1000,
    "two_sided": True,
    "bonferroni_correction": 1,
    "final_p_threshold": 0.05,
}


# =============================================================================
# data classes
# =============================================================================

# regression prep, inputs to the tuning model fitter
@dataclass(frozen=True)
class RegressionPrep:
    """Output of Phase 1: binned softnorm rates ready for tuning fits."""
    fr_stack: np.ndarray  # (n_dr_conds, n_bins, n_units)
    theta1: np.ndarray
    theta21: np.ndarray
    dr_cond_ids: list[int]
    neuron_indices: np.ndarray
    bin_time: np.ndarray  # s relative to MO; center of each sliding window


def subsample_regression_prep(
    prep: RegressionPrep,
    *,
    n_neurons: int = REG_QUICK_N_NEURONS,
    seed: int = CANONICAL_SEED,
) -> RegressionPrep:
    """Randomly subsample units for the quick regression diagnostic."""
    n_total = int(prep.fr_stack.shape[2])
    if n_neurons <= 0 or n_neurons >= n_total:
        return prep
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(n_total, size=n_neurons, replace=False))
    return RegressionPrep(
        fr_stack=prep.fr_stack[:, :, pick],
        theta1=prep.theta1,
        theta21=prep.theta21,
        dr_cond_ids=prep.dr_cond_ids,
        neuron_indices=np.asarray(prep.neuron_indices[pick], dtype=int),
        bin_time=prep.bin_time,
    )

# tuning fit result, for a single tuning model
@dataclass(frozen=True)
class TuningFitResult:
    adj_r2: float
    a1: float
    a2: float | None = None
    b: float | None = None
    theta_pd: float = 0.0
    c: float = 0.0


# =============================================================================
# Phase 1 — Preprocess (shared by NKT and RNN)
#   rates → sliding-window bin per trial → softnorm → condition average → RegressionPrep
# =============================================================================

def _softnorm(data: np.ndarray, *, eps: float = SOFTNORM_EPS) -> np.ndarray:
    """Per-unit min-max normalization (Double_Reach/tools/softnorm.m)."""
    n_units = data.shape[0]
    flat = data.reshape(n_units, -1)
    flat_boosted = flat * 1000 # multiply by 1000 to convert to Hz
    scale = flat_boosted.max(axis=1) - flat_boosted.min(axis=1) + eps
    return (flat_boosted / scale[:, None]).reshape(data.shape)


def prep_softn(
    rates: np.ndarray,
    conditions: np.ndarray,
    *,
    layout: RatesLayout = "trials_first",
    bin_width_ms: float = REG_BIN_WIDTH_MS,
    bin_step_ms: float = REG_BIN_STEP_MS,
    sample_fs: float = REG_SAMPLE_FS,
    condition_ids: Sequence[int] | None = None,
    dr_condition_ids: Sequence[int] | None = None,
) -> RegressionPrep:
    """
    Shared Fig. 5 regression prep for NKT and RNN.

    Matches ``Double_Reach/tools/prep_softn.m``: bin each trial, softnorm at
    trial level (scale uses all trials × bins per neuron), then condition average.

    ``rates`` layout:
      - ``trials_first``: ``(n_trials, n_time, n_units)`` — RNN rollouts
      - ``neurons_first``: ``(n_units, n_trials, n_time)`` — NKT

    Defaults use Wang 1–18 / DR 7–18. Pass ``condition_ids`` / ``dr_condition_ids``
    to include extra DR offsets (e.g. 19–36).
    """
    condition_ids = [int(c) for c in (condition_ids if condition_ids is not None else CONDITION_IDS)]
    dr_condition_ids = [
        int(c) for c in (dr_condition_ids if dr_condition_ids is not None else DR_CONDITION_IDS)
    ]
    extra_dr = [cid for cid in dr_condition_ids if cid not in condition_ids]
    if extra_dr:
        raise ValueError(f"dr_condition_ids not in condition_ids: {extra_dr}")

    conditions = np.asarray(conditions, dtype=int)
    rates = np.asarray(rates)
    keep = np.isin(conditions, condition_ids)
    if layout == "trials_first":
        rates = rates[keep]
        conditions = conditions[keep]
        rates = np.transpose(rates, (2, 0, 1))
    else:
        rates = rates[:, keep]
        conditions = conditions[keep]

    missing = [cid for cid in condition_ids if not np.any(conditions == cid)]
    if missing:
        raise ValueError(f"Missing regression conditions: {missing}")

    n_neurons, n_trials, n_time = rates.shape

    mo_sample_idx = int(round(MO_PRE_S * sample_fs))
    mo_post_samples = int(round(MO_POST_S * sample_fs))
    expected_len = mo_sample_idx + 1 + mo_post_samples
    if n_time <= mo_sample_idx:
        raise ValueError(
            f"rates time axis length {n_time} must exceed MO index {mo_sample_idx} "
            f"({MO_PRE_S} s pre at {sample_fs} Hz)"
        )
    if n_time > expected_len:
        rates = rates[:, :, :expected_len]
        n_time = expected_len

    # step3. bin width and step samples
    bin_width_samples = ms_to_samples(bin_width_ms, 1.0 / sample_fs)
    bin_step_samples = ms_to_samples(bin_step_ms, 1.0 / sample_fs)
    n_bins = (n_time - bin_width_samples) // bin_step_samples + 1
    bin_time = (
        np.arange(n_bins, dtype=float) * (bin_step_ms / 1000.0)
        + (bin_width_ms / 1000.0) / 2.0
        - MO_PRE_S
    )
    
    # step4. bin each trial (MATLAB: sum then *1000/bin_w ≡ mean * 1000 for Hz)
    binned_trials = np.zeros((n_neurons, n_trials, n_bins), dtype=np.float64)
    for i in range(n_bins):
        start = i * bin_step_samples
        end = start + bin_width_samples
        binned_trials[:, :, i] = rates[:, :, start:end].mean(axis=2)

    # step5. softnorm on trial-level binned rates (all kept trials × bins per neuron)
    binned_trials = _softnorm(binned_trials)

    # step6. condition average (SR included in softnorm pool)
    binned = np.stack(
        [binned_trials[:, conditions == cid, :].mean(axis=1) for cid in condition_ids],
        axis=1,
    )  # (n_units, n_conditions, n_bins)

    # step7. stack DR conditions
    cid_to_idx = {cid: i for i, cid in enumerate(condition_ids)}
    dr_cond_ids = list(dr_condition_ids)
    theta1_deg: list[float] = []
    theta21_deg: list[float] = []
    dr_slices: list[np.ndarray] = []

    for cid in dr_cond_ids:
        dr_slices.append(binned[:, cid_to_idx[cid], :].T)  # (n_bins, n_units)
        row = CONDITION_DF.loc[cid]
        if pd.isna(row["theta21"]):
            raise ValueError(f"condition {cid} has no theta21")
        theta1_deg.append(int(row["theta1"]))
        theta21_deg.append(int(row["theta21"]))

    fr_stack = np.stack(dr_slices, axis=0)  # (n_dr_conds, n_bins, n_units)

    return RegressionPrep(
        fr_stack=fr_stack,
        theta1=np.asarray(np.radians(theta1_deg), dtype=np.float64),
        theta21=np.asarray(np.radians(theta21_deg), dtype=np.float64),
        dr_cond_ids=dr_cond_ids,
        neuron_indices=np.arange(n_neurons, dtype=int),
        bin_time=bin_time,
    )


def load_nkt_for_regression(nkt_path: Path = NKT_PATH) -> RegressionPrep:
    """Load cached 100 Hz NKT trials and build ``RegressionPrep``."""
    from drnn.data.dataloader import load_nkt_trial_rates

    rates, conditions = load_nkt_trial_rates(nkt_path)
    return prep_softn(rates, conditions, layout="trials_first")


def regression_quick_stem(*, checkpoint: RolloutCheckpoint = "mse") -> str:
    """Filename stem for quick full-model-only regression fits."""
    return "regression_quick" if checkpoint == "mse" else "regression_quick_cca"


def regression_npz_stem(*, test: bool = False, checkpoint: RolloutCheckpoint = "mse") -> str:
    """Filename stem for saved observed regression fits."""
    if test:
        return "regression_test"
    return "regression" if checkpoint == "mse" else f"regression_{checkpoint}"


def regression_perm_npz_stem(*, test: bool = False, checkpoint: RolloutCheckpoint = "mse") -> str:
    """Filename stem for saved permutation null fits."""
    return regression_npz_stem(test=test, checkpoint=checkpoint).replace(
        "regression", "regression_perm", 1
    )


def regression_npz_paths(
    tag: str,
    *,
    test: bool = False,
    checkpoint: RolloutCheckpoint = "mse",
) -> dict[str, Path]:
    """Return ``fits`` and ``perm`` NPZ paths under ``c_outputs/{tag}/analysis/``."""
    analysis = OUTPUTS_DIR / tag / "analysis"
    return {
        "fits": analysis / f"{regression_npz_stem(test=test, checkpoint=checkpoint)}.npz",
        "perm": analysis / f"{regression_perm_npz_stem(test=test, checkpoint=checkpoint)}.npz",
    }


def _perm_sibling_path(fits_path: Path | str) -> Path:
    """Map ``regression*.npz`` to matching ``regression_perm*.npz``."""
    fits_path = Path(fits_path)
    perm_stem = fits_path.stem.replace("regression", "regression_perm", 1)
    return fits_path.with_name(f"{perm_stem}{fits_path.suffix}")


# =============================================================================
# Phase 2 — Tuning model fitters (one unit, one time bin)
#   fr (n_dr_conds,) + θ1, θ21 → four adjusted R² values
# =============================================================================

# generate the predicted firing rate for a given tuning model
def predict_tuning(
    model: TuningModelName,
    params: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
) -> np.ndarray:
    """Forward pass for one of the four Wang et al. cosine models."""
    theta_pd, c = params[-2], params[-1]
    cos1 = np.cos(theta1_rad - theta_pd)
    cos21 = np.cos(theta21_rad - theta_pd)

    if model == "single":
        a1 = params[0]
        return a1 * cos1 + c
    if model == "additive":
        a1, a2 = params[0], params[1]
        return a1 * cos1 + a2 * cos21 + c
    if model == "multiplicative":
        a1, b = params[0], params[1]
        return a1 * cos1 + b * cos21 * cos1 + c
    if model == "full":
        a1, a2, b = params[0], params[1], params[2]
        return a1 * cos1 + a2 * cos21 + b * cos21 * cos1 + c
    raise ValueError(f"Invalid model: {model}")


def _initial_guess(n_params: int, fr_values: np.ndarray) -> list[float]:
    coef = [np.random.randn() * 0.5 for _ in range(n_params - 2)]
    return coef + [float(np.random.uniform(0, 2 * np.pi)), float(np.mean(fr_values))]


# fit a single tuning model to the data
def _fit_tuning_model(
    model: TuningModelName,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    fr_values: np.ndarray,
    n_starts: int = 500,
) -> TuningFitResult:
    """Nonlinear least-squares fit for a single tuning model."""
    n_params = _MODEL_NPARAMS[model]
    n_obs = len(fr_values)
    best_cost = np.inf
    best_params = None
    
    # repeat the fit n_starts times
    for _ in range(n_starts):
        x0 = _initial_guess(n_params, fr_values)

        def residuals(p):
            return predict_tuning(model, p, theta1_rad, theta21_rad) - fr_values

        try:
            result = least_squares(residuals, x0, method="lm", max_nfev=2000)
            if result.cost < best_cost:
                best_cost = result.cost
                best_params = result.x
        except Exception:
            continue
    
    if best_params is None:
        return TuningFitResult(-1.0, 0.0)
    
    # calculate the adjusted R²
    ss_tot = np.sum((fr_values - np.mean(fr_values)) ** 2)
    if ss_tot < 1e-15:
        adj_r2 = 0.0
    else:
        r2 = 1.0 - (2.0 * best_cost) / ss_tot
        adj_r2 = 1.0 - ((n_obs - 1) / (n_obs - n_params)) * (1.0 - r2)

    # extract the parameters
    a1 = float(best_params[0])
    theta_pd = float(best_params[-2])
    c = float(best_params[-1])
    if model == "single":
        return TuningFitResult(adj_r2, a1, theta_pd=theta_pd, c=c)
    if model == "additive":
        return TuningFitResult(
            adj_r2, a1, a2=float(best_params[1]), theta_pd=theta_pd, c=c
        )
    if model == "multiplicative":
        return TuningFitResult(
            adj_r2, a1, b=float(best_params[1]), theta_pd=theta_pd, c=c
        )
    return TuningFitResult(
        adj_r2,
        a1,
        a2=float(best_params[1]),
        b=float(best_params[2]),
        theta_pd=theta_pd,
        c=c,
    )


def _fit_all_tuning_models(theta1_rad, theta21_rad, fr_values) -> dict[str, Any]:
    """Fit all four models on the same (θ1, θ21, fr) cross-condition vector."""
    single = _fit_tuning_model("single", theta1_rad, theta21_rad, fr_values)
    additive = _fit_tuning_model("additive", theta1_rad, theta21_rad, fr_values)
    multiplicative = _fit_tuning_model("multiplicative", theta1_rad, theta21_rad, fr_values)
    full = _fit_tuning_model("full", theta1_rad, theta21_rad, fr_values)
    return {
        "r2": {
            "r2_single": single.adj_r2,
            "r2_add": additive.adj_r2,
            "r2_mul": multiplicative.adj_r2,
            "r2_full": full.adj_r2,
        },
        "single_coefficients": {
            "a1": single.a1,
            "theta_pd": single.theta_pd,
            "c": single.c,
        },
        "additive_coefficients": {
            "a1": additive.a1,
            "a2": additive.a2 or 0.0,
            "theta_pd": additive.theta_pd,
            "c": additive.c,
        },
        "multiplicative_coefficients": {
            "a1": multiplicative.a1,
            "b": multiplicative.b or 0.0,
            "theta_pd": multiplicative.theta_pd,
            "c": multiplicative.c,
        },
        "full_coefficients": {
            "a1": full.a1,
            "a2": full.a2 or 0.0,
            "b": full.b or 0.0,
            "theta_pd": full.theta_pd,
            "c": full.c,
        },
    }


def _print_neuron_progress(completed: int, n_neurons: int) -> None:
    """Log completed neuron count during parallel or serial fits (flushed for batch logs)."""
    step = REG_NEURON_PROGRESS_STEP
    if completed % step == 0 or completed == n_neurons:
        print(f"      neuron {completed}/{n_neurons} ...", flush=True)


# fit all time bins for one neuron
def _fit_one_neuron_full(
    ni: int,
    fr_neuron: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
) -> tuple[int, dict[str, Any]]:
    """Fit only the full tuning model at each time bin for one neuron."""
    n_bins = fr_neuron.shape[1]
    row = {
        "r2": {"r2_full": np.zeros(n_bins, dtype=np.float64)},
        "full_coefficients": {
            key: np.zeros(n_bins, dtype=np.float64)
            for key in ("a1", "a2", "b", "theta_pd", "c")
        },
    }
    for bi in range(n_bins):
        fr = fr_neuron[:, bi]
        if fr.std() < 1e-10:
            continue
        full = _fit_tuning_model("full", theta1_rad, theta21_rad, fr)
        row["r2"]["r2_full"][bi] = full.adj_r2
        row["full_coefficients"]["a1"][bi] = full.a1
        row["full_coefficients"]["a2"][bi] = full.a2 or 0.0
        row["full_coefficients"]["b"][bi] = full.b or 0.0
        row["full_coefficients"]["theta_pd"][bi] = full.theta_pd
        row["full_coefficients"]["c"][bi] = full.c
    return ni, row


def _fit_all_neurons_full(
    fr_stack: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    *,
    n_jobs: int = NUM_WORKERS,
) -> dict[str, Any]:
    """Parallel full-model-only fits for every neuron."""
    n_neurons = fr_stack.shape[2]
    if n_jobs == 1:
        workers = 1
    else:
        cpu = os.cpu_count() or 1
        workers = max(1, min(cpu if n_jobs < 0 else min(n_jobs, cpu), n_neurons))

    rows: list[dict[str, Any] | None] = [None] * n_neurons
    if workers == 1:
        for ni in range(n_neurons):
            _, row = _fit_one_neuron_full(ni, fr_stack[:, :, ni], theta1_rad, theta21_rad)
            rows[ni] = row
            _print_neuron_progress(ni + 1, n_neurons)
    else:
        print(f"      parallel: {workers} workers ...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _fit_one_neuron_full, ni, fr_stack[:, :, ni], theta1_rad, theta21_rad
                )
                for ni in range(n_neurons)
            ]
            for future in as_completed(futures):
                ni, row = future.result()
                rows[ni] = row
                done += 1
                _print_neuron_progress(done, n_neurons)

    assert all(r is not None for r in rows)
    filled = rows[0]
    assert filled is not None
    return {
        block: {key: np.stack([rows[ni][block][key] for ni in range(n_neurons)], axis=0) for key in coeffs}
        for block, coeffs in filled.items()
    }


def _fit_one_neuron(
    ni: int,
    fr_neuron: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
) -> tuple[int, dict[str, Any]]:
    """Fit all time bins for one neuron."""
    n_bins = fr_neuron.shape[1]
    row = {
        "r2": {key: np.zeros(n_bins, dtype=np.float64) for key in _R2_KEYS},
        "single_coefficients": {
            key: np.zeros(n_bins, dtype=np.float64) for key in ("a1", "theta_pd", "c")
        },
        "additive_coefficients": {
            key: np.zeros(n_bins, dtype=np.float64)
            for key in ("a1", "a2", "theta_pd", "c")
        },
        "multiplicative_coefficients": {
            key: np.zeros(n_bins, dtype=np.float64)
            for key in ("a1", "b", "theta_pd", "c")
        },
        "full_coefficients": {
            key: np.zeros(n_bins, dtype=np.float64)
            for key in ("a1", "a2", "b", "theta_pd", "c")
        },
    }
    for bi in range(n_bins):
        fr = fr_neuron[:, bi]
        if fr.std() < 1e-10:
            continue
        fit = _fit_all_tuning_models(theta1_rad, theta21_rad, fr)
        for r2_key in _R2_KEYS:
            row["r2"][r2_key][bi] = fit["r2"][r2_key]
        for block in (
            "single_coefficients",
            "additive_coefficients",
            "multiplicative_coefficients",
            "full_coefficients",
        ):
            for coeff_key in row[block]:
                row[block][coeff_key][bi] = fit[block][coeff_key]
    return ni, row


 

# =============================================================================
# Parallel for all neurons / permutations
#   each task = one ``_fit_one_neuron`` call
# =============================================================================


def _fit_all_neurons(
    fr_stack: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    *,
    n_jobs: int = NUM_WORKERS,
) -> dict[str, Any]:
    """Fit every neuron in parallel; nested output like ``_fit_one_neuron`` × n_neurons."""
    n_neurons = fr_stack.shape[2]
    if n_jobs == 1:
        workers = 1
    else:
        cpu = os.cpu_count() or 1
        workers = max(1, min(cpu if n_jobs < 0 else min(n_jobs, cpu), n_neurons))

    rows: list[dict[str, Any] | None] = [None] * n_neurons
    if workers == 1:
        for ni in range(n_neurons):
            _, row = _fit_one_neuron(ni, fr_stack[:, :, ni], theta1_rad, theta21_rad)
            rows[ni] = row
            _print_neuron_progress(ni + 1, n_neurons)
    else:
        print(f"      parallel: {workers} workers ...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_fit_one_neuron, ni, fr_stack[:, :, ni], theta1_rad, theta21_rad)
                for ni in range(n_neurons)
            ]
            for future in as_completed(futures):
                ni, row = future.result()
                rows[ni] = row
                done += 1
                _print_neuron_progress(done, n_neurons)

    assert all(r is not None for r in rows)
    filled = rows[0]
    assert filled is not None
    return {
        block: {key: np.stack([rows[ni][block][key] for ni in range(n_neurons)], axis=0) for key in coeffs}
        for block, coeffs in filled.items()
    }


# for one neuron, we fit the model 500 times with different random initializations
# and then average the permutes to get the final fit, but this is essentially doing n_perm times of single neuron fitting
def _permutation_one_neuron(
    ni: int,
    fr_neuron: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    n_perms: int,
    *,
    n_jobs: int = NUM_WORKERS,
) -> tuple[int, dict[str, Any]]:
    """Average null fits; parallel reps each call ``_fit_one_neuron`` with shuffled labels."""
    idxs = [np.random.permutation(len(theta1_rad)) for _ in range(n_perms)]
    if n_jobs == 1:
        workers = 1
    else:
        cpu = os.cpu_count() or 1
        workers = max(1, min(cpu if n_jobs < 0 else min(n_jobs, cpu), n_perms))

    if workers == 1:
        perm_rows = [
            _fit_one_neuron(ni, fr_neuron, theta1_rad[idx], theta21_rad[idx])[1]
            for idx in idxs
        ]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_fit_one_neuron, ni, fr_neuron, theta1_rad[idx], theta21_rad[idx])
                for idx in idxs
            ]
            perm_rows = [f.result()[1] for f in futures]

    acc = {block: {k: v.copy() for k, v in coeffs.items()} for block, coeffs in perm_rows[0].items()}
    for row in perm_rows[1:]:
        for block in acc:
            for key in acc[block]:
                acc[block][key] += row[block][key]
    for block in acc:
        for key in acc[block]:
            acc[block][key] /= n_perms
    return ni, acc


def _permutation_all_neurons(
    fr_stack: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    n_perms: int,
    *,
    n_jobs: int = NUM_WORKERS,
    neurons: np.ndarray | None = None,
) -> dict[str, Any]:
    """Serial over neurons; each unit permutes in parallel via ``_permutation_one_neuron``."""
    n_neurons = fr_stack.shape[2]
    if neurons is None:
        neurons = np.arange(n_neurons, dtype=int)

    rows: list[dict[str, Any]] = []
    for i, ni in enumerate(neurons):
        if (i + 1) % 50 == 0 or i + 1 == len(neurons):
            print(f"      permutation unit {i + 1}/{len(neurons)} ...")
        _, row = _permutation_one_neuron(
            int(ni), fr_stack[:, :, int(ni)], theta1_rad, theta21_rad, n_perms, n_jobs=n_jobs,
        )
        rows.append(row)

    return {
        block: {key: np.stack([row[block][key] for row in rows], axis=0) for key in coeffs}
        for block, coeffs in rows[0].items()
    }


# =============================================================================
# Phase 3 — Fit observed + permutation nulls
# =============================================================================

def run_regression_full_only(
    prep: RegressionPrep,
    *,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Fit only the full Wang tuning model (fast diagnostic path)."""
    fr_stack = np.asarray(prep.fr_stack, dtype=np.float64)
    time_s = np.asarray(prep.bin_time, dtype=np.float64)
    theta1_rad = np.asarray(prep.theta1, dtype=np.float64)
    theta21_rad = np.asarray(prep.theta21, dtype=np.float64)
    neuron_indices = np.asarray(prep.neuron_indices, dtype=int)
    n_neurons = fr_stack.shape[2]
    if neuron_indices.shape[0] != n_neurons:
        raise ValueError(
            f"neuron_indices length {neuron_indices.shape[0]} != n_neurons {n_neurons}"
        )

    n_bins = fr_stack.shape[1]
    print(f"   Fitting {n_neurons} neurons × {n_bins} bins (full model only) ...")
    fits = _fit_all_neurons_full(fr_stack, theta1_rad, theta21_rad, n_jobs=n_jobs)
    return {
        "time_s": time_s,
        "fits": fits,
        "perm_fits": None,
        "theta1_rad": theta1_rad,
        "theta21_rad": theta21_rad,
        "n_neurons": n_neurons,
        "neuron_indices": neuron_indices,
        "dr_cond_ids": prep.dr_cond_ids,
        "n_perms": 0,
    }


def run_regression_onfr(
    prep: RegressionPrep,
    *,
    n_jobs: int = -1,
    run_permutation: bool = True,
    n_perms: int = N_PERMS,
) -> dict[str, Any]:
    """Fit all units on real labels; optionally fit permutation nulls."""
    fr_stack = np.asarray(prep.fr_stack, dtype=np.float64)
    time_s = np.asarray(prep.bin_time, dtype=np.float64)
    theta1_rad = np.asarray(prep.theta1, dtype=np.float64)
    theta21_rad = np.asarray(prep.theta21, dtype=np.float64)
    neuron_indices = np.asarray(prep.neuron_indices, dtype=int)
    n_conds, n_bins, n_neurons = fr_stack.shape
    if neuron_indices.shape[0] != n_neurons:
        raise ValueError(
            f"neuron_indices length {neuron_indices.shape[0]} != n_neurons {n_neurons}"
        )

    print(f"   Fitting {n_neurons} neurons × {n_bins} bins × 4 models ...")
    fits = _fit_all_neurons(fr_stack, theta1_rad, theta21_rad, n_jobs=n_jobs)

    if run_permutation:
        print(f"   Permutation ({n_perms} reps, {n_neurons} units × {n_bins} bins) ...")
        perm_fits = _permutation_all_neurons(
            fr_stack, theta1_rad, theta21_rad, n_perms, n_jobs=n_jobs,
        )
    else:
        perm_fits = None

    return {
        "time_s": time_s,
        "fits": fits,
        "perm_fits": perm_fits,
        "theta1_rad": theta1_rad,
        "theta21_rad": theta21_rad,
        "n_neurons": n_neurons,
        "neuron_indices": neuron_indices,
        "dr_cond_ids": prep.dr_cond_ids,
        "n_perms": n_perms if run_permutation else 0,
    }



def save_regression_fits(reg: dict[str, Any], npz_path: Path | str) -> Path:
    """Persist observed regression fits (no permutation nulls)."""
    fits = reg["fits"]
    full = fits["full_coefficients"]
    arrays: dict[str, Any] = {
        "time_s": reg["time_s"],
        "r2_single": fits["r2"]["r2_single"],
        "r2_add": fits["r2"]["r2_add"],
        "r2_mul": fits["r2"]["r2_mul"],
        "r2_full": fits["r2"]["r2_full"],
        "coeff_a1": np.abs(full["a1"]),
        "coeff_a2": np.abs(full["a2"]),
        "coeff_b": np.abs(full["b"]),
        "theta1_rad": reg["theta1_rad"],
        "theta21_rad": reg["theta21_rad"],
        "n_neurons": np.asarray(reg["n_neurons"]),
        "neuron_indices": reg.get("neuron_indices"),
    }
    return save_npz(npz_path, **arrays)


def save_regression_quick_fits(reg: dict[str, Any], npz_path: Path | str) -> Path:
    """Persist full-model-only fits for the quick coefficient diagnostic."""
    fits = reg["fits"]
    full = fits["full_coefficients"]
    arrays: dict[str, Any] = {
        "time_s": reg["time_s"],
        "r2_full": fits["r2"]["r2_full"],
        "coeff_a1": np.abs(full["a1"]),
        "coeff_a2": np.abs(full["a2"]),
        "coeff_b": np.abs(full["b"]),
        "theta1_rad": reg["theta1_rad"],
        "theta21_rad": reg["theta21_rad"],
        "n_neurons": np.asarray(reg["n_neurons"]),
        "neuron_indices": reg.get("neuron_indices"),
        "dr_cond_ids": np.asarray(reg.get("dr_cond_ids", []), dtype=int),
    }
    if "n_neurons_total" in reg:
        arrays["n_neurons_total"] = np.asarray(reg["n_neurons_total"])
    if "sample_seed" in reg:
        arrays["sample_seed"] = np.asarray(reg["sample_seed"])
    return save_npz(npz_path, **arrays)


_COEFF_BLOCK_KEYS = (
    "single_coefficients",
    "additive_coefficients",
    "multiplicative_coefficients",
    "full_coefficients",
)


def save_regression_full_fits(reg: dict[str, Any], npz_path: Path | str) -> Path:
    """Persist all four tuning models (signed coefficients) for offline analysis."""
    fits = reg["fits"]
    arrays: dict[str, Any] = {
        "time_s": reg["time_s"],
        "theta1_rad": reg["theta1_rad"],
        "theta21_rad": reg["theta21_rad"],
        "n_neurons": np.asarray(reg["n_neurons"]),
        "neuron_indices": reg.get("neuron_indices"),
        "dr_cond_ids": np.asarray(reg.get("dr_cond_ids", []), dtype=int),
    }
    for r2_key in _R2_KEYS:
        arrays[r2_key] = fits["r2"][r2_key]
    for block in _COEFF_BLOCK_KEYS:
        prefix = block.removesuffix("_coefficients")
        for coeff_key, values in fits[block].items():
            arrays[f"{prefix}_{coeff_key}"] = values
    return save_npz(npz_path, **arrays)


def save_regression_perm(reg: dict[str, Any], npz_path: Path | str) -> Path:
    """Persist permutation null fits to a separate NPZ."""
    perm_fits = reg.get("perm_fits")
    if perm_fits is None:
        raise ValueError("regression results missing perm_fits")
    perm_full = perm_fits["full_coefficients"]
    arrays: dict[str, Any] = {
        "time_s": reg["time_s"],
        "n_perms": np.asarray(reg.get("n_perms", 0)),
        "n_neurons": np.asarray(reg["n_neurons"]),
        "neuron_indices": reg.get("neuron_indices"),
    }
    for key in _R2_KEYS:
        arrays[f"perm_{key}"] = perm_fits["r2"][key]
    arrays["perm_coeff_a1"] = np.abs(perm_full["a1"])
    arrays["perm_coeff_a2"] = np.abs(perm_full["a2"])
    arrays["perm_coeff_b"] = np.abs(perm_full["b"])
    return save_npz(npz_path, **arrays)


def save_regression_results(reg: dict[str, Any], npz_path: Path | str) -> Path:
    """Persist observed fits; write permutation nulls to a sibling NPZ if present."""
    fits_path = save_regression_fits(reg, npz_path)
    perm_fits = reg.get("perm_fits")
    if perm_fits is not None:
        save_regression_perm(reg, _perm_sibling_path(fits_path))
    return fits_path



def run_permutation_onfr(
    prep: RegressionPrep,
    *,
    n_jobs: int = -1,
    n_perms: int = N_PERMS,
) -> dict[str, Any]:
    """Fit label-shuffle permutation nulls only."""
    fr_stack = np.asarray(prep.fr_stack, dtype=np.float64)
    time_s = np.asarray(prep.bin_time, dtype=np.float64)
    theta1_rad = np.asarray(prep.theta1, dtype=np.float64)
    theta21_rad = np.asarray(prep.theta21, dtype=np.float64)
    neuron_indices = np.asarray(prep.neuron_indices, dtype=int)
    n_neurons = fr_stack.shape[2]

    print(f"   Permutation ({n_perms} reps, {n_neurons} units) ...")
    perm_fits = _permutation_all_neurons(
        fr_stack, theta1_rad, theta21_rad, n_perms, n_jobs=n_jobs,
    )
    return {
        "time_s": time_s,
        "perm_fits": perm_fits,
        "n_neurons": n_neurons,
        "neuron_indices": neuron_indices,
        "n_perms": n_perms,
    }


def run_regression_quick_diagnostic(
    rates: Rates,
    *,
    output_dir: Path | str,
    stem: str | None = None,
    checkpoint: RolloutCheckpoint = "mse",
    split: str = "all",
    n_jobs: int = 16,
    bin_step_ms: float = REG_QUICK_BIN_STEP_MS,
    n_neurons: int = REG_QUICK_N_NEURONS,
    sample_seed: int = CANONICAL_SEED,
    plot: bool = True,
    suptitle: str | None = None,
    skip_existing: bool = False,
    plot_only: bool = False,
) -> Path | None:
    """Fit full model only, save ``regression_quick*.npz``, optional coefficient figure."""
    output_dir = Path(output_dir)
    stem = stem or regression_quick_stem(checkpoint=checkpoint)
    analysis_dir = output_dir / "analysis"
    fig_dir = output_dir / "figures"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fits_path = analysis_dir / f"{stem}.npz"
    fig_path = fig_dir / f"{stem}.svg"

    if plot_only:
        if not fits_path.is_file():
            return None
        if plot:
            plot_regression_coefficients(
                fits_path,
                save_path=fig_path,
                show=False,
                suptitle=suptitle,
            )
        return fits_path

    if skip_existing and fits_path.is_file() and (not plot or fig_path.is_file()):
        return fits_path

    data = rates.rollout_dict(split=split)
    prep = prep_softn(
        data["rates"],
        data["conditions"].astype(int),
        layout="trials_first",
        sample_fs=REG_SAMPLE_FS,
        bin_step_ms=bin_step_ms,
    )
    n_total = int(prep.fr_stack.shape[2])
    prep = subsample_regression_prep(prep, n_neurons=n_neurons, seed=sample_seed)
    if prep.fr_stack.shape[2] < n_total:
        print(
            f"   Quick regression: {prep.fr_stack.shape[2]}/{n_total} neurons "
            f"(seed={sample_seed})"
        )
    reg = run_regression_full_only(prep, n_jobs=n_jobs)
    reg["n_neurons_total"] = n_total
    reg["sample_seed"] = sample_seed
    save_regression_quick_fits(reg, fits_path)
    if plot:
        plot_regression_coefficients(
            fits_path,
            save_path=fig_path,
            show=False,
            suptitle=suptitle,
        )
    return fits_path


################################################################################
# Phase 4 — Load saved fits
################################################################################

def _fits_from_full_npz(reg: dict[str, Any]) -> dict[str, Any]:
    """Rebuild ``fits`` dict from ``save_regression_full_fits`` arrays."""
    fits: dict[str, Any] = {"r2": {key: reg[key] for key in _R2_KEYS}}
    for block in _COEFF_BLOCK_KEYS:
        prefix = block.removesuffix("_coefficients")
        coeffs = {
            key.split("_", 1)[1]: reg[key]
            for key in reg
            if key.startswith(f"{prefix}_") and key.count("_") >= 1
        }
        if coeffs:
            fits[block] = coeffs
    return fits


def load_regression_results(npz_path: Path | str) -> dict[str, Any]:
    """Load regression results from saved NPZ(s).

    Observed fits come from ``regression*.npz``. Permutation nulls are loaded
    from a sibling ``regression_perm*.npz`` when present.
    """
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as data:
        reg = {key: data[key] for key in data.files if key not in _LEGACY_EMBEDDED_KEYS}

    perm_path = _perm_sibling_path(npz_path)
    if perm_path.is_file():
        with np.load(perm_path, allow_pickle=False) as perm_data:
            for key in perm_data.files:
                if key.startswith("perm_") or key == "n_perms":
                    reg[key] = perm_data[key]

    reg["n_neurons"] = int(np.asarray(reg["n_neurons"]).item()) if "n_neurons" in reg else int(reg["r2_full"].shape[0])
    if "n_perms" in reg:
        reg["n_perms"] = int(np.asarray(reg["n_perms"]).item())
    else:
        reg["n_perms"] = 0
    if "full_a1" in reg:
        reg["fits"] = _fits_from_full_npz(reg)
        full = reg["fits"]["full_coefficients"]
        reg["coeff_a1"] = np.abs(full["a1"])
        reg["coeff_a2"] = np.abs(full["a2"])
        reg["coeff_b"] = np.abs(full["b"])
    else:
        reg["fits"] = {
            "r2": {key: reg[key] for key in _R2_KEYS},
            "full_coefficients": {
                "a1": reg["coeff_a1"],
                "a2": reg["coeff_a2"],
                "b": reg["coeff_b"],
            },
        }
    if "perm_r2_mul" in reg:
        reg["perm_fits"] = {
            "r2": {key: reg[f"perm_{key}"] for key in _R2_KEYS},
            "full_coefficients": {
                "a1": reg["perm_coeff_a1"],
                "a2": reg["perm_coeff_a2"],
                "b": reg["perm_coeff_b"],
            },
        }
    else:
        reg["perm_fits"] = None
    if "time_s" in reg:
        reg["time_s"] = np.asarray(reg["time_s"], dtype=np.float64)
    elif "time_ms" in reg:
        arr = np.asarray(reg["time_ms"], dtype=np.float64)
        reg["time_s"] = arr / 1000.0 if np.nanmax(np.abs(arr)) > 20.0 else arr
    else:
        raise KeyError("regression results missing time_s (or legacy time_ms)")

    return reg


def compute_regression_stats(reg: dict[str, Any]) -> dict[str, Any]:
    """Derive population permutation chance curves for plotting."""
    out = dict(reg)
    if out.get("perm_fits") is None:
        return out
    full = out["perm_fits"]["full_coefficients"]
    for name in ("a1", "a2", "b"):
        vals = np.abs(full[name])
        n_valid = np.sum(np.isfinite(vals), axis=0)
        out[f"chance_{name}"] = np.nanmean(vals, axis=0)
        out[f"chance_{name}_se"] = np.nanstd(vals, axis=0, ddof=1) / np.sqrt(np.maximum(n_valid, 1))
    return out


def _mean_sem(values: np.ndarray) -> tuple[float, float, int]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(vals))
    sem = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return mean, sem, n


def mo_r2_stats(
    reg_or_path: dict[str, Any] | Path | str,
    *,
    neuron_slice: slice | None = None,
) -> dict[str, Any]:
    """Population mean/SEM of additive, multiplicative, and Δ adj. R² at the MO bin."""
    if isinstance(reg_or_path, (str, Path)):
        reg = load_regression_results(reg_or_path)
    else:
        reg = dict(reg_or_path)
        if "time_s" not in reg and "time_ms" in reg:
            arr = np.asarray(reg["time_ms"], dtype=np.float64)
            reg["time_s"] = arr / 1000.0 if np.nanmax(np.abs(arr)) > 20.0 else arr
        if "fits" not in reg:
            reg["fits"] = {
                "r2": {key: reg[key] for key in _R2_KEYS},
                "full_coefficients": {
                    "a1": reg["coeff_a1"],
                    "a2": reg["coeff_a2"],
                    "b": reg["coeff_b"],
                },
            }

    time_s = np.asarray(reg["time_s"], dtype=np.float64)
    mo_bin = int(np.argmin(np.abs(time_s)))
    r2 = reg["fits"]["r2"]
    add = np.asarray(r2["r2_add"], dtype=np.float64)
    mul = np.asarray(r2["r2_mul"], dtype=np.float64)
    if neuron_slice is not None:
        add = add[neuron_slice]
        mul = mul[neuron_slice]
    add_mo = add[:, mo_bin]
    mul_mo = mul[:, mo_bin]
    delta_mo = mul_mo - add_mo

    r2_add_mean, r2_add_sem, n_add = _mean_sem(add_mo)
    r2_mul_mean, r2_mul_sem, n_mul = _mean_sem(mul_mo)
    delta_mean, delta_sem, n_delta = _mean_sem(delta_mo)
    return {
        "mo_bin": mo_bin,
        "mo_time_s": float(time_s[mo_bin]),
        "r2_add_mean": r2_add_mean,
        "r2_add_sem": r2_add_sem,
        "r2_mul_mean": r2_mul_mean,
        "r2_mul_sem": r2_mul_sem,
        "delta_r2_mean": delta_mean,
        "delta_r2_sem": delta_sem,
        "n_neurons": int(max(n_add, n_mul, n_delta)),
    }


_R2_CURVES = {
    "Single cosine": ("r2_single", "gray", 1.5),
    "Additive": ("r2_add", "#1f77b4", 2),
    "Multiplicative": ("r2_mul", "#d62728", 2),
    "Full": ("r2_full", "#2ca02c", 2),
}
_COEFF_CURVES = {
    "1st reach (|a1|)": ("coeff_a1", "gray"),
    "Additive (|a2|)": ("coeff_a2", "#1f77b4"),
    "Multiplicative (|b|)": ("coeff_b", "#d62728"),
}

# ``plot_regression_compare``: each column axes is this size (inches).
REG_COMPARE_PANEL_W_IN = 0.9
REG_COMPARE_PANEL_H_IN = 0.7
REG_COMPARE_WSPACE = 0.35
REG_COMPARE_HSPACE = 0.32
REG_COMPARE_MARGIN_TOP_IN = 0.78
REG_COMPARE_MARGIN_BOTTOM_IN = 0.32
# Figure-fraction vertical bands above ``axes[0,0]`` (titles + two legend rows).
REG_COMPARE_TITLE_BAND_FRAC = 0.028
REG_COMPARE_LEGEND_ROW_FRAC = 0.042
REG_COMPARE_LEGEND_GAP_FRAC = 0.010
REG_COMPARE_FIGURE_TOP_PAD_FRAC = 0.012


def _regression_compare_layout(
    n_cols: int,
    *,
    fig_width: float = FIGURE_WIDTH_IN,
) -> tuple[float, tuple[float, float, float, float], float, float]:
    """Figure height and ``subplots_adjust`` margins for fixed panel size (inches)."""
    n_rows = 2
    block_w = n_cols * REG_COMPARE_PANEL_W_IN + (n_cols - 1) * REG_COMPARE_WSPACE * REG_COMPARE_PANEL_W_IN
    block_h = n_rows * REG_COMPARE_PANEL_H_IN + (n_rows - 1) * REG_COMPARE_HSPACE * REG_COMPARE_PANEL_H_IN
    side_in = max(0.0, (fig_width - block_w) / 2.0)
    fig_height = block_h + REG_COMPARE_MARGIN_TOP_IN + REG_COMPARE_MARGIN_BOTTOM_IN
    margins = (
        side_in / fig_width,
        1.0 - side_in / fig_width,
        REG_COMPARE_MARGIN_BOTTOM_IN / fig_height,
        1.0 - REG_COMPARE_MARGIN_TOP_IN / fig_height,
    )
    return fig_height, margins, REG_COMPARE_WSPACE, REG_COMPARE_HSPACE


def _mean_go_rel_mo() -> float:
    """Mean go-cue time relative to movement onset (seconds)."""
    events = load_event()
    return float(np.nanmean(events["go"].to_numpy(dtype=np.float64) - events["move_onset"].to_numpy(dtype=np.float64)))


def _mark_go_mo(
    ax: plt.Axes,
    go_rel_mo: float,
    *,
    marker_size: float = GO_MARKER_SIZE,
    mo_linewidth: float = MO_LINEWIDTH,
) -> None:
    """Mark go cue (black up-triangle) and movement onset (gray dashed vertical line)."""
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot(
        go_rel_mo,
        0.0,
        marker="^",
        color="black",
        markerfacecolor="black",
        markersize=marker_size,
        linestyle="None",
        transform=trans,
        clip_on=False,
        zorder=6,
    )
    ax.axvline(
        x=0.0,
        color="gray",
        linestyle="--",
        linewidth=mo_linewidth,
        alpha=0.85,
        zorder=2,
    )


def _event_legend_handles(
    *,
    marker_size: float = GO_MARKER_SIZE,
    mo_linewidth: float = MO_LINEWIDTH,
) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker="^",
            color="black",
            markerfacecolor="black",
            linestyle="None",
            markersize=marker_size,
            label="Go Cue",
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="--",
            linewidth=mo_linewidth,
            label="MO",
        ),
    ]


def _add_time_scale(
    ax: plt.Axes,
    *,
    duration_s: float = 0.5,
    label: str = "500 ms",
    fontsize: float = 14,
) -> None:
    """Horizontal bar under the axes indicating ``duration_s`` of time."""
    xlim = ax.get_xlim()
    span = xlim[1] - xlim[0]
    x1 = xlim[1] - 0.04 * span
    x0 = x1 - duration_s
    if x0 < xlim[0]:
        x0 = xlim[0] + 0.04 * span
        x1 = x0 + duration_s
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    y = -0.08
    ax.plot(
        [x0, x1],
        [y, y],
        color="black",
        linewidth=2.0,
        solid_capstyle="butt",
        transform=trans,
        clip_on=False,
        zorder=6,
    )
    ax.text(
        0.5 * (x0 + x1),
        y - 0.05,
        label,
        transform=trans,
        ha="center",
        va="top",
        fontsize=fontsize,
        color="black",
        clip_on=False,
        zorder=6,
    )


def _smooth_curve(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    w = _PLOT_SMOOTH_WINDOW
    if w <= 1 or y.size < w:
        return y
    kernel = np.ones(w, dtype=float) / w
    return np.convolve(y, kernel, mode="same")


def _pop_mean_se(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=float).copy()
    arr[arr < 0] = np.nan
    m = np.nanmean(arr, axis=0)
    n_valid = np.sum(np.isfinite(arr), axis=0)
    se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n_valid, 1))
    return m, se


def _curve_mean_band(arr: np.ndarray, *, band: str = "2se") -> tuple[np.ndarray, np.ndarray]:
    """Return mean and shading half-width: 2×SEM (neurons), 1×SD (seeds), or none."""
    arr = np.asarray(arr, dtype=float)
    if band == "none":
        return np.nanmean(arr, axis=0), np.zeros(arr.shape[1:], dtype=np.float64)
    if band == "sd":
        mean = np.nanmean(arr, axis=0)
        n_valid = np.sum(np.isfinite(arr), axis=0)
        sd = np.full(mean.shape, np.nan, dtype=np.float64)
        ok = n_valid > 1
        sd[ok] = np.nanstd(arr[:, ok], axis=0, ddof=1)
        return mean, sd
    mean, se = _pop_mean_se(arr)
    return mean, 2.0 * se


def _prepare_coeff_plot(
    reg_or_path: dict[str, Any] | Path | str,
    *,
    neuron_slice: slice | None = None,
) -> dict[str, Any]:
    """Load regression NPZ for coefficient-only plotting."""
    if isinstance(reg_or_path, (str, Path)):
        with np.load(reg_or_path, allow_pickle=False) as data:
            reg = {key: data[key] for key in data.files}
    else:
        reg = dict(reg_or_path)

    if "time_s" in reg:
        time_s = np.asarray(reg["time_s"], dtype=np.float64)
    elif "time_ms" in reg:
        arr = np.asarray(reg["time_ms"], dtype=np.float64)
        time_s = arr / 1000.0 if np.nanmax(np.abs(arr)) > 20.0 else arr
    else:
        raise KeyError("regression results missing time_s (or legacy time_ms)")

    if "coeff_a1" in reg:
        coeff_a1 = np.asarray(reg["coeff_a1"], dtype=np.float64)
        coeff_a2 = np.asarray(reg["coeff_a2"], dtype=np.float64)
        coeff_b = np.asarray(reg["coeff_b"], dtype=np.float64)
    else:
        full = reg["fits"]["full_coefficients"]
        coeff_a1 = np.abs(full["a1"])
        coeff_a2 = np.abs(full["a2"])
        coeff_b = np.abs(full["b"])

    if neuron_slice is not None:
        coeff_a1 = coeff_a1[neuron_slice]
        coeff_a2 = coeff_a2[neuron_slice]
        coeff_b = coeff_b[neuron_slice]

    n_neurons = int(coeff_a1.shape[0])
    perm_path = _perm_sibling_path(reg_or_path) if isinstance(reg_or_path, (str, Path)) else None
    chance = {name: np.full(len(time_s), np.nan) for name in ("a1", "a2", "b")}
    chance_se = {name: np.full(len(time_s), np.nan) for name in ("a1", "a2", "b")}
    if perm_path is not None and perm_path.is_file():
        stats = compute_regression_stats(load_regression_results(reg_or_path))
        chance = {name: stats.get(f"chance_{name}", chance[name]) for name in chance}
        chance_se = {name: stats.get(f"chance_{name}_se", chance_se[name]) for name in chance_se}

    return {
        "n_neurons": n_neurons,
        "time_s": time_s,
        "arrays": {
            "coeff_a1": coeff_a1,
            "coeff_a2": coeff_a2,
            "coeff_b": coeff_b,
        },
        "chance": chance,
        "chance_se": chance_se,
    }


def _prepare_regression_plot(
    reg_or_path: dict[str, Any] | Path | str,
    *,
    neuron_slice: slice | None = None,
) -> dict[str, Any]:
    """Load / normalise regression results for plotting."""
    if isinstance(reg_or_path, (str, Path)):
        reg = load_regression_results(reg_or_path)
    else:
        reg = dict(reg_or_path)
        if "fits" not in reg:
            reg["fits"] = {
                "r2": {key: reg[key] for key in _R2_KEYS},
                "full_coefficients": {
                    "a1": reg["coeff_a1"],
                    "a2": reg["coeff_a2"],
                    "b": reg["coeff_b"],
                },
            }
        if "time_s" not in reg:
            if "time_ms" in reg:
                arr = np.asarray(reg["time_ms"], dtype=np.float64)
                reg["time_s"] = arr / 1000.0 if np.nanmax(np.abs(arr)) > 20.0 else arr
            else:
                raise KeyError("regression results missing time_s (or legacy time_ms)")

    reg = compute_regression_stats(reg)
    fits = reg["fits"]
    if neuron_slice is not None:
        fits = {
            block: {key: arr[neuron_slice] for key, arr in coeffs.items()}
            for block, coeffs in fits.items()
        }
    n_neurons = fits["r2"]["r2_add"].shape[0] if neuron_slice is not None else reg["n_neurons"]
    time_s = np.asarray(reg["time_s"], dtype=np.float64)
    full = fits["full_coefficients"]
    arrays = {
        **{key: fits["r2"][key] for key in _R2_KEYS},
        "coeff_a1": np.abs(full["a1"]),
        "coeff_a2": np.abs(full["a2"]),
        "coeff_b": np.abs(full["b"]),
    }
    chance = {name: reg.get(f"chance_{name}", np.full(len(time_s), np.nan)) for name in ("a1", "a2", "b")}
    chance_se = {
        name: reg.get(f"chance_{name}_se", np.full(len(time_s), np.nan)) for name in ("a1", "a2", "b")
    }
    return {
        "n_neurons": int(n_neurons),
        "time_s": time_s,
        "arrays": arrays,
        "chance": chance,
        "chance_se": chance_se,
    }


def _style_regression_ax(ax: plt.Axes, *, fontsize: float = FIGURE_FONTSIZE) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=fontsize)
    ax.grid(True, alpha=0.15)


def _draw_r2_panel(
    ax: plt.Axes,
    plot_data: dict[str, Any],
    *,
    title: str | None = None,
    show_ylabel: bool = True,
    show_legend: bool = True,
    show_xlabel: bool = True,
    fontsize: float = FIGURE_FONTSIZE,
    event_style: Literal["vline", "dots"] = "vline",
    go_rel_mo: float | None = None,
    go_marker_size: float = GO_MARKER_SIZE,
    linewidth_scale: float = 1.0,
    mo_linewidth: float | None = None,
) -> None:
    time_s = plot_data["time_s"]
    arrays = plot_data["arrays"]
    band = str(plot_data.get("band", "2se"))
    mo_lw = mo_linewidth if mo_linewidth is not None else MO_LINEWIDTH * linewidth_scale
    for label, (key, color, lw) in _R2_CURVES.items():
        m, hw = _curve_mean_band(arrays[key], band=band)
        m, hw = _smooth_curve(m), _smooth_curve(hw)
        ax.plot(time_s, m, color=color, linewidth=lw * linewidth_scale, label=label)
        if band != "none":
            ax.fill_between(time_s, m - hw, m + hw, color=color, alpha=0.15, linewidth=0)
    if event_style == "dots":
        _mark_go_mo(
            ax,
            _mean_go_rel_mo() if go_rel_mo is None else go_rel_mo,
            marker_size=go_marker_size,
            mo_linewidth=mo_lw,
        )
    else:
        ax.axvline(x=0, color="black", linestyle="--", alpha=0.4, label="MO")

    r2_mul_pt = arrays["r2_mul"].astype(float).copy()
    r2_add_pt = arrays["r2_add"].astype(float).copy()
    valid_pt = np.all(np.isfinite(r2_mul_pt) & np.isfinite(r2_add_pt), axis=1)
    if int(valid_pt.sum()) >= 2:
        rng_state = np.random.get_state()
        np.random.seed(0)
        try:
            clusters, _, t_sums, _ = permutest(
                r2_mul_pt[valid_pt].T,
                r2_add_pt[valid_pt].T,
                **_PERMUTEST_KWARGS,
            )
        finally:
            np.random.set_state(rng_state)
        for cluster, t_sum in zip(clusters, t_sums):
            idx = cluster[0]
            color = "#d62728" if t_sum > 0 else "#1f77b4"
            ax.axvspan(
                time_s[idx[0]],
                time_s[idx[-1]],
                0.97,
                1.0,
                color=color,
                alpha=1.0,
                linewidth=0,
                zorder=5,
                transform=ax.get_xaxis_transform(),
            )

    ax.set_xlabel("Time relative to MO (s)" if show_xlabel else "", fontsize=fontsize)
    ax.set_ylabel("Adjusted R²" if show_ylabel else "", fontsize=fontsize)
    if title is not None:
        ax.set_title(title, fontsize=fontsize, pad=8)
    if show_legend:
        ax.legend(fontsize=fontsize, loc="upper left", frameon=False)
    _style_regression_ax(ax, fontsize=fontsize)


def _draw_coeff_panel(
    ax: plt.Axes,
    plot_data: dict[str, Any],
    *,
    title: str | None = None,
    show_ylabel: bool = True,
    show_legend: bool = True,
    show_xlabel: bool = True,
    fontsize: float = FIGURE_FONTSIZE,
    event_style: Literal["vline", "dots"] = "vline",
    go_rel_mo: float | None = None,
    go_marker_size: float = GO_MARKER_SIZE,
    ylabel: str = "Mean |coefficient|",
    linewidth_scale: float = 1.0,
    mo_linewidth: float | None = None,
) -> None:
    time_s = plot_data["time_s"]
    arrays = plot_data["arrays"]
    chance = plot_data["chance"]
    chance_se = plot_data["chance_se"]
    band = str(plot_data.get("band", "2se"))
    mo_lw = mo_linewidth if mo_linewidth is not None else MO_LINEWIDTH * linewidth_scale
    for label, (key, color) in _COEFF_CURVES.items():
        m, hw = _curve_mean_band(arrays[key], band=band)
        m, hw = _smooth_curve(m), _smooth_curve(hw)
        ax.plot(time_s, m, color=color, linewidth=2 * linewidth_scale, label=label)
        if band != "none":
            ax.fill_between(time_s, m - hw, m + hw, color=color, alpha=0.15, linewidth=0)
    for name, color in (("a1", "gray"), ("a2", "#1f77b4"), ("b", "#d62728")):
        m = _smooth_curve(chance[name])
        se = _smooth_curve(chance_se[name]) if np.any(np.isfinite(chance_se[name])) else None
        if np.all(np.isnan(m)):
            continue
        if band != "none" and se is not None and np.any(np.isfinite(se)):
            ax.fill_between(time_s, m - 2 * se, m + 2 * se, color=color, alpha=0.2, linewidth=0)
        ax.plot(
            time_s,
            m,
            color=color,
            linestyle=":",
            alpha=0.7,
            linewidth=1.5 * linewidth_scale,
        )
    if event_style == "dots":
        _mark_go_mo(
            ax,
            _mean_go_rel_mo() if go_rel_mo is None else go_rel_mo,
            marker_size=go_marker_size,
            mo_linewidth=mo_lw,
        )
    else:
        ax.axvline(x=0, color="black", linestyle="--", alpha=0.4, label="MO")
    ax.set_xlabel("Time relative to MO (s)" if show_xlabel else "", fontsize=fontsize)
    ax.set_ylabel(ylabel if show_ylabel else "", fontsize=fontsize)
    if title is not None:
        ax.set_title(title, fontsize=fontsize, pad=8)
    if show_legend:
        ax.legend(fontsize=fontsize, loc="upper left", frameon=False)
    _style_regression_ax(ax, fontsize=fontsize)


def _save_regression_figure(fig: plt.Figure, save_path: Path | str | None) -> None:
    if save_path is None:
        return
    save_figure(fig, save_path)


def plot_regression_coefficients(
    reg_or_path: dict[str, Any] | Path | str,
    *,
    save_path: Path | str | None = None,
    show: bool = False,
    suptitle: str | None = "Full model coefficients",
    neuron_slice: slice | None = None,
) -> plt.Figure:
    """Plot population mean |a1|, |a2|, |b| from the full tuning model only."""
    plot_data = _prepare_coeff_plot(reg_or_path, neuron_slice=neuron_slice)
    fig, ax = plt.subplots(1, 1, figsize=figure_size(4.5, width=4.5))
    _draw_coeff_panel(
        ax,
        plot_data,
        title=f"Full model (n={plot_data['n_neurons']} units)",
        show_legend=True,
    )
    if suptitle:
        fig.suptitle(suptitle, fontsize=FIGURE_FONTSIZE, fontweight="bold")
    fig.tight_layout()
    _save_regression_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_regression(
    reg_or_path: dict[str, Any] | Path | str,
    *,
    save_path: Path | str | None = None,
    show: bool = False,
    suptitle: str = "Regression Analysis - Wang et al. Fig 5",
    neuron_slice: slice | None = None,
) -> plt.Figure:
    """Plot Wang Fig. 5 R² and coefficient panels (no MO scatter)."""
    plot_data = _prepare_regression_plot(reg_or_path, neuron_slice=neuron_slice)
    fig, axes = plt.subplots(1, 2, figsize=figure_size(4.2))
    _draw_r2_panel(
        axes[0],
        plot_data,
        title=f"Goodness-of-fit (n={plot_data['n_neurons']} units)",
    )
    _draw_coeff_panel(
        axes[1],
        plot_data,
        title="Full model coefficient weights",
    )
    if suptitle:
        fig.suptitle(suptitle, fontsize=FIGURE_FONTSIZE, fontweight="bold")
    fig.tight_layout()
    _save_regression_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_regression_compare(
    sources: list[tuple[str, dict[str, Any] | Path | str, slice | None]] | None = None,
    *,
    save_path: Path | str | None = None,
    show: bool = False,
    linewidth_scale: float = 1.0,
) -> plt.Figure:
    """2xN compare: rows = R² / coefficients; columns = Recorded + RNN models."""
    if sources is None:
        sources = [
            ("Recorded", OUTPUTS_DIR / "nkt" / "analysis" / "regression.npz", None),
            ("EMG RNN", OUTPUTS_DIR / "emg_rnn" / "analysis" / "regression.npz", None),
            ("Kinematics RNN", OUTPUTS_DIR / "kinematics_rnn" / "analysis" / "regression.npz", None),
            ("Torque RNN", OUTPUTS_DIR / "torque_rnn" / "analysis" / "regression.npz", None),
        ]

    plot_datas = []
    labels: list[str] = []
    for label, src, neuron_slice in sources:
        if isinstance(src, dict) and "arrays" in src and "time_s" in src:
            plot_data = src
        else:
            plot_data = _prepare_regression_plot(src, neuron_slice=neuron_slice)
        labels.append(label)
        plot_datas.append(plot_data)
    n_cols = len(labels)
    fontsize = 8.0
    go_marker_size = GO_MARKER_SIZE + 1.0
    go_rel_mo = _mean_go_rel_mo()
    mo_lw = MO_LINEWIDTH * linewidth_scale
    compare_height_in, compare_margins, compare_wspace, compare_hspace = _regression_compare_layout(
        n_cols,
    )
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=figure_size(compare_height_in, width=FIGURE_WIDTH_IN),
        sharey="row",
        squeeze=False,
    )

    for col, (_label, plot_data) in enumerate(zip(labels, plot_datas)):
        _draw_r2_panel(
            axes[0, col],
            plot_data,
            title=None,
            show_ylabel=col == 0,
            show_legend=False,
            show_xlabel=False,
            fontsize=fontsize,
            event_style="dots",
            go_rel_mo=go_rel_mo,
            go_marker_size=go_marker_size,
            linewidth_scale=linewidth_scale,
            mo_linewidth=mo_lw,
        )
        _draw_coeff_panel(
            axes[1, col],
            plot_data,
            title=None,
            show_ylabel=col == 0,
            show_legend=False,
            show_xlabel=False,
            fontsize=fontsize,
            event_style="dots",
            go_rel_mo=go_rel_mo,
            go_marker_size=go_marker_size,
            ylabel="Mean |coefficient|\n(from full regression)",
            linewidth_scale=linewidth_scale,
            mo_linewidth=mo_lw,
        )

    for row in range(2):
        for col in range(n_cols):
            ax = axes[row, col]
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False, length=0)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            if col != 0:
                ax.tick_params(axis="y", which="both", left=False, labelleft=False, length=0)
                ax.spines["left"].set_visible(False)
                ax.set_ylabel("")

    panel_letter_kw = dict(
        fontsize=10.0,
        fontweight="bold",
        va="bottom",
        ha="right",
        clip_on=False,
    )
    axes[0, 0].text(-0.06, 1.06, "a", transform=axes[0, 0].transAxes, **panel_letter_kw)
    axes[1, 0].text(-0.06, 1.06, "b", transform=axes[1, 0].transAxes, **panel_letter_kw)

    event_handles = _event_legend_handles(marker_size=go_marker_size, mo_linewidth=mo_lw)
    r2_handles = [
        Line2D([0], [0], color=color, linewidth=lw * linewidth_scale, label=label)
        for label, (_, color, lw) in _R2_CURVES.items()
    ]
    coeff_handles = [
        Line2D([0], [0], color=color, linewidth=2 * linewidth_scale, label=label)
        for label, (_, color) in _COEFF_CURVES.items()
    ]

    fig.subplots_adjust(
        left=compare_margins[0],
        right=compare_margins[1],
        bottom=compare_margins[2],
        top=compare_margins[3],
        hspace=compare_hspace,
        wspace=compare_wspace,
    )
    # One time scale bar under the bottom-left panel (first column only).
    _add_time_scale(axes[1, 0], fontsize=fontsize)
    left = axes[0, 0].get_position().x0
    right = axes[0, -1].get_position().x1
    bottom = axes[1, 0].get_position().y0
    axes_top = axes[0, 0].get_position().y1
    title_y = axes_top + 0.015
    coeff_legend_y = (
        title_y
        + REG_COMPARE_TITLE_BAND_FRAC
        + REG_COMPARE_LEGEND_GAP_FRAC
    )
    r2_legend_y = (
        coeff_legend_y
        + REG_COMPARE_LEGEND_ROW_FRAC
        + REG_COMPARE_LEGEND_GAP_FRAC
    )
    legend_top = r2_legend_y + REG_COMPARE_LEGEND_ROW_FRAC
    if legend_top > 1.0 - REG_COMPARE_FIGURE_TOP_PAD_FRAC:
        raise RuntimeError(
            "Regression compare legend exceeds figure top; "
            f"increase REG_COMPARE_MARGIN_TOP_IN (legend_top={legend_top:.3f})"
        )
    for col, col_title in enumerate(labels):
        col_x = 0.5 * (
            axes[0, col].get_position().x0 + axes[0, col].get_position().x1
        )
        fig.text(
            col_x,
            title_y,
            col_title,
            fontsize=fontsize,
            ha="center",
            va="bottom",
        )
    fig.text(
        0.5 * (left + right),
        bottom - 0.05,
        "Time relative to MO (s)",
        fontsize=fontsize,
        ha="center",
        va="top",
    )
    legend_kw = dict(
        bbox_transform=fig.transFigure,
        frameon=False,
        fontsize=fontsize,
        handlelength=1.4,
        columnspacing=0.65,
        handletextpad=0.35,
        borderaxespad=0.0,
        loc="lower center",
    )
    fig.legend(
        handles=r2_handles + event_handles,
        bbox_to_anchor=(0.5, r2_legend_y),
        ncol=len(r2_handles) + len(event_handles),
        **legend_kw,
    )
    fig.legend(
        handles=coeff_handles + event_handles,
        bbox_to_anchor=(0.5, coeff_legend_y),
        ncol=len(coeff_handles) + len(event_handles),
        **legend_kw,
    )

    if save_path is None:
        save_path = EXPERIMENTS_DIR / "single_neuron" / "regression_compare.svg"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, save_path, bbox_inches=None)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_regression_from_nkt(
    *,
    tag: str = "nkt",
    figure_stem: str = "regression",
    results_stem: str | None = None,
    show: bool = False,
    suptitle: str = "Regression Analysis - Wang et al. Fig 5",
    neuron_slice: slice | None = None,
    save_path: Path | str | None = None,
) -> dict[str, Path]:
    """Load saved NKT regression NPZ and write the figure."""
    stem = results_stem or figure_stem
    npz_path = OUTPUTS_DIR / tag / "analysis" / f"{stem}.npz"
    fig_path = Path(save_path) if save_path is not None else (
        EXPERIMENTS_DIR / "single_neuron" / f"{figure_stem}_nkt.svg"
        if figure_stem == "regression"
        else EXPERIMENTS_DIR / "single_neuron" / f"{figure_stem}.svg"
    )
    plot_regression(
        npz_path,
        save_path=fig_path,
        show=show,
        suptitle=suptitle,
        neuron_slice=neuron_slice,
    )
    return {"figure": fig_path, "results": npz_path}


def plot_regression_from_rollout(
    tag: str,
    *,
    figure_stem: str = "regression",
    show: bool = False,
    suptitle: str = "Regression Analysis - Wang et al. Fig 5",
    neuron_slice: slice | None = None,
    save_path: Path | str | None = None,
) -> dict[str, Path]:
    """Load saved rollout regression NPZ and write the figure."""
    npz_path = OUTPUTS_DIR / tag / "analysis" / "regression.npz"
    fig_path = Path(save_path) if save_path is not None else (
        run_figures_dir(tag) / f"{figure_stem}.svg"
    )
    plot_regression(
        npz_path,
        save_path=fig_path,
        show=show,
        suptitle=suptitle,
        neuron_slice=neuron_slice,
    )
    return {"figure": fig_path, "results": npz_path}
