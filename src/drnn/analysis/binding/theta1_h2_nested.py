"""Nested H1 vs H1+H2 harmonic tests along theta1 with theta21 as covariate.

Primary analysis: pooled DR 7–36 trial-level OLS with theta21 harmonics as nuisance.
Sensitivity: per dr_ind block (6 theta1 points, coupled theta21).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import f as f_dist, linregress
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from drnn.analysis.binding.binding_orthogonality import circular_offset_stats
from drnn.analysis.binding.dpca_subspaces import DR_IND_LEVELS, DpcaTrialPrep
from drnn.analysis.binding.load_vector_alignment import _adj_r2
from drnn.data.dataloader import CONDITION_DF

__all__ = [
    "Theta1H2BlockResult",
    "Theta1H2NestedResult",
    "Theta1H2NestedSnapshot",
    "bh_fdr",
    "design_h1_block",
    "design_h1_pooled",
    "design_h2_block",
    "design_h2_pooled",
    "fit_nested_harmonics_batch",
    "fit_prep_snapshot",
    "h2_amplitude_phase",
    "implied_phi_median_from_angles",
    "compare_implied_phi_references",
    "zero_point_rotation_test",
    "simulate_add_vs_mul_trials",
    "summarize_phi_vs_block_offset",
    "summarize_population",
    "trial_shuffle_null",
    "trial_theta_labels",
    "eval_nested_ols_on_split",
    "eval_sr_nested_ols_on_split",
    "run_repeated_holdout_nested_ols",
    "run_repeated_holdout_sr_nested_ols",
    "run_nested_cv_nested_ols_fold_scores",
    "run_nested_cv_sr_nested_ols_fold_scores",
]


def _deg_to_rad(deg: np.ndarray) -> np.ndarray:
    return np.deg2rad(np.asarray(deg, dtype=np.float64))


def _wrap_rad(x: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * np.asarray(x, dtype=np.float64)))


def design_h1_pooled(theta1_rad: np.ndarray, theta21_rad: np.ndarray) -> np.ndarray:
    """Reduced model: intercept + theta1 H1 + theta21 H1."""
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    t21 = np.asarray(theta21_rad, dtype=np.float64)
    return np.column_stack(
        [
            np.ones_like(t1),
            np.cos(t1),
            np.sin(t1),
            np.cos(t21),
            np.sin(t21),
        ]
    )


def design_h2_pooled(theta1_rad: np.ndarray, theta21_rad: np.ndarray) -> np.ndarray:
    """Full model: reduced + theta1 second harmonic."""
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    t21 = np.asarray(theta21_rad, dtype=np.float64)
    return np.column_stack(
        [
            np.ones_like(t1),
            np.cos(t1),
            np.sin(t1),
            np.cos(2.0 * t1),
            np.sin(2.0 * t1),
            np.cos(t21),
            np.sin(t21),
        ]
    )


def design_h1_block(theta1_rad: np.ndarray) -> np.ndarray:
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    return np.column_stack([np.ones_like(t1), np.cos(t1), np.sin(t1)])


def design_h2_block(theta1_rad: np.ndarray) -> np.ndarray:
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    return np.column_stack(
        [np.ones_like(t1), np.cos(t1), np.sin(t1), np.cos(2.0 * t1), np.sin(2.0 * t1)]
    )


def h2_amplitude_phase(a2: np.ndarray, b2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    amp2 = np.hypot(a2, b2)
    phase2 = 0.5 * np.arctan2(b2, a2)
    return amp2, phase2


def implied_phi_from_h2(
    h1_phase_rad: np.ndarray,
    h2_phase_rad: np.ndarray,
    block_offset_deg: float | np.ndarray,
) -> np.ndarray:
    """Infer interaction phase phi from H2 phase under theta21 = theta1 + offset."""
    offset_rad = _deg_to_rad(np.asarray(block_offset_deg, dtype=np.float64))
    phi = 2.0 * h2_phase_rad + offset_rad - h1_phase_rad
    return _wrap_rad(phi)


def bh_fdr(p_values: np.ndarray, *, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR; returns (reject_mask, p_fdr)."""
    p = np.asarray(p_values, dtype=np.float64).ravel()
    reject = np.zeros_like(p, dtype=bool)
    p_fdr = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return reject, p_fdr
    pv = p[valid]
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    reject_valid = q <= alpha
    inv = np.empty(m, dtype=int)
    inv[order] = np.arange(m)
    reject[valid] = reject_valid[inv]
    p_fdr[valid] = q[inv]
    return reject, p_fdr


def _block_offsets_deg() -> dict[int, float]:
    offsets: dict[int, float] = {}
    for cid in CONDITION_DF.index:
        if cid < 7:
            continue
        row = CONDITION_DF.loc[cid]
        if not bool(row["dr"]):
            continue
        dr_ind = int(row["dr_ind"])
        delta = float((float(row["theta21"]) - float(row["theta1"])) % 360.0)
        offsets.setdefault(dr_ind, delta)
    return offsets


BLOCK_OFFSETS_DEG = _block_offsets_deg()


def trial_theta_labels(conditions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map trial condition ids to theta1/theta21 radians and dr_ind."""
    cond = np.asarray(conditions, dtype=int)
    rows = CONDITION_DF.loc[cond]
    theta1_rad = _deg_to_rad(rows["theta1"].to_numpy())
    theta21_rad = _deg_to_rad(rows["theta21"].to_numpy())
    dr_ind = rows["dr_ind"].to_numpy(dtype=float)
    if np.isnan(dr_ind).any():
        missing = cond[np.isnan(dr_ind)]
        raise ValueError(
            f"Non-DR conditions in trial labels (missing theta21/dr_ind): {np.unique(missing).tolist()}"
        )
    return theta1_rad, theta21_rad, dr_ind.astype(int)


def _filter_dr_trials(trial_prep: DpcaTrialPrep) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep only DR trials with defined theta21."""
    cond = np.asarray(trial_prep.trial_conditions, dtype=int)
    dr_ids = set(int(c) for c in trial_prep.dr_cond_ids)
    keep = np.isin(cond, list(dr_ids))
    y = _trial_rate_matrix(trial_prep)[keep]
    theta1_rad, theta21_rad, dr_ind = trial_theta_labels(cond[keep])
    return y, theta1_rad, theta21_rad, dr_ind


@dataclass(frozen=True)
class NestedHarmonicFit:
    intercept: np.ndarray
    a1: np.ndarray
    b1: np.ndarray
    a2: np.ndarray
    b2: np.ndarray
    d1: np.ndarray | None = None
    e1: np.ndarray | None = None
    sse_red: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    sse_full: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    adj_r2_red: np.ndarray = field(default_factory=lambda: np.array([]))
    adj_r2_full: np.ndarray = field(default_factory=lambda: np.array([]))
    delta_adj_r2: np.ndarray = field(default_factory=lambda: np.array([]))
    f_stat: np.ndarray = field(default_factory=lambda: np.array([]))
    p_value: np.ndarray = field(default_factory=lambda: np.array([]))
    amp2: np.ndarray = field(default_factory=lambda: np.array([]))
    phase2: np.ndarray = field(default_factory=lambda: np.array([]))
    h1_phase: np.ndarray = field(default_factory=lambda: np.array([]))


def fit_nested_harmonics_batch(
    y: np.ndarray,
    design_red: np.ndarray,
    design_full: np.ndarray,
) -> NestedHarmonicFit:
    """Vectorized nested OLS for ``y`` shape ``(n_obs, n_units)``."""
    y = np.asarray(y, dtype=np.float64)
    x_red = np.asarray(design_red, dtype=np.float64)
    x_full = np.asarray(design_full, dtype=np.float64)
    n_obs, n_units = y.shape
    p_red = x_red.shape[1]
    p_full = x_full.shape[1]

    coef_red, _, _, _ = np.linalg.lstsq(x_red, y, rcond=None)
    coef_full, _, _, _ = np.linalg.lstsq(x_full, y, rcond=None)
    yhat_red = x_red @ coef_red
    yhat_full = x_full @ coef_full

    sse_red = np.sum((y - yhat_red) ** 2, axis=0)
    sse_full = np.sum((y - yhat_full) ** 2, axis=0)
    adj_r2_red = _adj_r2(y, yhat_red, n_params=p_red)
    adj_r2_full = _adj_r2(y, yhat_full, n_params=p_full)
    delta_adj_r2 = adj_r2_full - adj_r2_red

    df_num = p_full - p_red
    df_den = max(n_obs - p_full, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_stat = ((sse_red - sse_full) / df_num) / np.maximum(sse_full / df_den, 1e-15)
    f_stat = np.where(np.isfinite(f_stat) & (f_stat >= 0), f_stat, np.nan)
    p_value = f_dist.sf(f_stat, df_num, df_den)

    a1 = coef_full[1]
    b1 = coef_full[2]
    if p_full >= 5:
        a2 = coef_full[3]
        b2 = coef_full[4]
        d1 = coef_full[5] if p_full > 5 else None
        e1 = coef_full[6] if p_full > 6 else None
    else:
        a2 = coef_full[3]
        b2 = coef_full[4]
        d1 = None
        e1 = None

    amp2, phase2 = h2_amplitude_phase(a2, b2)
    h1_phase = np.arctan2(b1, a1)

    return NestedHarmonicFit(
        intercept=coef_full[0],
        a1=a1,
        b1=b1,
        a2=a2,
        b2=b2,
        d1=d1,
        e1=e1,
        sse_red=sse_red,
        sse_full=sse_full,
        adj_r2_red=adj_r2_red,
        adj_r2_full=adj_r2_full,
        delta_adj_r2=delta_adj_r2,
        f_stat=f_stat,
        p_value=p_value,
        amp2=amp2,
        phase2=phase2,
        h1_phase=h1_phase,
    )


@dataclass(frozen=True)
class Theta1H2BlockResult:
    dr_ind: int
    block_offset_deg: float
    fit: NestedHarmonicFit


@dataclass(frozen=True)
class Theta1H2NestedSnapshot:
    pooled: NestedHarmonicFit
    blocks: tuple[Theta1H2BlockResult, ...]
    n_trials: int
    n_units: int
    window_s: tuple[float, float]


def _trial_rate_matrix(trial_prep: DpcaTrialPrep) -> np.ndarray:
    """Trial-level prep rates ``(n_trials, n_units)``."""
    binned = np.asarray(trial_prep.binned_trials, dtype=np.float64)
    return binned.mean(axis=2).T


def fit_prep_snapshot(
    trial_prep: DpcaTrialPrep,
) -> Theta1H2NestedSnapshot:
    """Pooled + per-block nested harmonic fits on go-aligned prep trials."""
    y, theta1_rad, theta21_rad, dr_ind = _filter_dr_trials(trial_prep)

    pooled = fit_nested_harmonics_batch(
        y,
        design_h1_pooled(theta1_rad, theta21_rad),
        design_h2_pooled(theta1_rad, theta21_rad),
    )

    blocks: list[Theta1H2BlockResult] = []
    for di in DR_IND_LEVELS:
        mask = dr_ind == di
        if mask.sum() < 6:
            continue
        block_fit = fit_nested_harmonics_batch(
            y[mask],
            design_h1_block(theta1_rad[mask]),
            design_h2_block(theta1_rad[mask]),
        )
        blocks.append(
            Theta1H2BlockResult(
                dr_ind=int(di),
                block_offset_deg=BLOCK_OFFSETS_DEG.get(int(di), float("nan")),
                fit=block_fit,
            )
        )

    return Theta1H2NestedSnapshot(
        pooled=pooled,
        blocks=tuple(blocks),
        n_trials=y.shape[0],
        n_units=y.shape[1],
        window_s=(-0.4, 0.0),
    )


def eval_nested_ols_on_split(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    *,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    fdr_on_test: bool = False,
) -> tuple[float, float]:
    """Train nested OLS; test median Δ adj-R² (QC) and BH-FDR fraction.

    When ``fdr_on_test`` is False, FDR uses train-split nested F p-values (legacy).
    When True, FDR uses the same nested F statistic on held-out trial residuals
    (coefficients fixed from train).
    """
    y = np.asarray(y, dtype=np.float64)
    n_units = y.shape[1]
    qc = np.ones(n_units, dtype=bool) if qc_mask is None else np.asarray(qc_mask, dtype=bool)
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    t21 = np.asarray(theta21_rad, dtype=np.float64)
    y_tr, y_te = y[tr], y[te]
    x_red_tr = design_h1_pooled(t1[tr], t21[tr])
    x_full_tr = design_h2_pooled(t1[tr], t21[tr])
    train_fit = fit_nested_harmonics_batch(y_tr, x_red_tr, x_full_tr)

    coef_full = np.vstack(
        [
            train_fit.intercept,
            train_fit.a1,
            train_fit.b1,
            train_fit.a2,
            train_fit.b2,
            train_fit.d1 if train_fit.d1 is not None else np.zeros(n_units),
            train_fit.e1 if train_fit.e1 is not None else np.zeros(n_units),
        ]
    )
    coef_red, _, _, _ = np.linalg.lstsq(x_red_tr, y_tr, rcond=None)
    x_red_te = design_h1_pooled(t1[te], t21[te])
    x_full_te = design_h2_pooled(t1[te], t21[te])
    p_red = x_red_tr.shape[1]
    p_full = x_full_tr.shape[1]
    yhat_red_te = x_red_te @ coef_red
    yhat_full_te = x_full_te @ coef_full
    delta = _adj_r2(y_te, yhat_full_te, n_params=p_full) - _adj_r2(
        y_te, yhat_red_te, n_params=p_red
    )
    ss_tot_te = np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2, axis=0)
    # Drop test-flat units and absurd per-unit Δadj-R² before population summaries.
    delta_ok = (
        qc
        & np.isfinite(delta)
        & (ss_tot_te > 1e-8)
        & (delta >= -1.0)
        & (delta <= 1.0)
    )
    median_delta = float(np.nanmedian(delta[delta_ok])) if delta_ok.any() else float("nan")
    mean_delta = float(np.nanmean(delta[delta_ok])) if delta_ok.any() else float("nan")
    adj_red = _adj_r2(y_te, yhat_red_te, n_params=p_red)
    adj_full = _adj_r2(y_te, yhat_full_te, n_params=p_full)
    mean_adj_red = float(np.nanmean(adj_red[delta_ok])) if delta_ok.any() else float("nan")
    mean_adj_full = float(np.nanmean(adj_full[delta_ok])) if delta_ok.any() else float("nan")

    if fdr_on_test:
        n_obs_te = int(y_te.shape[0])
        sse_red = np.sum((y_te - yhat_red_te) ** 2, axis=0)
        sse_full = np.sum((y_te - yhat_full_te) ** 2, axis=0)
        df_num = p_full - p_red
        df_den = max(n_obs_te - p_full, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f_stat = ((sse_red - sse_full) / df_num) / np.maximum(sse_full / df_den, 1e-15)
        f_stat = np.where(np.isfinite(f_stat) & (f_stat >= 0), f_stat, np.nan)
        p_value = f_dist.sf(f_stat, df_num, df_den)
        reject, _ = bh_fdr(p_value, alpha=alpha)
        frac_fdr = float(np.mean(reject[qc])) if qc.any() else float("nan")
    else:
        reject, _ = bh_fdr(train_fit.p_value, alpha=alpha)
        frac_fdr = float(np.mean(reject[qc])) if qc.any() else float("nan")
    return median_delta, mean_delta, frac_fdr, mean_adj_red, mean_adj_full


def _stratified_holdout_splits_ols(
    y: np.ndarray,
    n_repeats: int,
    seed: int,
    *,
    train_frac: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(y, dtype=int)
    n = y.size
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_repeats):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=train_frac, random_state=seed + i)
        train_idx, test_idx = next(sss.split(np.zeros(n, dtype=np.float64), y))
        splits.append((train_idx, test_idx))
    return splits


def run_repeated_holdout_nested_ols(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    conditions: np.ndarray,
    *,
    n_repeats: int = 50,
    train_frac: float = 0.8,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    seed: int = 0,
    fdr_on_test: bool = False,
) -> dict[str, np.ndarray]:
    """Repeated 80/20 holdout nested OLS (test Δ adj-R²; FDR on train or test)."""
    nan = np.full(n_repeats, np.nan, dtype=np.float64)
    n = np.asarray(y).shape[0]
    if n < 2:
        return {
            "delta_adj_r2": nan,
            "mean_delta_adj_r2": nan,
            "frac_significant_fdr": nan,
        }
    splits = _stratified_holdout_splits_ols(
        conditions, n_repeats, seed, train_frac=train_frac
    )
    median_vals: list[float] = []
    mean_vals: list[float] = []
    fdr_vals: list[float] = []
    adj_red_vals: list[float] = []
    adj_full_vals: list[float] = []
    for tr, te in splits:
        med, mean, f, adj_red, adj_full = eval_nested_ols_on_split(
            y,
            theta1_rad,
            theta21_rad,
            tr,
            te,
            qc_mask=qc_mask,
            alpha=alpha,
            fdr_on_test=fdr_on_test,
        )
        median_vals.append(med)
        mean_vals.append(mean)
        fdr_vals.append(f)
        adj_red_vals.append(adj_red)
        adj_full_vals.append(adj_full)
    return {
        "delta_adj_r2": np.asarray(median_vals, dtype=np.float64),
        "mean_delta_adj_r2": np.asarray(mean_vals, dtype=np.float64),
        "frac_significant_fdr": np.asarray(fdr_vals, dtype=np.float64),
        "mean_adj_r2_red": np.asarray(adj_red_vals, dtype=np.float64),
        "mean_adj_r2_full": np.asarray(adj_full_vals, dtype=np.float64),
    }


def run_nested_cv_nested_ols_fold_scores(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    conditions: np.ndarray,
    *,
    n_folds: int = 5,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    seed: int = 0,
    fdr_on_test: bool = False,
) -> dict[str, np.ndarray]:
    """Per-fold nested OLS (test Δ adj-R²; FDR on train or test)."""
    nan = np.full(n_folds, np.nan, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.shape[0] < n_folds:
        return {
            "delta_adj_r2": nan,
            "mean_delta_adj_r2": nan,
            "frac_significant_fdr": nan,
            "mean_adj_r2_red": nan,
            "mean_adj_r2_full": nan,
        }
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy = np.zeros(y.shape[0], dtype=np.float64)
    median_vals: list[float] = []
    mean_vals: list[float] = []
    fdr_vals: list[float] = []
    adj_red_vals: list[float] = []
    adj_full_vals: list[float] = []
    for tr, te in skf.split(dummy, np.asarray(conditions, dtype=int)):
        med, mean, f, adj_red, adj_full = eval_nested_ols_on_split(
            y,
            theta1_rad,
            theta21_rad,
            tr,
            te,
            qc_mask=qc_mask,
            alpha=alpha,
            fdr_on_test=fdr_on_test,
        )
        median_vals.append(med)
        mean_vals.append(mean)
        fdr_vals.append(f)
        adj_red_vals.append(adj_red)
        adj_full_vals.append(adj_full)
    return {
        "delta_adj_r2": np.asarray(median_vals, dtype=np.float64),
        "mean_delta_adj_r2": np.asarray(mean_vals, dtype=np.float64),
        "frac_significant_fdr": np.asarray(fdr_vals, dtype=np.float64),
        "mean_adj_r2_red": np.asarray(adj_red_vals, dtype=np.float64),
        "mean_adj_r2_full": np.asarray(adj_full_vals, dtype=np.float64),
    }


def eval_theta1_only_nested_ols_on_split(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    *,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    fdr_on_test: bool = False,
) -> tuple[float, float, float]:
    """DR trials: nested H1(θ1) vs H1+H2(θ1) only; test Δ adj-R² and FDR."""
    y = np.asarray(y, dtype=np.float64)
    n_units = y.shape[1]
    qc = np.ones(n_units, dtype=bool) if qc_mask is None else np.asarray(qc_mask, dtype=bool)
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    y_tr, y_te = y[tr], y[te]
    x_red_tr = design_h1_block(t1[tr])
    x_full_tr = design_h2_block(t1[tr])
    train_fit = fit_nested_harmonics_batch(y_tr, x_red_tr, x_full_tr)

    coef_full = np.vstack(
        [train_fit.intercept, train_fit.a1, train_fit.b1, train_fit.a2, train_fit.b2]
    )
    coef_red, _, _, _ = np.linalg.lstsq(x_red_tr, y_tr, rcond=None)
    x_red_te = design_h1_block(t1[te])
    x_full_te = design_h2_block(t1[te])
    p_red = x_red_tr.shape[1]
    p_full = x_full_tr.shape[1]
    yhat_red_te = x_red_te @ coef_red
    yhat_full_te = x_full_te @ coef_full
    delta = _adj_r2(y_te, yhat_full_te, n_params=p_full) - _adj_r2(
        y_te, yhat_red_te, n_params=p_red
    )
    ss_tot_te = np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2, axis=0)
    delta_ok = (
        qc
        & np.isfinite(delta)
        & (ss_tot_te > 1e-8)
        & (delta >= -1.0)
        & (delta <= 1.0)
    )
    median_delta = float(np.nanmedian(delta[delta_ok])) if delta_ok.any() else float("nan")
    mean_delta = float(np.nanmean(delta[delta_ok])) if delta_ok.any() else float("nan")

    if fdr_on_test:
        n_obs_te = int(y_te.shape[0])
        sse_red = np.sum((y_te - yhat_red_te) ** 2, axis=0)
        sse_full = np.sum((y_te - yhat_full_te) ** 2, axis=0)
        df_num = p_full - p_red
        df_den = max(n_obs_te - p_full, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f_stat = ((sse_red - sse_full) / df_num) / np.maximum(sse_full / df_den, 1e-15)
        f_stat = np.where(np.isfinite(f_stat) & (f_stat >= 0), f_stat, np.nan)
        p_value = f_dist.sf(f_stat, df_num, df_den)
        reject, _ = bh_fdr(p_value, alpha=alpha)
        frac_fdr = float(np.mean(reject[qc])) if qc.any() else float("nan")
    else:
        reject, _ = bh_fdr(train_fit.p_value, alpha=alpha)
        frac_fdr = float(np.mean(reject[qc])) if qc.any() else float("nan")
    return median_delta, mean_delta, frac_fdr


def run_nested_cv_theta1_only_nested_ols_fold_scores(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    conditions: np.ndarray,
    *,
    n_folds: int = 5,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    seed: int = 0,
    fdr_on_test: bool = False,
) -> dict[str, np.ndarray]:
    """Per-fold θ1-only nested OLS on DR trials (same CV scheme as pooled joint H2)."""
    nan = np.full(n_folds, np.nan, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.shape[0] < n_folds:
        return {
            "delta_adj_r2": nan,
            "mean_delta_adj_r2": nan,
            "frac_significant_fdr": nan,
        }
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy = np.zeros(y.shape[0], dtype=np.float64)
    median_vals: list[float] = []
    mean_vals: list[float] = []
    fdr_vals: list[float] = []
    for tr, te in skf.split(dummy, np.asarray(conditions, dtype=int)):
        med, mean, f = eval_theta1_only_nested_ols_on_split(
            y,
            theta1_rad,
            tr,
            te,
            qc_mask=qc_mask,
            alpha=alpha,
            fdr_on_test=fdr_on_test,
        )
        median_vals.append(med)
        mean_vals.append(mean)
        fdr_vals.append(f)
    return {
        "delta_adj_r2": np.asarray(median_vals, dtype=np.float64),
        "mean_delta_adj_r2": np.asarray(mean_vals, dtype=np.float64),
        "frac_significant_fdr": np.asarray(fdr_vals, dtype=np.float64),
    }


def eval_sr_nested_ols_on_split(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    *,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """SR joint nested OLS: H1(θ1) vs H1+H2; test median Δ adj-R² and train FDR."""
    y = np.asarray(y, dtype=np.float64)
    n_units = y.shape[1]
    qc = np.ones(n_units, dtype=bool) if qc_mask is None else np.asarray(qc_mask, dtype=bool)
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    y_tr, y_te = y[tr], y[te]
    x_red_tr = design_h1_block(t1[tr])
    x_full_tr = design_h2_block(t1[tr])
    train_fit = fit_nested_harmonics_batch(y_tr, x_red_tr, x_full_tr)
    reject, _ = bh_fdr(train_fit.p_value, alpha=alpha)
    frac_fdr = float(np.mean(reject[qc])) if qc.any() else float("nan")

    coef_full = np.vstack(
        [train_fit.intercept, train_fit.a1, train_fit.b1, train_fit.a2, train_fit.b2]
    )
    coef_red, _, _, _ = np.linalg.lstsq(x_red_tr, y_tr, rcond=None)
    x_red_te = design_h1_block(t1[te])
    x_full_te = design_h2_block(t1[te])
    p_red = x_red_tr.shape[1]
    p_full = x_full_tr.shape[1]
    delta = _adj_r2(y_te, x_full_te @ coef_full, n_params=p_full) - _adj_r2(
        y_te, x_red_te @ coef_red, n_params=p_red
    )
    median_delta = float(np.nanmedian(delta[qc])) if qc.any() else float("nan")
    return median_delta, frac_fdr


def run_repeated_holdout_sr_nested_ols(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    conditions: np.ndarray,
    *,
    n_repeats: int = 50,
    train_frac: float = 0.8,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Repeated holdout joint nested H2 on single-reach trials."""
    nan = np.full(n_repeats, np.nan, dtype=np.float64)
    if np.asarray(y).shape[0] < 2:
        return {"delta_adj_r2": nan, "frac_significant_fdr": nan}
    splits = _stratified_holdout_splits_ols(conditions, n_repeats, seed, train_frac=train_frac)
    delta_vals: list[float] = []
    fdr_vals: list[float] = []
    for tr, te in splits:
        d, f = eval_sr_nested_ols_on_split(
            y, theta1_rad, tr, te, qc_mask=qc_mask, alpha=alpha
        )
        delta_vals.append(d)
        fdr_vals.append(f)
    return {
        "delta_adj_r2": np.asarray(delta_vals, dtype=np.float64),
        "frac_significant_fdr": np.asarray(fdr_vals, dtype=np.float64),
    }


def run_nested_cv_sr_nested_ols_fold_scores(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    conditions: np.ndarray,
    *,
    n_folds: int = 5,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Per-fold joint nested H2 on single-reach trials."""
    nan = np.full(n_folds, np.nan, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.shape[0] < n_folds:
        return {"delta_adj_r2": nan, "frac_significant_fdr": nan}
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy = np.zeros(y.shape[0], dtype=np.float64)
    delta_vals: list[float] = []
    fdr_vals: list[float] = []
    for tr, te in skf.split(dummy, np.asarray(conditions, dtype=int)):
        d, f = eval_sr_nested_ols_on_split(
            y, theta1_rad, tr, te, qc_mask=qc_mask, alpha=alpha
        )
        delta_vals.append(d)
        fdr_vals.append(f)
    return {
        "delta_adj_r2": np.asarray(delta_vals, dtype=np.float64),
        "frac_significant_fdr": np.asarray(fdr_vals, dtype=np.float64),
    }


def implied_phi_median_from_angles(
    y: np.ndarray,
    theta1_rad: np.ndarray,
    theta21_rad: np.ndarray,
    dr_ind: np.ndarray,
) -> np.ndarray:
    """Block-median implied interaction phase per neuron from trial-level rates."""
    n_units = y.shape[1]
    implied = np.full(n_units, np.nan, dtype=np.float64)
    block_phi = np.full((n_units, len(DR_IND_LEVELS)), np.nan, dtype=np.float64)

    for j, di in enumerate(DR_IND_LEVELS):
        mask = dr_ind == di
        if mask.sum() < 6:
            continue
        fit = fit_nested_harmonics_batch(
            y[mask],
            design_h1_block(theta1_rad[mask]),
            design_h2_block(theta1_rad[mask]),
        )
        block_phi[:, j] = implied_phi_from_h2(
            fit.h1_phase,
            fit.phase2,
            BLOCK_OFFSETS_DEG.get(int(di), np.nan),
        )

    for i in range(n_units):
        valid = np.isfinite(block_phi[i])
        if valid.any():
            implied[i] = np.angle(np.exp(1j * np.nanmedian(block_phi[i, valid])))
    return implied


def _circular_mean_deg(angles_rad: np.ndarray) -> float:
    valid = angles_rad[np.isfinite(angles_rad)]
    if valid.size == 0:
        return float("nan")
    return float(np.degrees(np.angle(np.mean(np.exp(1j * valid)))))


def zero_point_rotation_test(
    trial_prep: DpcaTrialPrep,
    *,
    qc_mask: np.ndarray,
    n_rot: int = 36,
    n_shuffle: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Verify implied-phi clustering is equivariant and not a coordinate-origin artifact."""
    y, theta1_rad, theta21_rad, dr_ind = _filter_dr_trials(trial_prep)
    phi0 = implied_phi_median_from_angles(y, theta1_rad, theta21_rad, dr_ind)
    qc = np.asarray(qc_mask, dtype=bool) & np.isfinite(phi0)
    if not qc.any():
        return {"error": "no QC neurons with finite implied phi"}

    stats0 = circular_offset_stats(phi0[qc])
    deltas = np.linspace(0.0, 2.0 * np.pi, n_rot, endpoint=False)
    r_vals: list[float] = []
    mu_vals: list[float] = []
    equivariance_r: list[float] = []
    mu_tracking_err_deg: list[float] = []

    for delta in deltas:
        phir = implied_phi_median_from_angles(
            y,
            theta1_rad + delta,
            theta21_rad + delta,
            dr_ind,
        )
        stats = circular_offset_stats(phir[qc])
        r_vals.append(stats.R)
        mu_vals.append(stats.mu_deg)
        residual = _wrap_rad(phir[qc] - phi0[qc] - delta)
        equivariance_r.append(float(np.abs(np.mean(np.exp(1j * residual)))))
        mu_tracking_err_deg.append(
            float(np.degrees(np.abs(_wrap_rad(np.deg2rad(stats.mu_deg) - np.deg2rad(stats0.mu_deg) - delta))))
        )

    r_coupled = np.asarray(r_vals, dtype=np.float64)
    r_t1_only: list[float] = []
    for delta in deltas[::3]:
        phir = implied_phi_median_from_angles(
            y,
            theta1_rad + delta,
            theta21_rad,
            dr_ind,
        )
        r_t1_only.append(circular_offset_stats(phir[qc]).R)

    rng = np.random.default_rng(seed)
    r_shuffle = np.empty(n_shuffle, dtype=np.float64)
    phi_qc = phi0[qc]
    for k in range(n_shuffle):
        r_shuffle[k] = circular_offset_stats(rng.uniform(0.0, 2.0 * np.pi, size=phi_qc.size)).R

    equivariance_mean = float(np.mean(equivariance_r))
    mu_track_mean = float(np.mean(mu_tracking_err_deg))
    r_shuffle_p95 = float(np.percentile(r_shuffle, 95))
    r_t1_only_mean = float(np.mean(r_t1_only))

    return {
        "n_qc": int(qc.sum()),
        "n_rotations": int(n_rot),
        "observed_R": stats0.R,
        "observed_mu_deg": stats0.mu_deg,
        "R_under_global_rotation": {
            "mean": float(np.mean(r_coupled)),
            "std": float(np.std(r_coupled)),
            "max_abs_dev_from_observed": float(np.max(np.abs(r_coupled - stats0.R))),
        },
        "mu_follows_rotation_origin_deg": {
            "mean_abs_error": mu_track_mean,
            "max_abs_error": float(np.max(mu_tracking_err_deg)),
        },
        "equivariance_consistency": {
            "mean_resultant": equivariance_mean,
            "mean_abs_neuron_error_deg": float(
                np.degrees(np.arccos(np.clip(equivariance_mean, -1.0, 1.0)))
            ),
        },
        "R_theta1_only_rotation_mean": r_t1_only_mean,
        "R_neuron_shuffle_null": {
            "mean": float(np.mean(r_shuffle)),
            "p95": r_shuffle_p95,
        },
        "verdict": {
            "R_invariant_under_global_rotation": bool(np.max(np.abs(r_coupled - stats0.R)) < 0.05),
            "mu_tracks_coordinate_origin": bool(mu_track_mean < 5.0),
            "neuron_phases_equivariant": bool(equivariance_mean > 0.95),
            "R_exceeds_neuron_shuffle_null": bool(stats0.R > r_shuffle_p95),
            "coupling_required": bool(r_t1_only_mean < stats0.R - 0.05),
            "clustering_not_coordinate_artifact": bool(
                equivariance_mean > 0.95
                and stats0.R > r_shuffle_p95
                and np.max(np.abs(r_coupled - stats0.R)) < 0.05
            ),
        },
        "interpretation": (
            "Global rotation of theta1 and theta21 together should shift the absolute mean mu by delta "
            "if clustering is only a coordinate-origin artifact; stable R with mu tracking delta would "
            "indicate a frame-dependent label. Uniform random phase null tests whether observed R exceeds "
            "chance concentration. If mu stays near theta1=0° lab origin across tests, treat absolute "
            "angle with caution and emphasize rotation-corrected or relative offsets."
        ),
        "_series": {
            "delta_deg": np.degrees(deltas).tolist(),
            "R": r_coupled.tolist(),
            "mu_deg": mu_vals,
        },
    }


def compare_implied_phi_references(
    implied_phi: np.ndarray,
    *,
    pd_rad: np.ndarray,
    ang21_m_rad: np.ndarray | None = None,
    phi_free: np.ndarray | None = None,
    qc_mask: np.ndarray,
) -> dict[str, Any]:
    """Compare population implied-phi direction to task and fitted reference angles."""
    qc = np.asarray(qc_mask, dtype=bool) & np.isfinite(implied_phi) & np.isfinite(pd_rad)
    if ang21_m_rad is not None:
        qc &= np.isfinite(ang21_m_rad)
    if phi_free is not None:
        qc &= np.isfinite(phi_free)
    if not qc.any():
        return {"error": "no QC neurons for reference comparison"}

    phi_qc = implied_phi[qc]
    mu_implied_deg = circular_offset_stats(phi_qc).mu_deg

    dr_rows = CONDITION_DF[(CONDITION_DF.index >= 7) & (CONDITION_DF["dr"] == True)]  # noqa: E712
    theta2_levels = sorted(int(v) for v in dr_rows["theta2"].dropna().unique())

    fixed_refs: dict[str, float] = {
        "theta1_lab_origin_0deg": 0.0,
        "theta1_lab_180deg": 180.0,
        "theta2_mean_across_dr_blocks": float(np.mean(theta2_levels)),
        "dr_coupling_offset_180deg": 180.0,
        "dr_coupling_offset_120deg": 120.0,
        "dr_coupling_offset_150deg": 150.0,
    }

    population_refs: dict[str, float] = {
        "population_mean_pd": _circular_mean_deg(pd_rad[qc]),
        "population_mean_pd_plus_180": _circular_mean_deg(pd_rad[qc] + np.pi),
    }
    if ang21_m_rad is not None:
        population_refs["population_mean_ang21_m"] = _circular_mean_deg(ang21_m_rad[qc])
    if phi_free is not None:
        population_refs["population_mean_free_phi"] = _circular_mean_deg(phi_free[qc])

    def _offset_payload(name: str, ref_deg: float) -> dict[str, float]:
        offset = float(np.degrees(_wrap_rad(np.deg2rad(ref_deg) - np.deg2rad(mu_implied_deg))))
        return {
            "reference_deg": ref_deg,
            "offset_wrap_ref_minus_mu_implied_deg": offset,
            "abs_offset_deg": abs(offset),
        }

    fixed_compare = {k: _offset_payload(k, v) for k, v in fixed_refs.items()}
    pop_compare = {k: _offset_payload(k, v) for k, v in population_refs.items()}

    per_neuron_refs: dict[str, dict[str, float]] = {}
    for label, arr in [
        ("pd", pd_rad),
        ("pd_plus_180", pd_rad + np.pi),
        ("ang21_m", ang21_m_rad),
        ("free_phi", phi_free),
    ]:
        if arr is None:
            continue
        offsets = _wrap_rad(arr[qc] - phi_qc)
        per_neuron_refs[label] = {
            "median_abs_offset_deg": float(np.median(np.degrees(np.abs(offsets)))),
            "circ_mean_offset_deg": _circular_mean_deg(offsets),
            "R": circular_offset_stats(offsets, mu0_rad=0.0).R,
        }

    all_refs = {**fixed_compare, **pop_compare}
    closest = min(all_refs.items(), key=lambda kv: kv[1]["abs_offset_deg"])

    return {
        "n_qc": int(qc.sum()),
        "implied_phi_mu_deg": mu_implied_deg,
        "fixed_task_references": fixed_compare,
        "population_references": pop_compare,
        "per_neuron_reference_offsets": per_neuron_refs,
        "closest_reference": {
            "name": closest[0],
            **closest[1],
        },
        "interpretation": (
            "Fixed task references use lab-frame theta1/theta2 anchors from condition_map.csv. "
            "Population references compare to circular means of fitted PD / ang21_m / free_phi. "
            "Small abs_offset to a reference suggests alignment; per-neuron offsets test whether "
            "implied phi tracks known neuron-specific phases."
        ),
    }


def trial_shuffle_null(
    trial_prep: DpcaTrialPrep,
    *,
    n_perm: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """Trial-level label shuffle null for pooled H2 F-test p-values, shape ``(n_perm, n_units)``."""
    y, theta1_rad, theta21_rad, _ = _filter_dr_trials(trial_prep)
    x_red = design_h1_pooled(theta1_rad, theta21_rad)
    x_full = design_h2_pooled(theta1_rad, theta21_rad)
    n_trials = y.shape[0]
    rng = np.random.default_rng(seed)
    null_p = np.full((n_perm, y.shape[1]), np.nan, dtype=np.float64)
    for k in range(n_perm):
        perm = rng.permutation(n_trials)
        fit = fit_nested_harmonics_batch(y, x_red[perm], x_full[perm])
        null_p[k] = fit.p_value
    return null_p


@dataclass(frozen=True)
class Theta1H2NestedResult:
    snapshot: Theta1H2NestedSnapshot
    summary: dict[str, Any]
    null_p_values: np.ndarray | None = None


def summarize_population(
    snapshot: Theta1H2NestedSnapshot,
    *,
    qc_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    null_p_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """Population summary with BH-FDR on pooled and block-level stats."""
    pooled = snapshot.pooled
    qc = np.ones(pooled.p_value.size, dtype=bool) if qc_mask is None else np.asarray(qc_mask, dtype=bool)

    reject, p_fdr = bh_fdr(pooled.p_value, alpha=alpha)
    reject_qc = reject & qc

    block_significant = np.zeros((pooled.p_value.size, len(snapshot.blocks)), dtype=bool)
    block_p = np.full((pooled.p_value.size, len(snapshot.blocks)), np.nan)
    block_amp2 = np.full((pooled.p_value.size, len(snapshot.blocks)), np.nan)
    block_phase2 = np.full((pooled.p_value.size, len(snapshot.blocks)), np.nan)
    block_implied_phi = np.full((pooled.p_value.size, len(snapshot.blocks)), np.nan)
    block_dr_ind = np.full(len(snapshot.blocks), np.nan)

    for j, block in enumerate(snapshot.blocks):
        block_dr_ind[j] = block.dr_ind
        block_p[:, j] = block.fit.p_value
        block_amp2[:, j] = block.fit.amp2
        block_phase2[:, j] = block.fit.phase2
        block_significant[:, j] = block.fit.p_value < alpha
        block_implied_phi[:, j] = implied_phi_from_h2(
            block.fit.h1_phase,
            block.fit.phase2,
            block.block_offset_deg,
        )

    n_blocks_sig = block_significant.sum(axis=1)
    pooled_sig_qc = reject_qc
    block_any_sig_qc = (block_significant & qc[:, None]).any(axis=1)

    summary: dict[str, Any] = {
        "n_units_total": int(pooled.p_value.size),
        "n_qc": int(qc.sum()),
        "n_trials": snapshot.n_trials,
        "window_s": list(snapshot.window_s),
        "alpha": alpha,
        "pooled": {
            "frac_significant_raw": float(np.mean(pooled.p_value[qc] < alpha)) if qc.any() else float("nan"),
            "frac_significant_fdr": float(np.mean(reject_qc)) if qc.any() else float("nan"),
            "median_amp2": float(np.nanmedian(pooled.amp2[qc])) if qc.any() else float("nan"),
            "median_delta_adj_r2": float(np.nanmedian(pooled.delta_adj_r2[qc])) if qc.any() else float("nan"),
            "std_delta_adj_r2": float(np.nanstd(pooled.delta_adj_r2[qc], ddof=1))
            if int(qc.sum()) > 1
            else float("nan"),
            "median_f_stat": float(np.nanmedian(pooled.f_stat[qc])) if qc.any() else float("nan"),
        },
        "blocks": {
            "dr_ind_levels": [int(b.dr_ind) for b in snapshot.blocks],
            "block_offsets_deg": [b.block_offset_deg for b in snapshot.blocks],
            "frac_any_block_significant_raw": float(np.mean(block_any_sig_qc)) if qc.any() else float("nan"),
            "frac_ge2_blocks_significant": float(np.mean((n_blocks_sig >= 2) & qc)) if qc.any() else float("nan"),
            "median_amp2_per_block": [
                float(np.nanmedian(block_amp2[qc, j])) if qc.any() else float("nan")
                for j in range(len(snapshot.blocks))
            ],
        },
        "consistency": {
            "frac_pooled_fdr_also_block_raw": float(
                np.mean(pooled_sig_qc & block_any_sig_qc)
            )
            / max(float(np.mean(pooled_sig_qc)), 1e-12)
            if pooled_sig_qc.any()
            else float("nan"),
            "frac_pooled_fdr_with_ge1_block": float(np.mean(pooled_sig_qc & block_any_sig_qc))
            if pooled_sig_qc.any()
            else float("nan"),
        },
        "block_implied_phi_median_deg": [
            float(np.degrees(np.angle(np.exp(1j * np.nanmedian(block_implied_phi[qc, j])))))
            if qc.any()
            else float("nan")
            for j in range(len(snapshot.blocks))
        ],
    }

    if null_p_values is not None:
        null = np.asarray(null_p_values, dtype=np.float64)
        obs = pooled.p_value[None, :]
        summary["null_calibration"] = {
            "n_perm": int(null.shape[0]),
            "expected_frac_significant": alpha,
            "empirical_frac_significant": float(np.mean(null < alpha)),
            "empirical_frac_significant_qc": float(np.mean(null[:, qc] < alpha)) if qc.any() else float("nan"),
            "p_empirical_vs_expected": float(np.mean((null < alpha).mean(axis=1) >= alpha)),
        }

    summary["evidence"] = {
        "additive_vs_multiplicative": (
            "Significant theta1 second harmonic (nested F-test) supports multiplicative "
            "structure; pure additive f(theta1)+g(theta21) cannot generate theta1 H2."
        ),
        "phase_inference": (
            "Block-level H2 phase2 implies interaction phase phi via "
            "phi = wrap(2*phase2 + block_offset - h1_phase), without assuming PD+180."
        ),
    }
    summary["_arrays"] = {
        "p_fdr": p_fdr,
        "reject_fdr": reject,
        "block_p": block_p,
        "block_amp2": block_amp2,
        "block_phase2": block_phase2,
        "block_implied_phi": block_implied_phi,
        "block_dr_ind": block_dr_ind,
        "n_blocks_sig": n_blocks_sig,
    }
    return summary


def summarize_phi_vs_block_offset(
    block_implied_phi: np.ndarray,
    block_offsets_deg: np.ndarray | list[float],
    *,
    qc_mask: np.ndarray,
    alpha: float = 0.05,
    min_blocks: int = 3,
) -> dict[str, Any]:
    """Test whether block-level implied φ tracks θ21 block offset (formula entanglement).

    If φ extraction is correct, implied φ should be offset-invariant (slope ≈ 0).
    A systematic slope ≠ 0 suggests φ is entangled with block offset structure and must
    be distinguished from global coordinate rotation artifacts before interpreting absolute phase.
    """
    phi = np.asarray(block_implied_phi, dtype=np.float64)
    offsets = np.asarray(block_offsets_deg, dtype=np.float64)
    qc = np.asarray(qc_mask, dtype=bool)
    n_blocks = phi.shape[1]
    if offsets.size != n_blocks:
        raise ValueError("block_offsets_deg length must match block_implied_phi columns")

    block_median_deg = np.full(n_blocks, np.nan, dtype=np.float64)
    for j in range(n_blocks):
        col = phi[qc, j]
        valid = np.isfinite(col)
        if valid.any():
            block_median_deg[j] = np.degrees(np.angle(np.exp(1j * np.nanmedian(col[valid]))))

    pop_valid = np.isfinite(block_median_deg)
    pop: dict[str, Any] = {"n_blocks": int(n_blocks), "n_blocks_finite": int(pop_valid.sum())}
    if pop_valid.sum() >= 2:
        slope, intercept, r_val, p_val, slope_se = linregress(
            offsets[pop_valid], block_median_deg[pop_valid]
        )
        pop.update(
            {
                "slope_deg_per_offset_deg": float(slope),
                "intercept_deg": float(intercept),
                "r": float(r_val),
                "p_value": float(p_val),
                "slope_se": float(slope_se),
                "block_median_deg": block_median_deg.tolist(),
                "block_offsets_deg": offsets.tolist(),
            }
        )
    else:
        pop["error"] = "insufficient finite block medians"

    per_slopes: list[float] = []
    per_p: list[float] = []
    per_r: list[float] = []
    per_n: list[int] = []
    for i in np.where(qc)[0]:
        valid = np.isfinite(phi[i]) & np.isfinite(offsets)
        if valid.sum() < min_blocks:
            continue
        off = offsets[valid]
        order = np.argsort(off)
        phi_unwrap_deg = np.degrees(np.unwrap(phi[i, valid][order]))
        off_sorted = off[order]
        slope, _, r_val, p_val, _ = linregress(off_sorted, phi_unwrap_deg)
        per_slopes.append(float(slope))
        per_p.append(float(p_val))
        per_r.append(float(r_val))
        per_n.append(int(valid.sum()))

    per: dict[str, Any] = {"n_neurons_tested": len(per_slopes)}
    if per_slopes:
        slopes_arr = np.asarray(per_slopes, dtype=np.float64)
        p_arr = np.asarray(per_p, dtype=np.float64)
        per.update(
            {
                "median_slope_deg_per_offset_deg": float(np.median(slopes_arr)),
                "mean_slope_deg_per_offset_deg": float(np.mean(slopes_arr)),
                "frac_slope_p_lt_alpha": float(np.mean(p_arr < alpha)),
                "frac_abs_slope_gt_0_5": float(np.mean(np.abs(slopes_arr) > 0.5)),
                "frac_abs_slope_gt_1_0": float(np.mean(np.abs(slopes_arr) > 1.0)),
                "median_r": float(np.median(per_r)),
            }
        )
    else:
        per["error"] = "no QC neurons with enough finite block phis"

    slope_pop = pop.get("slope_deg_per_offset_deg", float("nan"))
    p_pop = pop.get("p_value", float("nan"))
    offset_entangled = bool(np.isfinite(slope_pop) and np.isfinite(p_pop) and p_pop < alpha)
    slope_near_zero = bool(np.isfinite(slope_pop) and abs(slope_pop) < 0.3)
    slope_near_one = bool(np.isfinite(slope_pop) and abs(slope_pop - 1.0) < 0.3)

    return {
        "population_block_median_regression": pop,
        "per_neuron_regression": per,
        "flags": {
            "offset_dependent_population": offset_entangled,
            "slope_near_zero_population": slope_near_zero and not offset_entangled,
            "slope_near_one_population": slope_near_one,
        },
        "interpretation": (
            "Population regression of block-median implied φ on θ21 block offset (120–240°). "
            "Slope ≈ 0 supports offset-invariant φ (extraction consistent). "
            "Significant slope ≠ 0 indicates φ tracks block offset and must be separated from "
            "global rotation-null coordinate artifacts before trusting absolute phase. "
            "Slope ≈ 1 suggests incomplete offset removal in the φ formula."
        ),
        "recommended_next": (
            "If offset_dependent_population: inspect per-neuron slopes and formula terms (phase2, h1_phase) "
            "before rotation null. If slope_near_zero: proceed with rotation null and reference comparisons."
            if offset_entangled
            else "If slope_near_zero: proceed with rotation null; offset entanglement less likely at population level."
        ),
    }


def simulate_add_vs_mul_trials(
    *,
    n_units: int = 118,
    noise_std: float = 0.08,
    interaction_strength: float = 0.35,
    seed: int = 0,
) -> tuple[DpcaTrialPrep, DpcaTrialPrep]:
    """Synthetic DR 7–36 worlds: additive vs multiplicative interaction."""
    rng = np.random.default_rng(seed)
    from drnn.data.rates import Rates

    trial_prep = Rates.from_nkt(dr_range="7-36", align="go").prep_window(window_s=(-0.4, 0.0))
    cond = np.asarray(trial_prep.trial_conditions, dtype=int)
    dr_ids = set(int(c) for c in trial_prep.dr_cond_ids)
    keep = np.isin(cond, list(dr_ids))
    theta1_rad, theta21_rad, _ = trial_theta_labels(cond[keep])
    n_trials = int(keep.sum())
    n_units = min(n_units, trial_prep.binned_trials.shape[0])

    pd = rng.uniform(0, 2 * np.pi, size=n_units)
    phi = rng.uniform(0, 2 * np.pi, size=n_units)
    a1 = rng.uniform(0.4, 1.0, size=n_units)
    a2 = rng.uniform(0.1, 0.4, size=n_units)
    b_mul = rng.uniform(0.2, 0.8, size=n_units) * interaction_strength
    c = rng.normal(0.0, 0.1, size=n_units)

    add_rates = np.zeros((n_units, n_trials), dtype=np.float64)
    mul_rates = np.zeros((n_units, n_trials), dtype=np.float64)
    cos1 = np.cos(theta1_rad[:, None] - pd[None, :])
    cos21_add = np.cos(theta21_rad[:, None] - phi[None, :])
    cos21_mul = np.cos(theta21_rad[:, None] - phi[None, :])
    inter = cos1 * cos21_mul

    for i in range(n_units):
        add_rates[i] = c[i] + a1[i] * cos1[:, i] + a2[i] * cos21_add[:, i]
        mul_rates[i] = add_rates[i] + b_mul[i] * inter[:, i]

    add_rates = add_rates + rng.normal(0, noise_std, size=add_rates.shape)
    mul_rates = mul_rates + rng.normal(0, noise_std, size=mul_rates.shape)

    def _to_prep(rates: np.ndarray) -> DpcaTrialPrep:
        binned = rates[:, :, None]
        return DpcaTrialPrep(
            binned_trials=binned,
            trial_conditions=cond[keep].copy(),
            condition_ids=tuple(int(c) for c in trial_prep.dr_cond_ids),
            dr_cond_ids=trial_prep.dr_cond_ids,
            bin_time=trial_prep.bin_time.copy(),
            neuron_indices=trial_prep.neuron_indices[:n_units].copy(),
        )

    return _to_prep(add_rates), _to_prep(mul_rates)


def run_validation_synthetic(*, alpha: float = 0.05, n_perm: int = 100) -> dict[str, Any]:
    """Sanity check: mul population should show higher H2 significance than add."""
    add_prep, mul_prep = simulate_add_vs_mul_trials(seed=0)
    add_snap = fit_prep_snapshot(add_prep)
    mul_snap = fit_prep_snapshot(mul_prep)
    add_sum = summarize_population(add_snap, alpha=alpha)
    mul_sum = summarize_population(mul_snap, alpha=alpha)
    null_p = trial_shuffle_null(add_prep, n_perm=n_perm, seed=1)
    null_sum = summarize_population(add_snap, alpha=alpha, null_p_values=null_p)
    return {
        "additive_frac_significant_raw": add_sum["pooled"]["frac_significant_raw"],
        "multiplicative_frac_significant_raw": mul_sum["pooled"]["frac_significant_raw"],
        "additive_frac_significant_fdr": add_sum["pooled"]["frac_significant_fdr"],
        "multiplicative_frac_significant_fdr": mul_sum["pooled"]["frac_significant_fdr"],
        "null_calibration": null_sum.get("null_calibration", {}),
        "pass_mul_gt_add": mul_sum["pooled"]["frac_significant_raw"]
        > add_sum["pooled"]["frac_significant_raw"],
        "pass_null_near_alpha": abs(
            null_sum.get("null_calibration", {}).get("empirical_frac_significant", 1.0) - alpha
        )
        < 0.03,
    }
