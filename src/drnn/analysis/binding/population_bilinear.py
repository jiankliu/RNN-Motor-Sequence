"""Harmonic bilinear population model on Wang DR condition means (7–18).

v(θ1, θ2) ≈ μ + A u1 + B u2 + C (u1 ⊗ u2)

Cross-validated R² uses leave-one-condition-out on the 12 DR rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from drnn.constants import DR_CONDITION_IDS
from drnn.data.dataloader import CONDITION_DF

__all__ = [
    "design_population_additive",
    "design_population_bilinear",
    "dr_condition_angles",
    "fit_population_bilinear_dr",
    "loocv_r2",
    "run_synthetic_bilinear_sanity",
]


def dr_condition_angles(cond_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """θ1 and MovDir2 (θ21) in radians for DR rows, in fixed DR_CONDITION_IDS order.

    Second angle is ``theta21`` (MovDir2) from ``condition_map.csv``.

    Returns ``(dr_cond_ids, theta1_rad, theta21_rad)`` each length 12.
    """
    cond_ids = np.asarray(cond_ids, dtype=int)
    present = set(int(c) for c in cond_ids)
    dr_ids: list[int] = []
    t1: list[float] = []
    t2: list[float] = []
    for cid in DR_CONDITION_IDS:
        if int(cid) not in present:
            raise ValueError(f"Missing DR condition {cid} in cond_ids")
        row = CONDITION_DF.loc[int(cid)]
        if not bool(row["dr"]):
            raise ValueError(f"Condition {cid} is not DR")
        if pd_is_na(row["theta21"]):
            raise ValueError(f"DR condition {cid} has no theta21 in condition_map")
        dr_ids.append(int(cid))
        t1.append(np.deg2rad(float(row["theta1"])))
        t2.append(np.deg2rad(float(row["theta21"])))
    return (
        np.asarray(dr_ids, dtype=np.int32),
        np.asarray(t1, dtype=np.float64),
        np.asarray(t2, dtype=np.float64),
    )


def population_row_index(cond_ids: np.ndarray, cid: int) -> int:
    matches = np.where(cond_ids == int(cid))[0]
    if matches.size != 1:
        raise ValueError(f"Expected one row for condition {cid}, got {matches.size}")
    return int(matches[0])


def pd_is_na(val: object) -> bool:
    try:
        import pandas as pd

        return bool(pd.isna(val))
    except ImportError:
        return val is None or (isinstance(val, float) and np.isnan(val))


def _unit_direction(theta_rad: np.ndarray) -> np.ndarray:
    t = np.asarray(theta_rad, dtype=np.float64)
    return np.column_stack([np.cos(t), np.sin(t)])


def _kronecker_features(theta1_rad: np.ndarray, theta2_rad: np.ndarray) -> np.ndarray:
    c1, s1 = np.cos(theta1_rad), np.sin(theta1_rad)
    c2, s2 = np.cos(theta2_rad), np.sin(theta2_rad)
    return np.column_stack([c1 * c2, c1 * s2, s1 * c2, s1 * s2])


def design_population_additive(theta1_rad: np.ndarray, theta2_rad: np.ndarray) -> np.ndarray:
    """Design ``(n, 5)``: intercept, cos/sin θ1, cos/sin θ2."""
    t1 = np.asarray(theta1_rad, dtype=np.float64)
    t2 = np.asarray(theta2_rad, dtype=np.float64)
    u1 = _unit_direction(t1)
    u2 = _unit_direction(t2)
    return np.column_stack([np.ones_like(t1), u1, u2])


def design_population_bilinear(theta1_rad: np.ndarray, theta2_rad: np.ndarray) -> np.ndarray:
    """Design ``(n, 9)``: additive block + u1 ⊗ u2 (4 columns)."""
    x_add = design_population_additive(theta1_rad, theta2_rad)
    kron = _kronecker_features(theta1_rad, theta2_rad)
    return np.column_stack([x_add, kron])


def _ridge_solve(x: np.ndarray, y: np.ndarray, ridge_alpha: float | None) -> np.ndarray:
    """Coefficients ``(p, n_units)`` mapping ``x @ coef ≈ y``."""
    if ridge_alpha is None or ridge_alpha <= 0:
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        return coef
    xtx = x.T @ x
    p = x.shape[1]
    reg = xtx + float(ridge_alpha) * np.eye(p, dtype=np.float64)
    xty = x.T @ y
    return np.linalg.solve(reg, xty)


def loocv_r2(
    y: np.ndarray,
    x: np.ndarray,
    *,
    ridge_alpha: float | None = None,
) -> float:
    """Pooled leave-one-row-out R² over all entries of ``y`` (n_obs, n_units).

    Denominator uses per-unit means over all ``n_obs`` rows (global μ).
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_obs = y.shape[0]
    if x.shape[0] != n_obs:
        raise ValueError("x and y row counts must match")
    y_hat = np.zeros_like(y)
    for i in range(n_obs):
        mask = np.ones(n_obs, dtype=bool)
        mask[i] = False
        coef = _ridge_solve(x[mask], y[mask], ridge_alpha)
        y_hat[i] = x[i] @ coef
    mu = y.mean(axis=0, keepdims=True)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - mu) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def _mult_var_frac(y: np.ndarray, coef_mul: np.ndarray, x_mul: np.ndarray) -> tuple[float, np.ndarray]:
    """Fraction of ‖v - μ‖² explained by the ⊗ block; per-row v_mult (n_obs, n_units)."""
    y = np.asarray(y, dtype=np.float64)
    mu = y.mean(axis=0, keepdims=True)
    centered = y - mu
    ss_tot = float(np.sum(centered ** 2))
    # Interaction columns are indices 5:9
    c_block = coef_mul[5:9, :]
    v_mult = x_mul[:, 5:9] @ c_block
    ss_mult = float(np.sum(v_mult ** 2))
    frac = ss_mult / ss_tot if ss_tot > 0 else float("nan")
    return frac, v_mult


def fit_population_bilinear_dr(
    cond_ids: np.ndarray,
    population: np.ndarray,
    *,
    ridge_alpha: float | None = None,
) -> dict[str, Any]:
    """Fit additive vs bilinear models on DR 7–18 condition means.

    Returns CV R², delta, multiplicative variance fraction, and full-data coefficients.
    """
    population = np.asarray(population, dtype=np.float64)
    dr_ids, t1, t2 = dr_condition_angles(cond_ids)
    rows = [population_row_index(cond_ids, int(cid)) for cid in dr_ids]
    y = population[np.asarray(rows, dtype=int)]

    x_add = design_population_additive(t1, t2)
    x_mul = design_population_bilinear(t1, t2)

    r2_cv_add = loocv_r2(y, x_add, ridge_alpha=ridge_alpha)
    r2_cv_mul = loocv_r2(y, x_mul, ridge_alpha=ridge_alpha)
    delta_r2_cv = float(r2_cv_mul - r2_cv_add) if np.isfinite(r2_cv_mul) and np.isfinite(r2_cv_add) else float("nan")

    coef_add = _ridge_solve(x_add, y, ridge_alpha)
    coef_mul = _ridge_solve(x_mul, y, ridge_alpha)
    mult_frac, v_mult = _mult_var_frac(y, coef_mul, x_mul)

    yhat_add = x_add @ coef_add
    yhat_mul = x_mul @ coef_mul
    mu = y.mean(axis=0)
    ss_tot = float(np.sum((y - mu) ** 2))
    ss_res_add = float(np.sum((y - yhat_add) ** 2))
    ss_res_mul = float(np.sum((y - yhat_mul) ** 2))
    r2_train_add = float(1.0 - ss_res_add / ss_tot) if ss_tot > 0 else float("nan")
    r2_train_mul = float(1.0 - ss_res_mul / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "dr_cond_ids": dr_ids,
        "r2_cv_add": r2_cv_add,
        "r2_cv_mul": r2_cv_mul,
        "delta_r2_cv": delta_r2_cv,
        "mult_var_frac": mult_frac,
        "r2_train_add": r2_train_add,
        "r2_train_mul": r2_train_mul,
        "coef_add": coef_add,
        "coef_mul": coef_mul,
        "v_mult": v_mult,
        "predicted_add": yhat_add,
        "predicted_mul": yhat_mul,
        "population_dr": y,
        "ridge_alpha": ridge_alpha,
    }


def run_synthetic_bilinear_sanity(
    *,
    seed: int = 0,
    n_units: int = 40,
    noise_scale: float = 0.02,
) -> dict[str, Any]:
    """Generate DR means from known A,B,C; check CV prefers bilinear model."""
    rng = np.random.default_rng(seed)
    dr_ids, t1, t2 = dr_condition_angles(np.asarray(DR_CONDITION_IDS, dtype=int))
    x_mul = design_population_bilinear(t1, t2)
    n_obs = x_mul.shape[0]
    coef_true = rng.normal(scale=0.5, size=(x_mul.shape[1], n_units))
    # Ensure interaction block is non-trivial
    coef_true[5:9, :] *= 2.0
    y = x_mul @ coef_true + noise_scale * rng.standard_normal((n_obs, n_units))
    # Build fake cond_ids / population in Wang order
    from drnn.constants import CONDITION_IDS

    cond_ids = np.asarray(CONDITION_IDS, dtype=int)
    population = np.zeros((len(cond_ids), n_units), dtype=np.float64)
    for i, cid in enumerate(dr_ids):
        row = int(np.where(cond_ids == cid)[0][0])
        population[row] = y[i]
    population[:6] = rng.normal(scale=0.1, size=(6, n_units))

    result = fit_population_bilinear_dr(cond_ids, population)
    ok_delta = result["delta_r2_cv"] > 0.05
    ok_mult = result["mult_var_frac"] > 0.1
    return {
        "delta_r2_cv": float(result["delta_r2_cv"]),
        "mult_var_frac": float(result["mult_var_frac"]),
        "r2_cv_add": float(result["r2_cv_add"]),
        "r2_cv_mul": float(result["r2_cv_mul"]),
        "pass": bool(ok_delta and ok_mult),
    }
