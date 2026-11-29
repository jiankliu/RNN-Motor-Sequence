"""Per-unit nested ladder tests (M1 / M2 / M4) on Wang-18 condition means."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from drnn.analysis.binding.population_joint_ladder import LevelName, design, ols, pooled_r2
from drnn.analysis.binding.theta1_h2_nested import bh_fdr

__all__ = [
    "summarize_unit_ladder",
    "unit_nested_f_pvalue",
]


def unit_nested_f_pvalue(
    y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    reduced: LevelName,
    full: LevelName,
) -> tuple[float, float]:
    """Nested F-test p-value and delta pooled R² for one unit (n_cond,)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    Dr, _ = design(theta1, theta21, reduced)
    Df, _ = design(theta1, theta21, full)
    _, yhat_r = ols(y[:, None], Dr)
    _, yhat_f = ols(y[:, None], Df)
    yhat_r = yhat_r.ravel()
    yhat_f = yhat_f.ravel()
    n = y.shape[0]
    rr = np.linalg.matrix_rank(Dr)
    rf = np.linalg.matrix_rank(Df)
    df1 = rf - rr
    df2 = n - rf
    if df1 <= 0 or df2 <= 0:
        return float("nan"), float("nan")
    ssr = float(np.sum((y - yhat_r) ** 2))
    ssf = float(np.sum((y - yhat_f) ** 2))
    if ssf <= 0:
        return 0.0, pooled_r2(y[:, None], yhat_f) - pooled_r2(y[:, None], yhat_r)
    f_stat = ((ssr - ssf) / df1) / (ssf / df2)
    p = float(stats.f.sf(f_stat, df1, df2))
    dr2 = pooled_r2(y[:, None], yhat_f) - pooled_r2(y[:, None], yhat_r)
    return p, dr2


def summarize_unit_ladder(
    Y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Per-unit M4 vs M1 (any non-additive) and M4 vs M2 (joint beyond curvature)."""
    Y = np.asarray(Y, dtype=np.float64)
    n_units = Y.shape[1]
    p_m4_m1 = np.empty(n_units, dtype=np.float64)
    p_m4_m2 = np.empty(n_units, dtype=np.float64)
    dr2_m4_m1 = np.empty(n_units, dtype=np.float64)
    dr2_m4_m2 = np.empty(n_units, dtype=np.float64)
    for u in range(n_units):
        p_m4_m1[u], dr2_m4_m1[u] = unit_nested_f_pvalue(Y[:, u], theta1, theta21, "H1", "rel")
        p_m4_m2[u], dr2_m4_m2[u] = unit_nested_f_pvalue(Y[:, u], theta1, theta21, "H2marg", "rel")

    rej_m1, pfdr_m1 = bh_fdr(p_m4_m1, alpha=alpha)
    rej_m2, pfdr_m2 = bh_fdr(p_m4_m2, alpha=alpha)

    def _frac(mask: np.ndarray) -> float:
        valid = np.isfinite(p_m4_m1)
        return float(mask[valid].mean()) if valid.any() else float("nan")

    return {
        "n_units": n_units,
        "frac_nonadditive_raw": _frac(p_m4_m1 < alpha),
        "frac_joint_beyond_h2marg_raw": _frac(p_m4_m2 < alpha),
        "frac_nonadditive_fdr": float(rej_m1.mean()),
        "frac_joint_beyond_h2marg_fdr": float(rej_m2.mean()),
        "p_m4_vs_m1": p_m4_m1,
        "p_m4_vs_m2": p_m4_m2,
        "p_fdr_m4_vs_m1": pfdr_m1,
        "p_fdr_m4_vs_m2": pfdr_m2,
        "delta_r2_m4_vs_m1": dr2_m4_m1,
        "delta_r2_m4_vs_m2": dr2_m4_m2,
        "median_delta_r2_m4_vs_m2": float(np.nanmedian(dr2_m4_m2)),
    }


def summarize_unit_ladder_json(Y: np.ndarray, theta1: np.ndarray, theta21: np.ndarray) -> dict[str, Any]:
    """JSON-safe summary (drop per-unit arrays)."""
    full = summarize_unit_ladder(Y, theta1, theta21)
    return {k: v for k, v in full.items() if not isinstance(v, np.ndarray)}
