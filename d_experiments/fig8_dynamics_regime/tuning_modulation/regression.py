"""Pooled OLS and divisive / subtractive classification."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from common import TAU_INTERCEPT, TAU_SLOPE

ModulationClass = Literal[
    "divisive",
    "multiplicative",
    "subtractive",
    "additive",
    "divisive_subtractive",
    "mixed_other",
]


def pooled_ols(
    r_base: np.ndarray,
    r_mod: np.ndarray,
    *,
    min_base: float = 0.0,
) -> dict[str, Any]:
    """Fit ``r_mod = slope * r_base + intercept`` on pooled entries."""
    x = r_base.reshape(-1)
    y = r_mod.reshape(-1)
    use = np.isfinite(x) & np.isfinite(y)
    if min_base > 0:
        use &= x > min_base
    if use.sum() < 3:
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "r2": float("nan"),
            "n_pairs": int(use.sum()),
        }
    xu, yu = x[use], y[use]
    xm, ym = xu.mean(), yu.mean()
    var_x = float(np.sum((xu - xm) ** 2))
    if var_x < 1e-18:
        slope = float("nan")
        intercept = float("nan")
        r2 = float("nan")
    else:
        slope = float(np.sum((xu - xm) * (yu - ym)) / var_x)
        intercept = float(ym - slope * xm)
        pred = slope * xu + intercept
        ss_res = float(np.sum((yu - pred) ** 2))
        ss_tot = float(np.sum((yu - ym) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else float("nan")
    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "n_pairs": int(use.sum()),
    }


def classify_modulation(
    slope: float,
    intercept: float,
    *,
    tau_s: float = TAU_SLOPE,
    tau_i: float = TAU_INTERCEPT,
) -> ModulationClass:
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return "mixed_other"
    near0_i = abs(intercept) < tau_i
    near1_s = abs(slope - 1.0) < tau_s
    if slope < 1.0 - tau_s and near0_i:
        return "divisive"
    if slope > 1.0 + tau_s and near0_i:
        return "multiplicative"
    if near1_s and intercept < -tau_i:
        return "subtractive"
    if near1_s and intercept > tau_i:
        return "additive"
    if slope < 1.0 - tau_s and intercept < -tau_i:
        return "divisive_subtractive"
    return "mixed_other"
