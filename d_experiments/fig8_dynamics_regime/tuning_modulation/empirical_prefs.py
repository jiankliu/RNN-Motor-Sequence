"""Preferred direction from baseline tuning matrix only."""

from __future__ import annotations

from typing import Literal

import numpy as np

from common import PrefFit


def _cosine_design(angles_rad: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(angles_rad)), np.cos(angles_rad), np.sin(angles_rad)])


def preferred_directions(
    r_base: np.ndarray,
    angles_rad: np.ndarray,
    *,
    method: PrefFit,
) -> dict[str, np.ndarray]:
    """``r_base`` shape ``(n_cond, n_E)``; ``angles_rad[j]`` per condition row."""
    n_cond, n_e = r_base.shape
    if angles_rad.shape[0] != n_cond:
        raise ValueError("angles_rad length must match n_cond")

    if method == "argmax":
        idx = np.argmax(r_base, axis=0)
        pref = angles_rad[idx]
        return {"theta_pref_rad": pref, "pref_method": np.array([method])}

    design = _cosine_design(angles_rad)
    coef, _, _, _ = np.linalg.lstsq(design, r_base, rcond=None)
    b0, b1, b2 = coef[0], coef[1], coef[2]
    pref = np.arctan2(b2, b1) % (2.0 * np.pi)
    weak = r_base.var(axis=0) < 1e-8
    pref[weak] = np.nan
    return {"theta_pref_rad": pref, "pref_method": np.array([method])}
