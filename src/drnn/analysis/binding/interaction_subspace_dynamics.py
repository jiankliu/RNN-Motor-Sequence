"""Model-free interaction subspace via difference-of-differences contrasts (Wang 18).

Contrasts are orthogonal to any additive code (including curved marginal tuning).
With only 18 conditions, recovered interaction variance is a lower bound (~7% of a
full multiplicative pattern); contrasts identify direction and timing, not full amplitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from drnn.analysis.binding.dpca_subspaces import principal_angles_deg
from drnn.analysis.binding.population_joint_ladder import (
    angles_for_condition_ids,
    balanced_trial_time_tensor,
    condition_mean_time_tensor,
    joint_component,
)
from drnn.constants import CONDITION_IDS
from drnn.data.dataloader import CONDITION_DF
from drnn.data.rates import Rates

__all__ = [
    "ContrastPair",
    "build_wang18_contrast_pairs",
    "contrast_energy_time",
    "contrasts",
    "interaction_subspace_from_contrasts",
    "noise_contrast_floor",
    "occupancy_time",
    "run_model_free_timeline",
    "split_half_occupancy",
    "static_interaction_fraction",
]


@dataclass(frozen=True)
class ContrastPair:
    v_deg: int
    a_deg: int
    b_deg: int
    idx_cw_a: int
    idx_ccw_b: int
    idx_sr_a: int
    idx_sr_b: int
    cid_cw_a: int
    cid_ccw_b: int
    cid_sr_a: int
    cid_sr_b: int


def _row_index_by_cid() -> dict[int, int]:
    return {int(cid): i for i, cid in enumerate(CONDITION_IDS)}


def _sr_cw_ccw_row_maps() -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Maps first-reach direction (deg) -> row index in Y (CONDITION_IDS order)."""
    row_by_cid = _row_index_by_cid()
    sr: dict[int, int] = {}
    cw: dict[int, int] = {}
    ccw: dict[int, int] = {}
    for cid in CONDITION_IDS:
        row = CONDITION_DF.loc[int(cid)]
        t1 = int(row["theta1"])
        if not bool(row["dr"]):
            sr[t1] = row_by_cid[int(cid)]
            continue
        label = str(row["offset_label"])
        if label == "120cw":
            cw[t1] = row_by_cid[int(cid)]
        elif label == "120ccw":
            ccw[t1] = row_by_cid[int(cid)]
        else:
            raise ValueError(f"Wang-18 DR contrast indexing expects 120cw/120ccw, got {label!r} on {cid}")
    return sr, cw, ccw


def build_wang18_contrast_pairs() -> tuple[ContrastPair, ...]:
    """Six contrasts, one per second-movement direction (theta21 on DR)."""
    sr, cw, ccw = _sr_cw_ccw_row_maps()
    v_vals = sorted(
        {
            int(CONDITION_DF.loc[int(cid)]["theta21"])
            for cid in CONDITION_IDS
            if bool(CONDITION_DF.loc[int(cid)]["dr"])
        }
    )
    if len(v_vals) != 6:
        raise ValueError(f"Expected 6 unique DR theta21 values, got {v_vals}")
    pairs: list[ContrastPair] = []
    for v in v_vals:
        a = int((v - 150) % 360)
        b = int((v + 150) % 360)
        if a not in cw or b not in ccw or a not in sr or b not in sr:
            raise ValueError(f"Missing map entries for v={v}, a={a}, b={b}")
        icw, icc, isra, isrb = cw[a], ccw[b], sr[a], sr[b]
        cid_cw = CONDITION_IDS[icw]
        cid_cc = CONDITION_IDS[icc]
        t21_cw = int(CONDITION_DF.loc[cid_cw]["theta21"])
        t21_cc = int(CONDITION_DF.loc[cid_cc]["theta21"])
        if t21_cw != v or t21_cc != v:
            raise ValueError(f"theta21 mismatch for v={v}: cw={t21_cw}, ccw={t21_cc}")
        pairs.append(
            ContrastPair(
                v_deg=v,
                a_deg=a,
                b_deg=b,
                idx_cw_a=icw,
                idx_ccw_b=icc,
                idx_sr_a=isra,
                idx_sr_b=isrb,
                cid_cw_a=int(cid_cw),
                cid_ccw_b=int(cid_cc),
                cid_sr_a=int(CONDITION_IDS[isra]),
                cid_sr_b=int(CONDITION_IDS[isrb]),
            )
        )
    return tuple(pairs)


def contrasts(Y: np.ndarray, pairs: Sequence[ContrastPair] | None = None) -> np.ndarray:
    """``Y`` shape ``(18, *middle, n_units)`` -> ``(6, *middle, n_units)``."""
    Y = np.asarray(Y, dtype=np.float64)
    if pairs is None:
        pairs = build_wang18_contrast_pairs()
    outs: list[np.ndarray] = []
    for p in pairs:
        dr = (Y[p.idx_cw_a] - Y[p.idx_ccw_b]) - (Y[p.idx_sr_a] - Y[p.idx_sr_b])
        outs.append(dr)
    return np.stack(outs, axis=0)


def interaction_subspace_from_contrasts(
    C: np.ndarray,
    k: int,
    bin_mask: np.ndarray | None = None,
) -> np.ndarray:
    """``C`` ``(6, n_bins, n_units)`` or ``(6, n_units)``; returns ``U`` ``(n_units, k)``."""
    C = np.asarray(C, dtype=np.float64)
    if C.ndim == 2:
        M = C.T  # (n_units, 6)
    else:
        if bin_mask is None:
            M = C.transpose(2, 0, 1).reshape(C.shape[2], -1)
        else:
            mask = np.asarray(bin_mask, dtype=bool)
            M = C[:, mask, :].transpose(2, 0, 1).reshape(C.shape[2], -1)
    M = M - M.mean(axis=0, keepdims=True)
    u, _, _ = np.linalg.svd(M, full_matrices=False)
    kk = min(k, u.shape[1])
    return np.asarray(u[:, :kk], dtype=np.float64)


def occupancy_time(C: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Per time bin: fraction of contrast energy in column-space of ``U``."""
    C = np.asarray(C, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    if C.ndim == 2:
        proj = C @ U
        num = float(np.sum(proj**2))
        den = float(np.sum(C**2))
        return np.asarray([num / den if den > 0 else np.nan])
    n_bins = C.shape[1]
    out = np.empty(n_bins, dtype=np.float64)
    for t in range(n_bins):
        ct = C[:, t, :]
        proj = ct @ U
        num = float(np.sum(proj**2))
        den = float(np.sum(ct**2))
        out[t] = num / den if den > 0 else np.nan
    return out


def contrast_energy_time(C: np.ndarray) -> np.ndarray:
    """Total squared norm across 6 contrasts per bin."""
    C = np.asarray(C, dtype=np.float64)
    if C.ndim == 2:
        return np.asarray([float(np.sum(C**2))])
    return np.sum(C**2, axis=(0, 2))


def split_half_occupancy(
    trials_tb: np.ndarray,
    pairs: Sequence[ContrastPair],
    *,
    k: int,
    def_bin_mask: np.ndarray,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit ``U`` on mean of trial half A; occupancy on half B."""
    rng = np.random.default_rng(seed)
    n_tr = trials_tb.shape[0]
    perm = rng.permutation(n_tr)
    half = n_tr // 2
    mean_a = trials_tb[perm[:half]].mean(axis=0)
    mean_b = trials_tb[perm[half:]].mean(axis=0)
    ca = contrasts(mean_a, pairs)
    cb = contrasts(mean_b, pairs)
    U = interaction_subspace_from_contrasts(ca, k, bin_mask=def_bin_mask)
    return {
        "occupancy_fit_a_eval_b": occupancy_time(cb, U).tolist(),
        "occupancy_fit_a_eval_a": occupancy_time(ca, U).tolist(),
    }


def noise_contrast_floor(
    trials_tb: np.ndarray,
    pairs: Sequence[ContrastPair],
    *,
    k: int,
    def_bin_mask: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """p95 occupancy per bin from trial-resampled condition means."""
    rng = np.random.default_rng(seed)
    n_tr, _, n_bins, _ = trials_tb.shape
    Y = trials_tb.mean(axis=0)
    C0 = contrasts(Y, pairs)
    U = interaction_subspace_from_contrasts(C0, k, bin_mask=def_bin_mask)
    occ0 = occupancy_time(C0, U)
    null_bins = np.zeros((n_boot, n_bins), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_tr, size=n_tr)
        Yb = trials_tb[idx].mean(axis=0)
        Cb = contrasts(Yb, pairs)
        null_bins[b] = occupancy_time(Cb, U)
    p95 = np.nanpercentile(null_bins, 95, axis=0)
    return np.asarray(p95, dtype=np.float64)


def static_interaction_fraction(Y: np.ndarray, pairs: Sequence[ContrastPair] | None = None) -> float:
    """Fraction of total condition-mean SS in contrast patterns."""
    C = contrasts(Y, pairs)
    num = float(np.sum(C**2))
    den = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    return num / den if den > 0 else float("nan")


def _default_def_mask(bin_time: np.ndarray, t0: float = -0.4, t1: float = 0.0) -> np.ndarray:
    t = np.asarray(bin_time, dtype=np.float64)
    return (t >= t0) & (t <= t1)


def run_model_free_timeline(
    trial_prep: Rates,
    *,
    k: int = 3,
    def_window_s: tuple[float, float] = (-0.4, 0.0),
    n_boot: int = 200,
    trial_seed: int = 0,
    norm_const: float | None = None,
) -> dict[str, Any]:
    """Model-free interaction occupancy timeline."""
    pairs = build_wang18_contrast_pairs()
    _, Yt = condition_mean_time_tensor(trial_prep)
    trials_tb = balanced_trial_time_tensor(trial_prep, seed=trial_seed)
    bin_time = np.asarray(trial_prep.bin_time, dtype=np.float64)
    def_mask = (bin_time >= def_window_s[0]) & (bin_time <= def_window_s[1])

    flat = np.concatenate([Yt.reshape(-1, Yt.shape[-1]), trials_tb.reshape(-1, trials_tb.shape[-1])], axis=0)
    per_u_range = flat.max(axis=0) - flat.min(axis=0)
    const = norm_const if norm_const is not None else float(0.05 * np.median(per_u_range))
    per_u = per_u_range + const
    Yt_n = Yt / per_u.reshape(1, 1, -1)
    trials_n = trials_tb / per_u.reshape(1, 1, 1, -1)

    C = contrasts(Yt_n, pairs)
    U = interaction_subspace_from_contrasts(C, k, bin_mask=def_mask)
    occ = occupancy_time(C, U)
    energy = contrast_energy_time(C)
    noise_p95 = noise_contrast_floor(
        trials_n, pairs, k=k, def_bin_mask=def_mask, n_boot=n_boot, seed=trial_seed
    )
    split = split_half_occupancy(
        trials_n, pairs, k=k, def_bin_mask=def_mask, seed=trial_seed
    )

    return {
        "bin_time": bin_time.tolist(),
        "k": k,
        "def_window_s": list(def_window_s),
        "n_boot": n_boot,
        "contrast_pairs": [
            {
                "v_deg": p.v_deg,
                "a_deg": p.a_deg,
                "b_deg": p.b_deg,
                "cid_cw_a": p.cid_cw_a,
                "cid_ccw_b": p.cid_ccw_b,
            }
            for p in pairs
        ],
        "occupancy": occ.tolist(),
        "contrast_energy": energy.tolist(),
        "noise_occupancy_p95": noise_p95.tolist(),
        "static_interaction_fraction": static_interaction_fraction(Yt_n, pairs),
        "split_half": split,
        "subspace_U": U.tolist(),
    }


def ladder_combination_basis(
    Yt: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    def_mask: np.ndarray,
    k: int,
) -> np.ndarray:
    """PCA basis from ladder joint component stacked over definition window."""
    n_bins = Yt.shape[1]
    stacks: list[np.ndarray] = []
    for t in range(n_bins):
        if not def_mask[t]:
            continue
        J = joint_component(Yt[:, t, :], theta1, theta21)
        stacks.append(J.T)
    if not stacks:
        raise ValueError("Empty definition window for ladder basis")
    M = np.concatenate(stacks, axis=1)
    M = M - M.mean(axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(M, full_matrices=False)
    kk = min(k, u.shape[1])
    return np.asarray(u[:, :kk], dtype=np.float64)


def robustness_vs_ladder(
    U_contrast: np.ndarray,
    U_ladder: np.ndarray,
    occ_contrast: np.ndarray,
    combination_share_pct: Sequence[float],
) -> dict[str, float]:
    """Principal angles and correlation of occupancy with ladder combination share."""
    ang = principal_angles_deg(U_contrast, U_ladder)
    occ = np.asarray(occ_contrast, dtype=np.float64)
    comb = np.asarray(combination_share_pct, dtype=np.float64)
    if occ.shape != comb.shape:
        n = min(occ.size, comb.size)
        occ, comb = occ[:n], comb[:n]
    if occ.size < 2 or not np.all(np.isfinite(occ)) or not np.all(np.isfinite(comb)):
        corr = float("nan")
    else:
        corr = float(np.corrcoef(occ, comb)[0, 1])
    return {
        "mean_principal_angle_deg": float(np.mean(ang)),
        "min_principal_angle_deg": float(np.min(ang)),
        "occupancy_combination_corr": corr,
    }
