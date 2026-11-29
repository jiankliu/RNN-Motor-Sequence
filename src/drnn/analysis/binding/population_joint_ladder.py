"""Population bilinear ladder for double-reach sequence coding (Wang 18).

Tests whether population activity has structure that depends jointly on first reach
(theta1) and second-reach movement direction (theta21 = MovDir2), beyond additive and
marginally nonlinear tuning to each reach alone.

On the 18-condition design (theta21 = theta1 +/- 150 on DR), sum and relative-angle
joint terms are only partly identifiable from marginal curvature; prefer split-half or
noise-bootstrap reliability over leave-one-condition-out CV.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from drnn.constants import CONDITION_IDS
from drnn.data.dataloader import CONDITION_DF
from drnn.data.rates import Rates

LEVELS: tuple[str, ...] = ("base", "H1", "H2marg", "sum", "rel")
LevelName = Literal["base", "H1", "H2marg", "sum", "rel"]
SecondAngleFrame = Literal["theta21", "theta2"]

LadderBlockName = Literal["reach1", "reach2", "bending", "combination"]
LADDER_BLOCKS: tuple[LadderBlockName, ...] = ("reach1", "reach2", "bending", "combination")

__all__ = [
    "LEVELS",
    "LADDER_BLOCKS",
    "LadderBlockName",
    "SecondAngleFrame",
    "angles_for_condition_ids",
    "balanced_trial_tensor",
    "balanced_trial_time_tensor",
    "condition_mean_matrix",
    "condition_mean_time_tensor",
    "condition_ss_total",
    "delta_r2",
    "design",
    "drop_one_block_contributions",
    "drop_one_shares",
    "freedman_lane",
    "joint_component",
    "joint_residual_share",
    "joint_subspace",
    "ladder_block_column_indices",
    "loco_cv_r2",
    "noise_bootstrap_test",
    "noise_floor_drop_one_blocks",
    "ols",
    "pc_energy_curve",
    "phase_test",
    "phase_test_null",
    "pooled_F",
    "pooled_r2",
    "rank_report",
    "run",
    "run_sliding",
    "run_sliding_ladder_timeline",
    "soft_normalize",
    "split_half_r2",
]


# ----------------------------------------------------------------------------- design
def design(theta1: np.ndarray, theta21: np.ndarray, upto: LevelName = "rel") -> tuple[np.ndarray, list[str]]:
    t1 = np.deg2rad(np.asarray(theta1, dtype=np.float64))
    sr = np.isnan(theta21)
    dr = (~sr).astype(np.float64)
    t21 = np.deg2rad(np.where(sr, 0.0, np.asarray(theta21, dtype=np.float64)))
    blocks: dict[str, list[np.ndarray]] = {
        "base": [np.ones_like(t1), sr.astype(np.float64)],
        "H1": [np.cos(t1), np.sin(t1), dr * np.cos(t21), dr * np.sin(t21)],
        "H2marg": [
            np.cos(2 * t1),
            np.sin(2 * t1),
            dr * np.cos(2 * t21),
            dr * np.sin(2 * t21),
        ],
        "sum": [dr * np.cos(t1 + t21), dr * np.sin(t1 + t21)],
        "rel": [dr * np.sin(t21 - t1), dr * np.cos(t21 - t1)],
    }
    cols: list[np.ndarray] = []
    names: list[str] = []
    for lev in LEVELS[: LEVELS.index(upto) + 1]:
        cols += blocks[lev]
        names += [f"{lev}{i}" for i in range(len(blocks[lev]))]
    return np.column_stack(cols), names


def rank_report(theta1: np.ndarray, theta21: np.ndarray) -> dict[str, int]:
    out: dict[str, int] = {}
    prev = 0
    for lev in LEVELS:
        r = int(np.linalg.matrix_rank(design(theta1, theta21, lev)[0]))
        out[lev] = r - prev
        prev = r
    out["residual_df"] = len(theta1) - prev
    return out


# ----------------------------------------------------------------------------- Wang-18 I/O
def angles_for_condition_ids(
    cond_ids: Sequence[int] | np.ndarray,
    *,
    second_angle: SecondAngleFrame = "theta21",
) -> tuple[np.ndarray, np.ndarray]:
    """theta1 (deg) and second-angle (deg, NaN on SR) aligned with cond_ids rows.

    ``second_angle='theta21'`` uses MovDir2; ``'theta2'`` uses absolute target direction.
    """
    cond_ids = np.asarray(cond_ids, dtype=int)
    theta1: list[float] = []
    theta2: list[float] = []
    for cid in cond_ids:
        row = CONDITION_DF.loc[int(cid)]
        theta1.append(float(row["theta1"]))
        if not bool(row["dr"]):
            theta2.append(float("nan"))
            continue
        if second_angle == "theta21":
            val = row["theta21"]
            if pd.isna(val):
                raise ValueError(f"DR condition {cid} missing theta21")
            theta2.append(float(val))
        else:
            val = row["theta2"]
            if pd.isna(val):
                raise ValueError(f"DR condition {cid} missing theta2")
            theta2.append(float(val))
    return np.asarray(theta1, dtype=np.float64), np.asarray(theta2, dtype=np.float64)


def _trial_mean_over_bins(trial_prep: Rates) -> np.ndarray:
    """Per-trial mean prep rate, shape (n_trials, n_units)."""
    binned = np.asarray(trial_prep.binned_trials, dtype=np.float64)
    return binned.mean(axis=2).T


def condition_mean_matrix(trial_prep: Rates) -> tuple[np.ndarray, np.ndarray]:
    """Condition-mean population states, shape (18, n_units) and cond_ids."""
    y = _trial_mean_over_bins(trial_prep)
    cond = np.asarray(trial_prep.trial_conditions, dtype=int)
    rows: list[np.ndarray] = []
    ids: list[int] = []
    for cid in CONDITION_IDS:
        mask = cond == cid
        if not np.any(mask):
            raise ValueError(f"No trials for Wang condition {cid}")
        rows.append(y[mask].mean(axis=0))
        ids.append(int(cid))
    return np.asarray(ids, dtype=np.int32), np.stack(rows, axis=0)


def balanced_trial_tensor(trial_prep: Rates, seed: int = 0) -> np.ndarray:
    """Shape (n_trials_min, n_cond, n_units) with equal trials per condition."""
    y = _trial_mean_over_bins(trial_prep)
    cond = np.asarray(trial_prep.trial_conditions, dtype=int)
    rng = np.random.default_rng(seed)
    per_cond: list[np.ndarray] = []
    counts: list[int] = []
    for cid in CONDITION_IDS:
        mask = cond == cid
        if not np.any(mask):
            raise ValueError(f"No trials for Wang condition {cid}")
        trials_c = y[mask]
        counts.append(int(trials_c.shape[0]))
        per_cond.append(trials_c)
    n_min = min(counts)
    out = np.empty((n_min, len(CONDITION_IDS), y.shape[1]), dtype=np.float64)
    for j, trials_c in enumerate(per_cond):
        idx = rng.choice(trials_c.shape[0], size=n_min, replace=False)
        out[:, j, :] = trials_c[idx]
    return out


def condition_mean_time_tensor(trial_prep: Rates) -> tuple[np.ndarray, np.ndarray]:
    """Per-condition mean over trials, shape (18, n_bins, n_units)."""
    binned = np.asarray(trial_prep.binned_trials, dtype=np.float64)
    cond = np.asarray(trial_prep.trial_conditions, dtype=int)
    n_bins = binned.shape[2]
    n_units = binned.shape[0]
    rows: list[np.ndarray] = []
    ids: list[int] = []
    for cid in CONDITION_IDS:
        mask = cond == cid
        if not np.any(mask):
            raise ValueError(f"No trials for Wang condition {cid}")
        # (n_units, n_trials, n_bins) -> mean trials -> (n_bins, n_units)
        mean_t = binned[:, mask, :].mean(axis=1).T
        rows.append(mean_t)
        ids.append(int(cid))
    return np.asarray(ids, dtype=np.int32), np.stack(rows, axis=0)


def balanced_trial_time_tensor(trial_prep: Rates, seed: int = 0) -> np.ndarray:
    """Shape ``(n_trials_min, n_cond, n_bins, n_units)`` with equal trials per condition."""
    binned = np.asarray(trial_prep.binned_trials, dtype=np.float64)
    cond = np.asarray(trial_prep.trial_conditions, dtype=int)
    n_bins = binned.shape[2]
    n_units = binned.shape[0]
    rng = np.random.default_rng(seed)
    per_cond: list[np.ndarray] = []
    counts: list[int] = []
    for cid in CONDITION_IDS:
        mask = cond == cid
        if not np.any(mask):
            raise ValueError(f"No trials for Wang condition {cid}")
        # (n_units, n_trials, n_bins) -> (n_trials, n_bins, n_units)
        trials_c = np.transpose(binned[:, mask, :], (1, 2, 0))
        counts.append(int(trials_c.shape[0]))
        per_cond.append(trials_c)
    n_min = min(counts)
    out = np.empty((n_min, len(CONDITION_IDS), n_bins, n_units), dtype=np.float64)
    for j, trials_c in enumerate(per_cond):
        idx = rng.choice(trials_c.shape[0], size=n_min, replace=False)
        out[:, j, :, :] = trials_c[idx]
    return out


def ladder_block_column_indices(names: list[str]) -> dict[LadderBlockName, list[int]]:
    """Map plot blocks to design column indices for ``design(..., upto='rel')``."""
    idx = {n: i for i, n in enumerate(names)}

    def need(prefix: str, n: int) -> list[int]:
        return [idx[f"{prefix}{i}"] for i in range(n)]

    return {
        "reach1": need("H1", 2)[:2],
        "reach2": need("H1", 4)[2:4],
        "bending": need("H2marg", 4),
        "combination": need("sum", 2) + need("rel", 2),
    }


def _design_drop_columns(D: np.ndarray, drop: Sequence[int]) -> np.ndarray:
    keep = [i for i in range(D.shape[1]) if i not in set(drop)]
    return np.asarray(D[:, keep], dtype=np.float64)


def drop_one_block_contributions(
    Y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
) -> dict[LadderBlockName, float]:
    """Unique pooled R² per block via leave-one-block-out (full model = ``rel``)."""
    D, names = design(theta1, theta21, "rel")
    blocks = ladder_block_column_indices(names)
    _, yhat_full = ols(Y, D)
    r2_full = pooled_r2(Y, yhat_full)
    out: dict[LadderBlockName, float] = {}
    for block in LADDER_BLOCKS:
        D_red = _design_drop_columns(D, blocks[block])
        _, yhat_red = ols(Y, D_red)
        r2_red = pooled_r2(Y, yhat_red)
        out[block] = max(0.0, r2_full - r2_red)
    return out


def drop_one_shares(
    deltas: dict[LadderBlockName, float],
    *,
    eps: float = 1e-8,
) -> dict[LadderBlockName, float]:
    total = sum(deltas.values())
    if total <= eps:
        return {k: float("nan") for k in LADDER_BLOCKS}
    return {k: 100.0 * float(v) / total for k, v in deltas.items()}


def condition_ss_total(Y: np.ndarray) -> float:
    """Sum of squared deviations of condition means from grand mean (all units)."""
    Y = np.asarray(Y, dtype=np.float64)
    mu = Y.mean(axis=0, keepdims=True)
    return float(np.sum((Y - mu) ** 2))


# ----------------------------------------------------------------------------- fitting
def soft_normalize(Y: np.ndarray, const: float) -> np.ndarray:
    """Divide each unit by (range + const) so high-rate units do not dominate."""
    ax = tuple(range(Y.ndim - 1))
    rng_ = Y.max(axis=ax) - Y.min(axis=ax)
    return Y / (rng_ + const)


def ols(Y: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    B, *_ = np.linalg.lstsq(D, Y, rcond=None)
    return B, D @ B


def pooled_r2(Y: np.ndarray, Yhat: np.ndarray) -> float:
    return float(1 - ((Y - Yhat) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def delta_r2(Y: np.ndarray, theta1: np.ndarray, theta21: np.ndarray, reduced: LevelName, full: LevelName) -> float:
    dr, _ = design(theta1, theta21, reduced)
    df, _ = design(theta1, theta21, full)
    return pooled_r2(Y, ols(Y, df)[1]) - pooled_r2(Y, ols(Y, dr)[1])


def loco_cv_r2(Y: np.ndarray, theta1: np.ndarray, theta21: np.ndarray, level: LevelName) -> float:
    """Leave-one-condition-out pooled R2.

    Not recommended for the 18-condition design: holding out a condition can remove
    the data that identify curvature and sum terms.
    """
    D, _ = design(theta1, theta21, level)
    pred = np.empty_like(Y)
    for c in range(len(Y)):
        keep = np.arange(len(Y)) != c
        B, _ = ols(Y[keep], D[keep])
        pred[c] = D[c] @ B
    return pooled_r2(Y, pred)


def split_half_r2(
    trials: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    level: LevelName,
    n_splits: int = 50,
    seed: int = 0,
) -> float:
    """Fit on one half of trials, test on the other."""
    rng = np.random.default_rng(seed)
    D, _ = design(theta1, theta21, level)
    vals: list[float] = []
    for _ in range(n_splits):
        idx = rng.permutation(trials.shape[0])
        half = len(idx) // 2
        a, b = trials[idx[:half]].mean(0), trials[idx[half:]].mean(0)
        vals.append(pooled_r2(b, D @ ols(a, D)[0]))
    return float(np.mean(vals))


def pooled_F(Y: np.ndarray, Dr: np.ndarray, Df: np.ndarray) -> float:
    """Pooled-over-units F statistic for extra terms in Df beyond Dr."""
    rr, rf = np.linalg.matrix_rank(Dr), np.linalg.matrix_rank(Df)
    df1, df2 = rf - rr, len(Y) - rf
    ssr = ((Y - ols(Y, Dr)[1]) ** 2).sum()
    ssf = ((Y - ols(Y, Df)[1]) ** 2).sum()
    return float(((ssr - ssf) / df1) / (ssf / df2))


def noise_bootstrap_test(
    trials: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    reduced: LevelName,
    full: LevelName,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Reliability: extra structure vs trial noise (vector resampling per condition)."""
    rng = np.random.default_rng(seed)
    Y = trials.mean(0)
    Dr, _ = design(theta1, theta21, reduced)
    Df, _ = design(theta1, theta21, full)

    def gain(M: np.ndarray) -> float:
        return float(((M - ols(M, Dr)[1]) ** 2).sum() - ((M - ols(M, Df)[1]) ** 2).sum())

    _, Yr = ols(Y, Dr)
    resid = trials - Y[None]
    n_tr, n_cond = trials.shape[:2]
    obs = gain(Y)
    null = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_tr, size=(n_tr, n_cond))
        null[b] = gain(Yr + resid[idx, np.arange(n_cond)[None, :]].mean(0))
    p = float((1 + (null >= obs).sum()) / (1 + n_boot))
    return delta_r2(Y, theta1, theta21, reduced, full), p, null


def freedman_lane(
    Y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    reduced: LevelName,
    full: LevelName,
    n_perm: int = 1000,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Specificity: Freedman-Lane permutation on pooled F."""
    rng = np.random.default_rng(seed)
    Dr, _ = design(theta1, theta21, reduced)
    Df, _ = design(theta1, theta21, full)
    _, Yr = ols(Y, Dr)
    E = Y - Yr
    F_obs = pooled_F(Y, Dr, Df)
    null = np.array([pooled_F(Yr + E[rng.permutation(len(Y))], Dr, Df) for _ in range(n_perm)])
    p = float((1 + (null >= F_obs).sum()) / (1 + n_perm))
    return delta_r2(Y, theta1, theta21, reduced, full), p, null


# ----------------------------------------------------------------------------- where / form
def joint_component(
    Y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    reduced: LevelName = "H2marg",
    full: LevelName = "rel",
) -> np.ndarray:
    _, Yr = ols(Y, design(theta1, theta21, reduced)[0])
    _, Yf = ols(Y, design(theta1, theta21, full)[0])
    return Yf - Yr


def pc_energy_curve(
    Y: np.ndarray,
    J: np.ndarray,
    ks: Sequence[int] = (1, 2, 3, 4, 6, 8, 10, 15),
) -> list[tuple[int, float, float]]:
    Yc = Y - Y.mean(0)
    _, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    rows: list[tuple[int, float, float]] = []
    for k in ks:
        if k > len(S):
            break
        P = Vt[:k].T @ Vt[:k]
        rows.append(
            (
                int(k),
                float((S[:k] ** 2).sum() / (S**2).sum()),
                float(np.linalg.norm(J @ P) ** 2 / max(np.linalg.norm(J) ** 2, 1e-12)),
            )
        )
    return rows


def joint_subspace(Y: np.ndarray, theta1: np.ndarray, theta21: np.ndarray) -> dict[str, float]:
    D, names = design(theta1, theta21, "rel")
    B, _ = ols(Y, D)

    def idx(pre: str) -> list[int]:
        return [i for i, n in enumerate(names) if n.startswith(pre)]

    Bj = B[idx("sum") + idx("rel")]
    Ba = B[idx("H1")]

    def orth(M: np.ndarray) -> np.ndarray:
        _, S, Vt = np.linalg.svd(M, full_matrices=False)
        keep = S > 1e-8 * S.max()
        return Vt[keep].T

    Qj, Qa = orth(Bj), orth(Ba)
    sv = np.linalg.svd(Qj.T @ Qa, compute_uv=False)
    s = np.linalg.svd(Bj, compute_uv=False) ** 2
    return {
        "joint_participation_ratio": float(s.sum() ** 2 / (s**2).sum()),
        "align_with_additive": float((sv**2).mean()),
    }


def _phase_concentration_from_coef(B: np.ndarray, names: list[str]) -> float:
    def g(n: str) -> np.ndarray:
        return np.asarray(B[names.index(n)], dtype=np.float64).ravel()

    ph1 = np.arctan2(g("H11"), g("H10"))
    phs = np.arctan2(g("sum1"), g("sum0"))
    amp = np.hypot(g("sum0"), g("sum1")) * np.hypot(g("H10"), g("H11"))
    d = 2 * (phs - 2 * ph1)
    return float(np.abs((amp * np.exp(1j * d)).sum()) / max(amp.sum(), 1e-12))


def phase_test(Y: np.ndarray, theta1: np.ndarray, theta21: np.ndarray) -> float:
    D, names = design(theta1, theta21, "rel")
    B, _ = ols(Y, D)
    return _phase_concentration_from_coef(B, names)


def phase_test_null(
    Y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    *,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Null: pair each unit's sum-term phase with another unit's first-reach phase."""
    D, names = design(theta1, theta21, "rel")
    B, _ = ols(Y, D)

    def g(n: str) -> np.ndarray:
        return np.asarray(B[names.index(n)], dtype=np.float64).ravel()

    ph1 = np.arctan2(g("H11"), g("H10"))
    phs = np.arctan2(g("sum1"), g("sum0"))
    amp = np.hypot(g("sum0"), g("sum1")) * np.hypot(g("H10"), g("H11"))
    obs = _phase_concentration_from_coef(B, names)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    n_u = Y.shape[1]
    for i in range(n_perm):
        perm = rng.permutation(n_u)
        d = 2 * (phs - 2 * ph1[perm])
        null[i] = np.abs((amp * np.exp(1j * d)).sum()) / max(amp.sum(), 1e-12)
    return {
        "observed": obs,
        "null_mean": float(null.mean()),
        "null_std": float(null.std(ddof=1)),
        "null_p95": float(np.percentile(null, 95)),
        "p_empirical": float((1 + (null >= obs).sum()) / (1 + n_perm)),
    }


def joint_residual_share(
    Y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
) -> dict[str, float]:
    """Share of M2 (H2marg) residual SS explained by joint (sum+rel) block."""
    Dh2, _ = design(theta1, theta21, "H2marg")
    Drel, _ = design(theta1, theta21, "rel")
    _, yhat_h2 = ols(Y, Dh2)
    _, yhat_rel = ols(Y, Drel)
    ss_res_h2 = float(np.sum((Y - yhat_h2) ** 2))
    ss_res_rel = float(np.sum((Y - yhat_rel) ** 2))
    joint_ss = ss_res_h2 - ss_res_rel
    share = joint_ss / ss_res_h2 if ss_res_h2 > 0 else float("nan")
    ranks = rank_report(theta1, theta21)
    n_joint = ranks["sum"] + ranks["rel"]
    n_resid = ranks["residual_df"]
    expected_share = n_joint / (n_joint + n_resid) if (n_joint + n_resid) > 0 else float("nan")
    return {
        "joint_delta_r2": delta_r2(Y, theta1, theta21, "H2marg", "rel"),
        "ss_residual_after_h2marg": ss_res_h2,
        "joint_ss_gain": joint_ss,
        "share_of_h2marg_residual": share,
        "expected_share_random": expected_share,
        "share_ratio_vs_chance": share / expected_share if expected_share > 0 else float("nan"),
    }


def _jsonify_pc_curve(rows: list[tuple[int, float, float]]) -> list[dict[str, float | int]]:
    return [{"k": k, "var_explained": v, "joint_inside": j} for k, v, j in rows]


def run(
    Y: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    *,
    norm_const: float | None = None,
    n_perm: int = 1000,
    trials: np.ndarray | None = None,
) -> dict[str, Any]:
    if norm_const is not None:
        Y = soft_normalize(Y, norm_const)
    res: dict[str, Any] = {"ranks": rank_report(theta1, theta21)}
    res["dR2"] = {
        f"{a}->{b}": delta_r2(Y, theta1, theta21, a, b)  # type: ignore[arg-type]
        for a, b in zip(LEVELS[:-1], LEVELS[1:])
    }
    if trials is not None:
        if norm_const is not None:
            trials = soft_normalize(trials, norm_const)
        res["splithalfR2"] = {
            lev: split_half_r2(trials, theta1, theta21, lev) for lev in LEVELS[1:]
        }
        res["noise_joint"] = list(noise_bootstrap_test(trials, theta1, theta21, "H2marg", "rel", n_perm)[:2])
        res["noise_sum"] = list(noise_bootstrap_test(trials, theta1, theta21, "H2marg", "sum", n_perm)[:2])
    res["spec_joint"] = list(freedman_lane(Y, theta1, theta21, "H2marg", "rel", n_perm)[:2])
    res["spec_sum"] = list(freedman_lane(Y, theta1, theta21, "H2marg", "sum", n_perm)[:2])
    J = joint_component(Y, theta1, theta21)
    res["pc_curve"] = _jsonify_pc_curve(pc_energy_curve(Y, J))
    res["subspace"] = joint_subspace(Y, theta1, theta21)
    res["phase_concentration"] = phase_test(Y, theta1, theta21)
    res["phase_null"] = phase_test_null(Y, theta1, theta21, n_perm=n_perm, seed=0)
    res["residual_share"] = joint_residual_share(Y, theta1, theta21)
    return res


def run_sliding(
    Yt: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    *,
    norm_const: float | None = None,
    n_perm: int = 200,
) -> np.ndarray:
    """Yt: (n_cond, n_time, n_units). Returns (n_time, 2) with joint dR2 and perm p per bin."""
    if norm_const is not None:
        Yt = soft_normalize(Yt, norm_const)
    out: list[tuple[float, float]] = []
    for t in range(Yt.shape[1]):
        o, p, _ = freedman_lane(Yt[:, t], theta1, theta21, "H2marg", "rel", n_perm, seed=t)
        out.append((o, p))
    return np.asarray(out, dtype=np.float64)


def noise_floor_drop_one_blocks(
    trials: np.ndarray,
    theta1: np.ndarray,
    theta21: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[LadderBlockName, float]:
    """Trial-resampled noise floor (p95 of drop-one deltas) for one time bin.

    ``trials`` shape ``(n_trials, n_cond, n_units)``.
    """
    rng = np.random.default_rng(seed)
    Y = trials.mean(axis=0)
    D, names = design(theta1, theta21, "rel")
    blocks = ladder_block_column_indices(names)
    _, yhat_full = ols(Y, D)
    r2_full = pooled_r2(Y, yhat_full)
    resid = trials - Y[None]
    n_tr, n_cond = trials.shape[:2]

    def deltas_from(mean_y: np.ndarray) -> dict[LadderBlockName, float]:
        _, yh = ols(mean_y, D)
        rf = pooled_r2(mean_y, yh)
        d: dict[LadderBlockName, float] = {}
        for block in LADDER_BLOCKS:
            D_red = _design_drop_columns(D, blocks[block])
            _, yhr = ols(mean_y, D_red)
            d[block] = max(0.0, rf - pooled_r2(mean_y, yhr))
        return d

    null = {b: [] for b in LADDER_BLOCKS}
    for _ in range(n_boot):
        idx = rng.integers(0, n_tr, size=(n_tr, n_cond))
        resampled = yhat_full + resid[idx, np.arange(n_cond)[None, :]].mean(axis=0)
        for block, val in deltas_from(resampled).items():
            null[block].append(val)
    return {b: float(np.percentile(null[b], 95)) for b in LADDER_BLOCKS}


def run_sliding_ladder_timeline(
    trial_prep: Rates,
    *,
    second_angle: SecondAngleFrame = "theta21",
    norm_const: float | None = None,
    n_boot: int = 200,
    trial_seed: int = 0,
    share_eps: float = 1e-8,
) -> dict[str, Any]:
    """Drop-one ladder shares and SS_cond for each time bin."""
    cond_ids, Yt = condition_mean_time_tensor(trial_prep)
    theta1, theta21 = angles_for_condition_ids(cond_ids, second_angle=second_angle)
    trials_tb = balanced_trial_time_tensor(trial_prep, seed=trial_seed)
    n_bins = Yt.shape[1]
    bin_time = np.asarray(trial_prep.bin_time, dtype=np.float64)

    flat_all = np.concatenate(
        [Yt.reshape(-1, Yt.shape[-1]), trials_tb.reshape(-1, trials_tb.shape[-1])], axis=0
    )
    per_u_range = flat_all.max(axis=0) - flat_all.min(axis=0)
    const = norm_const if norm_const is not None else float(0.05 * np.median(per_u_range))
    per_u = per_u_range + const
    Yt_n = Yt / per_u.reshape(1, 1, -1)
    trials_n = trials_tb / per_u.reshape(1, 1, 1, -1)

    deltas_t: dict[LadderBlockName, list[float]] = {b: [] for b in LADDER_BLOCKS}
    shares_t: dict[LadderBlockName, list[float]] = {b: [] for b in LADDER_BLOCKS}
    noise_t: dict[LadderBlockName, list[float]] = {b: [] for b in LADDER_BLOCKS}
    ss_t: list[float] = []
    r2_full_t: list[float] = []

    D, _ = design(theta1, theta21, "rel")
    for t in range(n_bins):
        Y = Yt_n[:, t, :]
        d = drop_one_block_contributions(Y, theta1, theta21)
        sh = drop_one_shares(d, eps=share_eps)
        for b in LADDER_BLOCKS:
            deltas_t[b].append(d[b])
            shares_t[b].append(sh[b])
        ss_t.append(condition_ss_total(Y))
        _, yhat = ols(Y, D)
        r2_full_t.append(pooled_r2(Y, yhat))
        nf = noise_floor_drop_one_blocks(
            trials_n[:, :, t, :],
            theta1,
            theta21,
            n_boot=n_boot,
            seed=trial_seed + t,
        )
        for b in LADDER_BLOCKS:
            noise_t[b].append(nf[b])

    return {
        "bin_time": bin_time.tolist(),
        "second_angle": second_angle,
        "norm_const": float(per_u.mean()),
        "n_bins": n_bins,
        "n_units": int(Yt.shape[2]),
        "deltas": {b: deltas_t[b] for b in LADDER_BLOCKS},
        "shares_pct": {b: shares_t[b] for b in LADDER_BLOCKS},
        "noise_p95": {b: noise_t[b] for b in LADDER_BLOCKS},
        "ss_cond": ss_t,
        "r2_full": r2_full_t,
    }
