"""Linear load-vector alignment (CCA + Procrustes) for theta1 vs theta21 tuning."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.cross_decomposition import CCA

from drnn.analysis.binding.binding_orthogonality import (
    THETA1_LEVELS,
    _condition_theta_labels,
    prep_mean_rates,
)
from drnn.analysis.binding.dpca_subspaces import DpcaPrep, prep_softn_go_dr36


def _deg_to_rad(deg: np.ndarray | list[int]) -> np.ndarray:
    return np.deg2rad(np.asarray(deg, dtype=float))


def _cosine_design(angles_rad: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(angles_rad)), np.cos(angles_rad), np.sin(angles_rad)])


def _adj_r2(y: np.ndarray, y_hat: np.ndarray, n_params: int = 3) -> np.ndarray:
    """Adjusted R² per column of ``y`` (n_obs, n_units)."""
    n_obs = y.shape[0]
    ss_res = np.sum((y - y_hat) ** 2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2 = np.where(ss_tot > 1e-15, 1.0 - ss_res / ss_tot, 0.0)
    if n_obs <= n_params:
        return np.full_like(r2, np.nan)
    return 1.0 - (1.0 - r2) * (n_obs - 1) / (n_obs - n_params)


def _linear_harmonic_fit_vectorized(
    rates: np.ndarray,
    angles_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch linear cos/sin fit: ``rates`` ``(n_units, n_angles)``."""
    design = _cosine_design(angles_rad)  # (n_angles, 3)
    y = rates.T  # (n_angles, n_units)
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    intercept = coef[0]
    a = coef[1]
    b = coef[2]
    y_hat = design @ coef
    adj_r2 = _adj_r2(y, y_hat)
    return a, b, intercept, adj_r2


def _marginalize_rates_theta1(
    rates_by_cond: np.ndarray,
    theta1_deg: np.ndarray,
) -> np.ndarray:
    """Mean rates per theta1 level, shape ``(n_units, n_theta1)``."""
    n_units = rates_by_cond.shape[0]
    out = np.zeros((n_units, len(THETA1_LEVELS)), dtype=np.float64)
    for j, t1 in enumerate(THETA1_LEVELS):
        mask = theta1_deg == t1
        out[:, j] = rates_by_cond[:, mask].mean(axis=1)
    return out


def _marginalize_rates_theta21(
    rates_by_cond: np.ndarray,
    theta21_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean rates per theta21 level; returns ``(rates, theta21_deg_levels)``."""
    levels = sorted(int(v) for v in np.unique(theta21_deg))
    n_units = rates_by_cond.shape[0]
    out = np.zeros((n_units, len(levels)), dtype=np.float64)
    for j, t21 in enumerate(levels):
        mask = theta21_deg == t21
        out[:, j] = rates_by_cond[:, mask].mean(axis=1)
    return out, np.asarray(levels, dtype=int)


def extract_theta1_loads(
    rates_by_cond: np.ndarray,
    dr_cond_ids: np.ndarray | list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """θ21-marginalized θ1 linear load → ``V1 (N×2)``, adj-R²."""
    theta1_deg, _ = _condition_theta_labels(dr_cond_ids)
    marginal = _marginalize_rates_theta1(rates_by_cond, theta1_deg)
    a1, b1, _intercept, adj_r2 = _linear_harmonic_fit_vectorized(
        marginal, _deg_to_rad(THETA1_LEVELS)
    )
    v1 = np.column_stack([a1, b1])
    return v1, adj_r2, marginal


def _marginalize_rates_dr_ind(
    rates_by_cond: np.ndarray,
    dr_cond_ids: np.ndarray | list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Mean rates per dr_ind level (theta1 marginalized), ``(n_units, n_levels)``."""
    from drnn.analysis.binding.theta1_h2_nested import trial_theta_labels

    cond = np.asarray(dr_cond_ids, dtype=int)
    _, _, dr_ind = trial_theta_labels(cond)
    levels = sorted(int(v) for v in np.unique(dr_ind))
    n_units = rates_by_cond.shape[0]
    out = np.zeros((n_units, len(levels)), dtype=np.float64)
    for j, lev in enumerate(levels):
        mask = dr_ind == lev
        out[:, j] = rates_by_cond[:, mask].mean(axis=1)
    return out, np.asarray(levels, dtype=int)


def _discrete_contrast_design(n_levels: int) -> np.ndarray:
    """Reference coding: first level baseline; ``(n_levels, n_levels-1)``."""
    if n_levels < 2:
        return np.zeros((n_levels, 0), dtype=np.float64)
    design = np.zeros((n_levels, n_levels - 1), dtype=np.float64)
    for i in range(1, n_levels):
        design[i, i - 1] = 1.0
    return design


def _linear_discrete_contrast_fit_vectorized(
    rates: np.ndarray,
    n_levels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch fit per-level contrast loads: ``rates`` ``(n_units, n_levels)`` → ``(n_units, n_levels-1)``."""
    design = _discrete_contrast_design(n_levels)
    if design.shape[1] == 0:
        n_units = rates.shape[0]
        return np.zeros((n_units, 0), dtype=np.float64), np.full(n_units, np.nan)
    y = rates.T  # (n_levels, n_units)
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    y_hat = design @ coef
    adj_r2 = _adj_r2(y, y_hat, n_params=design.shape[1])
    return coef.T, adj_r2


def extract_dr_ind_loads_marginal(
    rates_by_cond: np.ndarray,
    dr_cond_ids: np.ndarray | list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """θ1-marginalized dr_ind contrast loads → ``Vdr (N×4)`` for 5 distance levels."""
    marginal, levels = _marginalize_rates_dr_ind(rates_by_cond, dr_cond_ids)
    v_dr, adj_r2 = _linear_discrete_contrast_fit_vectorized(marginal, len(levels))
    return v_dr, adj_r2, marginal


def extract_theta21_loads_marginal(
    rates_by_cond: np.ndarray,
    dr_cond_ids: np.ndarray | list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """θ1-marginalized θ21 linear load → ``V21 (N×2)``, adj-R²."""
    _, theta21_deg = _condition_theta_labels(dr_cond_ids)
    marginal, levels = _marginalize_rates_theta21(rates_by_cond, theta21_deg)
    a21, b21, _intercept, adj_r2 = _linear_harmonic_fit_vectorized(
        marginal, _deg_to_rad(levels)
    )
    v21 = np.column_stack([a21, b21])
    return v21, adj_r2, marginal


def extract_theta21_loads_per_block(
    rates_by_cond: np.ndarray,
    dr_cond_ids: np.ndarray | list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-θ1 block θ21 linear fit → vector-mean load ``V21 (N×2)``."""
    n_units = rates_by_cond.shape[0]
    theta1_deg, theta21_deg = _condition_theta_labels(dr_cond_ids)
    n_blocks = len(THETA1_LEVELS)
    block_a = np.full((n_units, n_blocks), np.nan, dtype=np.float64)
    block_b = np.full((n_units, n_blocks), np.nan, dtype=np.float64)
    block_r2 = np.full((n_units, n_blocks), np.nan, dtype=np.float64)

    for j, t1 in enumerate(THETA1_LEVELS):
        mask = theta1_deg == t1
        if mask.sum() < 2:
            continue
        levels = sorted(int(v) for v in np.unique(theta21_deg[mask]))
        block_rates = np.zeros((n_units, len(levels)), dtype=np.float64)
        for k, t21 in enumerate(levels):
            cond_mask = mask & (theta21_deg == t21)
            block_rates[:, k] = rates_by_cond[:, cond_mask].mean(axis=1)
        a, b, _c, r2 = _linear_harmonic_fit_vectorized(
            block_rates, _deg_to_rad(levels)
        )
        block_a[:, j] = a
        block_b[:, j] = b
        block_r2[:, j] = r2

    v21 = np.full((n_units, 2), np.nan, dtype=np.float64)
    median_r2 = np.nanmedian(block_r2, axis=1)
    for i in range(n_units):
        valid = np.isfinite(block_a[i]) & np.isfinite(block_b[i])
        if valid.sum() == 0:
            continue
        v21[i, 0] = block_a[i, valid].mean()
        v21[i, 1] = block_b[i, valid].mean()
    return v21, median_r2, block_r2


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, np.nan)
    return v / norms


def _rotation_angle_deg(R: np.ndarray) -> float:
    """Signed rotation angle (degrees) of a 2×2 orthogonal matrix."""
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


@dataclass
class CcaResult:
    canonical_correlations: np.ndarray
    x_c: np.ndarray
    y_c: np.ndarray


@dataclass
class ProcrustesResult:
    rotation: np.ndarray
    residual: float
    rotation_deg: float
    v1_rotated: np.ndarray


def fit_load_cca(v1: np.ndarray, v21: np.ndarray) -> CcaResult:
    """CCA between two N×2 load matrices."""
    n = v1.shape[0]
    if n < 3:
        nan = float("nan")
        return CcaResult(
            canonical_correlations=np.array([nan, nan]),
            x_c=np.full((n, 2), nan),
            y_c=np.full((n, 2), nan),
        )
    n_comp = min(2, v1.shape[1], v21.shape[1], n - 1)
    cca = CCA(n_components=n_comp, max_iter=2000)
    x_c, y_c = cca.fit_transform(v1, v21)
    cc = np.array(
        [np.corrcoef(x_c[:, i], y_c[:, i])[0, 1] for i in range(n_comp)],
        dtype=float,
    )
    if cc.size < 2:
        cc = np.pad(cc, (0, 2 - cc.size), constant_values=np.nan)
    return CcaResult(canonical_correlations=cc, x_c=x_c, y_c=y_c)


def fit_load_procrustes(v1: np.ndarray, v21: np.ndarray) -> ProcrustesResult:
    """Orthogonal Procrustes: find R minimizing ||V1 R - V21||."""
    if v1.shape[0] < 2:
        nan = float("nan")
        return ProcrustesResult(
            rotation=np.full((2, 2), nan),
            residual=nan,
            rotation_deg=nan,
            v1_rotated=np.full_like(v1, nan),
        )
    R, _scale = orthogonal_procrustes(v1, v21)
    v1_rot = v1 @ R
    residual = float(np.linalg.norm(v1_rot - v21))
    return ProcrustesResult(
        rotation=R,
        residual=residual,
        rotation_deg=_rotation_angle_deg(R),
        v1_rotated=v1_rot,
    )


def cosine_alignment(v1: np.ndarray, v21: np.ndarray) -> float:
    """Mean cos(angle(v21) - angle(v1)) over neurons."""
    n1 = np.linalg.norm(v1, axis=1)
    n21 = np.linalg.norm(v21, axis=1)
    valid = (n1 > 1e-12) & (n21 > 1e-12)
    if valid.sum() == 0:
        return float("nan")
    ang1 = np.arctan2(v1[valid, 1], v1[valid, 0])
    ang21 = np.arctan2(v21[valid, 1], v21[valid, 0])
    return float(np.mean(np.cos(ang21 - ang1)))


@dataclass
class AlignmentTestResult:
    """CCA + Procrustes + permutation null for one load pair."""

    label: str
    cca: CcaResult
    procrustes: ProcrustesResult
    cosine_alignment: float
    p_cc1: float
    p_residual: float
    null_cc1: np.ndarray
    null_residual: np.ndarray
    rotation_near_0deg: bool
    rotation_near_90deg: bool
    cca_significant: bool
    procrustes_significant: bool
    verdict: str


@dataclass
class LoadVectorAlignmentConfig:
    window_s: tuple[float, float] = (-0.4, 0.0)
    qc_r2_theta1: float = 0.1
    qc_r2_theta21_marginal: float = 0.1
    qc_r2_theta21_block: float = 0.0
    n_permutations: int = 2000
    rng_seed: int = 42
    rotation_tol_deg: float = 15.0
    alpha: float = 0.05
    normalized: bool = False


@dataclass
class LoadVectorAlignmentResult:
    v1: np.ndarray
    v21_marginal: np.ndarray
    v21_block: np.ndarray
    adj_r2_theta1: np.ndarray
    adj_r2_theta21_marginal: np.ndarray
    adj_r2_theta21_block: np.ndarray
    qc_mask_marginal: np.ndarray
    qc_mask_block: np.ndarray
    marginal: AlignmentTestResult
    block: AlignmentTestResult
    marginal_normalized: AlignmentTestResult | None
    block_normalized: AlignmentTestResult | None
    config: LoadVectorAlignmentConfig = field(repr=False)
    prep: DpcaPrep = field(repr=False)


def _build_qc_mask(
    adj_r2_theta1: np.ndarray,
    adj_r2_theta21: np.ndarray,
    v1: np.ndarray,
    v21: np.ndarray,
    *,
    qc_r2_theta1: float,
    qc_r2_theta21: float,
) -> np.ndarray:
    return (
        np.isfinite(v1).all(axis=1)
        & np.isfinite(v21).all(axis=1)
        & np.isfinite(adj_r2_theta1)
        & np.isfinite(adj_r2_theta21)
        & (adj_r2_theta1 > qc_r2_theta1)
        & (adj_r2_theta21 > qc_r2_theta21)
    )


def _alignment_verdict(
    cca_sig: bool,
    proc_sig: bool,
    rot_near_0: bool,
    rot_near_90: bool,
) -> str:
    if not cca_sig and not proc_sig:
        return "no_linear_alignment"
    if cca_sig and proc_sig and rot_near_0:
        return "supports_parallel_alignment"
    if cca_sig and proc_sig and rot_near_90:
        return "supports_orthogonal_alignment"
    if cca_sig or proc_sig:
        return "supports_linear_alignment"
    return "no_linear_alignment"


def permutation_null(
    v1: np.ndarray,
    v21: np.ndarray,
    *,
    n_permutations: int,
    rng: np.random.Generator,
    rotation_tol_deg: float,
    alpha: float,
    label: str,
) -> AlignmentTestResult:
    """Neuron-shuffle null on V21 rows."""
    obs_cca = fit_load_cca(v1, v21)
    obs_proc = fit_load_procrustes(v1, v21)
    obs_cc1 = float(obs_cca.canonical_correlations[0])
    obs_res = obs_proc.residual

    null_cc1 = np.empty(n_permutations, dtype=float)
    null_res = np.empty(n_permutations, dtype=float)
    n = v1.shape[0]

    for k in range(n_permutations):
        perm = rng.permutation(n)
        v21_perm = v21[perm]
        cca = fit_load_cca(v1, v21_perm)
        proc = fit_load_procrustes(v1, v21_perm)
        null_cc1[k] = cca.canonical_correlations[0]
        null_res[k] = proc.residual

    p_cc1 = float((null_cc1 >= obs_cc1).sum() / n_permutations) if np.isfinite(obs_cc1) else float("nan")
    p_res = float((null_res <= obs_res).sum() / n_permutations) if np.isfinite(obs_res) else float("nan")

    rot_deg = obs_proc.rotation_deg
    rot_near_0 = np.isfinite(rot_deg) and abs(rot_deg) < rotation_tol_deg
    rot_near_90 = np.isfinite(rot_deg) and abs(abs(rot_deg) - 90.0) < rotation_tol_deg
    cca_sig = p_cc1 < alpha
    proc_sig = p_res < alpha

    return AlignmentTestResult(
        label=label,
        cca=obs_cca,
        procrustes=obs_proc,
        cosine_alignment=cosine_alignment(v1, v21),
        p_cc1=p_cc1,
        p_residual=p_res,
        null_cc1=null_cc1,
        null_residual=null_res,
        rotation_near_0deg=rot_near_0,
        rotation_near_90deg=rot_near_90,
        cca_significant=cca_sig,
        procrustes_significant=proc_sig,
        verdict=_alignment_verdict(cca_sig, proc_sig, rot_near_0, rot_near_90),
    )


def _run_one_alignment(
    v1: np.ndarray,
    v21: np.ndarray,
    qc_mask: np.ndarray,
    *,
    config: LoadVectorAlignmentConfig,
    rng: np.random.Generator,
    label: str,
    normalize: bool,
) -> AlignmentTestResult | None:
    v1_q = v1[qc_mask]
    v21_q = v21[qc_mask]
    if v1_q.shape[0] < 3:
        return None
    if normalize:
        v1_q = _normalize_rows(v1_q)
        v21_q = _normalize_rows(v21_q)
        valid = np.isfinite(v1_q).all(axis=1) & np.isfinite(v21_q).all(axis=1)
        v1_q = v1_q[valid]
        v21_q = v21_q[valid]
        if v1_q.shape[0] < 3:
            return None
    return permutation_null(
        v1_q,
        v21_q,
        n_permutations=config.n_permutations,
        rng=rng,
        rotation_tol_deg=config.rotation_tol_deg,
        alpha=config.alpha,
        label=label,
    )


def run_load_vector_alignment(
    prep: DpcaPrep,
    config: LoadVectorAlignmentConfig | None = None,
) -> LoadVectorAlignmentResult:
    """End-to-end linear load-vector CCA + Procrustes analysis."""
    config = config or LoadVectorAlignmentConfig()
    rates = prep_mean_rates(prep)

    v1, adj_r2_theta1, _ = extract_theta1_loads(rates, prep.dr_cond_ids)
    v21_marg, adj_r2_theta21_marg, _ = extract_theta21_loads_marginal(rates, prep.dr_cond_ids)
    v21_block, adj_r2_theta21_block, _ = extract_theta21_loads_per_block(rates, prep.dr_cond_ids)

    qc_marg = _build_qc_mask(
        adj_r2_theta1,
        adj_r2_theta21_marg,
        v1,
        v21_marg,
        qc_r2_theta1=config.qc_r2_theta1,
        qc_r2_theta21=config.qc_r2_theta21_marginal,
    )
    qc_block = _build_qc_mask(
        adj_r2_theta1,
        adj_r2_theta21_block,
        v1,
        v21_block,
        qc_r2_theta1=config.qc_r2_theta1,
        qc_r2_theta21=config.qc_r2_theta21_block,
    )

    rng = np.random.default_rng(config.rng_seed)
    marg = _run_one_alignment(
        v1, v21_marg, qc_marg, config=config, rng=rng, label="marginal", normalize=False
    )
    block = _run_one_alignment(
        v1, v21_block, qc_block, config=config, rng=rng, label="block", normalize=False
    )
    if marg is None or block is None:
        raise ValueError("Insufficient QC neurons for load-vector alignment analysis")

    marg_norm = block_norm = None
    if config.normalized:
        rng_norm = np.random.default_rng(config.rng_seed + 1)
        marg_norm = _run_one_alignment(
            v1, v21_marg, qc_marg, config=config, rng=rng_norm, label="marginal_normalized", normalize=True
        )
        block_norm = _run_one_alignment(
            v1, v21_block, qc_block, config=config, rng=rng_norm, label="block_normalized", normalize=True
        )

    return LoadVectorAlignmentResult(
        v1=v1,
        v21_marginal=v21_marg,
        v21_block=v21_block,
        adj_r2_theta1=adj_r2_theta1,
        adj_r2_theta21_marginal=adj_r2_theta21_marg,
        adj_r2_theta21_block=adj_r2_theta21_block,
        qc_mask_marginal=qc_marg,
        qc_mask_block=qc_block,
        marginal=marg,
        block=block,
        marginal_normalized=marg_norm,
        block_normalized=block_norm,
        config=config,
        prep=prep,
    )


def run_nkt_load_vector_alignment(
    config: LoadVectorAlignmentConfig | None = None,
) -> LoadVectorAlignmentResult:
    """Load go-aligned NKT DR 7–36 and run load-vector alignment."""
    config = config or LoadVectorAlignmentConfig()
    prep = prep_softn_go_dr36(window_s=config.window_s)
    return run_load_vector_alignment(prep, config)
