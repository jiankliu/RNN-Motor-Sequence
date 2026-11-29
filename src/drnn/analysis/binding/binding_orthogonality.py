"""PD binding strength vs theta subspace orthogonality (Step 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy.stats import linregress

from drnn.analysis.binding.dpca_subspaces import DpcaPrep, prep_softn_go_dr36, principal_angles_deg
from drnn.analysis.regression import _fit_tuning_model
from drnn.data.dataloader import CONDITION_DF

THETA1_LEVELS: tuple[int, ...] = (0, 60, 120, 180, 240, 300)


@dataclass
class BindingOrthogonalityConfig:
    """Configuration for PD/phi binding vs orthogonality analysis."""

    window_s: tuple[float, float] = (-0.4, 0.0)
    qc_r2_pd: float = 0.1
    qc_median_r2_phi_block: float = 0.0
    variance_threshold: float = 0.80
    max_pca_dims: int = 6
    n_fit_starts: int = 500


@dataclass
class BindingOrthogonalityResult:
    """Per-neuron PD/phi fits and population binding / orthogonality metrics."""

    pd_rad: np.ndarray
    phi_rad: np.ndarray
    phi_blocks: np.ndarray
    adj_r2_pd: np.ndarray
    phi_block_adj_r2: np.ndarray
    phi_block_circular_sd: np.ndarray
    qc_mask: np.ndarray
    binding_slope_k: float
    binding_intercept: float
    binding_r2: float
    binding_rho_circ: float
    orthogonality_mean_angle_deg: float
    orthogonality_min_angle_deg: float
    orthogonality_angles_deg: np.ndarray
    basis_theta1: np.ndarray
    basis_theta21: np.ndarray
    n_dims_theta1: int
    n_dims_theta21: int
    n_units_qc: int
    config: BindingOrthogonalityConfig
    prep: DpcaPrep


@dataclass
class CircularOffsetStats:
    """Circular summary of phase offsets ``delta = phi - reference``."""

    n: int
    R: float
    mu_rad: float
    mu_deg: float
    circ_sd_rad: float
    circ_sd_deg: float
    rayleigh_z: float
    rayleigh_p: float
    v_test_stat: float
    v_test_p: float


MechanismVerdict = Literal[
    "uniform_unrelated",
    "strict_binding_at_zero",
    "offset_locking_at_nonzero",
    "insufficient_data",
]


def mechanism_verdict_from_stats(
    stats: CircularOffsetStats,
    *,
    alpha: float = 0.05,
    mu_zero_tol_deg: float = 15.0,
) -> MechanismVerdict:
    """Classify phi-PD offset distribution for mechanism II."""
    if stats.n < 3 or not np.isfinite(stats.rayleigh_p):
        return "insufficient_data"
    if stats.rayleigh_p > alpha:
        return "uniform_unrelated"
    if abs(stats.mu_deg) < mu_zero_tol_deg:
        return "strict_binding_at_zero"
    return "offset_locking_at_nonzero"


def compute_delta_pd(
    pd_rad: np.ndarray,
    phi_rad: np.ndarray,
    qc_mask: np.ndarray,
) -> tuple[np.ndarray, CircularOffsetStats]:
    """Wrapped phi-PD offsets for QC neurons and circular summary stats."""
    delta = _wrap_angle_rad(phi_rad[qc_mask] - pd_rad[qc_mask])
    return delta, circular_offset_stats(delta)


@dataclass
class OffsetLockingConfig:
    """Configuration for phi-PD offset locking analysis."""

    n_permutations: int = 2000
    rng_seed: int = 42
    mu_zero_tol_deg: float = 15.0
    R_weak_threshold: float = 0.3
    alpha: float = 0.05


@dataclass
class OffsetReferenceStats:
    """Offset-locking stats for one reference frame (PD or theta1 block)."""

    label: str
    delta_rad: np.ndarray
    stats: CircularOffsetStats
    p_perm: float
    null_R: np.ndarray
    null_R_p95: float


@dataclass
class OffsetLockingResult:
    """Fixed-offset locking test: phi vs PD and phi vs theta1 block."""

    delta_pd: OffsetReferenceStats
    delta_block: OffsetReferenceStats
    delta_block_vs_pd: OffsetReferenceStats
    verdict: str
    block_reference_better: bool
    config: OffsetLockingConfig = field(repr=False)


def _deg_to_rad(deg: Sequence[int] | np.ndarray) -> np.ndarray:
    return np.deg2rad(np.asarray(deg, dtype=float))


def _circular_mean(angles_rad: np.ndarray) -> float:
    angles_rad = np.asarray(angles_rad, dtype=float)
    if angles_rad.size == 0 or not np.all(np.isfinite(angles_rad)):
        return float("nan")
    return float(np.angle(np.mean(np.exp(1j * angles_rad))))


def _circular_sd(angles_rad: np.ndarray) -> float:
    angles_rad = np.asarray(angles_rad, dtype=float)
    valid = angles_rad[np.isfinite(angles_rad)]
    if valid.size == 0:
        return float("nan")
    r = np.abs(np.mean(np.exp(1j * valid)))
    if r <= 1e-12:
        return float("nan")
    return float(np.sqrt(-2.0 * np.log(r)))


def _wrap_angle_rad(delta_rad: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * np.asarray(delta_rad, dtype=float)))


def _circular_resultant_length(delta_rad: np.ndarray) -> float:
    valid = np.asarray(delta_rad, dtype=float)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return float("nan")
    return float(np.abs(np.mean(np.exp(1j * valid))))


def circular_offset_stats(
    delta_rad: np.ndarray,
    *,
    mu0_rad: float = 0.0,
) -> CircularOffsetStats:
    """Rayleigh / V-test summary for wrapped offset angles."""
    valid = _wrap_angle_rad(delta_rad)
    valid = valid[np.isfinite(valid)]
    n = int(valid.size)
    if n == 0:
        nan = float("nan")
        return CircularOffsetStats(
            n=0,
            R=nan,
            mu_rad=nan,
            mu_deg=nan,
            circ_sd_rad=nan,
            circ_sd_deg=nan,
            rayleigh_z=nan,
            rayleigh_p=nan,
            v_test_stat=nan,
            v_test_p=nan,
        )

    mean_vec = np.mean(np.exp(1j * valid))
    r_val = float(np.abs(mean_vec))
    mu = float(np.angle(mean_vec))
    circ_sd = float(np.sqrt(-2.0 * np.log(r_val))) if r_val > 1e-12 else float("nan")
    rayleigh_z = float(n * r_val**2)
    rayleigh_p = float(np.exp(-rayleigh_z))
    v_test_stat = float(n * r_val**2 * (1.0 - np.cos(mu - mu0_rad)))
    v_test_p = float(np.exp(-v_test_stat))

    return CircularOffsetStats(
        n=n,
        R=r_val,
        mu_rad=mu,
        mu_deg=float(np.degrees(mu)),
        circ_sd_rad=circ_sd,
        circ_sd_deg=float(np.degrees(circ_sd)) if np.isfinite(circ_sd) else float("nan"),
        rayleigh_z=rayleigh_z,
        rayleigh_p=rayleigh_p,
        v_test_stat=v_test_stat,
        v_test_p=v_test_p,
    )


def _permute_neuron_shuffle(
    phi_rad: np.ndarray,
    pd_rad: np.ndarray,
    qc_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shuffle PD across QC neurons; keep phi fixed."""
    phi = phi_rad[qc_mask]
    pd = pd_rad[qc_mask].copy()
    rng.shuffle(pd)
    return _wrap_angle_rad(phi - pd)


def _permute_block_shuffle(
    phi_blocks: np.ndarray,
    reference: np.ndarray,
    qc_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Within each theta1 block, shuffle phi among QC neurons."""
    shuffled = phi_blocks[qc_mask].copy()
    n_qc, n_blocks = shuffled.shape
    if reference.ndim == 1:
        if reference.size == n_blocks:
            ref = np.broadcast_to(reference, (n_qc, n_blocks))
        else:
            ref = np.broadcast_to(reference[:, np.newaxis], (n_qc, n_blocks))
    else:
        ref = reference
    for j in range(n_blocks):
        col = shuffled[:, j]
        finite = np.isfinite(col)
        if finite.sum() < 2:
            continue
        vals = col[finite].copy()
        rng.shuffle(vals)
        col[finite] = vals
        shuffled[:, j] = col
    delta = shuffled - ref
    return _wrap_angle_rad(delta[np.isfinite(shuffled)])


def offset_locking_permutation(
    delta_rad: np.ndarray,
    *,
    n_permutations: int,
    rng: np.random.Generator,
    null_mode: Literal["neuron_shuffle", "block_shuffle"],
    phi_rad: np.ndarray | None = None,
    pd_rad: np.ndarray | None = None,
    qc_mask: np.ndarray | None = None,
    phi_blocks: np.ndarray | None = None,
    reference: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Permutation null on resultant length R; returns (p_perm, null_R)."""
    obs_r = _circular_resultant_length(delta_rad)
    if not np.isfinite(obs_r):
        return float("nan"), np.array([], dtype=float)

    null_r = np.empty(n_permutations, dtype=float)
    for k in range(n_permutations):
        if null_mode == "neuron_shuffle":
            if phi_rad is None or pd_rad is None or qc_mask is None:
                raise ValueError("neuron_shuffle requires phi_rad, pd_rad, qc_mask")
            perm_delta = _permute_neuron_shuffle(phi_rad, pd_rad, qc_mask, rng)
        else:
            if phi_blocks is None or reference is None or qc_mask is None:
                raise ValueError("block_shuffle requires phi_blocks, reference, qc_mask")
            perm_delta = _permute_block_shuffle(phi_blocks, reference, qc_mask, rng)
        null_r[k] = _circular_resultant_length(perm_delta)

    p_perm = float((null_r >= obs_r).sum() / n_permutations)
    return p_perm, null_r


def _offset_verdict(
    delta_pd: OffsetReferenceStats,
    delta_block: OffsetReferenceStats,
    *,
    config: OffsetLockingConfig,
) -> tuple[str, bool]:
    """Classify offset-locking outcome and whether block ref beats PD ref."""
    block_better = (
        np.isfinite(delta_block.stats.R)
        and np.isfinite(delta_pd.stats.R)
        and delta_block.stats.R > delta_pd.stats.R
        and delta_block.p_perm < delta_pd.p_perm
    )

    def _single_verdict(ref: OffsetReferenceStats) -> str:
        s = ref.stats
        if not np.isfinite(s.R) or not np.isfinite(ref.p_perm):
            return "insufficient_data"
        if ref.p_perm > config.alpha and s.R < config.R_weak_threshold:
            return "does_not_support_offset_locking"
        if ref.p_perm <= config.alpha and abs(s.mu_deg) < config.mu_zero_tol_deg:
            return "supports_strict_binding"
        if ref.p_perm <= config.alpha and abs(s.mu_deg) >= config.mu_zero_tol_deg:
            return "supports_offset_locking"
        return "does_not_support_offset_locking"

    pd_v = _single_verdict(delta_pd)
    block_v = _single_verdict(delta_block)

    if block_better and block_v in (
        "supports_strict_binding",
        "supports_offset_locking",
    ):
        return "block_reference_better_than_pd", block_better
    if pd_v == "supports_offset_locking" or block_v == "supports_offset_locking":
        return "supports_offset_locking", block_better
    if pd_v == "supports_strict_binding" or block_v == "supports_strict_binding":
        return "supports_strict_binding", block_better
    return "does_not_support_offset_locking", block_better


def run_offset_locking_analysis(
    result: BindingOrthogonalityResult,
    config: OffsetLockingConfig | None = None,
) -> OffsetLockingResult:
    """Test fixed-offset locking for phi-PD and phi-theta1_block references."""
    config = config or OffsetLockingConfig()
    rng = np.random.default_rng(config.rng_seed)
    qc = result.qc_mask
    theta1_rad = _deg_to_rad(THETA1_LEVELS)

    delta_pd = _wrap_angle_rad(result.phi_rad[qc] - result.pd_rad[qc])
    stats_pd = circular_offset_stats(delta_pd)
    p_perm_pd, null_r_pd = offset_locking_permutation(
        delta_pd,
        n_permutations=config.n_permutations,
        rng=rng,
        null_mode="neuron_shuffle",
        phi_rad=result.phi_rad,
        pd_rad=result.pd_rad,
        qc_mask=qc,
    )

    phi_qc = result.phi_blocks[qc]
    delta_block_raw = phi_qc - theta1_rad[np.newaxis, :]
    delta_block = _wrap_angle_rad(delta_block_raw[np.isfinite(phi_qc)])
    stats_block = circular_offset_stats(delta_block)
    p_perm_block, null_r_block = offset_locking_permutation(
        delta_block,
        n_permutations=config.n_permutations,
        rng=rng,
        null_mode="block_shuffle",
        phi_blocks=result.phi_blocks,
        reference=theta1_rad,
        qc_mask=qc,
    )

    delta_bvp_raw = phi_qc - result.pd_rad[qc, np.newaxis]
    delta_bvp = _wrap_angle_rad(delta_bvp_raw[np.isfinite(phi_qc)])
    stats_bvp = circular_offset_stats(delta_bvp)
    p_perm_bvp, null_r_bvp = offset_locking_permutation(
        delta_bvp,
        n_permutations=config.n_permutations,
        rng=rng,
        null_mode="block_shuffle",
        phi_blocks=result.phi_blocks,
        reference=result.pd_rad[qc],
        qc_mask=qc,
    )

    ref_pd = OffsetReferenceStats(
        label="delta_pd",
        delta_rad=delta_pd,
        stats=stats_pd,
        p_perm=p_perm_pd,
        null_R=null_r_pd,
        null_R_p95=float(np.percentile(null_r_pd, 95)) if null_r_pd.size else float("nan"),
    )
    ref_block = OffsetReferenceStats(
        label="delta_block",
        delta_rad=delta_block,
        stats=stats_block,
        p_perm=p_perm_block,
        null_R=null_r_block,
        null_R_p95=float(np.percentile(null_r_block, 95)) if null_r_block.size else float("nan"),
    )
    ref_bvp = OffsetReferenceStats(
        label="delta_block_vs_pd",
        delta_rad=delta_bvp,
        stats=stats_bvp,
        p_perm=p_perm_bvp,
        null_R=null_r_bvp,
        null_R_p95=float(np.percentile(null_r_bvp, 95)) if null_r_bvp.size else float("nan"),
    )
    verdict, block_better = _offset_verdict(ref_pd, ref_block, config=config)

    return OffsetLockingResult(
        delta_pd=ref_pd,
        delta_block=ref_block,
        delta_block_vs_pd=ref_bvp,
        verdict=verdict,
        block_reference_better=block_better,
        config=config,
    )


def _condition_theta_labels(dr_cond_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    theta1_deg: list[int] = []
    theta21_deg: list[int] = []
    for cid in dr_cond_ids:
        row = CONDITION_DF.loc[cid]
        theta1_deg.append(int(row["theta1"]))
        if np.isnan(row["theta21"]):
            raise ValueError(f"condition {cid} missing theta21")
        theta21_deg.append(int(row["theta21"]))
    return np.asarray(theta1_deg, dtype=int), np.asarray(theta21_deg, dtype=int)


def prep_mean_rates(prep: DpcaPrep) -> np.ndarray:
    """Time-averaged softnorm rates ``(n_units, n_dr_conds)``."""
    return prep.fr_stack.mean(axis=1).T


def extract_pd_per_neuron(
    rates_by_cond: np.ndarray,
    dr_cond_ids: Sequence[int],
    *,
    n_starts: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """θ21-marginalized θ1 cosine fit → PD, amplitude, adj-R² per unit."""
    n_units, n_conds = rates_by_cond.shape
    theta1_deg, _ = _condition_theta_labels(dr_cond_ids)
    theta1_marginal = np.zeros((n_units, len(THETA1_LEVELS)), dtype=np.float64)
    for j, t1 in enumerate(THETA1_LEVELS):
        mask = theta1_deg == t1
        theta1_marginal[:, j] = rates_by_cond[:, mask].mean(axis=1)

    theta1_rad = _deg_to_rad(THETA1_LEVELS)
    pd_rad = np.full(n_units, np.nan, dtype=np.float64)
    adj_r2 = np.full(n_units, np.nan, dtype=np.float64)
    amp = np.full(n_units, np.nan, dtype=np.float64)

    for i in range(n_units):
        fit = _fit_tuning_model(
            "single",
            theta1_rad,
            theta1_rad,
            theta1_marginal[i],
            n_starts=n_starts,
        )
        pd_rad[i] = fit.theta_pd
        adj_r2[i] = fit.adj_r2
        amp[i] = fit.a1
    return pd_rad, amp, adj_r2


def extract_phi_per_neuron(
    rates_by_cond: np.ndarray,
    dr_cond_ids: Sequence[int],
    *,
    n_starts: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-θ1 θ21 cosine fits aggregated by circular mean → φ per unit."""
    n_units, _ = rates_by_cond.shape
    theta1_deg, theta21_deg = _condition_theta_labels(dr_cond_ids)
    n_blocks = len(THETA1_LEVELS)
    phi_blocks = np.full((n_units, n_blocks), np.nan, dtype=np.float64)
    block_r2 = np.full((n_units, n_blocks), np.nan, dtype=np.float64)

    for j, t1 in enumerate(THETA1_LEVELS):
        mask = theta1_deg == t1
        if mask.sum() < 2:
            continue
        t21_rad = _deg_to_rad(theta21_deg[mask])
        for i in range(n_units):
            fit = _fit_tuning_model(
                "single",
                t21_rad,
                t21_rad,
                rates_by_cond[i, mask],
                n_starts=n_starts,
            )
            phi_blocks[i, j] = fit.theta_pd
            block_r2[i, j] = fit.adj_r2

    phi_rad = np.array([_circular_mean(phi_blocks[i]) for i in range(n_units)])
    block_csd = np.array([_circular_sd(phi_blocks[i]) for i in range(n_units)])
    return phi_rad, block_r2, block_csd, phi_blocks


def binding_regression(
    pd_rad: np.ndarray,
    phi_rad: np.ndarray,
    qc_mask: np.ndarray,
) -> tuple[float, float, float, float]:
    """Cross-neuron φ ~ k·PD regression and circular binding index."""
    pd = pd_rad[qc_mask]
    phi = phi_rad[qc_mask]
    if pd.size < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    slope, intercept, r_val, _, _ = linregress(pd, phi)
    rho_circ = float(np.abs(np.mean(np.exp(1j * (phi - pd)))))
    return float(slope), float(intercept), float(r_val**2), rho_circ


def _marginalize_theta1(
    X: np.ndarray,
    theta1_deg: np.ndarray,
) -> np.ndarray:
    """Kobak θ1 marginal: ``(n_units, n_time, n_theta1)``."""
    n_units, n_time, _ = X.shape
    out = np.zeros((n_units, n_time, len(THETA1_LEVELS)), dtype=np.float64)
    for j, t1 in enumerate(THETA1_LEVELS):
        mask = theta1_deg == t1
        out[:, :, j] = X[:, :, mask].mean(axis=2)
    return out


def _marginalize_theta21(
    X: np.ndarray,
    theta21_deg: np.ndarray,
) -> np.ndarray:
    """Kobak θ21 marginal over unique second-reach directions."""
    levels = sorted(int(v) for v in np.unique(theta21_deg))
    n_units, n_time, _ = X.shape
    out = np.zeros((n_units, n_time, len(levels)), dtype=np.float64)
    for j, t21 in enumerate(levels):
        mask = theta21_deg == t21
        out[:, :, j] = X[:, :, mask].mean(axis=2)
    return out


def _pca_neural_basis(
    marginal: np.ndarray,
    *,
    variance_threshold: float,
    max_dims: int,
) -> tuple[np.ndarray, int]:
    """PCA on flattened marginal tensor; return ``(n_units, k)`` orthonormal basis."""
    n_units = marginal.shape[0]
    flat = marginal.reshape(n_units, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    if flat.shape[1] < 2:
        return np.zeros((n_units, 1)), 1
    u, s, _vt = np.linalg.svd(flat, full_matrices=False)
    var = s**2
    total = float(var.sum())
    if total <= 0:
        return np.zeros((n_units, 1)), 1
    cum = np.cumsum(var) / total
    k = int(np.searchsorted(cum, variance_threshold) + 1)
    k = max(1, min(max_dims, k, u.shape[1]))
    basis = u[:, :k]
    q, _ = np.linalg.qr(basis)
    return q[:, :k], k


def orthogonality_from_marginal_pca(
    prep: DpcaPrep,
    *,
    variance_threshold: float = 0.80,
    max_dims: int = 6,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray, int, int]:
    """Marginalized PCA subspaces and principal angles (degrees)."""
    X = np.transpose(prep.fr_stack, (2, 1, 0))  # (n_units, n_time, n_conds)
    theta1_deg, theta21_deg = _condition_theta_labels(prep.dr_cond_ids)
    m1 = _marginalize_theta1(X, theta1_deg)
    m2 = _marginalize_theta21(X, theta21_deg)
    basis1, k1 = _pca_neural_basis(
        m1, variance_threshold=variance_threshold, max_dims=max_dims
    )
    basis2, k2 = _pca_neural_basis(
        m2, variance_threshold=variance_threshold, max_dims=max_dims
    )
    angles = principal_angles_deg(basis1, basis2)
    mean_angle = float(np.mean(angles)) if angles.size else float("nan")
    min_angle = float(np.min(angles)) if angles.size else float("nan")
    return angles, mean_angle, min_angle, basis1, basis2, k1, k2


def run_binding_orthogonality_analysis(
    prep: DpcaPrep,
    config: BindingOrthogonalityConfig | None = None,
) -> BindingOrthogonalityResult:
    """End-to-end PD binding vs subspace orthogonality on a prepared DR stack."""
    config = config or BindingOrthogonalityConfig()
    rates = prep_mean_rates(prep)
    pd_rad, _, adj_r2_pd = extract_pd_per_neuron(
        rates, prep.dr_cond_ids, n_starts=config.n_fit_starts
    )
    phi_rad, block_r2, block_csd, phi_blocks = extract_phi_per_neuron(
        rates, prep.dr_cond_ids, n_starts=config.n_fit_starts
    )
    median_block_r2 = np.nanmedian(block_r2, axis=1)
    qc_mask = (
        np.isfinite(pd_rad)
        & np.isfinite(phi_rad)
        & (adj_r2_pd > config.qc_r2_pd)
        & (median_block_r2 > config.qc_median_r2_phi_block)
    )
    k, intercept, r2, rho = binding_regression(pd_rad, phi_rad, qc_mask)
    (
        angles,
        mean_angle,
        min_angle,
        basis1,
        basis2,
        k1,
        k2,
    ) = orthogonality_from_marginal_pca(
        prep,
        variance_threshold=config.variance_threshold,
        max_dims=config.max_pca_dims,
    )
    return BindingOrthogonalityResult(
        pd_rad=pd_rad,
        phi_rad=phi_rad,
        phi_blocks=phi_blocks,
        adj_r2_pd=adj_r2_pd,
        phi_block_adj_r2=block_r2,
        phi_block_circular_sd=block_csd,
        qc_mask=qc_mask,
        binding_slope_k=k,
        binding_intercept=intercept,
        binding_r2=r2,
        binding_rho_circ=rho,
        orthogonality_mean_angle_deg=mean_angle,
        orthogonality_min_angle_deg=min_angle,
        orthogonality_angles_deg=angles,
        basis_theta1=basis1,
        basis_theta21=basis2,
        n_dims_theta1=k1,
        n_dims_theta21=k2,
        n_units_qc=int(qc_mask.sum()),
        config=config,
        prep=prep,
    )


def run_nkt_binding_orthogonality(
    config: BindingOrthogonalityConfig | None = None,
) -> BindingOrthogonalityResult:
    """Load go-aligned NKT DR 7–36 and run binding vs orthogonality analysis."""
    config = config or BindingOrthogonalityConfig()
    prep = prep_softn_go_dr36(window_s=config.window_s)
    return run_binding_orthogonality_analysis(prep, config)
