"""dPCA demixing of theta1 / theta21 subspaces and principal-angle analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from dPCA import dPCA
from scipy.linalg import subspace_angles

from drnn.constants import CONDITION_IDS, DR_CONDITION_IDS, RolloutCheckpoint
from drnn.data.dataloader import CONDITION_DF
from drnn.data.rates import (
    DR_CONDITION_IDS_7_36,
    Rates,
)

RatesLayout = Literal["neurons_first", "trials_first"]

THETA1_LEVELS_DEG: tuple[int, ...] = (0, 60, 120, 180, 240, 300)
OFFSET_PAIR_INDEX: dict[str, int] = {"120ccw": 0, "120cw": 1}
DR_IND_LEVELS: tuple[int, ...] = (-2, -1, 0, 1, 2)
DPCA_LABELS = "abt"  # a=theta1, b=theta21 (within-theta1 pair), t=time
MarginalKey = Literal["a", "b", "t"]
LabelPermutationMode = Literal["theta1", "theta21", "both"]
DrRange = Literal["7-18", "7-36"]


@dataclass(frozen=True)
class DpcaPrep:
    """Go-aligned, soft-normalized condition averages for dPCA."""

    fr_stack: np.ndarray  # (n_dr_conds, n_bins, n_units)
    dr_cond_ids: tuple[int, ...]
    bin_time: np.ndarray  # seconds relative to go cue
    neuron_indices: np.ndarray


DpcaTrialPrep = Rates


@dataclass
class DpcaSubspaceConfig:
    """Configuration for theta dPCA subspace analysis."""

    window_s: tuple[float, float] = (-0.4, 0.0)
    dr_condition_ids: tuple[int, ...] = DR_CONDITION_IDS
    condition_ids: tuple[int, ...] = CONDITION_IDS
    n_components: int | dict[str, int] = 6
    regularizer: float = 0.01
    n_dims_theta1: int | None = None
    n_dims_theta21: int | None = None
    variance_threshold: float = 0.80
    dpca_labels: str = DPCA_LABELS


@dataclass
class DpcaSubspaceResult:
    """dPCA fit, marginal bases, and principal angles."""

    angles_deg: np.ndarray
    mean_angle_deg: float
    min_angle_deg: float
    basis_theta1: np.ndarray
    basis_theta21: np.ndarray
    basis_cis_dpca: np.ndarray
    basis_cis_marginal_pca: np.ndarray
    cis_ev_ratio_marginal_pca: float
    explained_variance_ratio: dict[str, np.ndarray]
    n_dims_theta1: int
    n_dims_theta21: int
    n_dims_cis: int
    config: DpcaSubspaceConfig
    bin_time: np.ndarray
    dpca_model: Any = field(repr=False, default=None)
    demixed: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    tensor: np.ndarray | None = field(repr=False, default=None)


@dataclass
class DpcaLabelPermutationResult:
    """Label-shuffle null distribution for principal angles."""

    mode: LabelPermutationMode
    n_shuffles: int
    null_min_angles_deg: np.ndarray
    null_mean_angles_deg: np.ndarray
    observed_min_angle_deg: float
    observed_mean_angle_deg: float
    p_value_min: float
    p_value_mean: float


@dataclass
class DpcaTrialPermutationResult:
    """Trial-level condition-label shuffle null for principal angles."""

    n_shuffles: int
    null_min_angles_deg: np.ndarray
    null_mean_angles_deg: np.ndarray
    observed_min_angle_deg: float
    observed_mean_angle_deg: float
    p_value_min: float
    p_value_mean: float
    trials_per_dr_condition: dict[int, int]


def _theta1_index(theta1_deg: int) -> int:
    try:
        return THETA1_LEVELS_DEG.index(int(theta1_deg))
    except ValueError as exc:
        raise ValueError(f"Unknown theta1 {theta1_deg}") from exc


def _offset_pair_index(offset_label: str) -> int:
    if offset_label not in OFFSET_PAIR_INDEX:
        raise ValueError(f"Unknown offset_label {offset_label!r}; expected 120ccw or 120cw")
    return OFFSET_PAIR_INDEX[offset_label]


def _dr_ind_index(dr_ind: int) -> int:
    try:
        return DR_IND_LEVELS.index(int(dr_ind))
    except ValueError as exc:
        raise ValueError(f"Unknown dr_ind {dr_ind}; expected one of {DR_IND_LEVELS}") from exc


def _uses_dr36_grid(dr_cond_ids: Sequence[int]) -> bool:
    return len(tuple(dr_cond_ids)) == len(DR_CONDITION_IDS_7_36)


def dpca_prep_from_trials(
    trial_prep: DpcaTrialPrep,
    trial_conditions: np.ndarray | None = None,
) -> DpcaPrep:
    """Condition-average trial prep and stack DR slices for dPCA."""
    conds = np.asarray(
        trial_prep.trial_conditions if trial_conditions is None else trial_conditions,
        dtype=int,
    )
    if conds.shape != trial_prep.trial_conditions.shape:
        raise ValueError(
            f"trial_conditions shape {conds.shape} != {trial_prep.trial_conditions.shape}"
        )

    dr_slices: list[np.ndarray] = []
    for cid in trial_prep.dr_cond_ids:
        mask = conds == cid
        if not np.any(mask):
            raise ValueError(f"No trials assigned to DR condition {cid}")
        dr_slices.append(trial_prep.binned_trials[:, mask, :].mean(axis=1).T)

    return DpcaPrep(
        fr_stack=np.stack(dr_slices, axis=0),
        dr_cond_ids=trial_prep.dr_cond_ids,
        bin_time=trial_prep.bin_time.copy(),
        neuron_indices=trial_prep.neuron_indices.copy(),
    )


def prep_softn_go(
    rates: np.ndarray,
    conditions: np.ndarray,
    *,
    layout: RatesLayout = "trials_first",
    window_s: tuple[float, float] = (-0.4, 0.0),
    condition_ids: Sequence[int] | None = None,
    dr_condition_ids: Sequence[int] | None = None,
) -> DpcaPrep:
    """Go-aligned trials, softnorm, prep-window mean, condition-average for dPCA."""
    base = Rates.from_aligned_100hz(
        rates,
        conditions,
        layout=layout,
        condition_ids=condition_ids,
        dr_condition_ids=dr_condition_ids,
        align="go",
    )
    return dpca_prep_from_trials(base.prep_window(window_s=window_s))


def build_dpca_tensor(
    prep: DpcaPrep,
    *,
    theta1_levels: Sequence[int] = THETA1_LEVELS_DEG,
) -> np.ndarray:
    """Pack DR condition averages into ``(n_units, n_time, n_theta1, n_theta21)``."""
    n_theta1 = len(theta1_levels)
    n_units = prep.fr_stack.shape[2]
    n_bins = prep.fr_stack.shape[1]
    cid_to_row = {cid: i for i, cid in enumerate(prep.dr_cond_ids)}

    if _uses_dr36_grid(prep.dr_cond_ids):
        n_theta21 = len(DR_IND_LEVELS)
        tensor = np.full((n_units, n_bins, n_theta1, n_theta21), np.nan, dtype=np.float64)
        for cid in prep.dr_cond_ids:
            row = CONDITION_DF.loc[cid]
            i1 = _theta1_index(int(row["theta1"]))
            i2 = _dr_ind_index(int(row["dr_ind"]))
            if not np.isnan(tensor[0, 0, i1, i2]):
                raise ValueError(f"Duplicate grid cell for condition {cid} at ({i1}, {i2})")
            tensor[:, :, i1, i2] = prep.fr_stack[cid_to_row[cid]].T
        grid_label = "6x5"
    else:
        n_theta21 = len(OFFSET_PAIR_INDEX)
        tensor = np.full((n_units, n_bins, n_theta1, n_theta21), np.nan, dtype=np.float64)
        for cid in prep.dr_cond_ids:
            row = CONDITION_DF.loc[cid]
            i1 = _theta1_index(int(row["theta1"]))
            i2 = _offset_pair_index(str(row["offset_label"]))
            if not np.isnan(tensor[0, 0, i1, i2]):
                raise ValueError(f"Duplicate grid cell for condition {cid} at ({i1}, {i2})")
            tensor[:, :, i1, i2] = prep.fr_stack[cid_to_row[cid]].T
        grid_label = "6x2"

    if np.isnan(tensor).any():
        missing = np.argwhere(np.isnan(tensor[0, 0]))
        raise ValueError(f"Incomplete {grid_label} theta grid; missing cells: {missing.tolist()}")
    return tensor


def _center_tensor(X: np.ndarray) -> np.ndarray:
    """Per-neuron mean subtraction (dPCA convention)."""
    X = np.asarray(X, dtype=np.float64)
    mean = X.reshape(X.shape[0], -1).mean(axis=1, keepdims=True)
    return X - mean.reshape(X.shape[0], 1, 1, 1)


def fit_dpca_subspaces(
    X: np.ndarray,
    *,
    labels: str = DPCA_LABELS,
    n_components: int | dict[str, int] = 6,
    regularizer: float = 0.01,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Fit dPCA and return the model plus demixed components."""
    X = _center_tensor(X)
    model = dPCA.dPCA(labels=labels, n_components=n_components, regularizer=regularizer)
    model.protect = ["t"]
    demixed = model.fit_transform(X)
    return model, demixed


def _n_dims_from_variance(ratios: np.ndarray, *, threshold: float, max_dims: int) -> int:
    ratios = np.asarray(ratios, dtype=float)
    if ratios.size == 0:
        return 1
    cumulative = np.cumsum(ratios)
    total = float(cumulative[-1]) if cumulative.size else 0.0
    if total <= 0:
        return 1
    normalized = cumulative / total
    hit = np.searchsorted(normalized, threshold) + 1
    return int(max(1, min(max_dims, hit)))


def compute_cis_basis_marginal_pca(prep: DpcaPrep) -> tuple[np.ndarray, float]:
    """CIS basis from condition-averaged temporal PCA (θ1 and θ21 marginalized).

    Average over all DR conditions → ``(n_time, n_units)``, per-neuron center,
    SVD → first neural loading ``(n_units, 1)`` and PC1 explained variance ratio.
    """
    fr_stack = np.asarray(prep.fr_stack, dtype=np.float64)
    time_cond_avg = fr_stack.mean(axis=0)
    flat = time_cond_avg.T
    flat = flat - flat.mean(axis=1, keepdims=True)
    n_units = flat.shape[0]
    if flat.shape[1] < 2:
        return np.zeros((n_units, 1), dtype=float), float("nan")
    u, s, _vt = np.linalg.svd(flat, full_matrices=False)
    var = s**2
    total = float(var.sum())
    ev_ratio = float(var[0] / total) if total > 0 else float("nan")
    basis = u[:, :1]
    q, _ = np.linalg.qr(basis)
    return q[:, :1], ev_ratio


def marginal_component_basis(
    dpca_fit: Any,
    marginal: MarginalKey,
    n_dims: int,
) -> np.ndarray:
    """Return ``(n_units, n_dims)`` orthonormal neural patterns for a marginal."""
    if marginal not in dpca_fit.P:
        raise KeyError(f"Marginal {marginal!r} not in dPCA patterns: {sorted(dpca_fit.P)}")
    patterns = np.asarray(dpca_fit.P[marginal], dtype=float)
    if patterns.ndim != 2:
        raise ValueError(f"Expected 2D patterns for marginal {marginal!r}, got {patterns.shape}")
    n_dims = min(n_dims, patterns.shape[1])
    basis = patterns[:, :n_dims].copy()
    q, _ = np.linalg.qr(basis)
    return q[:, :n_dims]


def principal_angles_deg(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between column-spaces of two orthonormal bases."""
    if basis_a.size == 0 or basis_b.size == 0:
        return np.array([], dtype=float)
    angles_rad = subspace_angles(basis_a, basis_b)
    return np.degrees(angles_rad)


def permute_dpca_tensor_labels(
    tensor: np.ndarray,
    mode: LabelPermutationMode,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shuffle θ1 and/or θ21 grid labels, preserving the factorial layout.

    - ``theta1``: permute rows (θ1 levels) of the condition tensor.
    - ``theta21``: permute columns (θ21 levels) independently within each row.
    - ``both``: apply both shuffles.
    """
    X = np.asarray(tensor, dtype=np.float64).copy()
    if X.ndim != 4 or X.shape[2] != len(THETA1_LEVELS_DEG):
        raise ValueError(
            f"Expected tensor (n_units, n_time, {len(THETA1_LEVELS_DEG)}, n_theta21), got {X.shape}"
        )

    if mode in ("theta1", "both"):
        row_perm = rng.permutation(X.shape[2])
        X = X[:, :, row_perm, :]

    if mode in ("theta21", "both"):
        for row in range(X.shape[2]):
            col_perm = rng.permutation(X.shape[3])
            X[:, :, row, :] = X[:, :, row, col_perm]

    return X


def _dpca_result_from_tensor(
    tensor: np.ndarray,
    config: DpcaSubspaceConfig,
    *,
    bin_time: np.ndarray,
    n_dims_theta1: int | None = None,
    n_dims_theta21: int | None = None,
) -> DpcaSubspaceResult:
    """Fit dPCA on a pre-built tensor and return principal-angle summary."""
    n_units = tensor.shape[0]
    max_dims = min(6, n_units - 1)

    model, demixed = fit_dpca_subspaces(
        tensor,
        labels=config.dpca_labels,
        n_components=config.n_components,
        regularizer=config.regularizer,
    )

    ev = model.explained_variance_ratio_
    n1 = n_dims_theta1
    if n1 is None:
        n1 = config.n_dims_theta1
    if n1 is None:
        n1 = _n_dims_from_variance(ev["a"], threshold=config.variance_threshold, max_dims=max_dims)

    n2 = n_dims_theta21
    if n2 is None:
        n2 = config.n_dims_theta21
    if n2 is None:
        n2 = _n_dims_from_variance(ev["b"], threshold=config.variance_threshold, max_dims=max_dims)
        if tensor.shape[3] == len(OFFSET_PAIR_INDEX):
            n2 = min(n2, 1)  # auto only: DR 7–18 has two offsets per theta1

    basis_theta1 = marginal_component_basis(model, "a", n1)
    basis_theta21 = marginal_component_basis(model, "b", n2)
    basis_cis_dpca = marginal_component_basis(model, "t", 1)
    angles = principal_angles_deg(basis_theta1, basis_theta21)

    return DpcaSubspaceResult(
        angles_deg=angles,
        mean_angle_deg=float(np.mean(angles)) if angles.size else float("nan"),
        min_angle_deg=float(np.min(angles)) if angles.size else float("nan"),
        basis_theta1=basis_theta1,
        basis_theta21=basis_theta21,
        basis_cis_dpca=basis_cis_dpca,
        basis_cis_marginal_pca=np.zeros((n_units, 1), dtype=float),
        cis_ev_ratio_marginal_pca=float("nan"),
        explained_variance_ratio={k: np.asarray(v, dtype=float) for k, v in ev.items()},
        n_dims_theta1=n1,
        n_dims_theta21=n2,
        n_dims_cis=1,
        config=config,
        bin_time=bin_time.copy(),
        dpca_model=model,
        demixed={k: np.asarray(v) for k, v in demixed.items()},
        tensor=tensor,
    )


def run_dpca_label_permutation_null(
    observed: DpcaSubspaceResult,
    *,
    mode: LabelPermutationMode = "both",
    n_shuffles: int = 200,
    seed: int = 0,
) -> DpcaLabelPermutationResult:
    """Label-shuffle null for principal angles (fixed subspace dims from observed fit)."""
    if observed.tensor is None:
        raise ValueError("observed.tensor required for label permutation")
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be >= 1")

    rng = np.random.default_rng(seed)
    null_mins: list[float] = []
    null_means: list[float] = []
    for _ in range(n_shuffles):
        permuted = permute_dpca_tensor_labels(observed.tensor, mode, rng)
        null_res = _dpca_result_from_tensor(
            permuted,
            observed.config,
            bin_time=observed.bin_time,
            n_dims_theta1=observed.n_dims_theta1,
            n_dims_theta21=observed.n_dims_theta21,
        )
        null_mins.append(null_res.min_angle_deg)
        null_means.append(null_res.mean_angle_deg)

    null_min = np.asarray(null_mins, dtype=float)
    null_mean = np.asarray(null_means, dtype=float)
    obs_min = float(observed.min_angle_deg)
    obs_mean = float(observed.mean_angle_deg)
    # Larger angle = more orthogonal. p = fraction of nulls at least as orthogonal.
    p_min = float(np.mean(null_min >= obs_min))
    p_mean = float(np.mean(null_mean >= obs_mean))

    return DpcaLabelPermutationResult(
        mode=mode,
        n_shuffles=n_shuffles,
        null_min_angles_deg=null_min,
        null_mean_angles_deg=null_mean,
        observed_min_angle_deg=obs_min,
        observed_mean_angle_deg=obs_mean,
        p_value_min=p_min,
        p_value_mean=p_mean,
    )


def permute_dr_trial_conditions(
    trial_prep: DpcaTrialPrep,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shuffle DR trial labels while preserving per-condition trial counts."""
    conds = trial_prep.trial_conditions.copy()
    dr_ids = trial_prep.dr_cond_ids
    dr_mask = np.isin(conds, dr_ids)
    dr_trial_idx = np.flatnonzero(dr_mask)
    sizes = [int(np.sum(conds == cid)) for cid in dr_ids]
    if sum(sizes) != dr_trial_idx.size:
        raise ValueError(
            f"DR trial count mismatch: {sum(sizes)} labels vs {dr_trial_idx.size} DR trials"
        )

    shuffled_idx = rng.permutation(dr_trial_idx)
    offset = 0
    for cid, size in zip(dr_ids, sizes):
        conds[shuffled_idx[offset : offset + size]] = cid
        offset += size
    return conds


def dr_trial_counts(trial_prep: DpcaTrialPrep) -> dict[int, int]:
    """Return trial counts per DR condition."""
    return {
        int(cid): int(np.sum(trial_prep.trial_conditions == cid))
        for cid in trial_prep.dr_cond_ids
    }


def run_dpca_trial_permutation_null(
    observed: DpcaSubspaceResult,
    trial_prep: DpcaTrialPrep,
    *,
    n_shuffles: int = 200,
    seed: int = 0,
) -> DpcaTrialPermutationResult:
    """Trial-level condition-label shuffle null (preserves counts per DR cell)."""
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be >= 1")

    rng = np.random.default_rng(seed)
    null_mins: list[float] = []
    null_means: list[float] = []
    for _ in range(n_shuffles):
        permuted_conds = permute_dr_trial_conditions(trial_prep, rng)
        perm_prep = dpca_prep_from_trials(trial_prep, permuted_conds)
        tensor = build_dpca_tensor(perm_prep)
        null_res = _dpca_result_from_tensor(
            tensor,
            observed.config,
            bin_time=perm_prep.bin_time,
            n_dims_theta1=observed.n_dims_theta1,
            n_dims_theta21=observed.n_dims_theta21,
        )
        null_mins.append(null_res.min_angle_deg)
        null_means.append(null_res.mean_angle_deg)

    null_min = np.asarray(null_mins, dtype=float)
    null_mean = np.asarray(null_means, dtype=float)
    obs_min = float(observed.min_angle_deg)
    obs_mean = float(observed.mean_angle_deg)
    p_min = float(np.mean(null_min >= obs_min))
    p_mean = float(np.mean(null_mean >= obs_mean))

    return DpcaTrialPermutationResult(
        n_shuffles=n_shuffles,
        null_min_angles_deg=null_min,
        null_mean_angles_deg=null_mean,
        observed_min_angle_deg=obs_min,
        observed_mean_angle_deg=obs_mean,
        p_value_min=p_min,
        p_value_mean=p_mean,
        trials_per_dr_condition=dr_trial_counts(trial_prep),
    )


def run_dpca_theta_analysis(
    prep: DpcaPrep,
    config: DpcaSubspaceConfig | None = None,
) -> DpcaSubspaceResult:
    """End-to-end dPCA theta1/theta21 subspace fit and principal-angle summary."""
    config = config or DpcaSubspaceConfig()
    tensor = build_dpca_tensor(prep)
    result = _dpca_result_from_tensor(
        tensor,
        config,
        bin_time=prep.bin_time,
        n_dims_theta1=config.n_dims_theta1,
        n_dims_theta21=config.n_dims_theta21,
    )
    basis_cis_marginal_pca, cis_ev = compute_cis_basis_marginal_pca(prep)
    result.basis_cis_marginal_pca = basis_cis_marginal_pca
    result.cis_ev_ratio_marginal_pca = cis_ev
    return result


def prep_softn_go_from_rollout(
    tag: str,
    *,
    checkpoint: RolloutCheckpoint = "mse",
    split: str = "all",
    window_s: tuple[float, float] = (-0.4, 0.0),
    condition_ids: Sequence[int] | None = None,
    dr_condition_ids: Sequence[int] | None = None,
) -> DpcaPrep:
    """Go-align the best-MSE rollout, then build prep data for dPCA."""
    base = Rates.from_rollout(
        tag,
        checkpoint=checkpoint,
        split=split,
        condition_ids=condition_ids,
        dr_condition_ids=dr_condition_ids,
        align="go",
    )
    return dpca_prep_from_trials(base.prep_window(window_s=window_s))


def prep_softn_go_dr36(
    *,
    window_s: tuple[float, float] = (-0.4, 0.0),
    condition_ids: Sequence[int] | None = None,
    dr_condition_ids: Sequence[int] | None = None,
) -> DpcaPrep:
    """Go-aligned NKT DR 7–36 prep stack for binding / dPCA analyses."""
    base = Rates("nkt", align="go", dr_range="7-36")
    if condition_ids is not None:
        base.condition_ids = tuple(int(c) for c in condition_ids)
    if dr_condition_ids is not None:
        base.dr_cond_ids = tuple(int(c) for c in dr_condition_ids)
    return dpca_prep_from_trials(base.take_prep_window(window_s=window_s))
