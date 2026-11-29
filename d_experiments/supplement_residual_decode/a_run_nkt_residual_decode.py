"""Decode θ1, θ21, joint, and marginals from fixed H1 / H2 subspaces on NKT.

The subspace is fit once per train split. Rates are the prep-window bins pooled
across time. An orthonormal basis ``Q`` is fixed. Each sliding bin then projects
that bin's population:

``Z(t) = R_t Q``

``Q`` does not change with time. ``R_t`` does. The decoder is fit again at each bin.

1. ``h1`` — project onto the 5-parameter H1 coefficient subspace.
2. ``h1_resid`` — population with that subspace removed.
3. ``h2`` — project onto the joint-model ``cos(2θ1), sin(2θ1)`` coefficient plane.
4. ``h1_h2_resid`` — population with the 7-parameter coefficient subspace removed.

``uv run python d_experiments/fig9_residual_decode/a_run_nkt_residual_decode.py --jobs -1 --force``
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_FIG6 = Path(__file__).resolve().parents[1] / "fig6_h2_exists"
if str(_FIG6) not in sys.path:
    sys.path.insert(0, str(_FIG6))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from drnn.constants import COMPARE_MODELS, PREP_WINDOW_S  # noqa: E402

from decode_synergy import (  # noqa: E402
    DECODE_SEED,
    DECODE_TRAIN_FRAC,
    stratified_holdout_splits,
)
from decode_synergy import (  # noqa: E402
    _balanced_accuracy,
    _predict_joint_from_marginal_product,
    _zscore_train_apply,
)
from fit_h1_h2 import (  # noqa: E402
    design_matrix_h1,
    design_matrix_h1_h2,
    labels_from_conditions,
    load_feature_npz,
    sliding_bin_features_path,
    sliding_features_dir,
    trial_theta_labels,
)

_EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_ROOT = _EXPERIMENT_DIR / "data"
DR_RANGE = "7-18"
DEFAULT_REPEATS = 100
DEFAULT_RUN_SEED = 44
_PROJ_ATOL = 1e-6
_SVD_RTOL = 1e-8

COMPONENTS: tuple[str, ...] = ("h1", "h1_resid", "h2", "h1_h2_resid")
SCORE_KEYS: tuple[str, ...] = (
    "theta1_accuracy",
    "theta21_accuracy",
    "joint_accuracy",
    "marginals_accuracy",
)
# H2 columns in the 7-parameter design: cos(2θ1), sin(2θ1).
_H2_COLS = slice(3, 5)

# Filled before the pool starts. Forked workers read these. Do not mutate.
_RATES: np.ndarray | None = None
_PREP_INDEX: np.ndarray | None = None
_X1: np.ndarray | None = None
_X_FULL: np.ndarray | None = None
_Y_THETA1: np.ndarray | None = None
_Y_THETA21: np.ndarray | None = None
_Y_JOINT: np.ndarray | None = None


def orthonormal_basis(vectors: np.ndarray) -> np.ndarray:
    """Orthonormal columns spanning ``vectors`` ``(n_neurons, k)``."""
    v = np.asarray(vectors, dtype=np.float64)
    u, singular, _vt = np.linalg.svd(v, full_matrices=False)
    if singular.size == 0 or float(singular[0]) <= 0.0:
        return u[:, :1]
    keep = singular > (_SVD_RTOL * float(singular[0]))
    if not np.any(keep):
        keep = np.zeros(singular.shape, dtype=bool)
        keep[0] = True
    return u[:, keep]


def fit_fixed_subspaces(
    rates: np.ndarray,
    x1: np.ndarray,
    x_full: np.ndarray,
    tr: np.ndarray,
    prep_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool prep-window train trials. Return ``Q1``, ``Q2``, ``Q_full``."""
    blocks = np.asarray(rates[prep_index][:, tr, :], dtype=np.float64)
    r_pool = blocks.reshape(-1, rates.shape[-1])
    n_prep = int(prep_index.size)
    x1_pool = np.tile(np.asarray(x1[tr], dtype=np.float64), (n_prep, 1))
    x_full_pool = np.tile(np.asarray(x_full[tr], dtype=np.float64), (n_prep, 1))
    b1, _, _, _ = np.linalg.lstsq(x1_pool, r_pool, rcond=None)
    b_full, _, _, _ = np.linalg.lstsq(x_full_pool, r_pool, rcond=None)
    q1 = orthonormal_basis(np.asarray(b1, dtype=np.float64).T)
    q2 = orthonormal_basis(np.asarray(b_full[_H2_COLS], dtype=np.float64).T)
    q_full = orthonormal_basis(np.asarray(b_full, dtype=np.float64).T)
    return q1, q2, q_full


def project_population(
    rates_bin: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    q_full: np.ndarray,
) -> dict[str, np.ndarray]:
    """Project one bin. ``Q`` is fixed. ``rates_bin`` is this bin's population."""
    r = np.asarray(rates_bin, dtype=np.float64)
    z1 = r @ q1
    z_full = r @ q_full
    return {
        "h1": z1,
        "h1_resid": r - z1 @ q1.T,
        "h2": r @ q2,
        "h1_h2_resid": r - z_full @ q_full.T,
    }


def projection_error(rates_bin: np.ndarray, q1: np.ndarray, pieces: dict[str, np.ndarray]) -> float:
    """Max abs error of ``R Q Q^T + residual`` for the H1 split."""
    recon = pieces["h1"] @ q1.T + pieces["h1_resid"]
    return float(np.max(np.abs(recon - rates_bin)))


def _column_space_coordinates(
    z_tr: np.ndarray,
    z_te: np.ndarray,
    *,
    rtol: float = _SVD_RTOL,
) -> tuple[np.ndarray, np.ndarray]:
    _u, singular, vt = np.linalg.svd(z_tr, full_matrices=False)
    if singular.size == 0 or singular[0] <= 0.0:
        return z_tr[:, :1], z_te[:, :1]
    keep = singular > (rtol * float(singular[0]))
    if not np.any(keep):
        keep = np.zeros(singular.shape, dtype=bool)
        keep[0] = True
    basis = vt[keep].T
    return z_tr @ basis, z_te @ basis


def _fit_logistic(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    solver: str,
) -> LogisticRegression | None:
    if len(np.unique(y_tr)) < 2:
        return None
    clf = LogisticRegression(solver=solver, max_iter=2000)
    clf.fit(z_tr, y_tr)
    return clf


def _score_one_matrix(
    z: np.ndarray,
    *,
    y_theta1: np.ndarray,
    y_theta21: np.ndarray,
    y_joint: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
) -> dict[str, float]:
    z_tr, z_te = _column_space_coordinates(*_zscore_train_apply(z[tr], z[te]))
    solver = "newton-cholesky" if z_tr.shape[1] <= 12 else "lbfgs"
    nan = float("nan")
    clf1 = _fit_logistic(z_tr, y_theta1[tr], solver=solver)
    clf21 = _fit_logistic(z_tr, y_theta21[tr], solver=solver)
    clf_joint = _fit_logistic(z_tr, y_joint[tr], solver=solver)
    acc1 = _balanced_accuracy(y_theta1[te], clf1.predict(z_te)) if clf1 is not None else nan
    acc21 = (
        _balanced_accuracy(y_theta21[te], clf21.predict(z_te)) if clf21 is not None else nan
    )
    acc_joint = (
        _balanced_accuracy(y_joint[te], clf_joint.predict(z_te)) if clf_joint is not None else nan
    )
    if clf1 is None or clf21 is None:
        acc_marg = nan
    else:
        pred_marg = _predict_joint_from_marginal_product(z_te, y_joint[tr], clf1, clf21)
        acc_marg = _balanced_accuracy(y_joint[te], pred_marg)
    return {
        "theta1_accuracy": acc1,
        "theta21_accuracy": acc21,
        "joint_accuracy": acc_joint,
        "marginals_accuracy": acc_marg,
    }


def _decode_one_repeat(tr: np.ndarray, te: np.ndarray) -> dict[str, np.ndarray]:
    if _RATES is None or _PREP_INDEX is None or _X1 is None or _X_FULL is None:
        raise RuntimeError("Shared rate arrays are not loaded")
    if _Y_THETA1 is None or _Y_THETA21 is None or _Y_JOINT is None:
        raise RuntimeError("Shared labels are not loaded")
    q1, q2, q_full = fit_fixed_subspaces(_RATES, _X1, _X_FULL, tr, _PREP_INDEX)
    n_bins = int(_RATES.shape[0])
    out = {
        name: {key: np.empty(n_bins, dtype=np.float64) for key in SCORE_KEYS}
        for name in COMPONENTS
    }
    proj_err = np.empty(n_bins, dtype=np.float64)
    for bi in range(n_bins):
        if bi > 0 and bi % 40 == 0:
            print(f"    bin {bi}/{n_bins}", flush=True)
        rates_bin = _RATES[bi]
        pieces = project_population(rates_bin, q1, q2, q_full)
        proj_err[bi] = projection_error(rates_bin, q1, pieces)
        for name in COMPONENTS:
            row = _score_one_matrix(
                pieces[name],
                y_theta1=_Y_THETA1,
                y_theta21=_Y_THETA21,
                y_joint=_Y_JOINT,
                tr=tr,
                te=te,
            )
            for key in SCORE_KEYS:
                out[name][key][bi] = row[key]
    out["_proj_err"] = proj_err  # type: ignore[assignment]
    return out


def _repeat_worker(payload: tuple[int, np.ndarray, np.ndarray]) -> tuple[int, dict]:
    split_i, tr, te = payload
    return split_i, _decode_one_repeat(tr, te)


def _worker_count(n_jobs: int, n_tasks: int) -> int:
    if n_jobs == 1 or n_tasks <= 1:
        return 1
    try:
        cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu = os.cpu_count() or 1
    if n_jobs < 0:
        return max(1, min(cpu, n_tasks))
    return max(1, min(n_jobs, cpu, n_tasks))


def _output_dir(model: str, run_seed: int | None) -> Path:
    if model == "nkt":
        return DATA_ROOT / "nkt"
    if run_seed is None:
        raise ValueError(f"{model} needs a run seed")
    return DATA_ROOT / model / f"seed_{run_seed:04d}"


def _component_path(model: str, name: str, run_seed: int | None) -> Path:
    return _output_dir(model, run_seed) / f"sliding_decode_{name}.npz"


def _stored_repeats(path: Path) -> int | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if "n_repeats" in data.files:
            return int(data["n_repeats"])
        if "theta1_accuracy" not in data.files:
            return None
        return int(np.asarray(data["theta1_accuracy"]).shape[0])


def _model_is_complete(model: str, run_seed: int | None, n_repeats: int) -> bool:
    counts = [_stored_repeats(_component_path(model, name, run_seed)) for name in COMPONENTS]
    return all(count == n_repeats for count in counts)


def _n_feature_bins(model: str, run_seed: int | None) -> int:
    folder = sliding_features_dir(model, dr_range=DR_RANGE, run_seed=run_seed)
    bins = sorted(folder.glob("bin_*.npz"))
    if not bins:
        raise FileNotFoundError(f"No sliding feature bins in {folder}")
    return len(bins)


def _load_sliding_population(
    model: str,
    run_seed: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_bins = _n_feature_bins(model, run_seed)
    rates = None
    times = None
    conditions = None
    for bi in range(n_bins):
        path = sliding_bin_features_path(model, bi, dr_range=DR_RANGE, run_seed=run_seed)
        stored = load_feature_npz(path)
        pop = np.asarray(stored["population"], dtype=np.float64)
        cond = np.asarray(stored["conditions"], dtype=int)
        if rates is None:
            rates = np.empty((n_bins, pop.shape[0], pop.shape[1]), dtype=np.float64)
            times = np.empty(n_bins, dtype=np.float64)
            conditions = cond
        elif not np.array_equal(cond, conditions):
            raise ValueError(f"{model} condition ids changed at bin {bi}")
        rates[bi] = pop
        times[bi] = float(stored["bin_time_s"])
    if rates is None or times is None or conditions is None:
        raise RuntimeError(f"No sliding bins loaded for {model}")
    return rates, times, conditions


def _save_component(
    model: str,
    name: str,
    repeat_scores: dict[str, np.ndarray],
    bin_time_s: np.ndarray,
    *,
    run_seed: int | None,
    n_trials: int,
    n_units: int,
    n_repeats: int,
    train_frac: float,
    seed: int,
    n_prep_bins: int,
) -> Path:
    path = _component_path(model, name, run_seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        bin_time_s=np.asarray(bin_time_s, dtype=np.float64),
        **{key: np.asarray(repeat_scores[key], dtype=np.float64) for key in SCORE_KEYS},
        component=np.asarray(name),
        model=np.asarray(model),
        dr_range=np.asarray(DR_RANGE),
        method=np.asarray("fixed_subspace"),
        n_trials=np.int64(n_trials),
        n_units=np.int64(n_units),
        n_repeats=np.int64(n_repeats),
        train_frac=np.float64(train_frac),
        seed=np.int64(seed),
        n_prep_bins=np.int64(n_prep_bins),
        prep_window_s=np.asarray(PREP_WINDOW_S, dtype=np.float64),
    )
    return path


def run_residual_decode(
    model: str,
    *,
    n_repeats: int = DEFAULT_REPEATS,
    train_frac: float = DECODE_TRAIN_FRAC,
    seed: int = DECODE_SEED,
    n_jobs: int = -1,
    force: bool = False,
    run_seed: int | None = DEFAULT_RUN_SEED,
) -> None:
    global _RATES, _PREP_INDEX, _X1, _X_FULL, _Y_THETA1, _Y_THETA21, _Y_JOINT
    feat_seed = None if model == "nkt" else run_seed
    if not force and _model_is_complete(model, feat_seed, n_repeats):
        print(f"[{model}] {n_repeats} repeats already saved. Pass --force to recompute.")
        return

    rates, times, conditions = _load_sliding_population(model, feat_seed)
    labels = labels_from_conditions(conditions)
    t1_rad, t21_rad = trial_theta_labels(conditions)
    prep = (times >= PREP_WINDOW_S[0]) & (times <= PREP_WINDOW_S[1])
    prep_index = np.flatnonzero(prep)
    if prep_index.size < 2:
        raise RuntimeError(f"{model}: need at least 2 prep bins, found {prep_index.size}")

    _RATES = rates
    _PREP_INDEX = prep_index
    _X1 = design_matrix_h1(t1_rad, t21_rad)
    _X_FULL = design_matrix_h1_h2(t1_rad, t21_rad)
    _Y_THETA1 = labels.y_theta1
    _Y_THETA21 = labels.y_theta21
    _Y_JOINT = labels.y_joint

    splits = stratified_holdout_splits(labels.y_joint, n_repeats, seed, train_frac=train_frac)
    workers = _worker_count(n_jobs, len(splits))
    seed_note = "" if feat_seed is None else f" seed {feat_seed}"
    print(
        f"[{model}{seed_note}] DR {DR_RANGE}: fixed subspace from {prep_index.size} prep bins "
        f"[{PREP_WINDOW_S[0]}, {PREP_WINDOW_S[1]}] s, "
        f"{rates.shape[0]} decode bins, {rates.shape[2]} units, "
        f"{n_repeats} repeats, jobs={workers}",
        flush=True,
    )

    results: list[dict | None] = [None] * n_repeats
    payloads = [(i, tr, te) for i, (tr, te) in enumerate(splits)]
    if workers == 1:
        for i, tr, te in payloads:
            results[i] = _decode_one_repeat(tr, te)
            _print_repeat_progress(model, i, n_repeats, results[i])
    else:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
            futures = [executor.submit(_repeat_worker, payload) for payload in payloads]
            n_done = 0
            for future in as_completed(futures):
                split_i, row = future.result()
                results[split_i] = row
                n_done += 1
                if n_done % 5 == 0 or n_done == n_repeats:
                    _print_repeat_progress(model, split_i, n_repeats, row, done=n_done)

    if any(row is None for row in results):
        raise RuntimeError(f"{model}: missing repeat result")
    rows = [row for row in results if row is not None]
    max_err = max(float(np.max(row["_proj_err"])) for row in rows)
    if max_err > _PROJ_ATOL:
        raise RuntimeError(f"{model}: H1 projection identity failed. max abs error={max_err}")
    print(f"[{model}] H1 projection max abs error={max_err:.3e}", flush=True)

    for name in COMPONENTS:
        repeat_scores = {
            key: np.stack([row[name][key] for row in rows], axis=0) for key in SCORE_KEYS
        }
        path = _save_component(
            model,
            name,
            repeat_scores,
            times,
            run_seed=feat_seed,
            n_trials=int(rates.shape[1]),
            n_units=int(rates.shape[2]),
            n_repeats=n_repeats,
            train_frac=train_frac,
            seed=seed,
            n_prep_bins=int(prep_index.size),
        )
        mean_t1 = float(np.nanmean(repeat_scores["theta1_accuracy"]))
        mean_t21 = float(np.nanmean(repeat_scores["theta21_accuracy"]))
        std_t1 = float(np.nanstd(repeat_scores["theta1_accuracy"].mean(axis=0)))
        print(
            f"Wrote {path}  mean θ1={mean_t1:.3f}  mean θ21={mean_t21:.3f}  "
            f"θ1 time-std={std_t1:.3f}",
            flush=True,
        )
    _RATES = None


def _print_repeat_progress(
    model: str,
    split_i: int,
    n_repeats: int,
    row: dict,
    *,
    done: int | None = None,
) -> None:
    y = np.asarray(row["h1"]["theta1_accuracy"], dtype=np.float64)
    prefix = f"{done}/{n_repeats} repeats" if done is not None else f"repeat {split_i + 1}/{n_repeats}"
    print(
        f"  [{model} {prefix}] H1 θ1 min={float(np.min(y)):.3f} max={float(np.max(y)):.3f}",
        flush=True,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fixed-subspace residual decode")
    parser.add_argument("--models", nargs="+", default=list(COMPARE_MODELS))
    parser.add_argument("--run-seed", type=int, default=DEFAULT_RUN_SEED)
    parser.add_argument("--jobs", type=int, default=-1, metavar="N")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = parser.parse_args()
    unknown = [model for model in args.models if model not in COMPARE_MODELS]
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")
    for model in args.models:
        run_residual_decode(
            model,
            n_repeats=args.repeats,
            n_jobs=args.jobs,
            force=args.force,
            run_seed=args.run_seed,
        )


if __name__ == "__main__":
    main()
