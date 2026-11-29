"""Prep-window H2 decode: synergy list (marginals, sequential, joint) plus direct θ1/θ21/δ."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from drnn.data.rates import Rates
from drnn.constants import DR_CONDITION_IDS, PREP_WINDOW_S

_FIG6_H2_EXISTS_DIR = Path(__file__).resolve().parents[1] / "fig6_h2_exists"
if str(_FIG6_H2_EXISTS_DIR) not in sys.path:
    sys.path.insert(0, str(_FIG6_H2_EXISTS_DIR))
from decode_synergy import (
    DELTA_N_CLASSES,
    DIRECT_KEYS,
    JOINT_N_CLASSES,
    PAIR_KEYS,
    THETA_N_CLASSES,
    eval_decode_holdout,
    kappa_from_balanced_accuracy,
)  # noqa: E402

KAPPA_KEYS: tuple[str, ...] = (
    "marginals_kappa",
    "sequential_kappa",
    "joint_kappa",
    "direct_theta1_kappa",
    "direct_theta21_kappa",
    "direct_delta_kappa",
)

DECODE_METRICS: tuple[tuple[str, str, str], ...] = tuple(
    (key, f"delta_{key}", label)
    for key, label in (
        ("marginals_kappa", "Δ marginals θ1×θ21 κ"),
        ("sequential_kappa", "Δ seq θ1→θ21 κ"),
        ("joint_kappa", "Δ joint (θ1, θ21) κ"),
        ("direct_theta1_kappa", "Δ direct θ1 κ"),
        ("direct_theta21_kappa", "Δ direct θ21 κ"),
        ("direct_delta_kappa", "Δ direct δ κ"),
    )
)


def prep_features(rollout_path: Path, dataset_tag: str) -> tuple[np.ndarray, np.ndarray]:
    base = Rates.from_rollout(
        dataset_tag,
        rollout_path=rollout_path,
        dr_condition_ids=DR_CONDITION_IDS,
    )
    trial_prep = base.prep_window(window_s=PREP_WINDOW_S)
    binned = np.asarray(trial_prep.binned_trials, dtype=np.float64)
    cond = np.asarray(trial_prep.trial_conditions, dtype=int)
    dr_ids = set(int(c) for c in DR_CONDITION_IDS)
    keep = np.isin(cond, list(dr_ids))
    features = binned[:, keep].mean(axis=2).T
    return features, cond[keep]


def compute_decode_kappas(
    features: np.ndarray,
    conditions: np.ndarray,
    *,
    seed: int = 0,
) -> dict[str, float]:
    """Holdout-repeat κ: marginals, sequential, joint, and direct θ1/θ21/δ."""
    scores = eval_decode_holdout(features, conditions, seed=seed)
    direct = {key: scores[key] for key in DIRECT_KEYS}
    pair = {key: scores[key] for key in PAIR_KEYS}
    return {
        "marginals_kappa": float(
            np.nanmean(
                kappa_from_balanced_accuracy(
                    pair["marginals_accuracy"], n_classes=JOINT_N_CLASSES
                )
            )
        ),
        "sequential_kappa": float(
            np.nanmean(
                kappa_from_balanced_accuracy(
                    pair["sequential_theta1_accuracy"], n_classes=JOINT_N_CLASSES
                )
            )
        ),
        "joint_kappa": float(
            np.nanmean(
                kappa_from_balanced_accuracy(pair["joint_accuracy"], n_classes=JOINT_N_CLASSES)
            )
        ),
        "direct_theta1_kappa": float(
            np.nanmean(
                kappa_from_balanced_accuracy(
                    direct["theta1_accuracy"], n_classes=THETA_N_CLASSES
                )
            )
        ),
        "direct_theta21_kappa": float(
            np.nanmean(
                kappa_from_balanced_accuracy(
                    direct["theta21_accuracy"], n_classes=THETA_N_CLASSES
                )
            )
        ),
        "direct_delta_kappa": float(
            np.nanmean(
                kappa_from_balanced_accuracy(
                    direct["delta_accuracy"], n_classes=DELTA_N_CLASSES
                )
            )
        ),
    }


def delta_kappas(
    scores: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    """Positive delta = decode got worse after perturbation."""
    return {
        f"delta_{key}": float(baseline[key]) - float(scores[key])
        for key in KAPPA_KEYS
        if key in baseline and key in scores
    }


def decode_condition_fields(
    scores: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float | dict[str, float]]:
    return {
        "kappa": scores,
        "baseline_kappa": baseline,
        **delta_kappas(scores, baseline),
    }
