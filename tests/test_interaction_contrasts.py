"""Tests for model-free Wang-18 interaction contrasts."""

from __future__ import annotations

import numpy as np

from drnn.analysis.binding.interaction_subspace_dynamics import (
    build_wang18_contrast_pairs,
    contrast_energy_time,
    contrasts,
    interaction_subspace_from_contrasts,
    occupancy_time,
    static_interaction_fraction,
)
from drnn.analysis.binding.population_joint_ladder import angles_for_condition_ids, design
from drnn.constants import CONDITION_IDS
from drnn.data.dataloader import CONDITION_DF


def _wang_angles() -> tuple[np.ndarray, np.ndarray]:
    return angles_for_condition_ids(np.asarray(CONDITION_IDS, dtype=int))


def test_contrast_pairs_matching_theta21() -> None:
    pairs = build_wang18_contrast_pairs()
    assert len(pairs) == 6
    for p in pairs:
        t21_cw = int(CONDITION_DF.loc[p.cid_cw_a]["theta21"])
        t21_cc = int(CONDITION_DF.loc[p.cid_ccw_b]["theta21"])
        assert t21_cw == p.v_deg == t21_cc


def test_additive_linear_zero_contrast() -> None:
    t1, t21 = _wang_angles()
    rng = np.random.default_rng(0)
    D, _ = design(t1, t21, "H1")
    Y = D @ rng.normal(size=(D.shape[1], 30))
    C = contrasts(Y)
    assert float(np.max(np.abs(C))) < 1e-10


def test_curvature_only_near_zero_contrast() -> None:
    t1, t21 = _wang_angles()
    rng = np.random.default_rng(1)
    D, _ = design(t1, t21, "H2marg")
    Y = D @ rng.normal(size=(D.shape[1], 25))
    C = contrasts(Y)
    assert float(np.max(np.abs(C))) < 1e-9


def test_joint_population_nonzero_contrast() -> None:
    t1, t21 = _wang_angles()
    rng = np.random.default_rng(2)
    D, _ = design(t1, t21, "rel")
    coef = rng.normal(size=(D.shape[1], 40))
    coef[5:9, :] *= 3.0
    Y = D @ coef
    C = contrasts(Y)
    assert float(np.sum(C**2)) > 1e-3
    frac = static_interaction_fraction(Y)
    assert frac > 0.01
    U = interaction_subspace_from_contrasts(C, k=3)
    occ = occupancy_time(C, U)
    assert float(np.nanmax(occ)) > 0.1


def test_contrast_energy_positive_on_joint() -> None:
    t1, t21 = _wang_angles()
    rng = np.random.default_rng(3)
    D, _ = design(t1, t21, "rel")
    Y = D @ rng.normal(size=(D.shape[1], 20))
    C = contrasts(Y)
    e = contrast_energy_time(C)
    assert float(e.sum()) > 0
