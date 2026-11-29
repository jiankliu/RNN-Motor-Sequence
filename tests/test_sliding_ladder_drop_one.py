"""Tests for sliding drop-one ladder blocks."""

from __future__ import annotations

import numpy as np

from drnn.analysis.binding.population_joint_ladder import (
    LADDER_BLOCKS,
    angles_for_condition_ids,
    design,
    drop_one_block_contributions,
    drop_one_shares,
    ladder_block_column_indices,
)
from drnn.constants import CONDITION_IDS


def _wang_angles() -> tuple[np.ndarray, np.ndarray]:
    return angles_for_condition_ids(np.asarray(CONDITION_IDS, dtype=int))


def test_block_indices_cover_rel_design() -> None:
    t1, t21 = _wang_angles()
    _, names = design(t1, t21, "rel")
    blocks = ladder_block_column_indices(names)
    used = sorted(i for b in LADDER_BLOCKS for i in blocks[b])
    base = [i for i, n in enumerate(names) if n.startswith("base")]
    assert used == [i for i in range(len(names)) if i not in base]


def test_additive_simulation_reach_dominates() -> None:
    t1, t21 = _wang_angles()
    rng = np.random.default_rng(0)
    D, _ = design(t1, t21, "H1")
    Y = D @ rng.normal(size=(D.shape[1], 40)) + rng.normal(scale=0.05, size=(18, 40))
    d = drop_one_block_contributions(Y, t1, t21)
    sh = drop_one_shares(d)
    assert sh["combination"] < sh["reach1"] + sh["reach2"]


def test_joint_terms_raise_combination_share() -> None:
    t1, t21 = _wang_angles()
    rng = np.random.default_rng(2)
    D_add, _ = design(t1, t21, "H1")
    D_joint, _ = design(t1, t21, "rel")
    Y_add = D_add @ rng.normal(size=(D_add.shape[1], 20))
    Y_joint = D_joint @ rng.normal(size=(D_joint.shape[1], 20))
    sh_add = drop_one_shares(drop_one_block_contributions(Y_add, t1, t21))
    sh_joint = drop_one_shares(drop_one_block_contributions(Y_joint, t1, t21))
    assert sh_joint["combination"] > sh_add["combination"]


def test_shares_sum_to_100_when_signal_present() -> None:
    t1, t21 = _wang_angles()
    rng = np.random.default_rng(1)
    D, _ = design(t1, t21, "rel")
    Y = D @ rng.normal(size=(D.shape[1], 30))
    d = drop_one_block_contributions(Y, t1, t21)
    sh = drop_one_shares(d)
    assert abs(sum(sh.values()) - 100.0) < 1.0
