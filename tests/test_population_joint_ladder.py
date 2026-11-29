"""Tests for population joint ladder (Wang 18)."""

from __future__ import annotations

import numpy as np

from drnn.analysis.binding.population_joint_ladder import (
    angles_for_condition_ids,
    delta_r2,
    noise_bootstrap_test,
    rank_report,
    run,
)
from drnn.constants import CONDITION_IDS
from drnn.data.dataloader import CONDITION_DF


def _wang18_demo_angles() -> tuple[np.ndarray, np.ndarray]:
    cond_ids = np.asarray(CONDITION_IDS, dtype=int)
    return angles_for_condition_ids(cond_ids)


def _make_demo_trials(
    rng: np.random.Generator,
    *,
    n_units: int = 80,
    n_trials: int = 40,
    sd: float = 0.15,
    nonlinear: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dirs = np.arange(0, 360, 60.0)
    theta1 = np.concatenate([dirs, dirs, dirs])
    theta21 = np.concatenate([np.full(6, np.nan), (dirs + 150) % 360, (dirs - 150) % 360])
    t1, t21 = np.deg2rad(theta1), np.deg2rad(np.nan_to_num(theta21))
    dr = (~np.isnan(theta21)).astype(float)
    Z = np.column_stack([np.cos(t1), np.sin(t1), dr * np.cos(t21), dr * np.sin(t21), 1 - dr])
    X = Z @ rng.normal(size=(5, n_units)) + rng.normal(0, 0.5, n_units)
    f = lambda x: np.where(x > 0, np.tanh(x), 0.0)
    M = f(X) if nonlinear else 0.3 * X
    trials = M[None] + rng.normal(0, sd, (n_trials,) + M.shape)
    return theta1, theta21, trials, M


def test_angles_sr_nan_dr_theta21_from_map() -> None:
    cond_ids = np.asarray(CONDITION_IDS, dtype=int)
    t1, t21 = angles_for_condition_ids(cond_ids)
    assert t1.shape == (18,)
    assert t21.shape == (18,)
    for cid, a1, a21 in zip(cond_ids, t1, t21):
        row = CONDITION_DF.loc[int(cid)]
        assert int(a1) == int(row["theta1"])
        if bool(row["dr"]):
            assert int(a21) == int(row["theta21"])
        else:
            assert np.isnan(a21)


def test_rank_report_wang18() -> None:
    theta1, theta21 = _wang18_demo_angles()
    ranks = rank_report(theta1, theta21)
    assert ranks["residual_df"] >= 0
    assert sum(ranks[lev] for lev in ("base", "H1", "H2marg", "sum", "rel")) + ranks["residual_df"] == 18


def test_negative_control_linear_additive() -> None:
    rng = np.random.default_rng(0)
    theta1, theta21, trials, _ = _make_demo_trials(rng, nonlinear=False)
    Y = trials.mean(0)
    res = run(Y, theta1, theta21, trials=trials, n_perm=200)
    joint_dr2 = delta_r2(Y, theta1, theta21, "H2marg", "rel")
    assert joint_dr2 < 0.15
    _, p = res["noise_joint"]
    assert p > 0.05


def test_nonlinear_joint_more_than_linear() -> None:
    rng = np.random.default_rng(1)
    theta1, theta21, trials, _ = _make_demo_trials(rng, nonlinear=True)
    res = run(trials.mean(0), theta1, theta21, trials=trials, n_perm=200)
    assert res["dR2"]["base->H1"] > 0.1


def test_noise_bootstrap_fpr_on_linear() -> None:
    rng = np.random.default_rng(2)
    theta1, theta21, trials, _ = _make_demo_trials(rng, nonlinear=False)
    ps = [
        noise_bootstrap_test(trials, theta1, theta21, "H2marg", "rel", n_boot=150, seed=s)[1]
        for s in range(20)
    ]
    assert np.mean(np.array(ps) < 0.05) < 0.4
