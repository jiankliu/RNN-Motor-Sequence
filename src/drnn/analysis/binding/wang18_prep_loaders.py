"""Load Wang 18-condition prep activity from NKT or RNN rollouts."""

from __future__ import annotations

from typing import Literal

import numpy as np

from drnn.constants import (
    CONDITION_IDS,
    DR_CONDITION_IDS,
    GO_COMPARE_POST_S,
    GO_COMPARE_PRE_S,
    MO_POST_S,
    MO_PRE_S,
    rnn_rollout_checkpoint_path,
    seed_run_dir,
)
from drnn.data.rates import Rates


def load_wang18_trial_prep_nkt(
    *,
    window_s: tuple[float, float] = (-0.4, 0.0),
) -> Rates:
    """Go-aligned prep trials for Wang conditions 1–18 (NKT)."""
    base = Rates.from_nkt(
        dr_range="7-18",
        align="go",
        condition_ids=CONDITION_IDS,
        dr_condition_ids=DR_CONDITION_IDS,
    )
    return base.prep_window(window_s=window_s)


def load_wang18_trial_prep_rollout(
    tag: str,
    *,
    seed: int | None = None,
    checkpoint: Literal["mse", "cca"] = "mse",
    window_s: tuple[float, float] = (-0.4, 0.0),
    align: Literal["go", "mo"] = "go",
    bin_width_ms: float = 200.0,
    bin_step_ms: float = 20.0,
) -> Rates:
    """Wang 1–18 trials from an RNN rollout (go- or MO-aligned)."""
    del bin_width_ms, bin_step_ms
    run_dir = seed_run_dir(tag, seed) if seed is not None else None
    rollout_path = (
        rnn_rollout_checkpoint_path(tag, checkpoint=checkpoint, run_dir=run_dir)
        if run_dir is not None
        else None
    )
    base = Rates.from_rollout(
        tag,
        checkpoint=checkpoint,
        rollout_path=rollout_path,
        align=align,
        condition_ids=CONDITION_IDS,
        dr_condition_ids=DR_CONDITION_IDS,
    )
    return base.prep_window(window_s=window_s)


def load_wang18_sliding_prep_nkt(
    *,
    align: Literal["go", "mo"] = "go",
    window_s: tuple[float, float] | None = None,
    bin_width_ms: float = 100.0,
    bin_step_ms: float = 20.0,
) -> Rates:
    """Sliding-window Wang 18 NKT trials."""
    if window_s is None:
        window_s = (
            (-GO_COMPARE_PRE_S, GO_COMPARE_POST_S)
            if align == "go"
            else (-MO_PRE_S, MO_POST_S)
        )
    base = Rates.from_nkt(
        dr_range="7-18",
        align=align,
        condition_ids=CONDITION_IDS,
        dr_condition_ids=DR_CONDITION_IDS,
    )
    return base.get_sliding_window(
        window_ms=bin_width_ms,
        step_ms=bin_step_ms,
        window_s=window_s,
    )


def load_wang18_sliding_prep_rollout(
    tag: str,
    seed: int,
    *,
    checkpoint: Literal["mse", "cca"] = "mse",
    align: Literal["go", "mo"] = "go",
    window_s: tuple[float, float] | None = None,
    bin_width_ms: float = 100.0,
    bin_step_ms: float = 20.0,
) -> Rates:
    """Sliding-window Wang 18 RNN rollout trials."""
    if window_s is None:
        window_s = (
            (-GO_COMPARE_PRE_S, GO_COMPARE_POST_S)
            if align == "go"
            else (-MO_PRE_S, MO_POST_S)
        )
    run_dir = seed_run_dir(tag, seed)
    rollout_path = rnn_rollout_checkpoint_path(tag, checkpoint=checkpoint, run_dir=run_dir)
    base = Rates.from_rollout(
        tag,
        checkpoint=checkpoint,
        rollout_path=rollout_path,
        align=align,
        condition_ids=CONDITION_IDS,
        dr_condition_ids=DR_CONDITION_IDS,
    )
    return base.get_sliding_window(
        window_ms=bin_width_ms,
        step_ms=bin_step_ms,
        window_s=window_s,
    )


def _trial_mean_rates(trial_prep: Rates) -> np.ndarray:
    """Per-trial mean prep rate, shape ``(n_trials, n_units)``."""
    binned = np.asarray(trial_prep.binned_trials, dtype=np.float64)
    return binned.mean(axis=2).T


def wang18_condition_means(trial_prep: Rates) -> tuple[np.ndarray, np.ndarray]:
    """Condition-mean population states, shape ``(18, n_units)`` and ``cond_ids``."""
    y = _trial_mean_rates(trial_prep)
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
