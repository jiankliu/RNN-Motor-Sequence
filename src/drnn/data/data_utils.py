"""NPZ I/O, rate normalization, aligned time grids, and NKT alignment helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from drnn.constants import (
    DT,
    GO_COMPARE_POST_S,
    GO_COMPARE_PRE_S,
    MO_POST_S,
    MO_PRE_S,
    RNN_PRE_S,
    NKT_EVENT_18CONDITIONS_PATH,
    NKT_GO_TRIALS_PATH,
    NKT_MO_TRIALS_PATH,
    TUNING_EXEC_WIN_S,
    TUNING_PREP_WIN_S,
)

SOFTNORM_EPS = 5.0

TuningPeriod = Literal["prep", "execution"]
NktAlign = Literal["mo", "go"]

########################################################
# I/O
########################################################


def save_npz(path: Path | str, **arrays: Any) -> Path:
    """Save arrays to an ``.npz`` file (creates parent dirs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{key: np.asarray(value) for key, value in arrays.items()})
    print(f"Saved: {path.resolve()}")
    return path


def load_npz(path: Path | str) -> dict[str, np.ndarray]:
    """Load all arrays from an ``.npz`` file."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


########################################################
# Sample timing
########################################################


def ms_to_samples(ms: float, dt_s: float) -> int:
    """Convert duration in ms to sample count given timestep ``dt_s`` (seconds)."""
    return max(1, int(round(float(ms) / 1000.0 / float(dt_s))))


def samples_to_ms(samples: int, dt_s: float) -> float:
    """Convert sample count to duration in ms given timestep ``dt_s`` (seconds)."""
    return float(samples) * 1000.0 * float(dt_s)


########################################################
# Rate transforms
########################################################


def softnorm(data: np.ndarray, *, eps: float = SOFTNORM_EPS) -> np.ndarray:
    """Per-unit min-max normalization (Double_Reach/tools/softnorm.m).

    Later Churchland papers state the factor explicitly as range + 5 spikes/s.
    Expects ``data`` with units on axis 0, e.g. ``(n_units, ...)``.
    """
    n_units = data.shape[0]
    flat = data.reshape(n_units, -1)
    flat_boosted = flat * 1000
    scale = (flat_boosted.max(axis=1) - flat_boosted.min(axis=1)) + eps
    return (flat_boosted / scale[:, None]).reshape(data.shape)


def softnorm_trials(
    rates: np.ndarray,
    *,
    soft_normalize: float = SOFTNORM_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Churchland-style soft-normalize trials-first rates ``(trials, time, neurons)``.

    Divides by per-neuron firing-rate range over flattened trial×time (+ ``soft_normalize``).
    Returns ``(normed, fr_range)``.
    """
    flat = rates.reshape(-1, rates.shape[-1])
    fr_range = flat.max(axis=0) - flat.min(axis=0)
    return rates / (fr_range + soft_normalize), fr_range


def softnorm_per_trial(
    rates: np.ndarray,
    *,
    soft_normalize: float = SOFTNORM_EPS,
) -> np.ndarray:
    """Soft-normalize ``(trials, time, neurons)`` per trial and unit over time.

    Unlike :func:`softnorm_trials`, each trial uses its own per-neuron range.
    """
    r = np.asarray(rates, dtype=np.float64)
    fr_range = r.max(axis=1) - r.min(axis=1)
    return r / (fr_range[:, None, :] + soft_normalize)


def subtract_cc_mean(
    rates: np.ndarray,
    conditions: np.ndarray,
    cond_ids: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtract cross-condition mean at each time from every trial.

    If ``cond_ids`` is None, use all unique condition labels present in ``conditions``.
    Returns ``(centered, cc_mean, used_cond_ids)``.
    """
    if cond_ids is None:
        ids: Sequence[int] = tuple(int(c) for c in sorted(np.unique(conditions)))
    else:
        ids = cond_ids

    avgs = []
    used = []
    for cid in ids:
        mask = conditions == cid
        if not np.any(mask):
            continue
        avgs.append(rates[mask].mean(axis=0))
        used.append(int(cid))
    if not avgs:
        raise ValueError("No conditions available for CC-mean subtraction")

    cond_avg = np.stack(avgs, axis=0)
    cc_mean = cond_avg.mean(axis=0)
    centered = rates - cc_mean[None, :, :]
    return centered, cc_mean, np.asarray(used, dtype=int)


########################################################
# Aligned time grids
########################################################


def anchor_bin_index_from_pre(window_pre_s: float, dt_s: float = DT) -> int:
    """Anchor (t=0) bin index for a grid with ``window_pre_s`` before the anchor."""
    return int(round(window_pre_s / dt_s))


def mo_bin_index(dt_s: float = DT) -> int:
    """Move-onset bin index for MO-aligned arrays sampled at ``1/dt_s`` Hz."""
    return anchor_bin_index_from_pre(MO_PRE_S, dt_s)


def relative_time_axis(
    n_time: int,
    *,
    window_pre_s: float,
    dt_s: float = DT,
) -> np.ndarray:
    """Time axis (s) relative to the alignment anchor for length ``n_time``."""
    pre = anchor_bin_index_from_pre(window_pre_s, dt_s)
    return (np.arange(n_time) - pre) * dt_s


def continuous_anchor_time_axis(n_time: int, window_pre: float, dt: float) -> np.ndarray:
    """Time axis (s) using continuous ``window_pre`` (not bin-rounded).

    RNN caches can use ``window_pre`` that does not match a bin-rounded grid; use
    :func:`relative_time_axis` for MO/go-aligned NKT grids instead.
    """
    return np.arange(n_time) * dt - window_pre


def rollout_bundle_time_axis(rates) -> np.ndarray:
    """Time axis (s) for cue-on rollout :class:`~drnn.data.rates.Rates` (bin-rounded pre)."""
    n_time = int(rates.binned_trials.shape[2])
    window_pre = float(
        rates.rollout_window_pre if rates.rollout_window_pre is not None else RNN_PRE_S
    )
    dt_s = 1.0 / float(rates.sample_hz)
    return relative_time_axis(n_time, window_pre_s=window_pre, dt_s=dt_s)


def tuning_window_bins(
    win_s: tuple[float, float],
    *,
    dt_s: float = DT,
    window_pre_s: float = MO_PRE_S,
) -> tuple[int, int]:
    """Bin index range ``[start, end)`` for a time window (seconds) relative to anchor."""
    anchor = anchor_bin_index_from_pre(window_pre_s, dt_s)
    return anchor + int(round(win_s[0] / dt_s)), anchor + int(round(win_s[1] / dt_s))


def mo_relative_bin_slice(
    t0_s: float,
    t1_s: float,
    *,
    dt_s: float = DT,
    window_pre_s: float = MO_PRE_S,
) -> tuple[int, int]:
    """Return ``[start, end)`` bin indices for an anchor-relative window in seconds."""
    return tuning_window_bins((t0_s, t1_s), dt_s=dt_s, window_pre_s=window_pre_s)


def mo_relative_time_axis(
    n_time: int,
    *,
    dt_s: float = DT,
    mo_pre_s: float = MO_PRE_S,
) -> np.ndarray:
    """Time axis in seconds relative to the alignment anchor."""
    return relative_time_axis(n_time, window_pre_s=mo_pre_s, dt_s=dt_s)


def tuning_window_for_period(
    period: TuningPeriod,
    *,
    dt_s: float = DT,
    window_pre_s: float = MO_PRE_S,
) -> tuple[int, int]:
    win_s = TUNING_PREP_WIN_S if period == "prep" else TUNING_EXEC_WIN_S
    return tuning_window_bins(win_s, dt_s=dt_s, window_pre_s=window_pre_s)


########################################################
# NKT alignment
########################################################


def nkt_trials_path(align: NktAlign = "mo") -> Path:
    """Path to go- or MO-aligned NKT trial NPZ under ``a_data/``."""
    if align == "mo":
        return NKT_MO_TRIALS_PATH
    if align == "go":
        return NKT_GO_TRIALS_PATH
    raise ValueError(f"Unknown NKT align {align!r}; expected 'mo' or 'go'")


def nkt_events_path() -> Path:
    """Shared NKT event table (absolute times; same for mo/go slices)."""
    return NKT_EVENT_18CONDITIONS_PATH


def window_for_nkt_align(align: NktAlign = "mo") -> tuple[float, float]:
    """Return ``(window_pre_s, window_post_s)`` for an NKT alignment."""
    if align == "mo":
        return MO_PRE_S, MO_POST_S
    if align == "go":
        return GO_COMPARE_PRE_S, GO_COMPARE_POST_S
    raise ValueError(f"Unknown NKT align {align!r}; expected 'mo' or 'go'")


def anchor_bin_index(align: NktAlign = "mo", *, dt_s: float = DT) -> int:
    """Sample index of t=0 (MO or go) on that NKT grid."""
    pre, _ = window_for_nkt_align(align)
    return anchor_bin_index_from_pre(pre, dt_s)
