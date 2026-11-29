"""NKT decode in the sequence-cue window (cue_on → cue_on + 400 ms).

``uv run python d_experiments/tests/run_nkt_cue_decode.py``

Uses MO-aligned NKT so the full cue display fits on the trial grid.
Decoding matches ``fig6_h2_exists`` (H2 readout + LDA):
  - Direct marginals: θ1, θ21 (and δ)
  - Combined: joint (θ1, θ21), marginals product, sequential θ1→θ21
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    ALL_CONDITION_IDS,
    CUE_DUR,
    DT,
    NKT_EVENT_18CONDITIONS_PATH,
    NKT_EVENT_19_36CONDITIONS_PATH,
    NKT_MO_TRIALS_19_36_PATH,
    NKT_MO_TRIALS_PATH,
    NKT_PATH,
    MO_PRE_S,
)
from drnn.data.generation import get_seqcue, load_NKT_18conditions
from drnn.data.rates import DR_CONDITION_IDS_7_36

EXPERIMENT_DIR = Path(__file__).resolve().parent
_FIG6_DIR = EXPERIMENT_DIR.parent / "fig6_h2_exists"
if str(_FIG6_DIR) not in sys.path:
    sys.path.insert(0, str(_FIG6_DIR))

from decode_synergy import DIRECT_KEYS, PAIR_KEYS, eval_decode_holdout  # noqa: E402

OUT_DIR = EXPERIMENT_DIR / "results"
N_REPEATS = 50
TRAIN_FRAC = 0.8
SEED = 0


def _load_mo_rates_and_events() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    rates_18, event_18 = load_NKT_18conditions(
        NKT_PATH,
        trials_path=NKT_MO_TRIALS_PATH,
        events_path=NKT_EVENT_18CONDITIONS_PATH,
        align="mo",
    )
    rates_36, event_36 = load_NKT_18conditions(
        NKT_PATH,
        trials_path=NKT_MO_TRIALS_19_36_PATH,
        events_path=NKT_EVENT_19_36CONDITIONS_PATH,
        align="mo",
    )
    rates = np.concatenate([rates_18, rates_36], axis=0)
    event = pd.concat([event_18, event_36], ignore_index=True)
    conditions = event["condition"].to_numpy(dtype=int)
    return rates, conditions, event


def _filter_wang_trials(
    rates: np.ndarray, conditions: np.ndarray, event: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    condition_ids = tuple(int(c) for c in ALL_CONDITION_IDS)
    conditions = np.asarray(conditions, dtype=int)
    rates = np.asarray(rates, dtype=float)
    keep = np.isin(conditions, condition_ids)
    return rates[keep], conditions[keep], event.loc[keep].reset_index(drop=True)


def nkt_cue_window_trial_features(
    rates: np.ndarray,
    conditions: np.ndarray,
    event: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial mean MO-aligned rates in [cue_on, cue_on + CUE_DUR] (100 Hz grid)."""
    from drnn.data.data_utils import softnorm

    rates, conditions, event = _filter_wang_trials(rates, conditions, event)
    if event.shape[0] != rates.shape[0]:
        raise ValueError("Event rows must match trial count.")

    target_fs = 1000.0 / float(DT)  # 100 Hz
    seqcue_on, seqcue_off = get_seqcue(
        event, fs=target_fs, window_pre=MO_PRE_S, anchor="move_onset"
    )
    n_trials, n_time, n_units = rates.shape
    cue_means = np.zeros((n_units, n_trials), dtype=np.float64)
    skipped = 0
    for ti in range(n_trials):
        start = max(0, int(seqcue_on[ti]))
        stop = min(n_time, int(seqcue_off[ti]))
        if stop <= start:
            skipped += 1
            continue
        # trials-first → neurons-first slice
        cue_means[:, ti] = rates[ti, start:stop, :].mean(axis=0)

    cue_means = softnorm(cue_means[:, :, np.newaxis]).squeeze(axis=2)

    dr_ids = set(DR_CONDITION_IDS_7_36)
    keep = np.isin(conditions, list(dr_ids))
    features = cue_means[:, keep].T
    cond_out = conditions[keep]
    if skipped:
        print(f"Warning: {skipped}/{n_trials} trials had empty cue window on MO grid.")
    return features, cond_out


def _summarize(scores: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(np.nanmean(v)) for k, v in scores.items()}


def main() -> None:
    rates, conditions, event = _load_mo_rates_and_events()
    features, conditions = nkt_cue_window_trial_features(rates, conditions, event)
    active_mask = features.mean(axis=0) > float(ACTIVE_MEAN_RATE_MIN)
    print(
        f"NKT sequence-cue window (cue_on → +{1000 * CUE_DUR:.0f} ms) | "
        f"trials={features.shape[0]} units={features.shape[1]} "
        f"active={int(active_mask.sum())}/{active_mask.size}"
    )

    scores = eval_decode_holdout(
        features[:, active_mask],
        conditions,
        n_repeats=N_REPEATS,
        train_frac=TRAIN_FRAC,
        seed=SEED,
    )
    direct = {key: scores[key] for key in DIRECT_KEYS}
    pair = {key: scores[key] for key in PAIR_KEYS}

    direct_mean = _summarize(direct)
    pair_mean = _summarize(pair)
    print("Direct (marginal readouts on H2 plane):")
    for k in DIRECT_KEYS:
        print(f"  {k}: {direct_mean[k]:.3f}")
    print("Combined condition decoding:")
    for k in PAIR_KEYS:
        print(f"  {k}: {pair_mean[k]:.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_DIR / "nkt_cue_window_decode_scores.npz",
        **direct,
        **pair,
        window_label=np.asarray("cue_on_to_cue_on_plus_400ms_mo_aligned"),
        cue_dur_s=np.float64(CUE_DUR),
        n_repeats=np.int64(N_REPEATS),
        train_frac=np.float64(TRAIN_FRAC),
    )
    summary = {
        "window": {
            "grid": "move_onset_aligned_mo",
            "t0": "cue_on",
            "t1": "cue_on + CUE_DUR",
        },
        "cue_dur_s": CUE_DUR,
        "n_trials": int(features.shape[0]),
        "n_units_active": int(active_mask.sum()),
        "direct_mean_kappa": direct_mean,
        "pair_mean_kappa": pair_mean,
    }
    (OUT_DIR / "nkt_cue_window_decode_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT_DIR / 'nkt_cue_window_decode_summary.json'}")


if __name__ == "__main__":
    main()
