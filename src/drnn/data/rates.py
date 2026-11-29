"""Trial population firing rates for analysis.

:class:`Rates` holds NKT data, RNN rollout checkpoints (cue-on grid), and derived
representations (aligned, sliding bins, prep window).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    ALL_CONDITION_IDS,
    CONDITION_IDS,
    DR_CONDITION_IDS,
    DT,
    GO_COMPARE_POST_S,
    GO_COMPARE_PRE_S,
    MO_PRE_S,
    NKT_DIR,
    OUTPUTS_DIR,
    PREP_WINDOW_S,
    RolloutCheckpoint,
    SR_CONDITION_IDS,
    run_analysis_dir,
    seed_run_dir,
)

from .data_utils import load_npz, ms_to_samples, relative_time_axis, save_npz
from .rnn_dataset import build_trial_dataset_for_tag

DR_CONDITION_IDS_7_36: tuple[int, ...] = tuple(range(7, 37))
PREP_BIN_WIDTH_MS = 200.0
PREP_BIN_STEP_MS = 20.0
SOFTNORM_EPS = 5.0

NktAlign = Literal["go", "mo"]
DrRange = Literal["7-18", "7-36"]
ReachKind = Literal["single", "double"]
RatesSourceTag = Literal["nkt", "cue", "cue_ei", "pca", "pca_ei"]

_SHORT_TAG_TO_RNN: dict[RatesSourceTag, str] = {
    "cue": "velocity_cue_short_until_go",
    "cue_ei": "velocity_cue_ei_short_until_go",
    "pca": "velocity_pca_short_until_go",
    "pca_ei": "velocity_pca_ei_short_until_go",
}

__all__ = [
    "DR_CONDITION_IDS_7_36",
    "DrRange",
    "PREP_BIN_STEP_MS",
    "PREP_BIN_WIDTH_MS",
    "Rates",
    "RatesSourceTag",
]

_REQUIRED_ROLLOUT_KEYS = ("predictions", "rates", "x", "conditions", "train_idx", "val_idx")
_ACTIVE_UNITS_RULE = "mo_raw_mean"


def active_units_npz_path(
    tag: RatesSourceTag,
    seed: int | None,
    checkpoint: RolloutCheckpoint,
) -> Path:
    """Stored MO raw-rate silent mask.

    RNNs: ``c_outputs/{model}/seed_XXXX/analysis/active_units_{checkpoint}.npz``.
    Recorded neurons have no seed: ``c_outputs/nkt/analysis/active_units.npz``.
    """
    if tag == "nkt":
        return run_analysis_dir("nkt") / "active_units.npz"
    if seed is None:
        raise ValueError(f"seed is required to store the active-unit mask for {tag}")
    long_tag = _SHORT_TAG_TO_RNN[tag]
    return seed_run_dir(long_tag, seed) / "analysis" / f"active_units_{checkpoint}.npz"


class Rates:
    """Population firing rates from NKT or an RNN rollout (100 Hz, go/MO-aligned).

    ``Rates(tag, seed, align=..., dr_range=...)`` loads ``condition_map.csv`` (all rows)
    plus trials for that source.
    """

    def __init__(
        self,
        tag: RatesSourceTag,
        seed: int | None = None,
        align: NktAlign = "go",
        dr_range: DrRange = "7-18",
        checkpoint: RolloutCheckpoint = "mse",
        softnorm: bool = True,
        non_silent: bool = True,
    ) -> None:
        from drnn.data.dataloader import load_condition_map

        self.condition_map = load_condition_map()
        self.source_tag = tag
        self.seed = seed
        self.align = align
        self.dr_range = dr_range
        self.checkpoint = checkpoint
        self.soft_normed = False
        self.silent_dropped = False
        self._rates_are_full = False
        self.active_mask: np.ndarray | None = None

        if tag == "nkt":
            self.from_nkt(dr_range=dr_range, align=align)
        elif tag in _SHORT_TAG_TO_RNN:
            if seed is None:
                raise ValueError(f"seed is required for tag {tag!r}")
            self.from_rnn(
                _SHORT_TAG_TO_RNN[tag],
                checkpoint=checkpoint,
                dr_range=dr_range,
                seed=seed,
                align=align,
            )
        else:
            raise ValueError(
                f"Unknown tag {tag!r}; use nkt, cue, cue_ei, pca, or pca_ei"
            )

        if non_silent:
            self.rates = self.non_silent(self.rates)
        if softnorm:
            self.rates = self.softnorm(self.rates)
            self.soft_normed = True

    ### ---------------------- Loading functions ---------------------- ###

    def _align_cue_on(
        self,
        rates: np.ndarray,
        go_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cue-on rollout rates → NKT go/MO window; returns ``(rates, go_index_in_window)``."""
        from drnn.constants import BEH_PATH, MO_POST_S
        from drnn.data.generation import load_event

        view = self.align
        dt = DT
        rates = np.asarray(rates, dtype=np.float64)
        go_idx = np.asarray(go_indices, dtype=int)
        n_trials = int(rates.shape[0])
        train_len = int(rates.shape[1])

        events = load_event(BEH_PATH)
        if len(events) != n_trials:
            raise ValueError(
                f"events ({len(events)}) and rollout trials ({n_trials}) are misaligned"
            )

        if view == "go":
            n_pre = int(round(GO_COMPARE_PRE_S / dt))
            n_post = int(round(GO_COMPARE_POST_S / dt))
            centers = go_idx
        elif view == "mo":
            n_pre = int(round(MO_PRE_S / dt))
            n_post = int(round(MO_POST_S / dt))
            rt = events["move_onset"].to_numpy(dtype=np.float64) - events["go"].to_numpy(
                dtype=np.float64
            )
            centers = go_idx + np.round(rt / dt).astype(int)
        else:
            raise ValueError(f"Unknown align {view!r}; expected 'go' or 'mo'")

        n_out = n_pre + n_post
        starts = centers - n_pre
        n_pad_left = int(np.sum(starts < 0))
        n_pad_right = int(np.sum(starts + n_out > train_len))
        if n_pad_left or n_pad_right:
            print(
                f"view={view!r}: edge-pad {n_pad_left} trials (before t=0) "
                f"and {n_pad_right} trials (after train end, T={train_len})"
            )

        out = np.empty((n_trials, n_out) + rates.shape[2:], dtype=rates.dtype)
        for i in range(n_trials):
            first = rates[i, 0]
            last = rates[i, train_len - 1]
            start = int(starts[i])
            for j in range(n_out):
                ti = start + j
                if ti < 0:
                    out[i, j] = first
                elif ti >= train_len:
                    out[i, j] = last
                else:
                    out[i, j] = rates[i, ti]

        if view == "go":
            go_in_window = np.full(n_trials, n_pre, dtype=np.int32)
        else:
            go_in_window = (centers - starts).astype(np.int32)
        return out, go_in_window

    def from_nkt(
        self,
        dr_range: DrRange = "7-36",
        align: NktAlign = "go",
    ) -> None:
        """Load cached 100 Hz NKT trials (``nkt_trials_*`` NPZ)."""
        NKT_EVENT_18CONDITIONS_PATH = NKT_DIR / "nkt_event_18conditions.csv"
        NKT_MO_TRIALS_PATH = NKT_DIR / "nkt_trials_18conditions_mo.npz"
        NKT_GO_TRIALS_PATH = NKT_DIR / "nkt_trials_18conditions_go.npz"
        NKT_EVENT_19_36CONDITIONS_PATH = NKT_DIR / "nkt_event_19_36conditions.csv"
        NKT_MO_TRIALS_19_36_PATH = NKT_DIR / "nkt_trials_19_36conditions_mo.npz"
        NKT_GO_TRIALS_19_36_PATH = NKT_DIR / "nkt_trials_19_36conditions_go.npz"

        if dr_range == "7-18":
            self.condition_ids = tuple(int(c) for c in CONDITION_IDS)
            self.dr_cond_ids = tuple(int(c) for c in DR_CONDITION_IDS)
            event = pd.read_csv(NKT_EVENT_18CONDITIONS_PATH)
            self.trial_conditions = event["condition"].to_numpy(dtype=int)
            trials_path = NKT_MO_TRIALS_PATH if align == "mo" else NKT_GO_TRIALS_PATH
            self.rates = np.load(trials_path)["nkt"]
        elif dr_range == "7-36":
            self.condition_ids = tuple(int(c) for c in ALL_CONDITION_IDS)
            self.dr_cond_ids = DR_CONDITION_IDS_7_36
            event = pd.read_csv(NKT_EVENT_19_36CONDITIONS_PATH)
            self.trial_conditions = event["condition"].to_numpy(dtype=int)
            trials_path = (
                NKT_GO_TRIALS_19_36_PATH
                if align == "go"
                else NKT_MO_TRIALS_19_36_PATH
            )
            self.rates = np.load(trials_path)["nkt"]
        else:
            raise ValueError(f"Unknown dr_range {dr_range!r}; expected '7-18' or '7-36'")

        pre = GO_COMPARE_PRE_S if align == "go" else MO_PRE_S
        self.time_axis = relative_time_axis(
            self.rates.shape[1], window_pre_s=pre, dt_s=DT
        )
        self._rates_are_full = True

    def from_rnn(
        self,
        tag: str,
        *,
        checkpoint: RolloutCheckpoint = "mse",
        dr_range: DrRange = "7-36",
        seed: int | None = None,
        align: NktAlign = "go",
    ) -> None:
        if seed is None:
            raise ValueError("seed is required for from_rnn")

        if dr_range == "7-18":
            self.condition_ids = tuple(int(c) for c in CONDITION_IDS)
            self.dr_cond_ids = tuple(int(c) for c in DR_CONDITION_IDS)
        elif dr_range == "7-36":
            self.condition_ids = tuple(int(c) for c in ALL_CONDITION_IDS)
            self.dr_cond_ids = DR_CONDITION_IDS_7_36
        else:
            raise ValueError(f"Unknown dr_range {dr_range!r}; expected '7-18' or '7-36'")

        run_dir = OUTPUTS_DIR / tag / f"seed_{seed:04d}"
        if checkpoint == "mse":
            rollout_path = run_dir / f"{tag}_rollout.npz"
        elif checkpoint == "cca":
            rollout_path = run_dir / f"{tag}_rollout_cca.npz"
        else:
            raise ValueError(f"Unknown checkpoint {checkpoint!r}")

        if not rollout_path.is_file():
            raise FileNotFoundError(f"Missing RNN rollout: {rollout_path}")

        with np.load(rollout_path) as rollout:
            missing = set(_REQUIRED_ROLLOUT_KEYS) - set(rollout.files)
            if missing:
                raise ValueError(f"RNN rollout missing required keys: {sorted(missing)}")
            arrays = {key: np.asarray(rollout[key]) for key in _REQUIRED_ROLLOUT_KEYS}

        cue_rates = np.asarray(arrays["rates"], dtype=np.float64)
        conditions = arrays["conditions"].astype(int)
        dataset, _ = build_trial_dataset_for_tag(tag)
        go_indices = np.asarray(dataset.go_indices, dtype=np.int32)
        self.rates, self.go_indices = self._align_cue_on(cue_rates, go_indices)
        self.trial_conditions = conditions
        self.train_idx = arrays["train_idx"].astype(int)
        self.val_idx = arrays["val_idx"].astype(int)
        self._rnn_long_tag = tag
        pre = GO_COMPARE_PRE_S if align == "go" else MO_PRE_S
        self.time_axis = relative_time_axis(
            self.rates.shape[1], window_pre_s=pre, dt_s=DT
        )
        self._rates_are_full = True

    def softnorm(self, rates: np.ndarray) -> np.ndarray:
        """Per-neuron softnorm over all trials × time; sets ``soft_normed`` and updates ``rates``."""
        rates = np.asarray(rates, dtype=np.float64)
        flat = rates.reshape(-1, rates.shape[-1])
        fr_range = flat.max(axis=0) - flat.min(axis=0)
        return rates / (fr_range + SOFTNORM_EPS)

    def mo_raw_active_mask(self, n_units: int) -> np.ndarray:
        """Load or write the MO raw-rate silent mask for this source.

        The mask is the mean over movement-onset trials and time, before soft-normalization.
        A unit at or below ``ACTIVE_MEAN_RATE_MIN`` is silent.
        """
        path = active_units_npz_path(self.source_tag, self.seed, self.checkpoint)
        if path.is_file():
            stored = load_npz(path)
            mask = np.asarray(stored["active_mask"], dtype=bool)
            min_rate = float(np.asarray(stored["min_rate"]))
            if mask.shape == (n_units,) and min_rate == float(ACTIVE_MEAN_RATE_MIN):
                return mask
        mo_rates = self._canonical_mo_raw_rates()
        if int(mo_rates.shape[2]) != n_units:
            raise ValueError(
                f"[{self.source_tag}] MO rates have {mo_rates.shape[2]} units, expected {n_units}"
            )
        mean_rate = mo_rates.mean(axis=(0, 1))
        mask = mean_rate > float(ACTIVE_MEAN_RATE_MIN)
        save_npz(
            path,
            active_mask=mask,
            mean_rate=mean_rate,
            min_rate=np.float64(ACTIVE_MEAN_RATE_MIN),
            n_units=np.int64(n_units),
            n_active=np.int64(mask.sum()),
            align=np.asarray("mo"),
            rule=np.asarray(_ACTIVE_UNITS_RULE),
        )
        return mask

    def _canonical_mo_raw_rates(self) -> np.ndarray:
        """Raw movement-onset rates on conditions 1–18, before the silent cut."""
        if (
            self.align == "mo"
            and self.dr_range == "7-18"
            and self._rates_are_full
            and not self.soft_normed
            and not self.silent_dropped
        ):
            return np.asarray(self.rates, dtype=np.float64)
        kwargs = dict(
            align="mo",
            dr_range="7-18",
            checkpoint=self.checkpoint,
            softnorm=False,
            non_silent=False,
        )
        if self.source_tag == "nkt":
            raw = Rates("nkt", **kwargs)
        else:
            raw = Rates(self.source_tag, seed=self.seed, **kwargs)
        return np.asarray(raw.rates, dtype=np.float64)

    def non_silent(self, rates: np.ndarray, min_rate: float = ACTIVE_MEAN_RATE_MIN) -> np.ndarray:
        """Drop silent units using the stored MO raw-rate mask.

        The cut is the raw movement-onset mean, before soft-normalization.
        ``min_rate`` must stay ``ACTIVE_MEAN_RATE_MIN``; the stored mask uses that value.
        """
        if self.silent_dropped:
            return self.rates
        if float(min_rate) != float(ACTIVE_MEAN_RATE_MIN):
            raise ValueError(
                f"silent cut is fixed at {ACTIVE_MEAN_RATE_MIN:g}; got {min_rate:g}"
            )
        rt = np.asarray(rates, dtype=np.float64)
        if rt.ndim != 3:
            raise ValueError(f"expected rates (n_trials, n_time, n_units), got {rt.shape}")
        n_units = int(rt.shape[2])
        mask = self.mo_raw_active_mask(n_units)
        if not np.any(mask):
            raise ValueError(
                f"[{self.source_tag}] no units passed the MO raw-rate silent cut"
            )
        self.active_mask = mask
        self.rates = rt[:, :, mask]
        self.silent_dropped = True
        print(
            f"  [{self.source_tag}] MO raw mean > {ACTIVE_MEAN_RATE_MIN:g}: "
            f"{int(mask.sum())}/{n_units}"
        )
        return self.rates

    def take_prep_window(
        self,
        window_s: tuple[float, float] = PREP_WINDOW_S,
    ) -> np.ndarray:
        """Mean firing rate in ``window_s`` on ``time_axis`` → ``(n_trials, n_units)``."""
        t_mask = (self.time_axis >= window_s[0]) & (self.time_axis <= window_s[1])
        if not np.any(t_mask):
            raise ValueError(f"No samples in prep window {window_s}")
        rt = np.asarray(self.rates, dtype=np.float64)
        return rt[:, t_mask, :].mean(axis=1)

    def take_sliding_window(
        self,
        *,
        window_ms: float = PREP_BIN_WIDTH_MS,
        step_ms: float = PREP_BIN_STEP_MS,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sliding mean bins on 100 Hz trials → ``(K, n_bins, N)`` and bin-center times."""
        rt = np.asarray(self.rates, dtype=np.float64)
        n_trials, n_time, n_units = rt.shape
        bin_width_samples = ms_to_samples(window_ms, DT)
        bin_step_samples = ms_to_samples(step_ms, DT)
        n_bins = (n_time - bin_width_samples) // bin_step_samples + 1
        if n_bins < 1:
            raise ValueError("Not enough samples for sliding bins on aligned grid.")
        out = np.zeros((n_trials, n_bins, n_units), dtype=np.float64)
        bin_times = np.zeros(n_bins, dtype=np.float64)
        for i in range(n_bins):
            start = i * bin_step_samples
            end = start + bin_width_samples
            out[:, i, :] = rt[:, start:end, :].mean(axis=1)
            bin_times[i] = float(self.time_axis[start:end].mean())
        return out, bin_times

    def _rollout_predictions_and_targets(self) -> tuple[np.ndarray, np.ndarray]:
        """Cue-on rollout predictions and training targets (full sequence, not go/MO window)."""
        if self.source_tag == "nkt":
            raise ValueError(
                "validation MSE is only defined for RNN sources (cue, cue_ei, pca, pca_ei)"
            )
        cached = getattr(self, "_rollout_pred_targ_cache", None)
        if cached is not None:
            return cached
        if self.seed is None:
            raise ValueError("seed is required to load rollout predictions for MSE")
        long_tag = getattr(self, "_rnn_long_tag", None) or _SHORT_TAG_TO_RNN[self.source_tag]
        run_dir = OUTPUTS_DIR / long_tag / f"seed_{self.seed:04d}"
        if self.checkpoint == "mse":
            rollout_path = run_dir / f"{long_tag}_rollout.npz"
        elif self.checkpoint == "cca":
            rollout_path = run_dir / f"{long_tag}_rollout_cca.npz"
        else:
            raise ValueError(f"Unknown checkpoint {self.checkpoint!r}")
        if not rollout_path.is_file():
            raise FileNotFoundError(f"Missing RNN rollout: {rollout_path}")
        with np.load(rollout_path) as rollout:
            predictions = np.asarray(rollout["predictions"], dtype=np.float64)
        dataset, _ = build_trial_dataset_for_tag(long_tag)
        targets = np.asarray(dataset.targets.numpy(), dtype=np.float64)
        if predictions.shape[0] != targets.shape[0]:
            raise ValueError(
                f"rollout predictions trials {predictions.shape[0]} != "
                f"dataset targets trials {targets.shape[0]}"
            )
        pair = (predictions, targets)
        self._rollout_pred_targ_cache = pair
        return pair

    def _per_trial_rollout_mse(self) -> np.ndarray:
        pred, targ = self._rollout_predictions_and_targets()
        sq = (pred - targ) ** 2
        return sq.reshape(sq.shape[0], -1).mean(axis=1)

    def validation_mse(self) -> float:
        """Mean squared error on validation trials (rollout predictions vs targets)."""
        if not hasattr(self, "val_idx") or self.val_idx is None or self.val_idx.size == 0:
            raise ValueError("Rates has no validation trials for MSE computation")
        trial_mse = self._per_trial_rollout_mse()
        val_idx = np.asarray(self.val_idx, dtype=int)
        return float(trial_mse[val_idx].mean())

    def mse_by_condition(self, cond_ids: Sequence[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-condition mean trial MSE on validation trials (predictions vs targets)."""
        if not hasattr(self, "val_idx") or self.val_idx is None or self.val_idx.size == 0:
            raise ValueError("Rates has no validation trials for MSE computation")
        trial_mse = self._per_trial_rollout_mse()
        cond = np.asarray(self.trial_conditions, dtype=int)
        val_idx = np.asarray(self.val_idx, dtype=int)
        cond_val = cond[val_idx]
        mse_val = trial_mse[val_idx]
        if cond_ids is None:
            ids = np.asarray(sorted(set(cond_val.tolist())), dtype=int)
        else:
            ids = np.asarray(sorted(int(c) for c in cond_ids), dtype=int)
        return ids, np.array([mse_val[cond_val == cid].mean() for cid in ids], dtype=np.float64)

    def validation_readout(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validation trials: ``(predictions, targets, conditions)`` on full cue-on sequence."""
        if not hasattr(self, "val_idx") or self.val_idx is None or self.val_idx.size == 0:
            raise ValueError("Rates has no validation trials for readout")
        pred, targ = self._rollout_predictions_and_targets()
        val_idx = np.asarray(self.val_idx, dtype=int)
        cond = np.asarray(self.trial_conditions, dtype=int)
        return pred[val_idx], targ[val_idx], cond[val_idx]

    def reach_trials(self, which: ReachKind) -> np.ndarray:
        """Return ``self.rates`` for single-reach (ids 1–6) or double-reach (all other) trials."""
        cond = np.asarray(self.trial_conditions, dtype=int)
        sr = np.isin(cond, SR_CONDITION_IDS)
        if which == "single":
            mask = sr
        elif which == "double":
            mask = ~sr
        else:
            raise ValueError(f"which must be 'single' or 'double', got {which!r}")
        if not np.any(mask):
            raise ValueError(f"[{self.source_tag}] no {which}-reach trials in trial_conditions")
        return np.asarray(self.rates, dtype=np.float64)[mask]
