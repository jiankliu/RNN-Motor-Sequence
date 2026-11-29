"""Dataset builders for fixed-length RNN trials."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from drnn.constants import (
    ALL_CONDITION_IDS,
    BEH_PATH,
    DATA_DIR,
    EMG_TRIALS_PATH,
    KINEMATICS_TRIALS_PATH,
    MUSCLE_ACTIVATION_TRIALS_PATH,
    NKT_EVENT_18CONDITIONS_PATH,
    NKT_EVENT_19_36CONDITIONS_PATH,
    PCA_INPUT_SPEC_19_36_PATH,
    PCA_RNN_SPEC_PATH,
    RNN_ANCHOR,
    RNN_POST_S,
    RNN_PRE_S,
    SHORT_DIRECTION_DURATION_MS,
    TORQUE_TRIALS_PATH,
    VELOCITY_TRIALS_PATH,
    CONDITION_IDS,
    NKT_EVENT_36CONDITIONS_PATH,
)

from .data_utils import ms_to_samples
from .generation import (
    get_gocue,
    get_seqcue,
    load_emg_trials,
    load_event,
    load_kinematics_trials,
    load_muscle_activation_trials,
    load_pca_input_spec,
    load_torque_trials,
    load_velocity_trials,
)

NKT_36_EVENTS_FALLBACK = NKT_EVENT_36CONDITIONS_PATH


def _default_cond_map() -> dict[int, dict[str, Any]]:
    """Condition metadata keyed by id (avoids circular import with dataloader)."""
    from drnn.data.dataloader import CONDITION_DF

    out: dict[int, dict[str, Any]] = {}
    for cid, row in CONDITION_DF.iterrows():
        theta21 = row["theta21"]
        out[int(cid)] = {
            "theta1": int(row["theta1"]),
            "theta21": None if pd.isna(theta21) else int(theta21),
            "dr": bool(row["dr"]),
        }
    return out


KINEMATICS_TARGET_NAMES = ("x_pos", "z_pos")
VELOCITY_TARGET_NAMES = ("x_vel", "z_vel")
TORQUE_TARGET_NAMES = ("shoulder_flexion", "elbow_flexion")


class DoubleReachDataset(Dataset):
    """Fixed-length trial dataset for PyTorch DataLoader usage."""

    def __init__(
        self,
        inputs,
        targets,
        conditions,
        go_indices,
        trial_idx=None,
    ):
        self.inputs = torch.as_tensor(inputs, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)
        self.conditions = np.asarray(conditions, dtype=np.int32)
        self.go_indices = np.asarray(go_indices, dtype=np.int32)
        if trial_idx is None:
            trial_idx = np.arange(self.inputs.shape[0], dtype=np.int32)
        self.trial_idx = np.asarray(trial_idx, dtype=np.int32)

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        return {
            "input": self.inputs[idx],
            "target": self.targets[idx],
            "go_index": int(self.go_indices[idx]),
        }


@dataclass
class RnnEvents:
    """Per-trial timing relative to move onset (t=0 at movement onset)."""

    conditions: np.ndarray
    go_end_rel: np.ndarray
    cue_on_rel: np.ndarray
    dt: float
    window_pre: float
    window_post: float
    n_time: int


################################################################################
#  INPUT BUILDERS
################################################################################


def _sample_dt_fs(targets_time: np.ndarray) -> tuple[float, int]:
    dt_s = float(targets_time[1] - targets_time[0])
    fs = int(np.round(1.0 / dt_s))
    return dt_s, fs


def _direction_duration_samples(duration_ms: int, dt_s: float) -> int:
    return ms_to_samples(duration_ms, dt_s)


def _per_trial_event_indices(
    events: pd.DataFrame,
    targets_time: np.ndarray,
    *,
    window_pre: float,
    anchor: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dt_s, fs = _sample_dt_fs(targets_time)
    go_index = get_gocue(events, fs=fs, window_pre=window_pre, anchor=anchor)
    seqcue_on_index, seqcue_off_index = get_seqcue(
        events, fs=fs, window_pre=window_pre, anchor=anchor
    )
    return go_index, seqcue_on_index, seqcue_off_index


def build_cue_inputs(
    events: pd.DataFrame,
    targets_time: np.ndarray,
    cond_map: Optional[Dict] = None,
    window_pre: float = RNN_PRE_S,
    *,
    anchor: str = RNN_ANCHOR,
    direction_duration_ms: int = SHORT_DIRECTION_DURATION_MS,
) -> np.ndarray:
    """Build sin/cos + fixation cue inputs.

    Fixation stays on until go. Direction channels are on from trial onset for
    ``direction_duration_ms`` (RNN trials are anchored at sequence cue on, t=0).
    """
    cond_map = cond_map or _default_cond_map()
    dt_s, _ = _sample_dt_fs(targets_time)
    go_index, seqcue_on_index, seqcue_off_index = _per_trial_event_indices(
        events, targets_time, window_pre=window_pre, anchor=anchor
    )
    conditions = np.array(events["condition"])
    direction_duration_samples = _direction_duration_samples(direction_duration_ms, dt_s)
    inputs = []
    for i, c_id in enumerate(conditions):
        rule = cond_map[int(c_id)]
        inputs.append(
            _fill_input_channels(
                rule,
                seq_cue_on=int(seqcue_on_index[i]),
                seq_cue_off=int(seqcue_off_index[i]),
                go_cue_on=int(go_index[i]),
                total_len=len(targets_time),
                direction_duration_samples=direction_duration_samples,
            )
        )
    return np.asarray(inputs)


def _fill_input_channels(
    rule,
    seq_cue_on: int,
    seq_cue_off: int,
    go_cue_on: int,
    total_len: int,
    *,
    direction_duration_samples: int,
):
    """Channel 0-3: target directions. Channel 4: fixation until go."""
    x_trial = np.zeros((total_len, 5))

    go_cue_on = max(0, min(int(go_cue_on), total_len))
    seq_cue_on = max(0, min(int(seq_cue_on), total_len))
    seq_cue_off = max(0, min(int(seq_cue_off), total_len))

    x_trial[:go_cue_on, -1] = 1.0
    if seq_cue_off > seq_cue_on:
        dir_end = min(int(direction_duration_samples), go_cue_on)
        if dir_end > 0:
            r1 = np.radians(int(rule["theta1"]))
            x_trial[:dir_end, 0] = np.sin(r1)
            x_trial[:dir_end, 1] = np.cos(r1)
            if rule["dr"] and rule["theta21"] is not None:
                r21 = np.radians(int(rule["theta21"]))
                x_trial[:dir_end, 2] = np.sin(r21)
                x_trial[:dir_end, 3] = np.cos(r21)
    return x_trial


def build_pca_trial_inputs(
    events: pd.DataFrame,
    targets_time: np.ndarray,
    pca_npz: Dict[int, np.ndarray],
    cond_map: Optional[Dict] = None,
    window_pre: float = RNN_PRE_S,
    *,
    anchor: str = RNN_ANCHOR,
    direction_duration_ms: int = SHORT_DIRECTION_DURATION_MS,
) -> np.ndarray:
    """Build condition-PCA + fixation inputs (short direction burst + fixation until go)."""
    cond_map = cond_map or _default_cond_map()
    dt_s, _ = _sample_dt_fs(targets_time)
    go_index, seqcue_on_index, seqcue_off_index = _per_trial_event_indices(
        events, targets_time, window_pre=window_pre, anchor=anchor
    )
    conditions = np.array(events["condition"])
    total_len = len(targets_time)
    direction_duration_samples = _direction_duration_samples(direction_duration_ms, dt_s)
    inputs = []
    for i, c_id in enumerate(conditions):
        c_id = int(c_id)
        if c_id not in pca_npz:
            if not pca_npz:
                raise ValueError("pca_npz is empty; cannot infer n_components")
            n_components = next(iter(pca_npz.values())).shape[0]
            inputs.append(np.zeros((total_len, n_components + 1), dtype=np.float64))
            continue
        x_trial = _fill_pca_input_channels(
            pca_npz[c_id],
            seq_cue_on=int(seqcue_on_index[i]),
            seq_cue_off=int(seqcue_off_index[i]),
            go_cue_on=int(go_index[i]),
            total_len=total_len,
            direction_duration_samples=direction_duration_samples,
        )
        inputs.append(x_trial)
    return np.stack(inputs)


def _fill_pca_input_channels(
    pca_vector,
    seq_cue_on: int,
    seq_cue_off: int,
    go_cue_on: int,
    total_len: int,
    *,
    direction_duration_samples: int,
):
    """PC channels for a short burst from onset; fixation until go."""
    pca_vector = np.asarray(pca_vector, dtype=np.float64).ravel()
    n_components = pca_vector.shape[0]
    x_trial = np.zeros((total_len, n_components + 1))

    go_cue_on = max(0, min(int(go_cue_on), total_len))
    seq_cue_on = max(0, min(int(seq_cue_on), total_len))
    seq_cue_off = max(0, min(int(seq_cue_off), total_len))

    x_trial[:go_cue_on, -1] = 1.0
    if seq_cue_off > seq_cue_on:
        dir_end = min(int(direction_duration_samples), go_cue_on)
        if dir_end > 0:
            x_trial[:dir_end, :n_components] = pca_vector
    return x_trial


def _target_names_stats(targets: np.ndarray, known_names: tuple[str, ...]) -> Dict[str, Any]:
    if targets.shape[-1] == len(known_names):
        names = known_names
    else:
        names = tuple(f"ch{i}" for i in range(targets.shape[-1]))
    return {"target_names": names}


def _muscle_activation_stats(targets: np.ndarray) -> Dict[str, Any]:
    names = tuple(f"muscle_{i}" for i in range(targets.shape[-1]))
    return {"target_names": names}


def build_trial_dataset(
    input_mode: Literal["cue", "pca"],
    target: Literal["emg", "kinematics", "velocity", "torque", "muscle_activation"],
    data_dir: Path | None = None,
    emg_trials_path: Path | None = None,
    kinematics_trials_path: Path | None = None,
    velocity_trials_path: Path | None = None,
    torque_trials_path: Path | None = None,
    muscle_activation_trials_path: Path | None = None,
    pca_spec_path: Path | None = None,
    beh_path: Path = BEH_PATH,
    cond_map: Optional[Dict] = None,
    window_pre: float = RNN_PRE_S,
    window_post: float = RNN_POST_S,
    dt: float = 0.01,
    n_pca_components: int | None = None,
    *,
    anchor: str = RNN_ANCHOR,
    direction_duration_ms: int = SHORT_DIRECTION_DURATION_MS,
    verbose: bool = True,
) -> tuple[DoubleReachDataset, Dict[str, Any]]:
    """Compose event preprocessing, input builders, and target loaders.

    RNN inputs/targets use sequence-onset (``cue_on``) alignment with a fixed
    ``RNN_POST_S`` length and trial-wise go/seq indices from real events.
    """
    if input_mode not in ("cue", "pca"):
        raise ValueError(f"input_mode must be 'cue' or 'pca'; got {input_mode!r}")
    if target not in ("emg", "kinematics", "velocity", "torque", "muscle_activation"):
        raise ValueError(
            "target must be 'emg', 'kinematics', 'velocity', 'torque', or "
            f"'muscle_activation'; got {target!r}"
        )

    window_pre = float(window_pre)
    window_post = float(window_post)

    if data_dir is not None:
        data_dir = Path(data_dir)
        emg_trials_path = data_dir / EMG_TRIALS_PATH.relative_to(DATA_DIR)
        kinematics_trials_path = data_dir / KINEMATICS_TRIALS_PATH.relative_to(DATA_DIR)
        velocity_trials_path = data_dir / VELOCITY_TRIALS_PATH.relative_to(DATA_DIR)
        torque_trials_path = data_dir / TORQUE_TRIALS_PATH.relative_to(DATA_DIR)
        muscle_activation_trials_path = (
            data_dir / MUSCLE_ACTIVATION_TRIALS_PATH.relative_to(DATA_DIR)
        )
        beh_path = data_dir / BEH_PATH.relative_to(DATA_DIR)
        if input_mode == "pca":
            pca_spec_path = data_dir / PCA_RNN_SPEC_PATH.relative_to(DATA_DIR)
    else:
        emg_trials_path = emg_trials_path or EMG_TRIALS_PATH
        kinematics_trials_path = kinematics_trials_path or KINEMATICS_TRIALS_PATH
        velocity_trials_path = velocity_trials_path or VELOCITY_TRIALS_PATH
        torque_trials_path = torque_trials_path or TORQUE_TRIALS_PATH
        muscle_activation_trials_path = (
            muscle_activation_trials_path or MUSCLE_ACTIVATION_TRIALS_PATH
        )
        pca_spec_path = pca_spec_path or PCA_RNN_SPEC_PATH

    cond_map = cond_map or _default_cond_map()

    if target == "emg":
        targets, targets_time = load_emg_trials(emg_trials_path)
        targets = targets[..., np.newaxis]
        stats: Dict[str, Any] = {"scale_factor": 1.0}
    elif target == "kinematics":
        targets, targets_time = load_kinematics_trials(kinematics_trials_path)
        stats = _target_names_stats(targets, KINEMATICS_TARGET_NAMES)
    elif target == "velocity":
        targets, targets_time = load_velocity_trials(velocity_trials_path)
        stats = _target_names_stats(targets, VELOCITY_TARGET_NAMES)
    elif target == "torque":
        targets, targets_time = load_torque_trials(torque_trials_path)
        stats = _target_names_stats(targets, TORQUE_TARGET_NAMES)
    else:
        targets, targets_time = load_muscle_activation_trials(muscle_activation_trials_path)
        stats = _muscle_activation_stats(targets)

    fs = int(np.round(1 / (targets_time[1] - targets_time[0])))

    events = load_event(beh_path)
    if len(events) != len(targets):
        raise ValueError(
            f"events ({len(events)} trials) and targets ({len(targets)} trials) are misaligned"
        )
    conditions = events["condition"].to_numpy(dtype=np.int32)
    go_indices = get_gocue(
        events, fs=fs, window_pre=window_pre, anchor=anchor
    ).astype(np.int32)

    n_pca_components_loaded: int | None = None
    if input_mode == "cue":
        inputs = build_cue_inputs(
            events,
            targets_time,
            cond_map=cond_map,
            window_pre=window_pre,
            anchor=anchor,
            direction_duration_ms=direction_duration_ms,
        )
        if verbose:
            print(
                f"   -> cue inputs {inputs.shape} "
                f"({direction_duration_ms} ms direction pulse from onset)"
            )
    else:
        cond_pc = np.asarray(load_pca_input_spec(pca_spec_path), dtype=np.float64)
        cond_ids = list(CONDITION_IDS)
        if cond_pc.shape[0] != len(cond_ids):
            raise ValueError(
                f"cond_pc_vector has {cond_pc.shape[0]} rows but cond_map has {len(cond_ids)} conditions"
            )
        n_pca_components_loaded = int(cond_pc.shape[1])
        if n_pca_components is not None and n_pca_components_loaded != n_pca_components:
            raise ValueError(
                f"n_pca_components={n_pca_components} but {Path(pca_spec_path).name} "
                f"has n_components={n_pca_components_loaded}"
            )
        pca_vectors = {int(cid): cond_pc[i] for i, cid in enumerate(cond_ids)}
        inputs = build_pca_trial_inputs(
            events,
            targets_time,
            pca_vectors,
            cond_map=cond_map,
            window_pre=window_pre,
            anchor=anchor,
            direction_duration_ms=direction_duration_ms,
        )
        if verbose:
            print(
                f"   -> {n_pca_components_loaded} PC + fixation until go "
                f"({direction_duration_ms} ms direction pulse from onset) | inputs {inputs.shape}"
            )

    stats.update(
        {
            "input_mode": input_mode,
            "target": target,
            "dt": float(targets_time[1] - targets_time[0]),
            "window_pre": window_pre,
            "window_post": window_post,
            "anchor": anchor,
            "direction_duration_ms": int(direction_duration_ms),
        }
    )
    if n_pca_components_loaded is not None:
        stats["n_pca_components"] = n_pca_components_loaded

    if verbose:
        print(
            f"   -> targets {targets.shape} | inputs {inputs.shape} | "
            f"anchor={anchor} | T={targets.shape[1]}"
        )

    dataset = DoubleReachDataset(
        inputs=inputs,
        targets=targets,
        conditions=conditions,
        go_indices=go_indices,
    )
    return dataset, stats


################################################################################
#  36-condition rollout input datasets
################################################################################


def load_nkt_events_36conditions() -> pd.DataFrame:
    """Event table for all 36 conditions (cached 36-cond CSV or 18 + 19–36 merge)."""
    for path in (NKT_36_EVENTS_FALLBACK, NKT_EVENT_19_36CONDITIONS_PATH):
        if not path.is_file():
            continue
        event = pd.read_csv(path)
        event["condition"] = event["condition"].astype(int)
        if event["condition"].nunique() >= 36:
            return event.reset_index(drop=True)

    if NKT_EVENT_18CONDITIONS_PATH.is_file() and NKT_EVENT_19_36CONDITIONS_PATH.is_file():
        event = pd.concat(
            [
                pd.read_csv(NKT_EVENT_18CONDITIONS_PATH),
                pd.read_csv(NKT_EVENT_19_36CONDITIONS_PATH),
            ],
            ignore_index=True,
        )
        event["condition"] = event["condition"].astype(int)
        if event["condition"].nunique() >= 36:
            return event.reset_index(drop=True)

    raise FileNotFoundError(
        f"Missing 36-condition events: tried {NKT_36_EVENTS_FALLBACK}, "
        f"{NKT_EVENT_19_36CONDITIONS_PATH}, and merge of "
        f"{NKT_EVENT_18CONDITIONS_PATH} + {NKT_EVENT_19_36CONDITIONS_PATH}"
    )


def load_merged_pca_vectors() -> dict[int, np.ndarray]:
    """PCA input vectors for conditions 1–18 and 19–36."""
    z18 = np.load(PCA_RNN_SPEC_PATH)
    z36 = np.load(PCA_INPUT_SPEC_19_36_PATH)
    out = {
        int(c): np.asarray(v, dtype=np.float64)
        for c, v in zip(z18["cond_ids"], z18["cond_pc_vector"])
    }
    out.update(
        {
            int(c): np.asarray(v, dtype=np.float64)
            for c, v in zip(z36["cond_ids"], z36["cond_pc_vector"])
        }
    )
    return out


def _stub_targets_dataset(
    inputs: np.ndarray,
    events: pd.DataFrame,
    targets_time: np.ndarray,
    n_out: int,
) -> DoubleReachDataset:
    n_trials, n_time, _ = inputs.shape
    targets = np.zeros((n_trials, n_time, n_out), dtype=np.float64)
    dt_s, fs = _sample_dt_fs(targets_time)
    go_indices = get_gocue(
        events, fs=fs, window_pre=RNN_PRE_S, anchor=RNN_ANCHOR
    ).astype(np.int32)
    conditions = events["condition"].to_numpy(dtype=np.int32)
    return DoubleReachDataset(
        inputs=inputs,
        targets=targets,
        conditions=conditions,
        go_indices=go_indices,
    )


def build_nkt36_rollout_dataset(
    *,
    input_mode: Literal["cue", "pca"],
    n_out: int,
    direction_duration_ms: int = SHORT_DIRECTION_DURATION_MS,
) -> tuple[DoubleReachDataset, pd.DataFrame]:
    """739-trial dataset (conditions 1–36) with stub targets for hidden-rate rollouts."""
    _, targets_time = load_emg_trials()
    events = load_nkt_events_36conditions()
    if input_mode == "cue":
        inputs = build_cue_inputs(
            events,
            targets_time,
            window_pre=RNN_PRE_S,
            anchor=RNN_ANCHOR,
            direction_duration_ms=direction_duration_ms,
        )
    else:
        pca_vectors = load_merged_pca_vectors()
        missing = [cid for cid in ALL_CONDITION_IDS if cid not in pca_vectors]
        if missing:
            raise ValueError(f"PCA spec missing conditions: {missing}")
        inputs = build_pca_trial_inputs(
            events,
            targets_time,
            pca_vectors,
            window_pre=RNN_PRE_S,
            anchor=RNN_ANCHOR,
            direction_duration_ms=direction_duration_ms,
        )
    dataset = _stub_targets_dataset(inputs, events, targets_time, n_out)
    return dataset, events


_SHORT_MS = {"direction_duration_ms": SHORT_DIRECTION_DURATION_MS}

_TAG_DATASET_KWARGS: dict[str, dict[str, Any]] = {
    "emg_rnn": {
        "input_mode": "pca",
        "target": "emg",
        "n_pca_components": 6,
        **_SHORT_MS,
    },
    "velocity_rnn": {
        "input_mode": "pca",
        "target": "velocity",
        "n_pca_components": 6,
        **_SHORT_MS,
    },
    "velocity_cue_short_until_go": {
        "input_mode": "cue",
        "target": "velocity",
        **_SHORT_MS,
    },
    "velocity_cue_ei_short_until_go": {
        "input_mode": "cue",
        "target": "velocity",
        **_SHORT_MS,
    },
    "velocity_pca_short_until_go": {
        "input_mode": "pca",
        "target": "velocity",
        "n_pca_components": 6,
        **_SHORT_MS,
    },
    "velocity_pca_ei_short_until_go": {
        "input_mode": "pca",
        "target": "velocity",
        "n_pca_components": 6,
        **_SHORT_MS,
    },
}


def _resolve_dataset_tag(tag: str) -> str:
    """Map sweep tags (e.g. ``velocity_pca_ei_short_until_go_a1e-07``) to a base dataset tag."""
    if tag in _TAG_DATASET_KWARGS:
        return tag
    for base in sorted(_TAG_DATASET_KWARGS, key=len, reverse=True):
        if tag.startswith(f"{base}_"):
            return base
    raise ValueError(
        f"Unknown RNN tag {tag!r}; expected one of {sorted(_TAG_DATASET_KWARGS)} "
        f"or a suffix of those (e.g. velocity_pca_ei_short_until_go_a1e-07)"
    )


def tag_dataset_kwargs(tag: str) -> dict[str, Any]:
    """Dataset builder kwargs for an RNN artifact tag (including sweep suffixes)."""
    return dict(_TAG_DATASET_KWARGS[_resolve_dataset_tag(tag)])


def build_trial_dataset_for_tag(tag: str) -> tuple[DoubleReachDataset, Dict[str, Any]]:
    """Rebuild the training dataset for a saved RNN tag."""
    return build_trial_dataset(**tag_dataset_kwargs(tag))
