"""Load preprocessed trial artifacts and saved RNN rollouts.

``generation.py`` builds and writes NPZ/CSV artifacts from raw ``.mat`` files;
this module is the single entry point for reading those caches plus trained
RNN rollout outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import pandas as pd

from drnn.constants import (
    DT,
    MO_POST_S,
    MO_PRE_S,
    NKT_PATH,
    OUTPUTS_DIR,
    RNN_POST_S,
    NKT_EVENT_36CONDITIONS_PATH,
    NKT_TRIALS_36CONDITIONS_PATH,
    RNN_PRE_S,
    CONDITION_IDS,
    rnn_artifact,
)

from .generation import (
    build_nkt_18conditions,
    load_behavior_mat,
    load_emg_trials,
    load_event,
    load_kinematics_trials,
    load_velocity_trials,
    load_muscle_activation_trials,
    load_NKT_18conditions,
    load_pca_input_spec,
    load_raw_kinematics_xyz,
    load_torque_trials,
)
from .rates import Rates
__all__ = [
    "CONDITION_DF",
    "Rates",
    "condition_average_trajectories",
    "condition_averages_dict",
    "history_to_arrays",
    "load_behavior_mat",
    "load_emg_trials",
    "load_condition_map",
    "load_event",
    "load_kinematics_trials",
    "load_velocity_trials",
    "load_torque_trials",
    "load_muscle_activation_trials",
    "load_NKT_18conditions",
    "load_nkt_condition_averages",
    "load_nkt_firing_rates",
    "load_nkt_raw",
    "load_nkt_trial_rates",
    "load_or_build_nkt_36",
    "load_pca_input_spec",
    "load_raw_kinematics_xyz",
    "save_aligned_rollout_views",
]

# =============================================================================
# Condition map
# =============================================================================


def load_condition_map(path: Path | None = None) -> pd.DataFrame:
    """Load ``condition_map.csv`` indexed by condition ``id``."""
    if path is None:
        from drnn.constants import CONDITION_MAP_PATH

        path = CONDITION_MAP_PATH
    df = pd.read_csv(path, dtype={"id": int, "theta1": int})
    for col in ("theta2", "dr_ind", "beh_count", "NKT_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["theta21"] = pd.to_numeric(df["theta21"], errors="coerce")
    df["dr"] = df["dr"].astype(str).str.strip().str.lower().eq("true")
    df["offset_label"] = df["offset_label"].replace("", pd.NA)
    df = df.set_index("id", verify_integrity=True)
    _assert_theta21_matches_mov_dir2(df)
    return df


def _assert_theta21_matches_mov_dir2(df: pd.DataFrame) -> None:
    """DR rows must store MovDir2 in ``theta21`` (see ``generation.generate_condition_map``)."""
    from drnn.data.generation import mov_dir2_from_condition_row

    for cid, row in df.iterrows():
        if not bool(row["dr"]):
            continue
        if pd.isna(row["theta2"]):
            raise ValueError(f"condition {cid}: DR row missing theta2")
        expected = mov_dir2_from_condition_row(row)
        if pd.isna(row["theta21"]) or int(row["theta21"]) != expected:
            raise ValueError(
                f"condition {cid}: theta21={row['theta21']} != MovDir2={expected}. "
                "Run: uv run python b_train_scripts/c_run_checks/generate_condition_map.py "
                "(or: from drnn.data.generation import generate_condition_map; generate_condition_map())"
            )


CONDITION_DF = load_condition_map()


# =============================================================================
# NKT recordings (cached 100 Hz NPZ or raw 1 kHz mat)
# =============================================================================

def load_nkt_trial_rates(
    nkt_path: Path = NKT_PATH,
    *,
    valid_conditions: list[int] | None = None,
    trials_path: Path | None = None,
    events_path: Path | None = None,
    align: Literal["mo", "go"] = "mo",
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached 100 Hz NKT trials (neurons 41–158).

    Default ``align='mo'`` reads ``nkt_trials_18conditions_mo.npz``.
    """
    rates, event = load_NKT_18conditions(
        nkt_path, trials_path, events_path, align=align
    )
    conditions = event["condition"].to_numpy(dtype=int)
    if valid_conditions is not None:
        keep = np.isin(conditions, valid_conditions)
        rates = rates[keep]
        conditions = conditions[keep]
    return rates, conditions


def load_nkt_raw(
    nkt_path: Path = NKT_PATH,
    *,
    valid_conditions: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load NKT as (n_neurons, n_trials, n_time_ms) spike counts."""
    if not nkt_path.exists():
        raise FileNotFoundError(f"NKT data not found at {nkt_path}.")

    valid_conditions = valid_conditions or list(CONDITION_IDS)
    with h5py.File(nkt_path, "r") as f:
        nkt = np.array(f["NKT"], dtype=np.float64)
        event_nkt = np.array(f["event"]).T

    conditions = event_nkt[:, 7].astype(int)
    keep = np.isin(conditions, valid_conditions)
    # File stores (time, trials, neurons); analysis uses (neurons, trials, time).
    nkt = np.transpose(nkt[:, keep, :], (2, 1, 0))
    conditions = conditions[keep]
    return nkt, conditions


def load_nkt_firing_rates(
    nkt_path: Path = NKT_PATH,
    *,
    valid_conditions: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rates, conditions)`` for NKT trials at 100 Hz, MO at index 130."""
    return load_nkt_trial_rates(nkt_path, valid_conditions=valid_conditions)


def load_nkt_condition_averages(
    nkt_path: Path = NKT_PATH,
    *,
    valid_conditions: list[int] | None = None,
) -> dict[int, np.ndarray]:
    """Return MO-aligned NKT condition means at 100 Hz (MO index 130)."""
    rates, conditions = load_nkt_firing_rates(nkt_path, valid_conditions=valid_conditions)
    return condition_averages_dict(rates, conditions)


def save_aligned_rollout_views(
    rates: Rates,
    *,
    out_dir: Path | None = None,
    events: pd.DataFrame | None = None,
    rollout_infix: str = "",
) -> dict[str, Path]:
    """Write NKT-matched go/mo views as ``{tag}_rollout{infix}_{view}.npz``.

    Default ``rollout_infix=""`` → ``emg_rnn_rollout_go.npz``.
    Use ``rollout_infix="_cca"`` → ``emg_rnn_rollout_cca_go.npz``.
    """
    if rates.tag is None:
        raise ValueError("save_aligned_rollout_views requires Rates.tag from rollout load")
    out_dir = Path(out_dir) if out_dir is not None else (OUTPUTS_DIR / rates.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for view in ("go", "mo"):
        aligned = rates.aligned_rollout_export(alignment=view, events=events)
        path = out_dir / f"{rates.tag}_rollout{rollout_infix}_{view}.npz"
        np.savez(
            path,
            predictions=aligned["predictions"],
            rates=aligned["rates"],
            x=aligned["x"],
            inputs=aligned["inputs"],
            targets=aligned["targets"],
            conditions=aligned["conditions"],
            go_indices=aligned["go_indices"],
            trial_idx=aligned["trial_idx"],
            window_pre=aligned["window_pre"],
            window_post=aligned["window_post"],
            dt=aligned["dt"],
            view=np.asarray(view),
            tag=np.asarray(rates.tag),
        )
        paths[view] = path
        print(f"Saved {view}-aligned rollout → {path} | rates {aligned['rates'].shape}")
    return paths


def history_to_arrays(rates: Rates) -> dict[str, np.ndarray]:
    """Normalize JSON/NPZ history into common arrays."""
    if rates.history_json is not None:
        epochs = rates.history_json.get("epochs", [])
        out: dict[str, np.ndarray] = {
            "epoch": np.array([row["epoch"] for row in epochs], dtype=np.int32),
            "train_mse": np.array([row["train_mse"] for row in epochs], dtype=np.float64),
            "val_mse": np.array([row["val_mse"] for row in epochs], dtype=np.float64),
        }
        if epochs and ("gamma" in epochs[0] or "rf_gamma" in epochs[0]):
            key = "gamma" if "gamma" in epochs[0] else "rf_gamma"
            out["gamma"] = np.array([row[key] for row in epochs], dtype=np.float64)
        if epochs and "persistent_modes" in epochs[0]:
            out["persistent_modes"] = np.array([row["persistent_modes"] for row in epochs], dtype=np.float64)
        return out
    if rates.tag is None:
        raise FileNotFoundError("history_to_arrays requires Rates.tag")
    history_npz_path = rnn_artifact(rates.tag, "history_npz")
    if history_npz_path.is_file():
        with np.load(history_npz_path) as npz:
            return {name: npz[name] for name in npz.files}
    raise FileNotFoundError(
        f"Missing history for {rates.tag!r}: "
        f'{rnn_artifact(rates.tag, "history_json")} and {history_npz_path}'
    )


# =============================================================================
# Shared trial helpers
# =============================================================================

def condition_average_trajectories(
    trajectories: np.ndarray,
    conditions: np.ndarray,
    *,
    sort_conditions: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Average trial trajectories by condition."""
    cond_ids = np.unique(conditions)
    if sort_conditions:
        cond_ids = np.sort(cond_ids)
    avg = np.stack([trajectories[conditions == cid].mean(axis=0) for cid in cond_ids], axis=0)
    return avg, cond_ids.astype(int)


def condition_averages_dict(
    trajectories: np.ndarray,
    conditions: np.ndarray,
    *,
    valid_conditions: list[int] | None = None,
) -> dict[int, np.ndarray]:
    """Return condition-mean trajectories keyed by condition id."""
    avg, cond_ids = condition_average_trajectories(trajectories, conditions)
    out = {int(cid): avg[i] for i, cid in enumerate(cond_ids)}
    if valid_conditions is None:
        return out
    valid = set(valid_conditions)
    return {cid: arr for cid, arr in out.items() if cid in valid}


def load_or_build_nkt_36(
    *,
    nkt_path: Path = NKT_PATH,
    out_dir: Path | None = None,
    trials_path: Path | None = None,
    events_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached 36-condition NKT trials, or build them under ``out_dir``.

    Defaults read/write ``a_data/nkt/nkt_trials_36conditions.npz`` and
    ``nkt_event_36conditions.csv``.
    """
    trials_path = trials_path or NKT_TRIALS_36CONDITIONS_PATH
    events_path = events_path or NKT_EVENT_36CONDITIONS_PATH
    trials_path.parent.mkdir(parents=True, exist_ok=True)

    if trials_path.exists() and events_path.exists():
        rates, event = load_NKT_18conditions(
            nkt_path, trials_path=trials_path, events_path=events_path
        )
        conditions = event["condition"].to_numpy(dtype=int)
        print(f"Loaded cached NKT: {rates.shape} from {trials_path}")
        return rates, conditions

    print(f"Building 36-condition NKT cache at {trials_path.parent} ...")
    rates, conditions, _event, _time = build_nkt_18conditions(
        nkt_path=nkt_path,
        events_output=events_path,
        trials_output=trials_path,
        cond_ids=range(1, 37),
    )
    print(
        f"Built NKT: {rates.shape}, "
        f"conditions {conditions.min()}-{conditions.max()}"
    )
    return rates, conditions
