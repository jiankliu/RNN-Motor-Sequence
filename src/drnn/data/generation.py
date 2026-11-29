"""Data generation and modality-specific preprocessing helpers.

Pipeline overview (call functions below from notebooks or one-off scripts):

1. **Events** — ``event.csv`` from ``behData.mat`` ``event_full``.
2. **EMG** — ``emg_trials.npz`` (see EMG section below).
3. **Kinematics** — ``kinematics_trials.npz`` (see kinematics section below).
4. **PCA input** — ``pca_input_spec.npz`` (see PCA section below).
5. **Condition map** — ``generate_condition_map()`` → ``condition_map.csv`` (``theta21`` = MovDir2 from ``theta1``/``theta2``).

``rnn_dataset.py`` loads these preprocessed artifacts and only builds trial inputs
(cue channels or tiled PCA vectors); it does not repeat EMG/kinematics/PCA scaling.
"""

# 1. whether to align to go cue(sussillo) or movement onset(wang) -> might change how the dynamics look
# 2. whether to do different timing for the sequence cue, basically 3 phases: 1. seq cue + go cue on 2. go cue on 3. go cue off -> rigorous / will not affect results

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.signal
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA

from drnn.constants import (
    BEH_PATH,
    CONDITION_MAP_PATH,
    CUE_DUR,
    DT,
    EMG_TRIALS_PATH,
    EVENT_COL,
    EVENT_CSV_PATH,
    EXTENDED_CONDITION_IDS,
    GO_COMPARE_POST_S,
    GO_COMPARE_PRE_S,
    KINEMATICS_TRIALS_PATH,
    VELOCITY_TRIALS_PATH,
    MO_POST_S,
    MO_PRE_S,
    NKT_EVENT_18CONDITIONS_PATH,
    NKT_EVENT_19_36CONDITIONS_PATH,
    NKT_GO_TRIALS_19_36_PATH,
    NKT_GO_TRIALS_PATH,
    NKT_MAT_MO_PRE_S,
    NKT_MO_TRIALS_19_36_PATH,
    NKT_MO_TRIALS_PATH,
    NKT_PATH,
    NKT_SOURCE_FS,
    OUTPUTS_DIR,
    PCA_INPUT_SPEC_19_36_PATH,
    PCA_RNN_SPEC_PATH,
    RNN_ANCHOR,
    RNN_POST_S,
    RNN_PRE_S,
    NKT_EVENT_36CONDITIONS_PATH,
    NKT_TRIALS_36CONDITIONS_PATH,
    rnn_run_dir,
    TORQUE_TRIALS_PATH,
    MUSCLE_ACTIVATION_TRIALS_PATH,
    CONDITION_IDS,
    WANG_CONDITION_SPEC,
    ALL_CONDITION_IDS,
)


### ---------------------------------------------------- ###
### -------------- Creates Events table --------------- ###
### ---------------------------------------------------- ###

# Creates ``event.csv``: one row per trial with cue/move/go timestamps and condition ID.
# ``load_event_table`` prefers the CSV; otherwise reads ``event_full`` from the .mat file.


def _events_dataframe_from_mat(beh_path: Path) -> pd.DataFrame:
    event_full = load_behavior_mat(beh_path)["event_full"]
    df = pd.DataFrame(event_full, columns=list(EVENT_COL))
    df["condition"] = df["condition"].astype(int)
    return df


def generate_events_csv(
    beh_path: Path = BEH_PATH,
    output: Path = EVENT_CSV_PATH,
) -> Path:
    """Export the `event_full` table from `behData.mat` as `event.csv`."""
    print(f"Loading events from {beh_path}")
    df = _events_dataframe_from_mat(beh_path)

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print(f"Saved {len(df)} trials → {output}")
    print(f"  columns: {list(df.columns)}")
    return output


### ---------------------------------------------------- ###
### ----------------- LOADING DATA --------------------- ###
### ---------------------------------------------------- ###

def load_behavior_mat(beh_path: Path = BEH_PATH) -> dict:
    """Load `behData.mat` once and raise a consistent error if it is missing."""
    if not beh_path.exists():
        raise FileNotFoundError(f"behData.mat not found: {beh_path}")
    return scipy.io.loadmat(beh_path)


def load_event(
    beh_path: Path = BEH_PATH,
) -> pd.DataFrame:
    """Load trial events; prefer ``event.csv`` (may include shifted ``move_onset``)."""
    if EVENT_CSV_PATH.exists():
        df = pd.read_csv(EVENT_CSV_PATH)
        df["condition"] = df["condition"].astype(int)
        return df
    return _events_dataframe_from_mat(beh_path)


### ---------------------------------------------------- ###
### ------------ Condition map (Wang DR) --------------- ###
### ---------------------------------------------------- ###

# ``theta2``: absolute second-target direction (Dir2).
# ``theta21``: MovDir2 (movement-coordinate second reach), from ``theta1`` and ``theta2``.
# behData.mat exposes ``event_full`` (trial condition ids) but no per-condition Dir table;
# static Wang 1–36 geometry lives in ``constants.WANG_CONDITION_SPEC``.


def mov_dir2_deg(theta1_deg: float, theta2_deg: float) -> int:
    """Movement-coordinate second reach angle (MovDir2).

    Matches ``gen_input`` in Wang et al. ``dr_paper_main_final.py``.
    """
    dir1 = float(theta1_deg)
    dir2 = float(theta2_deg)
    if dir2 - dir1 < 0:
        dir2 += 360.0
    mov = (dir1 + dir2 + 180.0) / 2.0
    return int(round(mov % 360.0))


def mov_dir2_from_condition_row(row: pd.Series) -> int:
    """MovDir2 for one condition-map row (double-reach only)."""
    if not bool(row["dr"]):
        raise ValueError("MovDir2 is defined only for double-reach conditions")
    theta2 = row["theta2"]
    if pd.isna(theta2):
        raise ValueError("DR row missing theta2 (absolute second target)")
    return mov_dir2_deg(float(row["theta1"]), float(theta2))


def _canonical_wang_condition_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": cid,
                "theta1": t1,
                "theta2": t2 if t2 is None else float(t2),
                "dr_ind": dr_ind if dr_ind is None else float(dr_ind),
                "dr": dr,
                "offset_label": offset_label,
            }
            for cid, t1, t2, dr_ind, dr, offset_label in WANG_CONDITION_SPEC
        ]
    )


def _condition_rows_from_beh(mat: dict) -> pd.DataFrame:
    """Condition geometry; mat has no Dir table (only ``event_full`` trial ids)."""
    for key in ("cond", "condition_map", "conditions", "cond_info"):
        if key in mat:
            raise NotImplementedError(
                f"behData.mat contains '{key}' but parsing is not implemented; "
                "extend _condition_rows_from_beh or use canonical Wang spec."
            )
    return _canonical_wang_condition_frame()


def _beh_trial_counts_from_mat(mat: dict) -> dict[int, float]:
    event_full = mat["event_full"]
    cond_col = EVENT_COL["condition"]
    conditions = event_full[:, cond_col].astype(int)
    counts = pd.Series(conditions).value_counts()
    return {int(k): float(v) for k, v in counts.items()}


def _theta21_for_condition_row(row: pd.Series) -> object:
    if not bool(row["dr"]) or pd.isna(row["theta2"]):
        return pd.NA
    return float(mov_dir2_deg(float(row["theta1"]), float(row["theta2"])))


def _attach_theta21_and_counts(
    df: pd.DataFrame,
    *,
    beh_counts: dict[int, float],
    nkt_by_id: dict[int, object] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    out["beh_count"] = out["id"].map(pd.Series(beh_counts))
    if nkt_by_id:
        out["NKT_count"] = out["id"].map(pd.Series(nkt_by_id))
    else:
        out["NKT_count"] = pd.NA
    out["theta21"] = out.apply(_theta21_for_condition_row, axis=1)
    return out[
        [
            "id",
            "theta1",
            "theta2",
            "dr_ind",
            "beh_count",
            "NKT_count",
            "theta21",
            "dr",
            "offset_label",
        ]
    ]


def generate_condition_map(
    beh_path: Path = BEH_PATH,
    output: Path = CONDITION_MAP_PATH,
    *,
    dry_run: bool = False,
) -> Path:
    """Build ``condition_map.csv`` from ``behData.mat`` and Wang condition geometry."""
    print(f"Loading condition map inputs from {beh_path}")
    mat = load_behavior_mat(beh_path)
    df = _condition_rows_from_beh(mat)
    beh_counts = _beh_trial_counts_from_mat(mat)
    nkt_by_id: dict[int, object] | None = None
    if output.is_file():
        prev = pd.read_csv(output, dtype={"id": int, "theta1": int})
        if "NKT_count" in prev.columns:
            nkt_by_id = {
                int(r["id"]): r["NKT_count"]
                for _, r in prev.iterrows()
                if pd.notna(r["NKT_count"])
            }
    out_df = _attach_theta21_and_counts(df, beh_counts=beh_counts, nkt_by_id=nkt_by_id)
    if not dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output, index=False)
        print(f"Wrote {len(out_df)} conditions → {output}")
    return output


def write_condition_map(path: Path | None = None, *, dry_run: bool = False) -> Path:
    """Backward-compatible alias for :func:`generate_condition_map`."""
    out = path or CONDITION_MAP_PATH
    return generate_condition_map(output=out, dry_run=dry_run)


def generate_condition_map_csv(path: Path | None = None) -> Path:
    """Alias for :func:`generate_condition_map`."""
    return generate_condition_map(output=path or CONDITION_MAP_PATH)


def _load_trials_npz(path: Path) -> np.lib.npyio.NpzFile:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Regenerate via drnn.data.generation (e.g. generate_emg_trials_dataset, generate_kinematics_trials_dataset, generate_pca_input_spec)"
        )
    return np.load(path)


def _load_trials_array(path: Path, value_key: str) -> tuple[np.ndarray, np.ndarray]:
    data = _load_trials_npz(path)
    return np.asarray(data[value_key]), np.asarray(data["time"])


def load_kinematics_trials(path: Path = KINEMATICS_TRIALS_PATH) -> tuple[np.ndarray, np.ndarray]:
    return _load_trials_array(path, "kinematics")


def load_velocity_trials(path: Path = VELOCITY_TRIALS_PATH) -> tuple[np.ndarray, np.ndarray]:
    return _load_trials_array(path, "velocity")


def load_raw_kinematics_xyz(
    path: Path = KINEMATICS_TRIALS_PATH,
    *,
    beh_path: Path = BEH_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Load raw Vicon XYZ trials ``(n_trials, n_time, 3)`` and condition IDs."""
    kinematics_npz = _load_trials_npz(path)
    if "xyz" in kinematics_npz.files:
        conditions = kinematics_npz["conditions"] if "conditions" in kinematics_npz.files else None
        if conditions is None:
            conditions = load_event(beh_path)["condition"].to_numpy()
        return np.asarray(kinematics_npz["xyz"], dtype=np.float64), np.asarray(conditions)
    return _extract_vicon_xyz_trials(beh_path=beh_path)


def load_emg_trials(path: Path = EMG_TRIALS_PATH) -> tuple[np.ndarray, np.ndarray]:
    return _load_trials_array(path, "emg")


def load_torque_trials(path: Path = TORQUE_TRIALS_PATH) -> tuple[np.ndarray, np.ndarray]:
    return _load_trials_array(path, "torque")


def load_muscle_activation_trials(
    path: Path = MUSCLE_ACTIVATION_TRIALS_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Return muscle activations ``(n_trials, n_time, n_muscles)`` and time axis."""
    return _load_trials_array(path, "muscle_activation")


### ---------------------------------------------------- ###
### ------------------ RESAMPLING DATA ----------------- ###
### ---------------------------------------------------- ###

# Irregular (t, y) → sort & average duplicate timestamps → linear interp at
# ``fs_interp`` (default 1000 Hz) → IIR decimate to ``target_fs`` (default 100 Hz).
# EMG uses the same upsampling step but adds rectify + 10 Hz envelope before decimation.

def sort_and_dedupe(t_raw: np.ndarray, y_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort by time and average samples that share the same timestamp."""
    order = np.argsort(t_raw)
    t_sorted = t_raw[order]
    y_sorted = y_raw[order]
    _, inv = np.unique(t_sorted, return_inverse=True)
    counts = np.bincount(inv)
    t_unique = np.unique(t_sorted)
    y_sorted = np.asarray(y_sorted)
    if y_sorted.ndim == 1:
        y_unique = np.bincount(inv, weights=y_sorted) / counts
    else:
        y_unique = np.column_stack(
            [np.bincount(inv, weights=y_sorted[:, c]) / counts for c in range(y_sorted.shape[1])]
        )
    return t_unique, y_unique


def resample_to_frequency(
    t_raw: np.ndarray,
    y_raw: np.ndarray,
    fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Sort/dedupe timestamps, then resample onto a snapped uniform grid.

    The output grid uses:
        t0 = floor(min_time * fs) / fs
        t1 = ceil(max_time * fs) / fs
        t_grid = t0, t0 + 1/fs, t0 + 2/fs, ...

    So e.g.:
      - 0.0000001 at 100 Hz -> starts at 0.00
      - 19.0000001 at 100 Hz -> starts at 19.00
    """
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")

    t_unique, y_unique = sort_and_dedupe(np.asarray(t_raw), np.asarray(y_raw))
    if t_unique.ndim != 1 or len(t_unique) < 2:
        raise ValueError("Need at least two time samples to resample")

    dt = 1.0 / fs
    t0 = np.floor(t_unique[0] * fs) / fs
    t1 = np.ceil(t_unique[-1] * fs) / fs

    # Include the right edge despite floating point noise.
    n_steps = int(np.round((t1 - t0) * fs)) + 1
    t_grid = t0 + np.arange(n_steps, dtype=np.float64) * dt
    t_grid = np.round(t_grid * fs) / fs
    
    y_unique = np.asarray(y_unique)
    if y_unique.ndim == 1:
        y_grid = interp1d(
            t_unique,
            y_unique,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
        )(t_grid)
    else:
        y_grid = np.column_stack(
            [
                interp1d(
                    t_unique,
                    y_unique[:, c],
                    kind="linear",
                    bounds_error=False,
                    fill_value="extrapolate",
                )(t_grid)
                for c in range(y_unique.shape[1])
            ]
        )
    return t_grid, y_grid



### ---------------------------------------------------- ###
### ------------------ ALIGNING DATA ----------------- ###
### ---------------------------------------------------- ###
# Trials are aligned to a fixed move-onset grid (``dt``), normalized, then saved to
# ``emg_trials.npz`` / ``kinematics_trials.npz``.


def trial_window_len(window_pre: float, window_post: float, dt: float) -> tuple[int, int, int]:
    """Return (n_pre, n_post, total_len) sample counts for a move-onset-aligned window."""
    n_pre = int(round(window_pre / dt))
    n_post = int(round(window_post / dt))
    return n_pre, n_post, n_pre + n_post


def _fixed_move_onset_grid(
    window_pre: float,
    window_post: float,
    dt: float,
) -> np.ndarray:
    """Move-onset-relative times from ``-window_pre`` to ``+window_post - dt``."""
    n_pre, _, total_len = trial_window_len(window_pre, window_post, dt)
    return (np.arange(total_len, dtype=np.float64) - n_pre) * dt


def take_trial(
    time: np.ndarray,
    data: np.ndarray,
    anchor: float,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate one trial onto a move-onset-relative fixed grid."""
    t_abs = anchor + grid
    y = interp1d(
        time,
        data,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )(t_abs)
    return grid, y


def take_trials(
    time: np.ndarray,
    data: np.ndarray,
    anchors: np.ndarray,
    window_pre: float = 1.3,
    window_post: float = 1.0,
    dt: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate each trial segment onto the standard MO-aligned sample grid."""
    time = np.asarray(time, dtype=np.float64)
    data = np.asarray(data)
    if dt is None:
        dt = float(time[1] - time[0])
    fs = round(1.0 / dt)
    dt = 1.0 / fs
    anchors = np.round(np.asarray(anchors, dtype=np.float64) * fs) / fs
    grid = _fixed_move_onset_grid(window_pre, window_post, dt)

    trial_values = []
    for anchor in anchors:
        _, y = take_trial(time, data, float(anchor), grid)
        trial_values.append(y)
    trial_times = np.broadcast_to(grid, (len(anchors), grid.size))
    return np.stack(trial_values, axis=0), trial_times


def _trial_start_on_anchor_grid(
    events: pd.DataFrame,
    fs: float,
    window_pre: float,
    anchor: str,
) -> np.ndarray:
    if anchor not in events.columns:
        raise ValueError(f"Unknown anchor {anchor!r}; expected an events column")
    anchors = np.round(events[anchor].to_numpy(dtype=np.float64) * fs) / fs
    return anchors - window_pre


def get_gocue(
    events: pd.DataFrame,
    fs: float = 1000.0,
    window_pre: float = 1.3,
    *,
    anchor: str = "move_onset",
) -> np.ndarray:
    """Per-trial go index on a grid anchored at ``anchor`` with ``window_pre`` before it."""
    trial_start = _trial_start_on_anchor_grid(events, fs, window_pre, anchor)
    go = np.round(events["go"].to_numpy(dtype=np.float64) * fs) / fs
    return np.round((go - trial_start) * fs).astype(np.int64)


def get_seqcue(
    events: pd.DataFrame,
    fs: float = 1000.0,
    window_pre: float = 1.3,
    *,
    anchor: str = "move_onset",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial sequence-cue on/off indices on an ``anchor``-aligned grid."""
    trial_start = _trial_start_on_anchor_grid(events, fs, window_pre, anchor)
    cue_on = np.round(events["cue_on"].to_numpy(dtype=np.float64) * fs) / fs
    seqcue_on = cue_on - trial_start
    seqcue_off = seqcue_on + CUE_DUR
    seqcue_on_ind = np.round(seqcue_on * fs).astype(np.int64)
    seqcue_on_ind[seqcue_on_ind < 0] = 0
    seqcue_off_ind = np.round(seqcue_off * fs).astype(np.int64)
    return seqcue_on_ind, seqcue_off_ind



def save_trials(
    values: np.ndarray,
    times: np.ndarray,
    output: Path,
    *,
    value_key: str = "emg",
) -> Path:
    """Save trial values and one shared MO-relative time axis."""
    values = np.asarray(values)
    times = np.asarray(times, dtype=np.float64)
    if times.ndim == 2:
        time_axis = times[0]
    else:
        time_axis = times
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **{value_key: values, "time": time_axis})
    print(f"Saved {values.shape[0]} trials → {output}")
    print(f"  {value_key}: {values.shape} | time: {time_axis.shape}")
    return output



### ---------------------------------------------------- ###
### ------------------ GENERATING EMG TRIALS ----------------- ###
### ---------------------------------------------------- ###
def emg_rectify(y: np.ndarray, baseline: float | None = None) -> np.ndarray:
    if baseline is None:
        baseline = float(np.mean(y))
    return np.abs(y - baseline)


def emg_envelope(y_rect: np.ndarray, fs: float, cutoff_hz: float = 10.0, order: int = 4) -> np.ndarray:
    b, a = scipy.signal.butter(order, cutoff_hz / (fs / 2), "low")
    return scipy.signal.filtfilt(b, a, y_rect)



def normalize_emg_trials(
    emg: np.ndarray,
    events: pd.DataFrame,
    fs: float,
    window_pre: float = 1.3,
    *,
    anchor: str = "move_onset",
    baseline_pre_go_s: float = 0.5,
) -> np.ndarray:
    """EMG step 4: demean over ``baseline_pre_go_s`` before go, then global ``× (1 / max|emg|)``."""
    out = np.asarray(emg, dtype=np.float64).copy()
    gocue_index = get_gocue(events, fs, window_pre=window_pre, anchor=anchor)
    n_baseline = int(round(baseline_pre_go_s * fs))
    for i in range(out.shape[0]):
        trial = out[i]
        go_i = int(gocue_index[i])
        start = max(0, go_i - n_baseline)
        baseline = trial[start:go_i]
        if baseline.size > 0:
            trial -= np.nanmean(baseline)
        out[i] = trial
    scale = np.nanmax(np.abs(out))
    out = out / scale
    return out

def generate_emg_trials_dataset(
    beh_path: Path = BEH_PATH,
    output: Path = EMG_TRIALS_PATH,
    window_pre: float = RNN_PRE_S,
    window_post: float = RNN_POST_S,
    interp_fs: float = 1000,
    target_fs: float = 100,
    *,
    anchor: str = RNN_ANCHOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Run EMG steps 1–4 and write ``emg_trials.npz`` (see section header above)."""

    # Step 1: Load raw irregular time series ``(t_raw, y_raw)``.
    raw = scipy.io.loadmat(beh_path)["emg"]
    t_raw, y_raw = raw[:, 0], raw[:, 1]
    print(
        f"EMG source: {beh_path} | anchor={anchor} | "
        f"window=[{-window_pre:+.2f}, +{window_post:.2f}]"
    )
    print("--- Processing EMG globally ---")

    t_fixed, y_fixed = resample_to_frequency(t_raw, y_raw, fs=interp_fs)
    y_rect = emg_rectify(y_fixed)
    y_env = emg_envelope(y_rect, fs=interp_fs)

    events = load_event(beh_path)
    if anchor not in events.columns:
        raise ValueError(f"Unknown anchor {anchor!r}")
    emg_trials, emg_trial_times = take_trials(
        t_fixed,
        y_env,
        np.asarray(events[anchor], dtype=np.float64),
        window_pre=window_pre,
        window_post=window_post,
    )

    emg_norm = normalize_emg_trials(
        emg_trials, events, interp_fs, window_pre=window_pre, anchor=anchor
    )

    factor = int(round(interp_fs / target_fs))
    emg_norm = emg_norm[:, ::factor]
    time_axis = emg_trial_times[0, ::factor]

    save_trials(emg_norm, time_axis, output)
    return emg_norm, time_axis
### ---------------------------------------------------- ###
### ------------------ GENERATING KINEMATICS TRIALS ----------------- ###
### ---------------------------------------------------- ###

# Source: ``behData.mat`` — ``vicon_time`` (sample times) and ``use_data`` (marker XYZ).
#
# Step 1 — Load raw Vicon traces (no global resampling; processing is per trial).
#
# Step 2 — Per-trial extraction (``resample_kinematics_trial``), same trial filters as EMG:
#   2a. Keep trials with valid ``move_onset``, condition, and ≥5 Vicon samples in window.
#   2b. Slice Vicon to ``[move_onset - window_pre, move_onset + window_post]``.
#   2c. Re-reference time to move onset; take marker XYZ from ``use_data``.
#   2d. Use ``-X`` and ``Z`` only (drop Y); call them ``x_pos``, ``z_pos``.
#   2e. Linearly interpolate ``x_pos``, ``z_pos`` onto the fixed RNN grid (``dt``).
#   2f. Velocity: ``np.gradient`` of position along the grid → ``x_vel``, ``z_vel``.
#   2g. Stack channels: ``(n_time, 4)`` = [x_pos, z_pos, x_vel, z_vel].
#
# Step 3 — Normalization (``normalize_kinematics_trials``):
#   3a. Flatten all trials × time; compute per-channel mean and std (4 channels).
#   3b. Z-score each channel: ``(y - mean_c) / std_c``; save ``target_mean``, ``target_std``.
#
# Output array ``kinematics``: shape ``(n_trials, n_time, 4)``, plus metadata as for EMG.


def normalize_kinematics_trials(
    kinematics: np.ndarray,
    events: pd.DataFrame,
    fs: float,
    window_pre: float = 1.3,
    *,
    anchor: str = "move_onset",
) -> np.ndarray:
    """Kinematics step 3: subtract prep (pre-go) mean; scale by rounded mean std."""
    sigma = np.round(np.mean(kinematics.std(axis=(0, 1))), 0)
    gocue_index = get_gocue(events, fs, window_pre=window_pre, anchor=anchor)
    out = np.empty_like(kinematics)
    for i in range(kinematics.shape[0]):
        prep_loc = kinematics[i, : gocue_index[i], :]
        prep_loc_mean = np.mean(prep_loc, axis=0)
        out[i] = (kinematics[i, :, :] - prep_loc_mean) / sigma
    return out


def _extract_vicon_xyz_trials(
    beh_path: Path = BEH_PATH,
    *,
    window_pre: float = 1.3,
    window_post: float = 1.0,
    interp_fs: float = 1000.0,
    target_fs: float = 100.0,
    anchor: str = "move_onset",
) -> tuple[np.ndarray, np.ndarray]:
    """Anchor-aligned raw Vicon XYZ (mm) per trial."""
    mat = load_behavior_mat(beh_path)
    vicon_time = mat["vicon_time"].flatten()
    use_data = np.asarray(mat["use_data"], dtype=np.float64)
    events = load_event(beh_path)
    anchors = np.asarray(events[anchor], dtype=np.float64)
    conditions = events["condition"].to_numpy()

    channel_trials = []
    for col in range(3):
        t_fixed, y_fixed = resample_to_frequency(vicon_time, use_data[:, col], fs=interp_fs)
        trials, _trial_times = take_trials(
            t_fixed,
            y_fixed,
            anchors,
            window_pre=window_pre,
            window_post=window_post,
        )
        channel_trials.append(trials)
    xyz_trials = np.stack(channel_trials, axis=-1)
    factor = int(round(interp_fs / target_fs))
    return xyz_trials[:, ::factor, :], conditions


def generate_kinematics_trials_dataset(
    beh_path: Path = BEH_PATH,
    output: Path = KINEMATICS_TRIALS_PATH,
    window_pre: float = RNN_PRE_S,
    window_post: float = RNN_POST_S,
    target_fs: float = 100,
    interp_fs: float = 1000,
    *,
    anchor: str = RNN_ANCHOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Run kinematics steps 1–3 and write ``kinematics_trials.npz``."""

    print(
        f"Loading kinematics from {beh_path} | anchor={anchor} | "
        f"window=[{-window_pre:+.2f}, +{window_post:.2f}]"
    )
    mat = scipy.io.loadmat(beh_path)
    vicon_time = mat["vicon_time"].flatten()
    use_data = mat["use_data"]

    x_time, x_fixed = resample_to_frequency(vicon_time, -use_data[:, 0], fs=interp_fs)
    z_time, z_fixed = resample_to_frequency(vicon_time, use_data[:, 2], fs=interp_fs)

    events = load_event(beh_path)
    anchors = np.asarray(events[anchor], dtype=np.float64)
    x_trials, trial_times = take_trials(
        x_time, x_fixed, anchors, window_pre=window_pre, window_post=window_post
    )
    z_trials, trial_times = take_trials(
        z_time, z_fixed, anchors, window_pre=window_pre, window_post=window_post
    )
    kinematics = np.stack([x_trials, z_trials], axis=-1)

    kin_norm = normalize_kinematics_trials(
        kinematics, events, interp_fs, window_pre=window_pre, anchor=anchor
    )

    factor = int(round(interp_fs / target_fs))
    kin_norm = kin_norm[:, ::factor]
    time_axis = trial_times[0, ::factor]
    xyz_trials = _extract_vicon_xyz_trials(
        beh_path,
        window_pre=window_pre,
        window_post=window_post,
        interp_fs=interp_fs,
        target_fs=target_fs,
        anchor=anchor,
    )[0]
    conditions = events["condition"].to_numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        kinematics=kin_norm,
        time=time_axis,
        xyz=xyz_trials,
        conditions=conditions,
    )
    print(f"Saved {kin_norm.shape[0]} trials → {output}")
    print(f"  kinematics: {kin_norm.shape} | xyz: {xyz_trials.shape} | time: {time_axis.shape}")
    return kin_norm, time_axis


### ---------------------------------------------------- ###
### ------------------ GENERATING VELOCITY TRIALS ----------------- ###
### ---------------------------------------------------- ###
# Source: ``behData.mat`` ``use_data`` cols 3 and 5 (vx, vz in mm/s), with the same
# planar sign convention as kinematics (``x_vel = -vx``, ``z_vel = vz``). Vicon is
# already 100 Hz; trials are anchor-aligned on that grid, normalized like kinematics.


def _extract_planar_velocity_from_mat(
    beh_path: Path = BEH_PATH,
    *,
    window_pre: float = RNN_PRE_S,
    window_post: float = RNN_POST_S,
    target_fs: float = 100,
    anchor: str = RNN_ANCHOR,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Anchor-aligned planar velocity from native ``use_data`` vx/vz columns."""
    mat = load_behavior_mat(beh_path)
    vicon_time = mat["vicon_time"].flatten()
    use_data = mat["use_data"]

    x_time, x_vel = resample_to_frequency(vicon_time, -use_data[:, 3], fs=target_fs)
    z_time, z_vel = resample_to_frequency(vicon_time, use_data[:, 5], fs=target_fs)

    events = load_event(beh_path)
    anchors = np.asarray(events[anchor], dtype=np.float64)
    x_trials, trial_times = take_trials(
        x_time, x_vel, anchors, window_pre=window_pre, window_post=window_post
    )
    z_trials, trial_times = take_trials(
        z_time, z_vel, anchors, window_pre=window_pre, window_post=window_post
    )
    return np.stack([x_trials, z_trials], axis=-1), trial_times[0], events


def _velocity_from_position_gradient(
    beh_path: Path = BEH_PATH,
    *,
    window_pre: float = RNN_PRE_S,
    window_post: float = RNN_POST_S,
    target_fs: float = 100,
    interp_fs: float = 1000,
    anchor: str = RNN_ANCHOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy velocity: ``np.gradient`` of upsampled ``-X`` / ``Z`` position."""
    mat = load_behavior_mat(beh_path)
    vicon_time = mat["vicon_time"].flatten()
    use_data = mat["use_data"]

    x_time, x_fixed = resample_to_frequency(vicon_time, -use_data[:, 0], fs=interp_fs)
    z_time, z_fixed = resample_to_frequency(vicon_time, use_data[:, 2], fs=interp_fs)

    events = load_event(beh_path)
    anchors = np.asarray(events[anchor], dtype=np.float64)
    x_trials, trial_times = take_trials(
        x_time, x_fixed, anchors, window_pre=window_pre, window_post=window_post
    )
    z_trials, _trial_times = take_trials(
        z_time, z_fixed, anchors, window_pre=window_pre, window_post=window_post
    )

    dt = 1.0 / interp_fs
    velocity = np.stack(
        [
            np.gradient(x_trials, dt, axis=1),
            np.gradient(z_trials, dt, axis=1),
        ],
        axis=-1,
    )
    factor = int(round(interp_fs / target_fs))
    return velocity[:, ::factor], trial_times[0, ::factor]


def generate_velocity_trials_dataset(
    beh_path: Path = BEH_PATH,
    output: Path = VELOCITY_TRIALS_PATH,
    window_pre: float = RNN_PRE_S,
    window_post: float = RNN_POST_S,
    target_fs: float = 100,
    *,
    anchor: str = RNN_ANCHOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Write ``behav_velocity_trials.npz`` from native Vicon vx/vz in ``behData.mat``."""

    print(
        f"Loading velocity from {beh_path} | native use_data cols 3,5 | "
        f"anchor={anchor} | window=[{-window_pre:+.2f}, +{window_post:.2f}] | "
        f"fs={target_fs:g} Hz"
    )
    velocity, trial_times, events = _extract_planar_velocity_from_mat(
        beh_path,
        window_pre=window_pre,
        window_post=window_post,
        target_fs=target_fs,
        anchor=anchor,
    )
    vel_norm = normalize_kinematics_trials(
        velocity, events, target_fs, window_pre=window_pre, anchor=anchor
    )
    conditions = events["condition"].to_numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        velocity=vel_norm,
        time=trial_times,
        conditions=conditions,
    )
    print(f"Saved {vel_norm.shape[0]} trials → {output}")
    print(f"  velocity: {vel_norm.shape} | time: {trial_times.shape}")
    return vel_norm, trial_times


def compare_velocity_extraction_methods(
    beh_path: Path = BEH_PATH,
    *,
    window_pre: float = RNN_PRE_S,
    window_post: float = RNN_POST_S,
    target_fs: float = 100,
    anchor: str = RNN_ANCHOR,
) -> dict[str, float | np.ndarray]:
    """Compare native mat vx/vz vs gradient-of-upsampled-position velocity."""
    native, _times, events = _extract_planar_velocity_from_mat(
        beh_path,
        window_pre=window_pre,
        window_post=window_post,
        target_fs=target_fs,
        anchor=anchor,
    )
    gradient, _ = _velocity_from_position_gradient(
        beh_path,
        window_pre=window_pre,
        window_post=window_post,
        target_fs=target_fs,
        anchor=anchor,
    )
    if native.shape != gradient.shape:
        raise ValueError(f"shape mismatch: native {native.shape} vs gradient {gradient.shape}")

    diff = gradient - native
    native_norm = normalize_kinematics_trials(
        native, events, target_fs, window_pre=window_pre, anchor=anchor
    )
    gradient_norm = normalize_kinematics_trials(
        gradient, events, target_fs, window_pre=window_pre, anchor=anchor
    )
    diff_norm = gradient_norm - native_norm

    def _channel_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        flat_a = a.reshape(-1)
        flat_b = b.reshape(-1)
        rmse = float(np.sqrt(np.mean((flat_a - flat_b) ** 2)))
        denom = float(np.std(flat_b) + 1e-12)
        nrmse = rmse / denom
        corr = float(np.corrcoef(flat_a, flat_b)[0, 1])
        peak_a = float(np.max(np.abs(a)))
        peak_b = float(np.max(np.abs(b)))
        return {
            "corr": corr,
            "rmse": rmse,
            "nrmse": nrmse,
            "peak_a": peak_a,
            "peak_b": peak_b,
            "peak_ratio": peak_a / (peak_b + 1e-12),
        }

    per_trial_rmse = np.sqrt(np.mean(diff**2, axis=(1, 2)))
    per_trial_corr = np.array(
        [
            np.corrcoef(native[i].reshape(-1), gradient[i].reshape(-1))[0, 1]
            for i in range(native.shape[0])
        ]
    )
    return {
        "x_vel_raw": _channel_stats(gradient[..., 0], native[..., 0]),
        "z_vel_raw": _channel_stats(gradient[..., 1], native[..., 1]),
        "x_vel_norm": _channel_stats(gradient_norm[..., 0], native_norm[..., 0]),
        "z_vel_norm": _channel_stats(gradient_norm[..., 1], native_norm[..., 1]),
        "trial_rmse_median": float(np.median(per_trial_rmse)),
        "trial_rmse_p95": float(np.percentile(per_trial_rmse, 95)),
        "trial_corr_median": float(np.median(per_trial_corr)),
        "trial_corr_min": float(np.min(per_trial_corr)),
        "max_abs_diff_raw": float(np.max(np.abs(diff))),
        "max_abs_diff_norm": float(np.max(np.abs(diff_norm))),
    }




### ---------------------------------------------------- ###
### ------------------ BUILDING NKT TRIALS ----------------- ###
### ---------------------------------------------------- ###

# ``NKT_158.mat`` stores 158 neurons; indices 1–40 are from another monkey.
# Keep MATLAB neurons 41–158 → Python slice ``[40:158]`` on the neuron axis.
NKT_NEURON_START = 40
NKT_NEURON_STOP = 158


def _mean_bin_nkt(
    nkt: np.ndarray,
    source_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Downsample NKT firing rates by averaging samples within target-rate time bins."""
    if target_fs <= 0:
        raise ValueError(f"target_fs must be positive, got {target_fs}")
    if target_fs > source_fs:
        raise ValueError(f"target_fs ({target_fs}) cannot exceed source_fs ({source_fs})")

    n_time = nkt.shape[-1]
    mo_idx = int(round(NKT_MAT_MO_PRE_S * source_fs))
    sample_times = (np.arange(n_time) - mo_idx) / source_fs
    dt_out = 1.0 / target_fs
    # Relabel around corrected MO (event.csv −150 ms): same samples, new zero.
    mo_shift_s = NKT_MAT_MO_PRE_S - MO_PRE_S
    sample_times = sample_times + mo_shift_s
    window_pre = MO_PRE_S
    window_post = MO_POST_S
    bin_starts = np.arange(-window_pre, window_post, dt_out)

    out = np.empty((nkt.shape[0], nkt.shape[1], len(bin_starts)), dtype=np.float64)
    for i, start in enumerate(bin_starts):
        stop = start + dt_out
        mask = (sample_times >= start) & (sample_times < stop)
        if not np.any(mask):
            raise ValueError(f"No NKT samples found in bin [{start:.6f}, {stop:.6f})")
        out[:, :, i] = nkt[:, :, mask].mean(axis=-1)
    return out


def build_nkt_18conditions(
    nkt_path: Path = NKT_PATH,
    events_output: Path | None = None,
    trials_output: Path | None = None,
    cond_ids: Optional[Iterable[int]] = None,
    target_fs: float = 100.0,
    window_pre: float = MO_PRE_S,
    window_post: float = MO_POST_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter NKT to neurons 41–158 and conditions 1–18; downsample; save CSV + ``.npz``."""
    if not nkt_path.exists():
        raise FileNotFoundError(f"Missing NKT file: {nkt_path}")
    if cond_ids is None:
        cond_ids = range(1, 19)

    data_dir = nkt_path.parent
    events_output = events_output or NKT_EVENT_18CONDITIONS_PATH
    trials_output = trials_output or NKT_MO_TRIALS_PATH

    # step 2: load the nkt data
    with h5py.File(nkt_path, "r") as f:
        nkt_raw = np.array(f["NKT"])  # (T, K, N) @ 1 kHz
        event = np.array(f["event"]).T  # (K, 11)

    nkt = nkt_raw.transpose(2, 1, 0)  # (N, K, T)
    nkt = nkt[NKT_NEURON_START:NKT_NEURON_STOP]  # MATLAB neurons 41–158 only
    conditions = event[:, EVENT_COL["condition"]].astype(int)

    cond_ids_set = {int(c) for c in cond_ids}
    mask = np.isin(conditions, list(cond_ids_set))
    nkt = nkt[:, mask, :]
    conditions = conditions[mask]
    event = event[mask]

    nkt_ds = _mean_bin_nkt(nkt, NKT_SOURCE_FS, target_fs)  # (N, K, T)
    dt = 1.0 / target_fs
    time_axis = _fixed_move_onset_grid(window_pre, window_post, dt)
    nkt_trials = np.transpose(nkt_ds, (1, 2, 0))  # (n_trials, n_time, n_neurons)

    events_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(event, columns=list(EVENT_COL)).to_csv(events_output, index=False)
    save_trials(nkt_trials, time_axis, trials_output, value_key="nkt")
    print(f"Saved filtered events → {events_output}")
    print(f"  neurons: {NKT_NEURON_START + 1}–{NKT_NEURON_STOP} (n={nkt_trials.shape[-1]})")

    return nkt_trials, conditions, event, time_axis


def load_NKT_18conditions(
    nkt_path: Path = NKT_PATH,
    trials_path: Path | None = None,
    events_path: Path | None = None,
    *,
    align: str = "mo",
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load filtered 100 Hz NKT trials and events from disk.

    ``align='mo'`` → ``nkt_trials_18conditions_mo.npz``;
    ``align='go'`` → ``nkt_trials_18conditions_go.npz``.
    Falls back to legacy ``nkt_trials_18conditions.npz`` for MO if ``_mo`` is missing.
    """
    from drnn.data.data_utils import nkt_events_path, nkt_trials_path

    data_dir = nkt_path.parent
    if trials_path is None:
        trials_path = nkt_trials_path(align)  # type: ignore[arg-type]
        legacy = data_dir / "nkt_trials_18conditions.npz"
        if align == "mo" and not trials_path.exists() and legacy.exists():
            trials_path = legacy
    events_path = events_path or nkt_events_path()
    if not events_path.exists():
        events_path = data_dir / "nkt_event_18conditions.csv"
    if not trials_path.exists():
        raise FileNotFoundError(
            f"Missing {trials_path}. Run build_nkt_18conditions() / build_nkt_go_aligned() first."
        )
    if not events_path.exists():
        raise FileNotFoundError(
            f"Missing {events_path}. Run build_nkt_18conditions() first."
        )

    nkt_trials = np.load(trials_path)["nkt"]  # (K, T, N) @ target_fs
    event = pd.read_csv(events_path)
    return nkt_trials, event


def build_nkt_go_aligned(
    *,
    nkt_path: Path = NKT_PATH,
    mo_trials_path: Path | None = None,
    mo_events_path: Path | None = None,
    trials_output: Path = NKT_GO_TRIALS_PATH,
    events_output: Path = NKT_EVENT_18CONDITIONS_PATH,
    window_pre: float = GO_COMPARE_PRE_S,
    window_post: float = GO_COMPARE_POST_S,
    dt: float = DT,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Slice MO-aligned NKT to a fixed go-aligned window (all trials; max shared range)."""
    rates, event = load_NKT_18conditions(
        nkt_path, mo_trials_path, mo_events_path, align="mo"
    )
    n_pre = int(round(window_pre / dt))
    n_post = int(round(window_post / dt))
    n_out = n_pre + n_post
    mo_idx = int(round(MO_PRE_S / dt))
    rt = event["move_onset"].to_numpy(dtype=np.float64) - event["go"].to_numpy(dtype=np.float64)
    go_idx = mo_idx - np.round(rt / dt).astype(int)

    starts = go_idx - n_pre
    stops = go_idx + n_post
    if np.any(starts < 0) or np.any(stops > rates.shape[1]):
        bad = int(np.sum((starts < 0) | (stops > rates.shape[1])))
        raise ValueError(
            f"Go window [-{window_pre}, +{window_post}] does not fit {bad} NKT trials "
            f"(go_idx min/max={go_idx.min()}/{go_idx.max()}, T={rates.shape[1]})"
        )

    out = np.empty((rates.shape[0], n_out, rates.shape[2]), dtype=np.float64)
    for i in range(rates.shape[0]):
        out[i] = rates[i, starts[i] : stops[i]]

    time_axis = (np.arange(n_out) - n_pre) * dt
    trials_output.parent.mkdir(parents=True, exist_ok=True)
    if not events_output.exists():
        event.to_csv(events_output, index=False)
    save_trials(out, time_axis, trials_output, value_key="nkt")
    print(
        f"Go-aligned NKT: {out.shape} | window=[-{window_pre}, +{window_post}] | "
        f"saved → {trials_output}"
    )
    return out, event, time_axis


def build_nkt_19_36conditions(
    nkt_path: Path = NKT_PATH,
    events_output: Path | None = None,
    trials_output: Path | None = None,
    target_fs: float = 100.0,
    window_pre: float = MO_PRE_S,
    window_post: float = MO_POST_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter NKT to neurons 41–158 and conditions 19–36; downsample; save CSV + ``.npz``."""
    return build_nkt_18conditions(
        nkt_path=nkt_path,
        events_output=events_output or NKT_EVENT_19_36CONDITIONS_PATH,
        trials_output=trials_output or NKT_MO_TRIALS_19_36_PATH,
        cond_ids=EXTENDED_CONDITION_IDS,
        target_fs=target_fs,
        window_pre=window_pre,
        window_post=window_post,
    )


def build_nkt_go_aligned_19_36(
    *,
    nkt_path: Path = NKT_PATH,
    mo_trials_path: Path | None = None,
    mo_events_path: Path | None = None,
    trials_output: Path = NKT_GO_TRIALS_19_36_PATH,
    events_output: Path = NKT_EVENT_19_36CONDITIONS_PATH,
    window_pre: float = GO_COMPARE_PRE_S,
    window_post: float = GO_COMPARE_POST_S,
    dt: float = DT,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Slice MO-aligned 19–36 NKT to the go-aligned compare window (edge-pad if needed)."""
    rates, event = load_NKT_18conditions(
        nkt_path,
        mo_trials_path or NKT_MO_TRIALS_19_36_PATH,
        mo_events_path or NKT_EVENT_19_36CONDITIONS_PATH,
        align="mo",
    )
    n_pre = int(round(window_pre / dt))
    n_post = int(round(window_post / dt))
    n_out = n_pre + n_post
    mo_idx = int(round(MO_PRE_S / dt))
    rt = event["move_onset"].to_numpy(dtype=np.float64) - event["go"].to_numpy(dtype=np.float64)
    go_idx = mo_idx - np.round(rt / dt).astype(int)
    starts = go_idx - n_pre
    t_len = rates.shape[1]

    n_pad_left = int(np.sum(starts < 0))
    n_pad_right = int(np.sum(starts + n_out > t_len))
    if n_pad_left or n_pad_right:
        print(
            f"19–36 go align: edge-pad {n_pad_left} trials (before MO window) "
            f"and {n_pad_right} trials (after MO window, T={t_len})"
        )

    out = np.empty((rates.shape[0], n_out, rates.shape[2]), dtype=np.float64)
    for i in range(rates.shape[0]):
        first = rates[i, 0]
        last = rates[i, t_len - 1]
        start = int(starts[i])
        for j in range(n_out):
            ti = start + j
            if ti < 0:
                out[i, j] = first
            elif ti >= t_len:
                out[i, j] = last
            else:
                out[i, j] = rates[i, ti]

    time_axis = (np.arange(n_out) - n_pre) * dt
    trials_output.parent.mkdir(parents=True, exist_ok=True)
    if not events_output.exists():
        event.to_csv(events_output, index=False)
    save_trials(out, time_axis, trials_output, value_key="nkt")
    print(
        f"Go-aligned NKT (19–36): {out.shape} | window=[-{window_pre}, +{window_post}] | "
        f"saved → {trials_output}"
    )
    return out, event, time_axis




### ---------------------------------------------------- ###
### ------------------ GENERATING PCA INPUT SPEC ----------------- ###
### ---------------------------------------------------- ###
# Source: NKT neural recordings (via ``build_nkt_18conditions`` + ``load_NKT_18conditions``).
# Neurons are restricted to MATLAB indices 41–158 (118 neurons) before PCA fitting.
# Fitting logic in ``generate_pca_input_spec``; normalization below.
#
# Step 1 — Load NKT, align to movement onset, downsample to ``target_fs`` (100 Hz).
#
# Step 2 — Per trial, extract sequence-cue display window (cue_on → cue_on + CUE_DUR):
#   2a. MO-aligned NKT window ``[-window_pre, +window_post]``.
#   2b. Clip to grid; average whatever portion of the 400 ms cue is available.
#
# Step 3 — Condition-level average across trials.
#
# Step 4 — PCA across all 36 conditions; split save 1–18 (RNN training) and 19–36.
#
# Step 5 — Normalization: one global max-abs scale over all 36 × PC entries.
#
# At training time, ``build_pca_trial_inputs`` tiles each condition's PC vector onto
# the pre-go segment and appends a fixation channel (not stored in this .npz).


def load_pca_input_spec(path: Path = PCA_RNN_SPEC_PATH) -> np.lib.npyio.NpzFile:
    pca_spec = _load_trials_npz(path)
    return pca_spec["cond_pc_vector"]


def pca_spec_from_npz(
    data: np.lib.npyio.NpzFile,
    cond_ids: Optional[Iterable[int]] = None,
    window_post: float = MO_POST_S,
) -> dict[str, object]:
    """Reconstruct the spec dict expected by ``build_pca_trial_inputs``."""
    cond_ids = list(cond_ids) if cond_ids is not None else list(CONDITION_IDS)
    cond_pc = np.asarray(data["cond_pc_vector"], dtype=np.float64)
    if cond_pc.shape[0] != len(cond_ids):
        raise ValueError(
            f"cond_pc_vector has {cond_pc.shape[0]} rows but expected {len(cond_ids)} conditions"
        )
    return {
        "cond_pc_vector": {
            int(cid): cond_pc[i] for i, cid in enumerate(cond_ids)
        },
        "n_components": int(cond_pc.shape[1]),
        "window_post": float(window_post),
    }



def normalize_pca_pc_vectors(
    cond_pc_vector: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Scale PC scores uniformly so ``max(|pc|) == 1`` (values in ``[-1, 1]``).

    Uses one global factor on all condition × PC entries, so relative geometry in
    PC space (angles, pairwise differences) is unchanged.
    """
    values = np.asarray(cond_pc_vector, dtype=np.float64)
    scale = float(np.max(np.abs(values)))
    if scale < eps:
        scale = 1.0
    stats = {"mean": 0.0, "scale": scale}
    return values / scale, stats





def generate_pca_input_spec(
    nkt_path: Path = NKT_PATH,
    output: Path = PCA_RNN_SPEC_PATH,
    *,
    target_fs: float = 100.0,
    n_components: int = 5,
    window_pre: float = 1.3,
    window_post: float = 1.0,
) -> Path:
    """Fit PCA on all 36 conditions; save the 1–18 slice (see ``generate_pca_input_specs``)."""
    del window_post
    output_18, _ = generate_pca_input_specs(
        nkt_path,
        output_18=output,
        target_fs=target_fs,
        n_components=n_components,
        window_pre=window_pre,
    )
    return output_18


def generate_pca_input_spec_19_36(
    nkt_path: Path = NKT_PATH,
    output: Path = PCA_INPUT_SPEC_19_36_PATH,
    *,
    target_fs: float = 100.0,
    n_components: int = 6,
    window_pre: float = 1.3,
) -> Path:
    """Fit PCA on all 36 conditions; save the 19–36 slice (see ``generate_pca_input_specs``)."""
    _, output_19_36 = generate_pca_input_specs(
        nkt_path,
        output_19_36=output,
        target_fs=target_fs,
        n_components=n_components,
        window_pre=window_pre,
    )
    return output_19_36


PCA_INPUT_SPEC_36_PATH = rnn_run_dir("velocity_cue_short_until_go") / "pca_input_spec_36.npz"


def _load_nkt_all_conditions(
    nkt_path: Path = NKT_PATH,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load 36-condition MO-aligned NKT (build cache if missing)."""
    trials_path = NKT_TRIALS_36CONDITIONS_PATH
    events_path = NKT_EVENT_36CONDITIONS_PATH
    if not trials_path.exists() or not events_path.exists():
        build_nkt_18conditions(
            nkt_path,
            events_output=events_path,
            trials_output=trials_path,
            cond_ids=ALL_CONDITION_IDS,
        )
    return load_NKT_18conditions(
        nkt_path, trials_path=trials_path, events_path=events_path, align="mo"
    )


def _cue_window_condition_prep(
    nkt: np.ndarray,
    event: pd.DataFrame,
    cond_ids: Iterable[int],
    *,
    target_fs: float = 100.0,
    window_pre: float = 1.3,
) -> dict[int, np.ndarray]:
    """Condition-mean NKT in the sequence-cue window (same recipe as ``generate_pca_input_spec``)."""
    conditions = event.loc[:, "condition"].astype(int)
    n_trials, n_time, _n_neurons = nkt.shape
    seqcue_on_index, seqcue_off_index = get_seqcue(
        event, fs=target_fs, window_pre=window_pre
    )
    trial_prep_mean: Dict[int, np.ndarray] = {}
    skipped = 0
    for trial_idx in range(n_trials):
        start = max(0, int(seqcue_on_index[trial_idx]))
        stop = min(n_time, int(seqcue_off_index[trial_idx]))
        if stop <= start:
            skipped += 1
            continue
        trial_prep_mean[trial_idx] = nkt[trial_idx, start:stop, :].mean(axis=0)
    if skipped:
        print(f"   -> skipped {skipped}/{n_trials} trials with no cue window on MO grid")

    cond_prep_activity: dict[int, np.ndarray] = {}
    cond_arr = conditions.to_numpy()
    for cid in cond_ids:
        mask = cond_arr == cid
        trial_vecs = [
            trial_prep_mean[i] for i in np.where(mask)[0] if i in trial_prep_mean
        ]
        if not trial_vecs:
            continue
        cond_prep_activity[int(cid)] = np.stack(trial_vecs, axis=0).mean(axis=0)

    missing = set(int(c) for c in cond_ids) - set(cond_prep_activity.keys())
    if missing:
        raise ValueError(
            f"NKT missing valid preparatory trials for conditions: {sorted(missing)}"
        )
    return cond_prep_activity


def _load_prep_all_conditions(
    nkt_path: Path = NKT_PATH,
    *,
    target_fs: float = 100.0,
    window_pre: float = 1.3,
) -> dict[int, np.ndarray]:
    """Cue-window condition-mean prep activity for all 36 conditions."""
    build_nkt_18conditions(nkt_path)
    build_nkt_19_36conditions(nkt_path)
    nkt18, event18 = load_NKT_18conditions(
        nkt_path, NKT_MO_TRIALS_PATH, NKT_EVENT_18CONDITIONS_PATH, align="mo"
    )
    nkt36, event36 = load_NKT_18conditions(
        nkt_path, NKT_MO_TRIALS_19_36_PATH, NKT_EVENT_19_36CONDITIONS_PATH, align="mo"
    )
    prep18 = _cue_window_condition_prep(
        nkt18, event18, CONDITION_IDS, target_fs=target_fs, window_pre=window_pre
    )
    prep36 = _cue_window_condition_prep(
        nkt36, event36, EXTENDED_CONDITION_IDS, target_fs=target_fs, window_pre=window_pre
    )
    return {**prep18, **prep36}


def generate_pca_input_specs(
    nkt_path: Path = NKT_PATH,
    output_18: Path = PCA_RNN_SPEC_PATH,
    output_19_36: Path = PCA_INPUT_SPEC_19_36_PATH,
    *,
    target_fs: float = 100.0,
    n_components: int = 6,
    window_pre: float = 1.3,
) -> tuple[Path, Path]:
    """Fit PCA on all 36 conditions; save 1–18 and 19–36 specs with shared scaling."""
    all_ids = list(ALL_CONDITION_IDS)
    wang_ids = list(CONDITION_IDS)
    ext_ids = list(EXTENDED_CONDITION_IDS)

    prep = _load_prep_all_conditions(
        nkt_path, target_fs=target_fs, window_pre=window_pre
    )
    n_neurons = int(next(iter(prep.values())).shape[0])
    cond_matrix = np.stack([prep[cid] for cid in all_ids], axis=0)
    n_comp = min(n_components, n_neurons, len(all_ids))
    if n_comp < 1:
        raise ValueError("Cannot fit PCA with fewer than 1 component")

    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(cond_matrix)
    var_ratio = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)

    print("--- Normalizing PCA PC vectors (all 36 conditions) ---")
    scores_norm, pc_stats = normalize_pca_pc_vectors(scores)
    scale = float(pc_stats["scale"])
    print(
        f"   -> global max-abs scale | pc_scale={scale:.4f} "
        f"| max|pc|={np.max(np.abs(scores_norm)):.4f}"
    )

    n_wang = len(wang_ids)
    scores_18 = scores_norm[:n_wang]
    scores_19_36 = scores_norm[n_wang:]
    fit_cond_ids = np.asarray(all_ids, dtype=np.int32)

    output_18.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_18,
        cond_pc_vector=scores_18,
        cond_ids=np.asarray(wang_ids, dtype=np.int32),
        explained_variance_ratio=var_ratio,
        pc_scale=np.asarray(scale, dtype=np.float64),
        fit_condition_ids=fit_cond_ids,
    )
    np.savez(
        output_19_36,
        cond_pc_vector=scores_19_36,
        cond_ids=np.asarray(ext_ids, dtype=np.int32),
        explained_variance_ratio=var_ratio,
        pc_scale=np.asarray(scale, dtype=np.float64),
        fit_condition_ids=fit_cond_ids,
    )

    print(f"Saved PCA input spec (1–18) → {output_18}")
    print(
        f"  cond_pc_vector: {scores_18.shape} | {n_comp} PCs | "
        f"var all36: {float(var_ratio.sum()) * 100:.1f}% | pc_scale: {scale:.4f}"
    )
    print(f"Saved PCA input spec (19–36) → {output_19_36}")
    print(
        f"  cond_pc_vector: {scores_19_36.shape} | {n_comp} PCs | "
        f"max|pc| 19–36={np.max(np.abs(scores_19_36)):.4f}"
    )
    return output_18, output_19_36


def project_pca_input_all_conditions(
    nkt_path: Path = NKT_PATH,
    output: Path | None = None,
    *,
    n_components: int = 6,
    target_fs: float = 100.0,
    window_pre: float = 1.3,
) -> dict[str, np.ndarray | Path | float]:
    """Fit PCA on all 36 conditions; write combined 36-row spec (e.g. for plotting)."""
    all_ids = list(ALL_CONDITION_IDS)
    output = Path(output) if output is not None else PCA_INPUT_SPEC_36_PATH

    prep = _load_prep_all_conditions(
        nkt_path, target_fs=target_fs, window_pre=window_pre
    )
    n_neurons = int(next(iter(prep.values())).shape[0])
    cond_matrix = np.stack([prep[cid] for cid in all_ids], axis=0)
    n_comp = min(n_components, n_neurons, len(all_ids))
    if n_comp < 1:
        raise ValueError("Cannot fit PCA with fewer than 1 component")

    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(cond_matrix)
    all_norm, pc_stats = normalize_pca_pc_vectors(scores)
    scale = float(pc_stats["scale"])
    var_ratio = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    cond_ids = np.asarray(all_ids, dtype=np.int32)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        cond_pc_vector=all_norm,
        cond_ids=cond_ids,
        explained_variance_ratio=var_ratio,
        pc_scale=np.asarray(scale, dtype=np.float64),
        fit_condition_ids=cond_ids,
    )
    print(f"Saved 36-condition PCA input spec → {output}")
    print(
        f"  cond_pc_vector: {all_norm.shape} | {n_comp} PCs | "
        f"var all36: {float(var_ratio.sum()) * 100:.1f}% | "
        f"pc_scale: {scale:.4f} | "
        f"max|pc| all36={np.max(np.abs(all_norm)):.4f}"
    )
    return {
        "cond_pc_vector": all_norm,
        "cond_ids": cond_ids,
        "explained_variance_ratio": var_ratio,
        "pc_scale": scale,
        "output": output,
    }


