"""NKT window means and PCA for supp2_pca_input (self-contained analysis helpers)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from drnn.constants import (
    ALL_CONDITION_IDS,
    EXTENDED_CONDITION_IDS,
    NKT_EVENT_18CONDITIONS_PATH,
    NKT_EVENT_19_36CONDITIONS_PATH,
    NKT_MO_TRIALS_19_36_PATH,
    NKT_MO_TRIALS_PATH,
    NKT_PATH,
    PCA_RNN_SPEC_PATH,
    CONDITION_IDS,
)
from drnn.data.generation import (
    build_nkt_18conditions,
    build_nkt_19_36conditions,
    get_gocue,
    get_seqcue,
    load_NKT_18conditions,
    normalize_pca_pc_vectors,
)

SUPP2_DIR = Path(__file__).resolve().parent
PREP_SPEC_NPZ = SUPP2_DIR / "conditional_input_pca_prep_all36.npz"

TARGET_FS = 100.0
WINDOW_PRE = 1.3
ANCHOR = "move_onset"
DEFAULT_N_COMPONENTS = 6
PREP_WINDOW_LABEL = "seqcue_off_to_go_cue_exclusive"


def _ensure_mo_nkt(nkt_path: Path = NKT_PATH) -> None:
    build_nkt_18conditions(nkt_path)
    build_nkt_19_36conditions(nkt_path)


def load_mo_nkt_blocks(
    nkt_path: Path = NKT_PATH,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame]:
    """MO-aligned 18- and 19–36-condition NKT blocks."""
    _ensure_mo_nkt(nkt_path)
    nkt18, event18 = load_NKT_18conditions(
        nkt_path,
        NKT_MO_TRIALS_PATH,
        NKT_EVENT_18CONDITIONS_PATH,
        align="mo",
    )
    nkt36, event36 = load_NKT_18conditions(
        nkt_path,
        NKT_MO_TRIALS_19_36_PATH,
        NKT_EVENT_19_36CONDITIONS_PATH,
        align="mo",
    )
    return nkt18, event18, nkt36, event36


def cue_window_condition_means(
    nkt: np.ndarray,
    event: pd.DataFrame,
    cond_ids: Iterable[int],
    *,
    target_fs: float = TARGET_FS,
    window_pre: float = WINDOW_PRE,
) -> dict[int, np.ndarray]:
    """Condition-mean NKT in [seqcue_on, seqcue_off) — matches training PCA input spec."""
    conditions = event.loc[:, "condition"].astype(int)
    n_trials, n_time, _n_neurons = nkt.shape
    seqcue_on_index, seqcue_off_index = get_seqcue(
        event, fs=target_fs, window_pre=window_pre, anchor=ANCHOR
    )
    trial_means: dict[int, np.ndarray] = {}
    skipped = 0
    for trial_idx in range(n_trials):
        start = max(0, int(seqcue_on_index[trial_idx]))
        stop = min(n_time, int(seqcue_off_index[trial_idx]))
        if stop <= start:
            skipped += 1
            continue
        trial_means[trial_idx] = nkt[trial_idx, start:stop, :].mean(axis=0)
    if skipped:
        print(f"   -> skipped {skipped}/{n_trials} trials with empty cue window")

    cond_arr = conditions.to_numpy()
    cond_activity: dict[int, np.ndarray] = {}
    for cid in cond_ids:
        mask = cond_arr == cid
        vecs = [trial_means[i] for i in np.where(mask)[0] if i in trial_means]
        if not vecs:
            continue
        cond_activity[int(cid)] = np.stack(vecs, axis=0).mean(axis=0)

    missing = {int(c) for c in cond_ids} - set(cond_activity.keys())
    if missing:
        raise ValueError(
            f"NKT missing valid cue-window trials for conditions: {sorted(missing)}"
        )
    return cond_activity


def load_cue_window_prep_all_conditions(
    nkt_path: Path = NKT_PATH,
    *,
    target_fs: float = TARGET_FS,
    window_pre: float = WINDOW_PRE,
) -> dict[int, np.ndarray]:
    nkt18, event18, nkt36, event36 = load_mo_nkt_blocks(nkt_path)
    prep18 = cue_window_condition_means(
        nkt18, event18, CONDITION_IDS, target_fs=target_fs, window_pre=window_pre
    )
    prep36 = cue_window_condition_means(
        nkt36,
        event36,
        EXTENDED_CONDITION_IDS,
        target_fs=target_fs,
        window_pre=window_pre,
    )
    return {**prep18, **prep36}


def fit_cue_window_pca_spec(
    nkt_path: Path = NKT_PATH,
    *,
    n_components: int = DEFAULT_N_COMPONENTS,
    target_fs: float = TARGET_FS,
    window_pre: float = WINDOW_PRE,
) -> dict[str, np.ndarray]:
    """PCA on 36 cue-window condition means (training recipe)."""
    all_ids = list(ALL_CONDITION_IDS)
    wang_ids = list(CONDITION_IDS)
    prep = load_cue_window_prep_all_conditions(
        nkt_path, target_fs=target_fs, window_pre=window_pre
    )
    n_neurons = int(next(iter(prep.values())).shape[0])
    cond_matrix = np.stack([prep[cid] for cid in all_ids], axis=0)
    n_comp = min(n_components, n_neurons, len(all_ids))
    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(cond_matrix)
    scores_norm, pc_stats = normalize_pca_pc_vectors(scores)
    return {
        "cond_pc_vector_all36": scores_norm,
        "cond_pc_vector_18": scores_norm[: len(wang_ids)],
        "cond_ids_all36": np.asarray(all_ids, dtype=np.int32),
        "cond_ids_18": np.asarray(wang_ids, dtype=np.int32),
        "explained_variance_ratio": np.asarray(
            pca.explained_variance_ratio_, dtype=np.float64
        ),
        "pc_scale": np.asarray(float(pc_stats["scale"]), dtype=np.float64),
    }


def verify_against_training_spec(
    path: Path = PCA_RNN_SPEC_PATH,
    nkt_path: Path = NKT_PATH,
) -> dict[str, float]:
    """Recompute cue-window PCA and compare to ``nkt_pca_input_spec.npz`` (18 conditions)."""
    saved = np.load(path)
    saved_scores = np.asarray(saved["cond_pc_vector"], dtype=np.float64)
    saved_ids = np.asarray(saved["cond_ids"], dtype=np.int32)
    recomputed = fit_cue_window_pca_spec(nkt_path)
    rec_scores = recomputed["cond_pc_vector_18"]
    if saved_scores.shape != rec_scores.shape:
        raise ValueError(
            f"Shape mismatch: saved {saved_scores.shape} vs recomputed {rec_scores.shape}"
        )
    max_abs = float(np.max(np.abs(saved_scores - rec_scores)))
    saved_scale = float(np.asarray(saved["pc_scale"]).item())
    rec_scale = float(recomputed["pc_scale"].item())
    print(
        f"Cue-window PCA verify vs {path.name} | "
        f"conditions={list(saved_ids)} | max|Δ|={max_abs:.6e} | "
        f"pc_scale saved={saved_scale:.6f} recomputed={rec_scale:.6f}"
    )
    return {"max_abs_diff": max_abs, "pc_scale_saved": saved_scale, "pc_scale_recomputed": rec_scale}


def prep_window_trial_means(
    nkt: np.ndarray,
    event: pd.DataFrame,
    *,
    target_fs: float = TARGET_FS,
    window_pre: float = WINDOW_PRE,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial mean firing in [seqcue_off, go) on the MO grid."""
    conditions = event.loc[:, "condition"].astype(int).to_numpy()
    n_trials, n_time, _n_neurons = nkt.shape
    _seqcue_on, seqcue_off_index = get_seqcue(
        event, fs=target_fs, window_pre=window_pre, anchor=ANCHOR
    )
    go_index = get_gocue(
        event, fs=target_fs, window_pre=window_pre, anchor=ANCHOR
    )
    rows: list[np.ndarray] = []
    conds: list[int] = []
    skipped = 0
    for trial_idx in range(n_trials):
        start = max(0, int(seqcue_off_index[trial_idx]))
        stop = min(n_time, int(go_index[trial_idx]))
        if stop <= start:
            skipped += 1
            continue
        rows.append(nkt[trial_idx, start:stop, :].mean(axis=0))
        conds.append(int(conditions[trial_idx]))
    if skipped:
        print(f"   -> skipped {skipped}/{n_trials} trials with empty prep window")
    if not rows:
        raise ValueError("No valid prep-window trials")
    return np.stack(rows, axis=0), np.asarray(conds, dtype=np.int32)


def load_prep_window_trial_means(
    nkt_path: Path = NKT_PATH,
    *,
    target_fs: float = TARGET_FS,
    window_pre: float = WINDOW_PRE,
) -> tuple[np.ndarray, np.ndarray]:
    nkt18, event18, nkt36, event36 = load_mo_nkt_blocks(nkt_path)
    x18, c18 = prep_window_trial_means(
        nkt18, event18, target_fs=target_fs, window_pre=window_pre
    )
    x36, c36 = prep_window_trial_means(
        nkt36, event36, target_fs=target_fs, window_pre=window_pre
    )
    return np.concatenate([x18, x36], axis=0), np.concatenate([c18, c36], axis=0)


def condition_mean_pc_scores(
    trial_scores: np.ndarray,
    conditions: np.ndarray,
    cond_ids: Iterable[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean PC coordinates across trials within each condition."""
    cond_ids_list = list(cond_ids) if cond_ids is not None else list(ALL_CONDITION_IDS)
    conditions = np.asarray(conditions, dtype=int)
    rows: list[np.ndarray] = []
    out_ids: list[int] = []
    for cid in cond_ids_list:
        mask = conditions == int(cid)
        if not np.any(mask):
            raise ValueError(f"No trials for condition {cid}")
        rows.append(trial_scores[mask].mean(axis=0))
        out_ids.append(int(cid))
    return np.stack(rows, axis=0), np.asarray(out_ids, dtype=np.int32)


def fit_prep_window_pca_spec(
    nkt_path: Path = NKT_PATH,
    *,
    n_components: int = DEFAULT_N_COMPONENTS,
    target_fs: float = TARGET_FS,
    window_pre: float = WINDOW_PRE,
) -> dict[str, np.ndarray | str]:
    """PCA on prep-window trial means; condition points = mean PC scores across trials."""
    trial_means, conditions = load_prep_window_trial_means(
        nkt_path, target_fs=target_fs, window_pre=window_pre
    )
    n_trials, n_neurons = trial_means.shape
    n_comp = min(n_components, n_neurons, n_trials)
    if n_comp < 1:
        raise ValueError("Cannot fit PCA with fewer than 1 component")

    pca = PCA(n_components=n_comp)
    trial_scores = pca.fit_transform(trial_means)
    cond_scores, cond_ids = condition_mean_pc_scores(trial_scores, conditions)
    cond_scores_norm, pc_stats = normalize_pca_pc_vectors(cond_scores)
    var_ratio = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)

    print(
        f"Prep-window PCA ({PREP_WINDOW_LABEL}) | trials={n_trials} | "
        f"{n_comp} PCs | var explained {float(var_ratio.sum()) * 100:.1f}% | "
        f"pc_scale={float(pc_stats['scale']):.4f}"
    )

    return {
        "cond_pc_vector": cond_scores_norm,
        "cond_ids": cond_ids,
        "explained_variance_ratio": var_ratio,
        "pc_scale": np.asarray(float(pc_stats["scale"]), dtype=np.float64),
        "window_label": PREP_WINDOW_LABEL,
        "n_trials_fit": np.asarray(n_trials, dtype=np.int32),
    }


def save_prep_window_spec(
    spec: dict[str, np.ndarray | str],
    path: Path = PREP_SPEC_NPZ,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    window_label = spec["window_label"]
    assert isinstance(window_label, str)
    np.savez(
        path,
        cond_pc_vector=np.asarray(spec["cond_pc_vector"], dtype=np.float64),
        cond_ids=np.asarray(spec["cond_ids"], dtype=np.int32),
        explained_variance_ratio=np.asarray(
            spec["explained_variance_ratio"], dtype=np.float64
        ),
        pc_scale=np.asarray(spec["pc_scale"], dtype=np.float64),
        window_label=np.asarray(window_label),
        n_trials_fit=np.asarray(spec["n_trials_fit"], dtype=np.int32),
    )
    print(f"Saved prep-window spec → {path}")
    return path
