"""Shared repo constants: data paths, timing, Wang conditions, RNN artifact layout."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

# =============================================================================
# 1. Repo discovery
# =============================================================================


def _find_repo_root(start: Path) -> Path:
    for path in (start, *start.parents):
        if (path / "pyproject.toml").is_file():
            return path
    raise RuntimeError(f"Could not locate repo root from {start}")


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = _find_repo_root(PACKAGE_DIR)

# =============================================================================
# 2. Data paths
# =============================================================================

DATA_DIR = REPO_ROOT / "a_data"
SOURCE_DIR = DATA_DIR / "source"
BEHAV_DIR = DATA_DIR / "behav"
NKT_DIR = DATA_DIR / "nkt"
OUTPUTS_DIR = REPO_ROOT / "c_outputs"
EXPERIMENTS_DIR = REPO_ROOT / "d_experiments"
FIG4_JPCA_DIR = EXPERIMENTS_DIR / "fig4_jpca"

CANONICAL_SEED = 44
SEEDS = (CANONICAL_SEED,)
UNTIL_GO_SEEDS = SEEDS


def seed_run_dir(tag: str, seed: int) -> Path:
    """Per-seed run directory ``c_outputs/{tag}/seed_{seed:04d}/``."""
    return OUTPUTS_DIR / tag / f"seed_{seed:04d}"


def resolve_output_tag_from_run_dir(run_dir: Path) -> str:
    """Grid output tag from ``c_outputs/{tag}/`` or ``.../{tag}/.../seed_XXXX/``."""
    resolved = run_dir.resolve()
    if resolved.name.startswith("seed_"):
        for parent in resolved.parents:
            if parent.parent == OUTPUTS_DIR:
                return parent.name
    # legacy: c_outputs/{tag}/seeds/seed_XXXX/
    if resolved.parent.name == "seeds" and resolved.name.startswith("seed_"):
        return resolved.parent.parent.name
    return resolved.name


def run_analysis_dir(tag: str) -> Path:
    """Per-model analysis NPZ directory under ``c_outputs/{tag}/analysis/``."""
    return OUTPUTS_DIR / tag / "analysis"


def run_figures_dir(tag: str) -> Path:
    """Per-model figure directory under ``c_outputs/{tag}/figures/``."""
    return OUTPUTS_DIR / tag / "figures"

BEH_PATH = SOURCE_DIR / "behData.mat"
NKT_PATH = SOURCE_DIR / "NKT_158.mat"
EMG_TRIALS_PATH = BEHAV_DIR / "behav_emg_trials.npz"
KINEMATICS_TRIALS_PATH = BEHAV_DIR / "behav_kinematics_trials.npz"
VELOCITY_TRIALS_PATH = BEHAV_DIR / "behav_velocity_trials.npz"
TORQUE_TRIALS_PATH = BEHAV_DIR / "behav_torque_trials.npz"
MUSCLE_ACTIVATION_TRIALS_PATH = BEHAV_DIR / "behav_muscle_activation_trials.npz"
PCA_RNN_SPEC_PATH = NKT_DIR / "nkt_pca_input_spec.npz"
PCA_INPUT_SPEC_19_36_PATH = NKT_DIR / "nkt_pca_input_spec_19_36.npz"
EVENT_CSV_PATH = BEHAV_DIR / "behav_events.csv"
CONDITION_MAP_PATH = DATA_DIR / "condition_map.csv"
NKT_EVENT_18CONDITIONS_PATH = NKT_DIR / "nkt_event_18conditions.csv"
NKT_MO_TRIALS_PATH = NKT_DIR / "nkt_trials_18conditions_mo.npz"
NKT_GO_TRIALS_PATH = NKT_DIR / "nkt_trials_18conditions_go.npz"
NKT_EVENT_19_36CONDITIONS_PATH = NKT_DIR / "nkt_event_19_36conditions.csv"
NKT_MO_TRIALS_19_36_PATH = NKT_DIR / "nkt_trials_19_36conditions_mo.npz"
NKT_GO_TRIALS_19_36_PATH = NKT_DIR / "nkt_trials_19_36conditions_go.npz"
NKT_TRIALS_36CONDITIONS_PATH = NKT_DIR / "nkt_trials_36conditions.npz"
NKT_EVENT_36CONDITIONS_PATH = NKT_DIR / "nkt_event_36conditions.csv"

# =============================================================================
# 3. Timing
# =============================================================================

# NKT_158.mat is cut with labeled MO at 1.3 s into the trial (2301 bins @ 1 kHz).
# Analysis uses corrected move_onset (−150 ms in event.csv), so the same samples
# are labeled [-1.15, +1.15] s around the corrected MO (same 2.3 s span).
NKT_SOURCE_FS = 1000
NKT_MAT_MO_PRE_S = 1.3  # baked MO location in NKT_158.mat / source grids
DT = 0.01  # 100 Hz analysis timestep (s)
MO_PRE_S = 1.15
MO_POST_S = 1.15

# Go-aligned NKT compare window (max shared from MO-windowed NKT_158).
GO_COMPARE_PRE_S = 0.67
GO_COMPARE_POST_S = 1.15
GO_ALIGN_WINDOW_S: tuple[float, float] = (-GO_COMPARE_PRE_S, GO_COMPARE_POST_S)

# One prep bin per trial before go (synergy decode, H₂ fits, fig6/fig7).
PREP_WINDOW_S: tuple[float, float] = (-0.3, 0.0)

# RNN train window: sequence-cue onset (`cue_on`) at t=0; post covers movement.
# NKT compare views slice/pad from this grid (edge-repeat if window starts before 0).
RNN_ANCHOR = "cue_on"
RNN_PRE_S = 0.0
RNN_POST_S = 2.66

TUNING_PREP_WIN_S: tuple[float, float] = (-0.4, -0.1)
TUNING_EXEC_WIN_S: tuple[float, float] = (0.1, 0.4)
# Silent cut: raw MO-aligned mean rate (trials × time), before soft-normalization.
# The mask is stored once per seed. At or below this value is silent.
ACTIVE_MEAN_RATE_MIN: float = 0.001
VAR_FR_THRESH: float = 1e-6


# =============================================================================
# 4. Condition IDs
# =============================================================================

SR_CONDITION_IDS    = (1, 2, 3, 4, 5, 6)
DR_CONDITION_IDS    = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
CONDITION_IDS       = SR_CONDITION_IDS + DR_CONDITION_IDS
EXTENDED_CONDITION_IDS = tuple(range(19, 37))
ALL_CONDITION_IDS = tuple(range(1, 37))

# Wang 36-condition geometry for ``condition_map.csv`` (id, theta1, theta2, dr_ind, dr, offset_label).
# ``theta2`` is absolute second-target direction (Dir2); ``theta21`` is computed at export time.
WANG_CONDITION_SPEC: tuple[tuple[int, int, object, object, bool, str], ...] = (
    (1, 0, None, None, False, "SR"),
    (2, 60, None, None, False, "SR"),
    (3, 120, None, None, False, "SR"),
    (4, 180, None, None, False, "SR"),
    (5, 240, None, None, False, "SR"),
    (6, 300, None, None, False, "SR"),
    (7, 0, 240, -2.0, True, "120ccw"),
    (8, 60, 300, -2.0, True, "120ccw"),
    (9, 120, 0, -2.0, True, "120ccw"),
    (10, 180, 60, -2.0, True, "120ccw"),
    (11, 240, 120, -2.0, True, "120ccw"),
    (12, 300, 180, -2.0, True, "120ccw"),
    (13, 0, 120, -1.0, True, "120cw"),
    (14, 60, 180, -1.0, True, "120cw"),
    (15, 120, 240, -1.0, True, "120cw"),
    (16, 180, 300, -1.0, True, "120cw"),
    (17, 240, 0, -1.0, True, "120cw"),
    (18, 300, 60, -1.0, True, "120cw"),
    (19, 0, 180, 0.0, True, "180"),
    (20, 60, 240, 0.0, True, "180"),
    (21, 120, 300, 0.0, True, "180"),
    (22, 180, 0, 0.0, True, "180"),
    (23, 240, 60, 0.0, True, "180"),
    (24, 300, 120, 0.0, True, "180"),
    (25, 0, 300, 1.0, True, "60ccw"),
    (26, 60, 0, 1.0, True, "60ccw"),
    (27, 120, 60, 1.0, True, "60ccw"),
    (28, 180, 120, 1.0, True, "60ccw"),
    (29, 240, 180, 1.0, True, "60ccw"),
    (30, 300, 240, 1.0, True, "60ccw"),
    (31, 0, 60, 2.0, True, "60cw"),
    (32, 60, 120, 2.0, True, "60cw"),
    (33, 120, 180, 2.0, True, "60cw"),
    (34, 180, 240, 2.0, True, "60cw"),
    (35, 240, 300, 2.0, True, "60cw"),
    (36, 300, 0, 2.0, True, "60cw"),
)


# =============================================================================
# 5. Trial events
# =============================================================================

EVENT_COL = {
    "trial_start": 0,
    "cue_on": 1,
    "go": 2,
    "move_onset": 3,
    "reach1_peak": 4,
    "reach1_end": 5,
    "trial_end": 6,
    "condition": 7,
    "move_onset_2": 8,
    "reach2_peak": 9,
    "reach2_end": 10,
}

CUE_DUR = 0.400  # seconds — visual target display duration
SHORT_DIRECTION_DURATION_MS = 300  # RNN direction pulse at cue_on (*_short_until_go cue + PCA tags)

# =============================================================================
# 6. RNN artifacts (canonical velocity short_until_go training tags)
# =============================================================================

COMPARE_SOURCE_LABELS: dict[str, str] = {
    "nkt": "NKT",
    "velocity_cue_short_until_go": "Velocity cue short_until_go",
    "velocity_pca_short_until_go": "Velocity PCA short_until_go",
    "velocity_cue_ei_short_until_go": "Velocity cue EI short_until_go",
    "velocity_pca_ei_short_until_go": "Velocity PCA EI short_until_go",
}

# (Rates tag, output folder under c_outputs, figure panel label)
COMPARE_RATES_PANELS: tuple[tuple[str, str, str], ...] = (
    ("nkt", "nkt", "Recorded"),
    ("cue", "velocity_cue_short_until_go", "Cue RNN"),
    ("pca", "velocity_pca_short_until_go", "PCA RNN"),
    ("cue_ei", "velocity_cue_ei_short_until_go", "Cue EI-RNN"),
    ("pca_ei", "velocity_pca_ei_short_until_go", "PCA EI-RNN"),
)

COMPARE_MODELS: tuple[str, ...] = tuple(folder for _tag, folder, _label in COMPARE_RATES_PANELS)

COMPARE_LABEL_BY_FOLDER: dict[str, str] = {
    folder: label for _tag, folder, label in COMPARE_RATES_PANELS
}
COMPARE_FOLDER_BY_TAG: dict[str, str] = {
    tag: folder for tag, folder, _label in COMPARE_RATES_PANELS
}
COMPARE_TAG_BY_FOLDER: dict[str, str] = {
    folder: tag for tag, folder, _label in COMPARE_RATES_PANELS
}
# Index 0 is cue and index 2 is PCA. Callers use those positions.
RNN_TAGS: tuple[str, ...] = tuple(
    COMPARE_FOLDER_BY_TAG[tag] for tag in ("cue", "cue_ei", "pca", "pca_ei")
)


def _default_rnn_artifacts(tag: str) -> dict[str, str]:
    """Filename layout for ad-hoc tags (e.g. ``emg_rnn_cuewin`` or ``emg_rnn_tau005``)."""
    return {
        "checkpoint": f"best_{tag}.pth",
        "history_npz": f"{tag}_history.npz",
        "history_json": f"{tag}_history.json",
        "rollout": f"{tag}_rollout.npz",
    }


def rnn_artifact_in_run_dir(tag: str, kind: str, run_dir: Path) -> Path:
    """Named RNN artifact path under an explicit run directory."""
    filenames = _default_rnn_artifacts(tag)
    if kind not in filenames:
        raise ValueError(f"Unknown artifact kind {kind!r}; expected one of {tuple(filenames)}")
    return run_dir / filenames[kind]


def rnn_artifact(tag: str, kind: str) -> Path:
    """Path to a named RNN artifact (``checkpoint``, ``history_npz``, ``history_json``, ``rollout``).

    Layout: ``best_{tag}.pth``, ``{tag}_history.*``, ``{tag}_rollout.npz`` under
    ``c_outputs/{tag}/``. Rollout files under ``c_outputs/archive/{tag}/`` are used
    when the primary run directory has no rollout NPZ.
    """
    artifacts = _default_rnn_artifacts(tag)
    if kind not in artifacts:
        raise ValueError(f"Unknown artifact kind {kind!r}; expected one of {tuple(artifacts)}")
    primary = OUTPUTS_DIR / tag / artifacts[kind]
    if primary.exists() or kind != "rollout":
        return primary
    archive = OUTPUTS_DIR / "archive" / tag / artifacts[kind]
    return archive if archive.exists() else primary


def rnn_run_dir(tag: str, seed: int | None = None) -> Path:
    """Run directory ``c_outputs/{tag}/`` or ``c_outputs/{tag}/seed_{seed:04d}/``."""
    if seed is not None:
        return seed_run_dir(tag, seed)
    return OUTPUTS_DIR / tag


RolloutCheckpoint = Literal["mse", "cca"]


def rnn_rollout_checkpoint_path(
    tag: str,
    *,
    checkpoint: RolloutCheckpoint = "mse",
    run_dir: Path | None = None,
) -> Path:
    """Rollout NPZ for the best-MSE run or the best-CCA checkpoint."""
    if checkpoint == "mse":
        if run_dir is not None:
            return rnn_artifact_in_run_dir(tag, "rollout", run_dir)
        return rnn_artifact(tag, "rollout")
    if checkpoint == "cca":
        base = run_dir or rnn_run_dir(tag)
        preferred = base / f"{tag}_rollout_cca.npz"
        if preferred.is_file():
            return preferred
        legacy = base / f"{tag}_rollout_best_cca.npz"
        if legacy.is_file():
            return legacy
        canonical_rollout = (
            rnn_artifact_in_run_dir(tag, "rollout", base)
            if run_dir is not None
            else rnn_artifact(tag, "rollout")
        )
        dataset_legacy = canonical_rollout.with_name(
            canonical_rollout.name.replace("_rollout.npz", "_rollout_best_cca.npz")
        )
        if dataset_legacy.is_file():
            return dataset_legacy
        dataset_cca = canonical_rollout.with_name(
            canonical_rollout.name.replace("_rollout.npz", "_rollout_cca.npz")
        )
        if dataset_cca.is_file():
            return dataset_cca
        return preferred
    raise ValueError(f"Unknown rollout checkpoint {checkpoint!r}; expected 'mse' or 'cca'")


# =============================================================================
# 7. Plot styling
# =============================================================================

# SR conditions 1-6 first-reach directions (fixed in condition_map.csv).
FIRST_REACH_DIRECTIONS: tuple[int, ...] = (0, 60, 120, 180, 240, 300)

FIRST_REACH_DIRECTION_COLORS: dict[int, str] = {
    0: "#e41a1c",
    60: "#ff7f00",
    120: "#4daf4a",
    180: "#377eb8",
    240: "#984ea3",
    300: "#a65628",
}

CONDITION_VARIANT_MARKERS: tuple[str, ...] = ("o", "s", "^")
_CONDITION_VARIANT_LINE_STYLES: tuple[str, ...] = ("-", "--", ":")

# Wang Fig 1b RGB keyed by condition ID 1..18.
WANG_FIG1B_CONDITION_COLOURS: dict[int, tuple[float, float, float]] = {
    1: (1.0, 0.0, 0.0),
    2: (0.4, 0.7, 0.3),
    3: (0.0, 0.5, 0.8),
    4: (1.0, 0.7, 0.0),
    5: (0.0, 0.8, 0.8),
    6: (0.8, 0.0, 0.8),
    7: (1.0, 0.5, 0.0),
    8: (0.2, 0.8, 0.1),
    9: (0.58, 0.8, 1.0),
    10: (1.0, 0.9, 0.0),
    11: (0.2, 0.8, 0.8),
    12: (0.8, 0.2, 0.8),
    13: (1.0, 0.0, 0.5),
    14: (0.5, 0.9, 0.1),
    15: (0.2, 0.2, 0.8),
    16: (0.9, 0.76, 0.4),
    17: (0.6, 0.8, 0.8),
    18: (0.8, 0.6, 0.8),
}


FIRST_REACH_DIRECTION_WANG_COLORS: dict[int, tuple[float, float, float]] = {
    FIRST_REACH_DIRECTIONS[cid - 1]: WANG_FIG1B_CONDITION_COLOURS[cid] for cid in range(1, 7)
}


def condition_style(condition_id: int) -> dict[str, str]:
    """Color, marker, and linestyle for one Wang condition ID (1–36)."""
    cid = int(condition_id)
    if not 1 <= cid <= 36:
        raise ValueError(f"condition_id must be 1..36, got {cid}")
    group = (cid - 1) % 6
    variant = ((cid - 1) // 6) % 3
    direction = FIRST_REACH_DIRECTIONS[group]
    return {
        "color": FIRST_REACH_DIRECTION_COLORS[direction],
        "marker": CONDITION_VARIANT_MARKERS[variant],
        "linestyle": _CONDITION_VARIANT_LINE_STYLES[variant],
    }
