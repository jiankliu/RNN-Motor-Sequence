"""Paths and shared settings for empirical tuning modulation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from drnn.constants import (
    ALL_CONDITION_IDS,
    DR_CONDITION_IDS,
    SR_CONDITION_IDS,
    TUNING_EXEC_WIN_S,
    TUNING_PREP_WIN_S,
)

_TM_DIR = Path(__file__).resolve().parent
_FIG8_DIR = _TM_DIR.parent
if str(_FIG8_DIR) not in sys.path:
    sys.path.insert(0, str(_FIG8_DIR))

from fig8_common import (  # noqa: E402
    RunRef,
    add_run_cli,
    coerce_run,
    iter_runs_from_args,
    load_pv_som_model,
)
EXPERIMENT_DIR = _TM_DIR
DATA_DIR = _TM_DIR / "data"
# Block-scale and block-delta files live with the fig7 EI perturbation scripts.
_FIG7_EI_DATA = _TM_DIR.parents[1] / "fig7_ei" / "data"

ConditionSet = Literal["sr", "dr7-18", "all36"]
ReadoutKind = Literal["exec", "prep", "peak"]
PrefFit = Literal["argmax", "cosine"]
PerturbTarget = Literal["som", "pv"]

TAU_SLOPE = 0.1
TAU_INTERCEPT = 0.02

DEFAULT_WEE_ALPHAS: tuple[float, ...] = (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15)


def condition_ids_for(set_name: ConditionSet) -> tuple[int, ...]:
    if set_name == "sr":
        return SR_CONDITION_IDS
    if set_name == "dr7-18":
        return DR_CONDITION_IDS
    return ALL_CONDITION_IDS


def modulation_json_path(
    run: RunRef,
    *,
    target: PerturbTarget,
    delta: float,
    conditions: ConditionSet,
    readout: ReadoutKind,
) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p")
    return (
        DATA_DIR
        / run.tag
        / f"seed_{run.seed:04d}"
        / f"modulation_{target}_d{dslug}_{conditions}_{readout}.json"
    )


def modulation_npz_path(json_path: Path) -> Path:
    return json_path.with_suffix(".npz")


def scatter_svg_path(run: RunRef, target: PerturbTarget, delta: float, conditions: ConditionSet) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p")
    return EXPERIMENT_DIR / f"scatter_{run.tag}_seed{run.seed:04d}_{target}_d{dslug}_{conditions}.svg"


def wee_json_path(run: RunRef, target: PerturbTarget, delta: float) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p")
    return DATA_DIR / run.tag / f"seed_{run.seed:04d}" / f"wee_sweep_{target}_d{dslug}.json"


def wee_svg_path(run: RunRef, target: PerturbTarget, delta: float) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p")
    return EXPERIMENT_DIR / f"wee_trajectory_{run.tag}_seed{run.seed:04d}_{target}_d{dslug}.svg"


def readout_window_s(readout: ReadoutKind) -> tuple[float, float]:
    if readout == "prep":
        return TUNING_PREP_WIN_S
    return TUNING_EXEC_WIN_S


def mechanism_json_path(
    run: RunRef,
    *,
    target: PerturbTarget,
    delta: float,
    conditions: ConditionSet,
    readout: ReadoutKind,
) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p")
    return (
        DATA_DIR
        / run.tag
        / f"seed_{run.seed:04d}"
        / f"mechanism_{target}_d{dslug}_{conditions}_{readout}.json"
    )


def mechanism_npz_path(json_path: Path) -> Path:
    return json_path.with_suffix(".npz")


def block_delta_dir(run: RunRef) -> Path:
    return _FIG7_EI_DATA / run.tag / f"seed_{run.seed:04d}" / "block_delta_h2"


def block_delta_summary_path(run: RunRef) -> Path:
    return block_delta_dir(run) / "summary.json"


def block_delta_rollout_path(run: RunRef, block: str, delta: float) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p").replace("-", "m")
    return block_delta_dir(run) / f"rollout_{block}_d{dslug}.npz"


def block_delta_h2_path(run: RunRef, block: str, delta: float) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p").replace("-", "m")
    return block_delta_dir(run) / f"h2_{block}_d{dslug}.npz"


def block_delta_h2_plot_path(run: RunRef, delta: float) -> Path:
    dslug = f"{delta:.3g}".replace(".", "p").replace("-", "m")
    return EXPERIMENT_DIR / f"block_delta_h2_{run.tag}_seed{run.seed:04d}_d{dslug}.svg"


def _scale_slug(scale: float) -> str:
    return f"{scale:.3g}".replace(".", "p").replace("-", "m")


def block_scale_dir(run: RunRef) -> Path:
    name = "block_scale_h2"
    checkpoint = getattr(run, "checkpoint", "mse")
    if checkpoint and checkpoint != "mse":
        name = f"block_scale_h2_{checkpoint}"
    return _FIG7_EI_DATA / run.tag / f"seed_{run.seed:04d}" / name


def block_scale_summary_path(run: RunRef) -> Path:
    return block_scale_dir(run) / "summary.json"


def block_scale_rollout_path(run: RunRef, block: str, scale: float) -> Path:
    return block_scale_dir(run) / f"rollout_{block}_s{_scale_slug(scale)}.npz"


def block_scale_h2_path(run: RunRef, block: str, scale: float) -> Path:
    return block_scale_dir(run) / f"h2_{block}_s{_scale_slug(scale)}.npz"
