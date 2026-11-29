"""Paths and shared imports for fig8 dynamical-regime analysis."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from drnn.constants import DT, UNTIL_GO_SEEDS

EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
_FIG7_DIR = EXPERIMENT_DIR.parent / "fig7_ei_disruption"
_RUN_CHECKS = EXPERIMENT_DIR.parents[1] / "b_train_scripts" / "c_run_checks"

for _p in (_FIG7_DIR, _RUN_CHECKS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_fig7_path = _FIG7_DIR / "common.py"
_spec = importlib.util.spec_from_file_location("fig7_ei_common", _fig7_path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load {_fig7_path}")
_fig7 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _fig7
_spec.loader.exec_module(_fig7)

ALL_TAGS = _fig7.ALL_TAGS
DEFAULT_CHECKPOINT = _fig7.DEFAULT_CHECKPOINT
RunRef = _fig7.RunRef
add_run_cli = _fig7.add_run_cli
checkpoint_path = _fig7.checkpoint_path
coerce_run = _fig7.coerce_run
load_pv_som_model = _fig7.load_pv_som_model
runs_from_cli = _fig7.runs_from_cli

# Autonomous u=0 segment after go: analyze rates in [POST_GO_START_S, POST_GO_END_S) post-go.
POST_GO_START_S = 5.0
POST_GO_END_S = 10.0
POST_MO_S = POST_GO_START_S  # legacy alias (delay before analysis window)
AUTONOMOUS_ANALYSIS_S = POST_GO_END_S - POST_GO_START_S

POST_MO_BINS = int(round(POST_GO_START_S / DT))
ANALYSIS_BINS = int(round(AUTONOMOUS_ANALYSIS_S / DT))
AUTONOMOUS_TOTAL_BINS = int(round(POST_GO_END_S / DT))

LYAPUNOV_STEPS = ANALYSIS_BINS  # Lyapunov on the analysis window (from its start state)
LYAPUNOV_RENORM = 10
LYAPUNOV_REPLICATES = 3

CLASSIFIER_VERSION = "martorell4_v1"

__all__ = [
    "ALL_TAGS",
    "ANALYSIS_BINS",
    "AUTONOMOUS_ANALYSIS_S",
    "AUTONOMOUS_TOTAL_BINS",
    "CLASSIFIER_VERSION",
    "DATA_DIR",
    "DEFAULT_CHECKPOINT",
    "DT",
    "EXPERIMENT_DIR",
    "LYAPUNOV_RENORM",
    "LYAPUNOV_REPLICATES",
    "LYAPUNOV_STEPS",
    "POST_GO_END_S",
    "POST_GO_START_S",
    "POST_MO_BINS",
    "POST_MO_S",
    "RunRef",
    "UNTIL_GO_SEEDS",
    "add_run_cli",
    "checkpoint_path",
    "coerce_run",
    "load_pv_som_model",
    "runs_from_cli",
]


def metrics_json_path(run: RunRef) -> Path:
    return DATA_DIR / run.tag / f"seed_{run.seed:04d}" / "regime_metrics.json"


def metrics_npz_path(run: RunRef) -> Path:
    return DATA_DIR / run.tag / f"seed_{run.seed:04d}" / "regime_metrics.npz"


def iter_runs_from_args(args) -> list[RunRef]:
    """Resolve runs from fig7 CLI args plus optional ``--run-seed``."""
    if getattr(args, "run_seed", None) is not None:
        args.seeds = [int(args.run_seed)]
    return runs_from_cli(args)
