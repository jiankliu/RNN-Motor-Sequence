#!/usr/bin/env python3
"""Post-training checks for a seed directory under ``c_outputs/{tag}/``.

Selectable analyses: rollouts, jPCA, direction tuning, weights report, quick regression.
Run order (after rollouts when needed): jPCA → tuning → weights → regression.

When multiple analyses run, order is: rollouts (if requested), then jPCA, tuning,
weights report, then quick regression last.

Example::

    uv run python b_train_scripts/c_run_checks/pipeline.py \\
        --run-dir c_outputs/velocity_pca_ei_short_until_go/.../seed_0043 \\
        --checkpoint both \\
        --analyses jpca,tuning,weights,regression_quick

Rollout-only::

    uv run python b_train_scripts/c_run_checks/pipeline.py \\
        --run-dir c_outputs/.../seed_0043 \\
        --analyses rollout \\
        --checkpoint mse
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys


def _hide_cuda_if_cpu_only_argv() -> None:
    """Quick regression / weights fit on CPU; hide GPUs before ``import torch``."""
    if "--analyses" not in sys.argv:
        return
    idx = sys.argv.index("--analyses")
    if idx + 1 >= len(sys.argv):
        return
    raw = sys.argv[idx + 1].strip().lower()
    if raw in ("regression_quick", "weights"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return
    parts = {p.strip() for p in raw.split(",") if p.strip()}
    if parts and parts <= {"regression_quick", "weights"}:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


_hide_cuda_if_cpu_only_argv()
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch

from drnn.analysis.excitatory_subset import subset_rates_excitatory
from drnn.analysis.direction_tuning import _fit_direction_tuning, plot_direction_tuning
from drnn.analysis.jpca import (
    JPCA_NUM_PCS,
    JPCA_WINDOW_MS,
    run_jpca,
)
from drnn.analysis.regression import (
    REG_QUICK_BIN_STEP_MS,
    REG_QUICK_N_NEURONS,
    regression_quick_stem,
    run_regression_quick_diagnostic,
)
from drnn.constants import CANONICAL_SEED
from drnn.analysis.binding.pca_rnn_run_analysis import (
    ANALYSIS_SPECS,
    AnalysisSpec,
    resolve_analysis_spec,
)
from drnn.constants import (
    FIG4_JPCA_DIR,
    OUTPUTS_DIR,
    RolloutCheckpoint,
    resolve_output_tag_from_run_dir,
    rnn_artifact_in_run_dir,
    rnn_rollout_checkpoint_path,
)
from drnn.data import split_indices
from drnn.data.rates import Rates
from drnn.data.dataloader import CONDITION_DF, load_nkt_trial_rates
from drnn.data.data_utils import save_npz
from drnn.models import (
    SussilloTrainConfig,
    build_rnn_from_config,
    load_state_dict_checkpoint,
)
from drnn.models.sussillo_trainer import save_rollout_npz
from drnn.models.velocity_runs import (
    GRID_CELLS,
    ArchName,
    GridCell,
    InputMode,
    TargetName,
    build_grid_dataset,
    resolve_grid_cell,
)
from drnn.utils import FIGURE_WIDTH_IN

_REPO_ROOT = Path(__file__).resolve().parents[2]
FIG4_DIR = FIG4_JPCA_DIR
if str(FIG4_DIR) not in sys.path:
    sys.path.insert(0, str(FIG4_DIR))

from plot_jpca_compare import plot_jpca_compare  # noqa: E402

JPCA_COMPARE_NUM_JPCS = 6
RolloutKind = Literal["mse", "cca"]
ROLLOUT_KINDS: tuple[RolloutKind, ...] = ("mse", "cca")

JPCA_BLOCK_1_18: tuple[int, ...] = tuple(range(1, 19))
JPCA_BLOCKS: dict[str, tuple[int, ...]] = {
    "1_18": JPCA_BLOCK_1_18,
}

_WRAPPER_TEMPLATE = '''#!/usr/bin/env python3
"""Post-training checks for ``c_outputs/{tag}/``."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_RUN_DIR = Path(__file__).resolve().parent
_REPO = _RUN_DIR.parents[2]
_SCRIPT = _REPO / "b_train_scripts" / "c_run_checks" / "pipeline.py"


def _load_checks_pipeline():
    spec = importlib.util.spec_from_file_location("c_run_checks_pipeline", _SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {{_SCRIPT}}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    mod = _load_checks_pipeline()
    mod.run_checks_for_dir(_RUN_DIR, argv=sys.argv[1:])
'''

DEFAULT_ANALYSES: frozenset[str] = frozenset({"jpca", "tuning", "weights", "regression_quick"})
ALL_ANALYSES: frozenset[str] = frozenset(
    {"rollout", "jpca", "tuning", "regression_quick", "weights"}
)
TRAIN_FRACTION = 0.8
SEED = 43
N_PCA_COMPONENTS = 6


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    output_dir: Path
    tag: str
    history_json: Path
    checkpoint: Path
    rollout_path: Path
    kind: RolloutKind


def _checkpoint_for_kind(run_dir: Path, tag: str, kind: RolloutKind) -> Path:
    if kind == "mse":
        return rnn_artifact_in_run_dir(tag, "checkpoint", run_dir)
    return run_dir / "best_cca.pth"


def _rollout_118_path(run_dir: Path, tag: str, kind: RolloutKind) -> Path:
    checkpoint: RolloutCheckpoint = "mse" if kind == "mse" else "cca"
    return rnn_rollout_checkpoint_path(tag, checkpoint=checkpoint, run_dir=run_dir)


def _paths_for_kind(
    run_dir: Path,
    tag: str,
    kind: RolloutKind,
    base_output_dir: Path,
) -> RunPaths:
    return RunPaths(
        run_dir=run_dir,
        output_dir=base_output_dir,
        tag=tag,
        history_json=rnn_artifact_in_run_dir(tag, "history_json", run_dir),
        checkpoint=_checkpoint_for_kind(run_dir, tag, kind),
        rollout_path=_rollout_118_path(run_dir, tag, kind),
        kind=kind,
    )


def _analysis_dirs(output_dir: Path) -> tuple[Path, Path]:
    analysis_dir = output_dir / "analysis"
    tuning_dir = output_dir / "figures" / "direction_tuning"
    for path in (analysis_dir, tuning_dir):
        path.mkdir(parents=True, exist_ok=True)
    return analysis_dir, tuning_dir


def _jpca_artifact_names(kind: RolloutKind, block_slug: str, *, suffix: str = "") -> tuple[str, str]:
    return f"jpca_{block_slug}_{kind}{suffix}", f"jpca_compare_{block_slug}_{kind}{suffix}"


def _direction_tuning_stem(kind: RolloutKind, period: str) -> str:
    if period == "prep":
        return f"direction_tuning_{kind}"
    return f"direction_tuning_exec_{kind}"


def _mask_by_block(
    rates: np.ndarray,
    conditions: np.ndarray,
    keep_ids: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isin(conditions, keep_ids)
    if not np.any(mask):
        raise ValueError(f"No trials for conditions {keep_ids}")
    return rates[mask], conditions[mask]


def _pca_fill_for_cell(cell: GridCell) -> Literal["until_go", "cue_window"]:
    return "until_go"


def _resolve_grid_cell(
    tag: str,
    *,
    target: TargetName | None,
    input_mode: InputMode | None,
    arch: ArchName | None,
) -> GridCell:
    if target is not None and input_mode is not None and arch is not None:
        return resolve_grid_cell(target=target, input_mode=input_mode, arch=arch)
    for cell in GRID_CELLS:
        if tag == cell.output_tag or tag.startswith(f"{cell.output_tag}_"):
            return cell
    known = ", ".join(sorted(ANALYSIS_SPECS))
    raise ValueError(f"Unknown tag {tag!r}; expected a known grid tag ({known}).")


def _resolve_spec(
    tag: str,
    *,
    target: TargetName | None,
    input_mode: InputMode | None,
    arch: ArchName | None,
) -> AnalysisSpec:
    try:
        return resolve_analysis_spec(tag)
    except ValueError:
        cell = _resolve_grid_cell(tag, target=target, input_mode=input_mode, arch=arch)
        rollout_checkpoint = "cca" if cell.arch == "ei" else "mse"
        return AnalysisSpec(
            tag,
            cell.dataset_tag,
            f"{cell.target} {cell.input_mode} {cell.arch} ({tag})",
            rollout_checkpoint=rollout_checkpoint,
        )


def _load_history(run_dir: Path, tag: str) -> dict[str, Any] | None:
    path = rnn_artifact_in_run_dir(tag, "history_json", run_dir)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sussillo_config_from_history(history: dict[str, Any] | None, cell: GridCell) -> SussilloTrainConfig:
    field_names = {f.name for f in fields(SussilloTrainConfig)}
    raw = dict(history.get("config", {})) if history else {}
    payload = {k: v for k, v in raw.items() if k in field_names}
    if cell.arch == "ei" and not payload.get("dale_pv_som"):
        payload["dale_pv_som"] = True
    if "hidden_size" not in payload:
        payload["hidden_size"] = 200
    if "tau" not in payload:
        payload["tau"] = 0.05
    return SussilloTrainConfig(**payload)


def _build_analysis_model(
    cell: GridCell,
    history: dict[str, Any] | None,
    n_in: int,
    n_out: int,
    device: torch.device,
) -> torch.nn.Module:
    config = _sussillo_config_from_history(history, cell)
    return build_rnn_from_config(config, n_in, n_out, device)


def _val_mse_from_rollout(rates: Rates) -> float:
    return rates.validation_mse()


def _metrics_from_history(history: dict[str, Any] | None) -> dict[str, float | None]:
    if not history:
        return {"best_val_mse": None, "best_cca_val_mse": None}
    best_cca_val_mse = history.get("best_cca_val_mse")
    return {
        "best_val_mse": float(history["best_val_mse"]) if "best_val_mse" in history else None,
        "best_cca_val_mse": float(best_cca_val_mse) if best_cca_val_mse is not None else None,
    }


@torch.no_grad()
def _ensure_rollout(
    paths: RunPaths,
    spec: AnalysisSpec,
    cell: GridCell,
    *,
    device: torch.device,
    plot_only: bool = False,
) -> Path:
    if paths.rollout_path.is_file() and plot_only:
        return paths.rollout_path

    history = _load_history(paths.run_dir, paths.tag)
    config = _sussillo_config_from_history(history, cell)
    dataset, _stats = build_grid_dataset(cell, n_pca_components=N_PCA_COMPONENTS)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, SEED)

    sample = dataset[0]
    n_in = int(sample["input"].shape[-1])
    n_out = int(sample["target"].shape[-1])
    model = _build_analysis_model(cell, history, n_in, n_out, device)
    load_state_dict_checkpoint(model, paths.checkpoint)

    paths.rollout_path.parent.mkdir(parents=True, exist_ok=True)
    save_rollout_npz(
        paths.rollout_path,
        model=model,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        device=device,
        batch_size=64,
        metadata={
            "tag": paths.tag,
            "hidden_size": config.hidden_size,
            "tau": config.tau,
        },
    )
    return paths.rollout_path


def _suppress_stdout():
    return contextlib.redirect_stdout(io.StringIO())


def _fit_jpca_block_rnn(
    rates: np.ndarray,
    conditions: np.ndarray,
    *,
    output_dir: Path,
    kind: RolloutKind,
    block_slug: str,
    window_ms: tuple[int, int],
    model_label: str,
    artifact_suffix: str = "",
) -> dict[str, Any]:
    analysis_dir, _ = _analysis_dirs(output_dir)
    npz_stem, _ = _jpca_artifact_names(kind, block_slug, suffix=artifact_suffix)
    keep_ids = JPCA_BLOCKS[block_slug]
    rates_sub, cond_sub = _mask_by_block(rates, conditions, keep_ids)
    rnn_cond_ids = tuple(sorted(int(c) for c in np.unique(cond_sub)))
    result = run_jpca(
        rates_sub,
        cond_sub,
        window_ms=window_ms,
        num_pcs=JPCA_NUM_PCS,
        num_jpcs=JPCA_COMPARE_NUM_JPCS,
        condition_ids=rnn_cond_ids,
        npz_path=analysis_dir / f"{npz_stem}.npz",
    )
    return result


def _cleanup_stale_jpca(output_dir: Path) -> None:
    fig_dir = output_dir / "figures"
    analysis_dir = output_dir / "analysis"
    jpca_subdir = fig_dir / "jpca"
    if jpca_subdir.is_dir():
        for path in jpca_subdir.glob("*"):
            path.unlink(missing_ok=True)
        jpca_subdir.rmdir()
    for pattern in ("jpca_compare*.svg",):
        for path in fig_dir.glob(pattern):
            if path.name != "jpca_compare.svg":
                path.unlink(missing_ok=True)
    for kind in ROLLOUT_KINDS:
        (analysis_dir / f"jpca_{kind}.npz").unlink(missing_ok=True)
        for slug in ("1_36", "7_18", "19_36", "7_36"):
            (analysis_dir / f"jpca_{slug}_{kind}.npz").unlink(missing_ok=True)


def _write_jpca_combined_figure(
    output_dir: Path,
    spec: AnalysisSpec,
    *,
    rnn_by_block_kind: dict[tuple[str, RolloutKind], dict[str, Any]],
    window_ms: tuple[int, int],
    figure_name: str = "jpca_compare.svg",
) -> None:
    """One figure: Recorded + mse/cca for conditions 1–18."""
    if not rnn_by_block_kind:
        return

    block_slug = "1_18"
    block_label = "1–18"
    results_by_label: dict[str, dict[str, Any]] = {}

    if any(k[0] == block_slug for k in rnn_by_block_kind):
        nkt_rates, nkt_conds = load_nkt_trial_rates(align="mo")
        nkt_cond_ids = tuple(sorted(int(c) for c in np.unique(nkt_conds)))
        nkt_result = run_jpca(
            nkt_rates,
            nkt_conds,
            window_ms=window_ms,
            num_pcs=JPCA_NUM_PCS,
            num_jpcs=JPCA_COMPARE_NUM_JPCS,
            condition_ids=nkt_cond_ids,
        )
        results_by_label[f"Recorded\n{block_label}"] = nkt_result

        for kind in ROLLOUT_KINDS:
            rnn_result = rnn_by_block_kind.get((block_slug, kind))
            if rnn_result is None:
                continue
            results_by_label[f"{spec.label}\n({kind}) {block_label}"] = rnn_result

    if not results_by_label:
        return

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_path = fig_dir / figure_name
    n_cols = len(results_by_label)
    plot_jpca_compare(
        results_by_label,
        save_path=save_path,
        width=FIGURE_WIDTH_IN * max(1.0, n_cols / 2.0),
    )


def _cleanup_stale_direction_tuning(output_dir: Path) -> None:
    tuning_dir = output_dir / "figures" / "direction_tuning"
    analysis_dir = output_dir / "analysis"
    stale_figure_patterns = (
        "prep_tuning_*.svg",
        "exec_tuning_*.svg",
        "direction_tuning.svg",
        "direction_tuning_exec.svg",
    )
    stale_npz_patterns = (
        "prep_tuning_*.npz",
        "exec_tuning_*.npz",
        "direction_tuning.npz",
        "direction_tuning_exec.npz",
    )
    for pattern in stale_figure_patterns:
        for path in tuning_dir.glob(pattern):
            path.unlink(missing_ok=True)
    for pattern in stale_npz_patterns:
        for path in analysis_dir.glob(pattern):
            path.unlink(missing_ok=True)


def _run_direction_tuning(
    rates: np.ndarray,
    conditions: np.ndarray,
    *,
    output_dir: Path,
    kind: RolloutKind,
) -> None:
    """SR-only direction tuning (conditions 1–6) for prep and execution windows."""
    _cleanup_stale_direction_tuning(output_dir)
    analysis_dir, tuning_dir = _analysis_dirs(output_dir)

    for period in ("prep", "execution"):
        stem = _direction_tuning_stem(kind, period)
        results = _fit_direction_tuning(
            rates,
            conditions,
            CONDITION_DF,
            period=period,
        )
        save_npz(
            analysis_dir / f"{stem}.npz",
            r2=results["r2"],
            theta_pd_rad=results["theta_pd_rad"],
            theta_pd_deg=results["theta_pd_deg"],
            period=np.asarray(results["period"]),
            window_s=np.asarray(results["window_s"]),
            n_neurons=np.asarray(results["n_neurons"]),
            n_trials=np.asarray(results["n_trials"]),
            t1_trial_counts=np.asarray(results["t1_trial_counts"]),
        )
        fig_path = tuning_dir / f"{stem}.svg"
        plot_direction_tuning(results, save_path=fig_path, show=False)


def _run_quick_regression(
    paths: RunPaths,
    spec: AnalysisSpec,
    rates: Rates,
    *,
    n_jobs: int,
    bin_step_ms: float,
    n_neurons: int,
    sample_seed: int,
    plot_only: bool,
) -> None:
    checkpoint: RolloutCheckpoint = "mse" if paths.kind == "mse" else "cca"
    label = "MSE" if paths.kind == "mse" else "CCA"
    run_regression_quick_diagnostic(
        rates,
        output_dir=paths.output_dir,
        checkpoint=checkpoint,
        stem=regression_quick_stem(checkpoint=checkpoint),
        n_jobs=n_jobs,
        bin_step_ms=bin_step_ms,
        n_neurons=n_neurons,
        sample_seed=sample_seed,
        plot=True,
        suptitle=f"{spec.label} {paths.run_dir.name} ({label})",
        plot_only=plot_only,
    )


def _run_118_analysis(
    paths: RunPaths,
    spec: AnalysisSpec,
    *,
    do_jpca: bool,
    do_tuning: bool,
    window_ms: tuple[int, int],
    jpca_rnn: dict[tuple[str, RolloutKind], dict[str, Any]],
    excitatory_mask: np.ndarray | None = None,
    jpca_artifact_suffix: str = "",
) -> None:
    """Diagnostics on the 1–18 training rollout (MO-aligned)."""
    rates = Rates.from_rollout_npz(
        paths.tag,
        rollout_path=paths.rollout_path,
        dataset_tag=spec.dataset_tag,
    )
    aligned = rates.aligned_rollout_export(alignment="mo")
    rates = np.asarray(aligned["rates"], dtype=float)
    conditions = np.asarray(aligned["conditions"], dtype=int)
    if excitatory_mask is not None:
        rates = subset_rates_excitatory(rates, excitatory_mask)

    label = f"{spec.label} ({paths.kind})"
    if do_jpca:
        jpca_rnn[("1_18", paths.kind)] = _fit_jpca_block_rnn(
            rates,
            conditions,
            output_dir=paths.output_dir,
            kind=paths.kind,
            block_slug="1_18",
            window_ms=window_ms,
            model_label=f"{label} 1–18",
            artifact_suffix=jpca_artifact_suffix,
        )

    if do_tuning:
        _run_direction_tuning(
            rates,
            conditions,
            output_dir=paths.output_dir,
            kind=paths.kind,
        )


def install_run_analysis_wrappers(*, tags: tuple[str, ...] | None = None) -> list[Path]:
    """Write ``c_outputs/{tag}/run_analysis.py`` for each grid tag."""
    tag_list = tags or tuple(sorted(ANALYSIS_SPECS))
    installed: list[Path] = []
    for tag in tag_list:
        dest = OUTPUTS_DIR / tag / "run_analysis.py"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(_WRAPPER_TEMPLATE.format(tag=tag), encoding="utf-8")
        dest.chmod(0o755)
        installed.append(dest)
        print(f"installed {dest}")
    return installed


CheckpointChoice = Literal["mse", "cca", "both"]


def parse_analyses(raw: str) -> frozenset[str]:
    text = raw.strip().lower()
    if text == "all":
        return ALL_ANALYSES
    parts = {p.strip() for p in text.split(",") if p.strip()}
    unknown = parts - ALL_ANALYSES
    if unknown:
        raise ValueError(f"Unknown analyses {sorted(unknown)}; choose from {sorted(ALL_ANALYSES)} or 'all'")
    return frozenset(parts)


def _kinds_for_checkpoint(choice: CheckpointChoice) -> tuple[RolloutKind, ...]:
    if choice == "both":
        return ROLLOUT_KINDS
    if choice == "cca":
        return ("cca",)
    return ("mse",)


def run_checks(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Missing run directory: {run_dir}")

    analyses = parse_analyses(args.analyses)
    if args.skip_regression:
        analyses = analyses - {"regression_quick"}

    tag = resolve_output_tag_from_run_dir(run_dir)
    output_dir = run_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    spec = _resolve_spec(tag, target=None, input_mode=None, arch=None)
    cell = _resolve_grid_cell(tag, target=None, input_mode=None, arch=None)
    window_ms = (int(JPCA_WINDOW_MS[0]), int(JPCA_WINDOW_MS[1]))
    cpu_only = analyses <= {"regression_quick", "weights"}
    device = torch.device("cpu" if cpu_only else ("cuda" if torch.cuda.is_available() else "cpu"))

    do_rollout = "rollout" in analyses
    do_jpca = "jpca" in analyses
    do_tuning = "tuning" in analyses
    do_regression = "regression_quick" in analyses
    do_weights = "weights" in analyses

    kinds = _kinds_for_checkpoint(args.checkpoint)
    checkpoint_paths: list[RunPaths] = []
    for kind in kinds:
        paths = _paths_for_kind(run_dir, tag, kind, output_dir)
        if paths.checkpoint.is_file():
            checkpoint_paths.append(paths)
    jpca_rnn: dict[tuple[str, RolloutKind], dict[str, Any]] = {}

    need_118_rollout = do_rollout or do_jpca or do_tuning or do_regression
    if need_118_rollout:
        plot_only_rollout = args.plot_only and not do_rollout
        for paths in checkpoint_paths:
            with _suppress_stdout():
                _ensure_rollout(
                    paths,
                    spec,
                    cell,
                    device=device,
                    plot_only=plot_only_rollout,
                )

    if do_jpca:
        for paths in checkpoint_paths:
            with _suppress_stdout():
                _run_118_analysis(
                    paths,
                    spec,
                    do_jpca=True,
                    do_tuning=False,
                    window_ms=window_ms,
                    jpca_rnn=jpca_rnn,
                    excitatory_mask=None,
                    jpca_artifact_suffix="",
                )
        with _suppress_stdout():
            if jpca_rnn:
                _cleanup_stale_jpca(output_dir)
                _write_jpca_combined_figure(
                    output_dir,
                    spec,
                    rnn_by_block_kind=jpca_rnn,
                    window_ms=window_ms,
                    figure_name="jpca_compare.svg",
                )

    if do_tuning:
        for paths in checkpoint_paths:
            with _suppress_stdout():
                _run_118_analysis(
                    paths,
                    spec,
                    do_jpca=False,
                    do_tuning=True,
                    window_ms=window_ms,
                    jpca_rnn=jpca_rnn,
                    excitatory_mask=None,
                    jpca_artifact_suffix="",
                )

    if do_weights:
        from weights_report import CONN_THRESHOLD_DEFAULT, write_weights_reports

        write_weights_reports(
            run_dir,
            tag=tag,
            kinds=kinds,
            conn_threshold=CONN_THRESHOLD_DEFAULT,
            device=device,
        )

    if do_regression:
        for paths in checkpoint_paths:
            rollout_rates = Rates.from_rollout_npz(
                paths.tag,
                rollout_path=paths.rollout_path,
                dataset_tag=spec.dataset_tag,
            )
            label = "MSE" if paths.kind == "mse" else "CCA"
            print(f"Quick regression ({label}) ...")
            _run_quick_regression(
                paths,
                spec,
                rollout_rates,
                n_jobs=args.n_jobs,
                bin_step_ms=REG_QUICK_BIN_STEP_MS,
                n_neurons=REG_QUICK_N_NEURONS,
                sample_seed=CANONICAL_SEED,
                plot_only=args.plot_only,
            )

    print(f"Checks complete -> {output_dir}")


def run_checks_for_dir(run_dir: Path, *, argv: list[str] | None = None) -> None:
    """Run post-training checks (used by ``c_outputs/{tag}/run_analysis.py`` wrappers)."""
    parser = argparse.ArgumentParser(description=__doc__)
    _add_checks_arguments(parser)
    ns = parser.parse_args(argv or [])
    ns.run_dir = run_dir.resolve()
    run_checks(ns)


def _add_checks_arguments(parser: argparse.ArgumentParser) -> None:
    default_analyses = ",".join(sorted(DEFAULT_ANALYSES))
    parser.add_argument(
        "--analyses",
        default=default_analyses,
        help=f"Comma list or 'all' (default: {default_analyses})",
    )
    parser.add_argument(
        "--checkpoint",
        choices=("mse", "cca", "both"),
        default="both",
        help="Which checkpoint(s) drive rollouts and plots (default: both)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip rollout regeneration; replot from existing NPZs/checkpoints",
    )
    parser.add_argument(
        "--skip-regression",
        action="store_true",
        help="Skip quick full-model regression (~15 min per checkpoint)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=10,
        help="Parallel workers for quick regression (default: 8)",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Run directory under c_outputs/{tag}/")
    _add_checks_arguments(parser)
    return parser.parse_args(argv)


def main() -> None:
    run_checks(parse_args())


if __name__ == "__main__":
    main()
