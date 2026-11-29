"""Velocity short-until-go model registry and training entrypoints (cue/pca × rnn/ei)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch

from drnn.constants import RNN_TAGS, rnn_artifact, rnn_artifact_in_run_dir
from drnn.data import split_indices
from drnn.data.rnn_dataset import build_trial_dataset, tag_dataset_kwargs
from drnn.models.sussillo_trainer import (
    EARLY_STOPPING_MIN_DELTA,
    EITrainConfig,
    SussilloTrainConfig,
    train_ei_rnn,
    train_sussillo_rnn,
)

TargetName = Literal["emg", "velocity"]
InputMode = Literal["cue", "pca"]
ArchName = Literal["rnn", "ei"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_FRACTION = 0.8
N_PCA_COMPONENTS = 6
EXCITATORY_FRACTION = 0.6


@dataclass(frozen=True)
class GridCell:
    target: TargetName
    input_mode: InputMode
    arch: ArchName
    output_tag: str
    dataset_tag: str


GRID_CELLS: tuple[GridCell, ...] = (
    GridCell(
        "velocity",
        "cue",
        "rnn",
        "velocity_cue_short_until_go",
        "velocity_rnn",
    ),
    GridCell(
        "velocity",
        "cue",
        "ei",
        "velocity_cue_ei_short_until_go",
        "velocity_rnn",
    ),
    GridCell(
        "velocity",
        "pca",
        "rnn",
        "velocity_pca_short_until_go",
        "velocity_rnn",
    ),
    GridCell(
        "velocity",
        "pca",
        "ei",
        "velocity_pca_ei_short_until_go",
        "velocity_rnn",
    ),
)

_grid_tags = frozenset(cell.output_tag for cell in GRID_CELLS)
if _grid_tags != frozenset(RNN_TAGS):
    raise RuntimeError(f"GRID_CELLS output tags {_grid_tags} != RNN_TAGS {frozenset(RNN_TAGS)}")


def resolve_grid_cell(
    *,
    target: TargetName,
    input_mode: InputMode,
    arch: ArchName,
) -> GridCell:
    for cell in GRID_CELLS:
        if cell.target == target and cell.input_mode == input_mode and cell.arch == arch:
            return cell
    raise ValueError(f"No grid cell for target={target!r} input={input_mode!r} arch={arch!r}")


def build_grid_dataset(
    cell: GridCell,
    *,
    n_pca_components: int = 6,
    verbose: bool = False,
):
    kwargs = tag_dataset_kwargs(cell.output_tag)
    if n_pca_components != 6:
        kwargs = {**kwargs, "n_pca_components": n_pca_components}
    return build_trial_dataset(**kwargs, verbose=verbose)


def artifact_paths(output_tag: str, run_dir: Path | None) -> tuple[Path, Path, Path, Path]:
    if run_dir is not None:
        return (
            rnn_artifact_in_run_dir(output_tag, "checkpoint", run_dir),
            rnn_artifact_in_run_dir(output_tag, "history_npz", run_dir),
            rnn_artifact_in_run_dir(output_tag, "history_json", run_dir),
            rnn_artifact_in_run_dir(output_tag, "rollout", run_dir),
        )
    return (
        rnn_artifact(output_tag, "checkpoint"),
        rnn_artifact(output_tag, "history_npz"),
        rnn_artifact(output_tag, "history_json"),
        rnn_artifact(output_tag, "rollout"),
    )


def write_seed_summary(
    *,
    run_dir: Path,
    output_tag: str,
    seed: int,
    hparams: dict[str, Any],
    history_json_path: Path,
) -> None:
    summary: dict[str, Any] = {
        "tag": output_tag,
        "seed": seed,
        "run_dir": str(run_dir),
        "hparams": hparams,
        "finished_at": datetime.now(UTC).isoformat(),
    }
    if history_json_path.is_file():
        history = json.loads(history_json_path.read_text(encoding="utf-8"))
        summary["best_val_mse"] = history.get("best_val_mse")
        summary["best_cca"] = history.get("best_cca_tight_mean")
        summary["best_cca_epoch"] = history.get("best_cca_epoch")
        summary["best_cca_val_mse"] = history.get("best_cca_val_mse")
    (run_dir / "seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_ei_grid_training(
    *,
    target: TargetName,
    input_mode: InputMode,
    hparams: dict[str, Any],
    seed: int,
    cca_interval: int,
    pv_fraction_of_inhibitory: float = 0.5,
    excitatory_fraction: float | None = None,
    batch_size: int | None = None,
    require_healthy_dynamics: bool = True,
    enable_spike_revert: bool = True,
    output_tag: str | None = None,
    run_dir: Path | None = None,
    e_to_e_init_connection_prob: float | None = None,
    e_to_e_init_min_degree: bool = True,
    allow_som_to_som_recurrent: bool = False,
    allow_self_recurrent: bool = True,
    pv_divisive: bool = True,
    recurrent_block_init_probs: object | None = None,
    recurrent_init: str = "spectral",
    j_spectral_radius_init: float | None = None,
    resume: bool = False,
    initial_checkpoint: Path | None = None,
) -> str:
    cell = resolve_grid_cell(target=target, input_mode=input_mode, arch="ei")
    hp = dict(hparams)
    epochs_fit = int(hp["epochs"])

    output_tag = output_tag or cell.output_tag
    checkpoint, history_path, history_json_path, rollout_path = artifact_paths(output_tag, run_dir)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    dataset, _stats = build_grid_dataset(cell, n_pca_components=N_PCA_COMPONENTS)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, seed)

    input_label = "cue" if input_mode == "cue" else "PCA"
    cfg_kwargs: dict[str, Any] = {
        "label": f"{input_label}-{target} EI RNN {input_mode}",
        "hidden_size": int(hp["hidden_size"]),
        "tau": float(hp["tau"]),
        "excitatory_fraction": (
            float(excitatory_fraction) if excitatory_fraction is not None else EXCITATORY_FRACTION
        ),
        "pv_fraction_of_inhibitory": pv_fraction_of_inhibitory,
        "epochs": epochs_fit,
        "lr": float(hp["lr"]),
        "alpha": float(hp["alpha"]),
        "beta": float(hp["beta"]),
        "gamma": float(hp["gamma"]),
        "seed": seed,
        "early_stopping_patience": (
            None if hp.get("early_stopping_patience") is None else int(hp["early_stopping_patience"])
        ),
        "early_stopping_min_delta": float(hp.get("early_stopping_min_delta", EARLY_STOPPING_MIN_DELTA)),
        "require_healthy_dynamics": require_healthy_dynamics,
        "enable_spike_revert": enable_spike_revert,
        "tag": output_tag,
        "dataset_tag": cell.dataset_tag,
        "checkpoint": checkpoint,
        "history_path": history_path,
        "history_json_path": history_json_path,
        "rollout_path": rollout_path,
        "cca_interval_epochs": cca_interval,
        "e_to_e_init_connection_prob": e_to_e_init_connection_prob,
        "e_to_e_init_min_degree": e_to_e_init_min_degree,
        "allow_som_to_som_recurrent": allow_som_to_som_recurrent,
        "allow_self_recurrent": allow_self_recurrent,
        "pv_divisive": pv_divisive,
        "recurrent_block_init_probs": recurrent_block_init_probs,
        "recurrent_init": recurrent_init,
        "j_spectral_radius_init": j_spectral_radius_init,
        "resume": resume,
        "initial_checkpoint": initial_checkpoint,
    }
    if "tau_leak" in hp:
        cfg_kwargs["tau_leak"] = float(hp["tau_leak"])

    train_ei_rnn(
        dataset,
        train_idx,
        val_idx,
        DEVICE,
        EITrainConfig(**cfg_kwargs),
        batch_size=batch_size,
    )
    if run_dir is not None:
        write_seed_summary(
            run_dir=run_dir,
            output_tag=output_tag,
            seed=seed,
            hparams=hp,
            history_json_path=history_json_path,
        )
    return output_tag


def run_standard_rnn_training(
    *,
    target: TargetName,
    input_mode: InputMode,
    hparams: dict[str, Any],
    seed: int,
    cca_interval: int,
    batch_size: int | None = None,
    require_healthy_dynamics: bool = True,
    enable_spike_revert: bool = True,
    output_tag: str | None = None,
    run_dir: Path | None = None,
    resume: bool = False,
    initial_checkpoint: Path | None = None,
) -> str:
    """Train velocity cue- or PCA-input standard (non-EI) Sussillo RNN."""
    cell = resolve_grid_cell(target=target, input_mode=input_mode, arch="rnn")
    hp = dict(hparams)
    epochs_fit = int(hp["epochs"])

    output_tag = output_tag or cell.output_tag
    checkpoint, history_path, history_json_path, rollout_path = artifact_paths(output_tag, run_dir)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    dataset, _stats = build_grid_dataset(cell, n_pca_components=N_PCA_COMPONENTS)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, seed)

    input_label = "cue" if input_mode == "cue" else "PCA"
    cfg_kwargs: dict[str, Any] = {
        "label": f"{input_label}-{target} RNN {input_mode}",
        "tag": output_tag,
        "dataset_tag": cell.dataset_tag,
        "hidden_size": int(hp["hidden_size"]),
        "tau": float(hp["tau"]),
        "epochs": epochs_fit,
        "lr": float(hp["lr"]),
        "alpha": float(hp["alpha"]),
        "beta": float(hp["beta"]),
        "gamma": float(hp["gamma"]),
        "seed": seed,
        "early_stopping_patience": (
            None if hp.get("early_stopping_patience") is None else int(hp["early_stopping_patience"])
        ),
        "early_stopping_min_delta": float(hp.get("early_stopping_min_delta", EARLY_STOPPING_MIN_DELTA)),
        "require_healthy_dynamics": require_healthy_dynamics,
        "enable_spike_revert": enable_spike_revert,
        "checkpoint": checkpoint,
        "history_path": history_path,
        "history_json_path": history_json_path,
        "rollout_path": rollout_path,
        "cca_interval_epochs": cca_interval,
        "resume": resume,
        "initial_checkpoint": initial_checkpoint,
    }
    if "tau_leak" in hp:
        cfg_kwargs["tau_leak"] = float(hp["tau_leak"])

    train_sussillo_rnn(
        dataset,
        train_idx,
        val_idx,
        DEVICE,
        SussilloTrainConfig(**cfg_kwargs),
        batch_size=batch_size,
    )
    if run_dir is not None:
        write_seed_summary(
            run_dir=run_dir,
            output_tag=output_tag,
            seed=seed,
            hparams=hp,
            history_json_path=history_json_path,
        )
    return output_tag
