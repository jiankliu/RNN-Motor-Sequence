"""Training configs, checkpoint I/O, model factory, and Sussillo training loop."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from drnn.constants import ACTIVE_MEAN_RATE_MIN

from .ei_rnn import EIRNN
from .losses import (
    SussilloLoss,
    prep_mask_from_go_indices,
    readout_frobenius_norm,
)
from .sussillo_rnn import (
    SussilloRNN,
    init_hidden_baseline,
    init_hidden_baseline_rates,
    init_per_unit_heterogeneity,
)

# --- training config ---


CCA_INTERVAL_EPOCHS = 10
EARLY_STOPPING_MIN_DELTA = 1e-4


@dataclass
class StandardTrainConfig:
    """Shared training options for all RNN architectures."""

    tag: str = ""
    dataset_tag: str = ""
    hidden_size: int = 200
    tau: float = 0.05
    tau_leak: float | None = None
    epochs: int = 2500
    lr: float = 1e-3
    alpha: float = 1e-6
    beta: float = 1e-5
    gamma: float = 0.01
    task_loss: str = "mse"
    soft_dtw_gamma: float = 1.0
    soft_dtw_band: int | None = 20
    soft_dtw_subsample: int = 2
    soft_dtw_move_only: bool = True
    fr_floor: float = 0.15
    fr_floor_weight: float = 1.0
    freeze_readout: bool = False
    prep_fr_floor: float = 0.15
    prep_fr_weight: float = 0.0
    prep_null_weight: float = 0.0
    w_norm_target: float | None = None
    w_norm_weight: float = 0.0
    project_w_norm: bool = False
    alpha_per_unit_jitter: float = 0.0
    hidden_baseline_x: float = 0.0
    hidden_baseline_r: float = 0.0
    init_dale_excitatory_readout: bool = True
    label: str = "Standard RNN"
    require_healthy_dynamics: bool = True
    enable_spike_revert: bool = False
    spike_factor: float = 2.5
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = EARLY_STOPPING_MIN_DELTA
    seed: int = 42
    verbose: bool = True
    cca_interval_epochs: int | None = CCA_INTERVAL_EPOCHS
    cca_interval_until_mse: int | None = None
    cca_mse_threshold: float | None = None
    cca_batch_size: int = 64
    cca_events_path: Path | None = None
    cca_checkpoint: Path | None = None
    cca_rollout_path: Path | None = None
    checkpoint: Path | None = None
    history_path: Path | None = None
    history_json_path: Path | None = None
    rollout_path: Path | None = None
    resume: bool = False
    initial_checkpoint: Path | None = None
    abort_unhealthy_after: int | None = None


@dataclass
class EITrainConfig(StandardTrainConfig):
    """Training config for the E / PV / SOM EI RNN."""

    excitatory_fraction: float = 0.8
    pv_fraction_of_inhibitory: float = 0.5
    e_to_e_init_connection_prob: float | None = None
    e_to_e_init_min_degree: bool = True
    allow_som_to_som_recurrent: bool = False
    allow_self_recurrent: bool = True
    pv_divisive: bool = True
    recurrent_block_init_probs: object | None = None
    recurrent_init: str = "spectral"
    j_spectral_radius_init: float | None = None
    label: str = "EI RNN"


@dataclass
class SussilloTrainConfig(StandardTrainConfig):
    """Full training config. ``dale_pv_som`` selects ``EIRNN`` and is kept so saved checkpoints still load."""

    label: str = "Sussillo RNN"
    dale_pv_som: bool = False
    excitatory_fraction: float = 0.8
    pv_fraction_of_inhibitory: float = 0.5
    e_to_e_init_connection_prob: float | None = None
    e_to_e_init_min_degree: bool = True
    allow_som_to_som_recurrent: bool = False
    allow_self_recurrent: bool = True
    pv_divisive: bool = True
    recurrent_block_init_probs: object | None = None
    recurrent_init: str = "spectral"
    j_spectral_radius_init: float | None = None


def _j_spectral_radius(model: torch.nn.Module) -> float:
    if not hasattr(model, "J"):
        raise ValueError("model has no recurrent J parameter")
    return float(torch.linalg.eigvals(model.J).abs().max().item())


def _rescale_j_spectral_radius(model: torch.nn.Module, target: float) -> tuple[float, float]:
    """Scale ``model.J`` so max |eigenvalue| equals ``target``. Returns (sr_before, sr_after)."""
    if target <= 0:
        raise ValueError(f"j_spectral_radius_init must be > 0; got {target}")
    with torch.no_grad():
        sr_before = _j_spectral_radius(model)
        if sr_before <= 0:
            raise ValueError(f"cannot rescale J with spectral radius {sr_before}")
        model.J.data.mul_(target / sr_before)
        sr_after = _j_spectral_radius(model)
    return sr_before, sr_after


def to_sussillo_config(config: StandardTrainConfig, **flags) -> SussilloTrainConfig:
    """Build a ``SussilloTrainConfig`` from a specialized config plus architecture flags."""
    sussillo_fields = {f.name for f in fields(SussilloTrainConfig)}
    payload = {name: getattr(config, name) for name in sussillo_fields if hasattr(config, name)}
    payload.update({k: v for k, v in flags.items() if k in sussillo_fields})
    return SussilloTrainConfig(**payload)

# --- rollout I/O ---


def split_indices(
    conditions: np.ndarray,
    train_frac: float = 0.8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/val split: each condition keeps ~train_frac in train."""
    conditions = np.asarray(conditions)
    if conditions.ndim != 1:
        raise ValueError(f"conditions must be 1-D; got shape {conditions.shape}")
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1); got {train_frac}")

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for cond_id in np.unique(conditions):
        trials = np.flatnonzero(conditions == cond_id)
        rng.shuffle(trials)
        n_train = int(len(trials) * train_frac)
        if n_train == len(trials) and len(trials) > 1:
            n_train = len(trials) - 1
        elif n_train == 0 and len(trials) > 1:
            n_train = 1
        train_parts.append(trials[:n_train])
        val_parts.append(trials[n_train:])

    return (
        np.concatenate(train_parts).astype(np.int32),
        np.concatenate(val_parts).astype(np.int32),
    )


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_history_json(
    path: Path | None,
    *,
    tag: str,
    best_val_mse: float,
    config: Any,
    epochs: list[dict[str, Any]],
    cca_trace: list[dict[str, Any]] | None = None,
    best_cca_tight_mean: float | None = None,
    best_cca_epoch: int | None = None,
    best_cca_val_mse: float | None = None,
    cca_checkpoint: Path | str | None = None,
    cca_rollout_path: Path | str | None = None,
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "tag": tag,
        "best_val_mse": float(best_val_mse),
        "config": _jsonable(config),
        "epochs": _jsonable(epochs),
    }
    if cca_trace:
        payload["cca_trace"] = _jsonable(cca_trace)
    if best_cca_tight_mean is not None and best_cca_epoch is not None:
        payload["best_cca_tight_mean"] = float(best_cca_tight_mean)
        payload["best_cca_epoch"] = int(best_cca_epoch)
        if best_cca_val_mse is not None and np.isfinite(best_cca_val_mse):
            payload["best_cca_val_mse"] = float(best_cca_val_mse)
        if cca_checkpoint is not None:
            payload["cca_checkpoint"] = str(cca_checkpoint)
        if cca_rollout_path is not None:
            payload["cca_rollout_path"] = str(cca_rollout_path)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@torch.no_grad()
def run_rollout(
    *,
    model: torch.nn.Module,
    dataset: Any,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    model.eval().to(device)
    inputs = dataset.inputs
    predictions, rates, xs = [], [], []
    for start in range(0, len(inputs), batch_size):
        pred, r, x = model(inputs[start : start + batch_size].to(device))
        predictions.append(pred.cpu().numpy())
        rates.append(r.cpu().numpy())
        xs.append(x.cpu().numpy())

    return {
        "predictions": np.concatenate(predictions, axis=0),
        "rates": np.concatenate(rates, axis=0),
        "x": np.concatenate(xs, axis=0),
        "conditions": np.asarray(dataset.conditions),
        "train_idx": np.asarray(train_idx, dtype=np.int32),
        "val_idx": np.asarray(val_idx, dtype=np.int32),
    }


@torch.no_grad()
def save_rollout_npz(
    path: Path | None,
    *,
    model: torch.nn.Module,
    dataset: Any,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    batch_size: int,
    metadata: dict[str, Any] | None = None,
) -> None:
    if path is None:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = run_rollout(
        model=model,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        device=device,
        batch_size=batch_size,
    )
    if metadata:
        for key in ("tag", "hidden_size"):
            if key in metadata:
                payload[key] = metadata[key]

    np.savez(path, **payload)


def _state_dict_hidden_size(state_dict: dict[str, torch.Tensor]) -> int | None:
    j = state_dict.get("J")
    if j is not None:
        return int(j.shape[0])
    return None


def _checkpoint_payload_state_dict(checkpoint: object, key: str | None = None) -> dict[str, torch.Tensor]:
    if key is not None:
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Expected mapping checkpoint when key={key!r}")
        state_dict = checkpoint[key]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise TypeError(f"Checkpoint is not a state dict: {type(state_dict)}")
    return state_dict


def _checkpoint_stored_best_val_mse(checkpoint: object) -> float | None:
    if isinstance(checkpoint, dict) and "best_val_mse" in checkpoint:
        val = float(checkpoint["best_val_mse"])
        if np.isfinite(val):
            return val
    return None


def save_val_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    *,
    best_val_mse: float,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "best_val_mse": float(best_val_mse)},
        checkpoint_path,
    )


def _checkpoint_hidden_size(checkpoint_path: Path, key: str | None = None) -> int | None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    try:
        state_dict = _checkpoint_payload_state_dict(checkpoint, key)
    except TypeError:
        return None
    return _state_dict_hidden_size(state_dict)


def remove_stale_checkpoint(
    checkpoint_path: Path | None,
    *,
    expected_hidden: int,
    verbose: bool,
) -> None:
    if checkpoint_path is None or not checkpoint_path.exists():
        return
    ckpt_hidden = _checkpoint_hidden_size(checkpoint_path)
    if ckpt_hidden is None or ckpt_hidden == expected_hidden:
        return
    if verbose:
        print(
            f"Removing stale checkpoint {checkpoint_path} "
            f"(hidden={ckpt_hidden}, expected={expected_hidden})",
            flush=True,
        )
    checkpoint_path.unlink()


def load_state_dict_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    key: str | None = None,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = _checkpoint_payload_state_dict(checkpoint, key)
    ckpt_hidden = _state_dict_hidden_size(state_dict)
    model_hidden = getattr(model, "hidden_size", None)
    if (
        ckpt_hidden is not None
        and model_hidden is not None
        and ckpt_hidden != model_hidden
    ):
        raise RuntimeError(
            f"Checkpoint hidden size {ckpt_hidden} != model hidden size {model_hidden} "
            f"({checkpoint_path})"
        )
    model.load_state_dict(state_dict)


def load_val_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
) -> float | None:
    """Load weights; return ``best_val_mse`` stored at save time (if any)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = _checkpoint_payload_state_dict(checkpoint, None)
    ckpt_hidden = _state_dict_hidden_size(state_dict)
    model_hidden = getattr(model, "hidden_size", None)
    if (
        ckpt_hidden is not None
        and model_hidden is not None
        and ckpt_hidden != model_hidden
    ):
        raise RuntimeError(
            f"Checkpoint hidden size {ckpt_hidden} != model hidden size {model_hidden} "
            f"({checkpoint_path})"
        )
    model.load_state_dict(state_dict)
    return _checkpoint_stored_best_val_mse(checkpoint)


def load_rollout_weights(
    model: torch.nn.Module,
    checkpoint_path: Path | None,
    best_state: dict[str, torch.Tensor] | None,
    *,
    verbose: bool,
    label: str,
) -> str:
    """Load best weights for rollout; fall back to in-memory best_state on mismatch."""
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            load_state_dict_checkpoint(model, checkpoint_path)
            return f"{label} checkpoint"
        except RuntimeError as exc:
            if verbose:
                print(
                    f"Could not load {label} checkpoint ({checkpoint_path}): {exc}",
                    flush=True,
                )
    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(f"Rollout using in-memory best-val weights for {label}", flush=True)
        return f"{label} best_state"
    if verbose:
        print(f"Rollout using final in-memory weights for {label}", flush=True)
    return f"{label} final"

# --- model factory ---


def architecture_label(config: SussilloTrainConfig) -> str:
    if config.dale_pv_som:
        return f"ei(pv_frac={config.pv_fraction_of_inhibitory:g})"
    return "standard"


def build_rnn_from_config(
    config: SussilloTrainConfig,
    n_in: int,
    n_out: int,
    device: torch.device,
    *,
    model: torch.nn.Module | None = None,
) -> torch.nn.Module:
    """Instantiate the RNN architecture implied by ``config`` (standard or PV/SOM)."""
    if config.dale_pv_som:
        built = EIRNN(
            n_in,
            config.hidden_size,
            n_out,
            tau=config.tau,
            tau_leak=config.tau_leak,
            excitatory_fraction=config.excitatory_fraction,
            pv_fraction=config.pv_fraction_of_inhibitory,
            e_to_e_init_connection_prob=getattr(config, "e_to_e_init_connection_prob", None),
            e_to_e_init_min_degree=getattr(config, "e_to_e_init_min_degree", True),
            allow_som_to_som_recurrent=getattr(config, "allow_som_to_som_recurrent", False),
            allow_self_recurrent=getattr(config, "allow_self_recurrent", True),
            pv_divisive=getattr(config, "pv_divisive", True),
            recurrent_block_init_probs=getattr(config, "recurrent_block_init_probs", None),
            recurrent_init=getattr(config, "recurrent_init", "spectral"),
        )
    elif model is not None:
        built = model
    else:
        built = SussilloRNN(n_in, config.hidden_size, n_out, tau=config.tau, tau_leak=config.tau_leak)

    return built.to(device)

# --- training loop ---


def _hidden_population_for_dale(model: torch.nn.Module) -> torch.Tensor | None:
    pop = getattr(model, "unit_population", None)
    if pop is not None:
        return pop
    return getattr(model, "neuron_sign", None)




def _val_loss_improved(new_val: float, best_val: float, min_delta: float) -> bool:
    """True when validation MSE improved by more than ``min_delta``."""
    if not np.isfinite(best_val):
        return True
    return new_val < best_val - min_delta


def _load_resume_training_state(history_json_path: Path | None) -> dict[str, Any] | None:
    if history_json_path is None or not history_json_path.is_file():
        return None
    payload = json.loads(history_json_path.read_text(encoding="utf-8"))
    epoch_rows = payload.get("epochs") or []
    if not epoch_rows:
        return None
    start_epoch = int(epoch_rows[-1]["epoch"]) + 1
    train_hist = [float(row["train_mse"]) for row in epoch_rows if "train_mse" in row]
    cca_trace = payload.get("cca_trace") or []
    best_val_mse = float(payload.get("best_val_mse", float("inf")))
    best_cca_tight = float(payload.get("best_cca_tight_mean", float("-inf")))
    best_cca_epoch = int(payload.get("best_cca_epoch", -1))
    best_cca_val_mse = float(payload.get("best_cca_val_mse", float("inf")))
    return {
        "start_epoch": start_epoch,
        "train_hist": train_hist,
        "epoch_records": epoch_rows,
        "cca_trace": list(cca_trace),
        "best_val_mse": best_val_mse,
        "best_cca_tight": best_cca_tight,
        "best_cca_epoch": best_cca_epoch,
        "best_cca_val_mse": best_cca_val_mse,
    }


def _resolve_tag(config: SussilloTrainConfig) -> str:
    if config.tag:
        return config.tag
    for path in (config.rollout_path, config.history_json_path, config.history_path, config.checkpoint):
        if path is None:
            continue
        stem = path.stem
        for suffix in ("_history", "_rollout"):
            if stem.endswith(suffix):
                return stem[: -len(suffix)]
    return "rnn"


def _resolve_dataset_tag(config: SussilloTrainConfig, *, tag: str) -> str:
    return config.dataset_tag or tag


def _resolve_cca_checkpoint(config: SussilloTrainConfig) -> Path | None:
    if config.cca_interval_epochs is None:
        return None
    if config.cca_checkpoint is not None:
        return config.cca_checkpoint
    if config.checkpoint is not None:
        return config.checkpoint.parent / "best_cca.pth"
    return None


def _resolve_cca_rollout_path(config: SussilloTrainConfig) -> Path | None:
    if config.cca_interval_epochs is None:
        return None
    if config.cca_rollout_path is not None:
        return config.cca_rollout_path
    if config.rollout_path is not None:
        return config.rollout_path.with_name(f"{config.rollout_path.stem}_cca{config.rollout_path.suffix}")
    return None


def _maybe_save_best_cca(
    model: SussilloRNN,
    epoch: int,
    cca_scores: dict[str, float],
    *,
    cca_checkpoint: Path | None,
    best_cca_tight: float,
    best_cca_epoch: int,
    best_cca_val_mse: float,
    val_mse: float,
    persistent_modes: int,
    require_healthy_dynamics: bool,
    cca_mse_threshold: float | None = None,
    val_mse_for_threshold: float | None = None,
) -> tuple[float, int, float, str]:
    """Save ``best_cca.pth`` when ``cc_tight_mean`` improves and dynamics are healthy."""
    cc = float(cca_scores["cc_tight_mean"])
    msg = f" | cc_tight_mean={cc:.4f}"
    threshold_val = val_mse if val_mse_for_threshold is None else val_mse_for_threshold
    if cca_mse_threshold is not None and threshold_val > cca_mse_threshold:
        if cc > best_cca_tight:
            msg += f" [SKIP CCA save: val_mse={threshold_val:.4f}>{cca_mse_threshold:g}]"
        return best_cca_tight, best_cca_epoch, best_cca_val_mse, msg
    if not np.isfinite(cc):
        msg += " [CCA skipped: non-finite rates]"
        return best_cca_tight, best_cca_epoch, best_cca_val_mse, msg
    healthy = persistent_modes >= 1
    if require_healthy_dynamics and not healthy:
        if cc > best_cca_tight:
            msg += f" [SKIP collapsed modes={persistent_modes}]"
        return best_cca_tight, best_cca_epoch, best_cca_val_mse, msg
    if cc <= best_cca_tight:
        return best_cca_tight, best_cca_epoch, best_cca_val_mse, msg
    if cca_checkpoint is not None:
        cca_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), cca_checkpoint)
        msg += f" [SAVED CCA={cc:.4f} val_mse={val_mse:.4f}]"
    return cc, epoch, val_mse, msg


def _effective_cca_interval(
    config: SussilloTrainConfig,
    best_val_mse: float,
    *,
    persistent_modes: int | None = None,
) -> int:
    if config.cca_interval_epochs is None:
        return 0
    if persistent_modes is not None and persistent_modes <= 1:
        return CCA_INTERVAL_EPOCHS
    if (
        config.cca_interval_until_mse is not None
        and config.cca_mse_threshold is not None
        and best_val_mse > config.cca_mse_threshold
    ):
        return config.cca_interval_until_mse
    return config.cca_interval_epochs


def _should_score_cca(
    epoch: int,
    total_epochs: int,
    interval: int,
) -> bool:
    if interval <= 0:
        return False
    if epoch == 0 or epoch == total_epochs - 1:
        return True
    return epoch % interval == 0


def _cca_mse_threshold_notice(
    config: SussilloTrainConfig,
    *,
    scheduling_best_val: float,
    cca_mse_threshold_reached: bool,
    verbose: bool,
) -> bool:
    if (
        config.cca_mse_threshold is not None
        and scheduling_best_val <= config.cca_mse_threshold
        and not cca_mse_threshold_reached
    ):
        if verbose:
            print(
                f"val_mse reached {config.cca_mse_threshold:g} "
                f"(best={scheduling_best_val:.6f}); "
                f"CCA interval -> {config.cca_interval_epochs} epochs",
                flush=True,
            )
        return True
    return cca_mse_threshold_reached


def _freeze_readout(model: SussilloRNN) -> None:
    """Fix readout to zero so ``z = Wr + b`` is identically zero."""
    with torch.no_grad():
        model.W.zero_()
        model.bz.zero_()
    model.W.requires_grad_(False)
    model.bz.requires_grad_(False)


def _ensure_nonzero_readout(model: SussilloRNN, target_norm: float | None) -> None:
    """Initialize / rescale W away from zero when enforcing a nontrivial nullspace."""
    if not hasattr(model, "W"):
        return
    pop = _hidden_population_for_dale(model)
    with torch.no_grad():
        if float(model.W.abs().sum()) == 0.0:
            if pop is not None:
                exc = pop > 0
                n_exc = max(int(exc.sum().item()), 1)
                scale = 1.0 / np.sqrt(n_exc)
                model.W.data[:, exc] = torch.randn(
                    model.output_size,
                    n_exc,
                    device=model.W.device,
                    dtype=model.W.dtype,
                ) * scale
            else:
                scale = 1.0 / max(float(np.sqrt(model.hidden_size)), 1.0)
                model.W.data.normal_(0.0, scale)
        if target_norm is not None and target_norm > 0:
            cur = torch.linalg.norm(model.W)
            if float(cur) > 0:
                model.W.mul_(float(target_norm) / cur)


@torch.no_grad()
def _project_readout_norm(model: SussilloRNN, target_norm: float) -> None:
    """Hard-project ``||W||_F`` to ``target_norm`` after an optimizer step."""
    if not hasattr(model, "W") or target_norm <= 0:
        return
    cur = torch.linalg.norm(model.W)
    if float(cur) > 0:
        model.W.mul_(float(target_norm) / cur)


@torch.no_grad()
def _project_excitatory_readout(model: SussilloRNN) -> None:
    """Zero readout weights on inhibitory hidden units (E-only readout)."""
    pop = _hidden_population_for_dale(model)
    if not hasattr(model, "W") or pop is None:
        return
    model.W.data[:, pop <= 0] = 0.0


def _train_mse(
    model: SussilloRNN,
    loader: DataLoader,
    loss_fn: SussilloLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    *,
    project_w_norm: bool = False,
    w_norm_target: float | None = None,
) -> float:
    model.train()
    num = den = 0.0
    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["target"].to(device)
        go_indices = batch["go_index"].to(device) if "go_index" in batch else None
        optimizer.zero_grad()
        outputs, rates, x_states = model(inputs)
        loss, metrics = loss_fn(
            outputs, targets, rates, x_states=x_states, go_indices=go_indices
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if hasattr(model, "project_recurrent_weights"):
            model.project_recurrent_weights()
        if hasattr(model, "project_pv_weights"):
            model.project_pv_weights()
        if project_w_norm and w_norm_target is not None:
            _project_readout_norm(model, w_norm_target)
        _project_excitatory_readout(model)
        num += metrics["task_num"]
        den += metrics["task_den"]
    return num / max(den, 1.0)


def _silent_unit_stats(
    model: SussilloRNN,
    rate_sum: torch.Tensor,
    rate_count: int,
) -> dict[str, int]:
    """Silent = whole-trial mean rate <= ``ACTIVE_MEAN_RATE_MIN`` on the val pass."""
    if rate_count <= 0:
        return {}
    mean_u = rate_sum / float(rate_count)
    silent = mean_u <= float(ACTIVE_MEAN_RATE_MIN)
    stats: dict[str, int] = {
        "n_silent": int(silent.sum().item()),
        "n_units": int(mean_u.numel()),
    }
    pop = _hidden_population_for_dale(model)
    if pop is not None:
        exc = pop > 0
        stats["n_exc"] = int(exc.sum().item())
        stats["n_silent_exc"] = int((silent & exc).sum().item())
    return stats


def _val_mse_and_modes(
    model: SussilloRNN,
    loader: DataLoader,
    device: torch.device,
    loss_fn: SussilloLoss | None = None,
) -> tuple[float, int, dict[str, int]]:
    model.eval()
    num = den = 0.0
    x_sum: torch.Tensor | None = None
    x_count = 0
    rate_sum: torch.Tensor | None = None
    rate_count = 0
    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            outputs, rates, x_states = model(inputs)
            if loss_fn is not None and loss_fn.task_loss != "mse":
                go_indices = batch["go_index"].to(device) if "go_index" in batch else None
                _, metrics = loss_fn(
                    outputs, targets, rates, x_states=x_states, go_indices=go_indices
                )
                num += metrics["task_num"]
                den += metrics["task_den"]
            else:
                err = outputs - targets
                num += torch.sum(err**2).item()
                den += err.numel()
            batch_sum = x_states.sum(dim=(0, 1))
            x_sum = batch_sum if x_sum is None else x_sum + batch_sum
            x_count += x_states.shape[0] * x_states.shape[1]
            batch_rate_sum = rates.sum(dim=(0, 1))
            rate_sum = batch_rate_sum if rate_sum is None else rate_sum + batch_rate_sum
            rate_count += rates.shape[0] * rates.shape[1]
    silent_stats = _silent_unit_stats(model, rate_sum, rate_count) if rate_sum is not None else {}
    return num / max(den, 1.0), model.count_persistent_modes(x_sum, x_count), silent_stats


@torch.no_grad()
def _rollout_rates(
    model: SussilloRNN,
    inputs: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval().to(device)
    chunks: list[np.ndarray] = []
    hidden = model.hidden_size
    for start in range(0, inputs.shape[0], batch_size):
        batch = inputs[start : start + batch_size].to(device)
        init = model.initial_hidden_state(batch.shape[0], device)
        _pred, rates, _x = model(batch, initial_state=init)
        chunks.append(rates.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _score_cca_vs_nkt(
    model: SussilloRNN,
    dataset: Any,
    events: Any,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    from drnn.analysis.cca import mo_align_cue_on_rates, score_mo_aligned_cca
    from drnn.constants import DT

    rates = _rollout_rates(model, dataset.inputs, device=device, batch_size=batch_size)
    rates_mo = mo_align_cue_on_rates(
        rates,
        np.asarray(dataset.go_indices, dtype=int),
        events,
        dt=DT,
    )
    return score_mo_aligned_cca(rates_mo, np.asarray(dataset.conditions, dtype=int))


def run_rnn_training(
    dataset: Any,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    config: SussilloTrainConfig,
    batch_size: int | None = None,
    model: torch.nn.Module | None = None,
    *,
    log_pv_som_init: bool = False,
) -> dict:
    torch.manual_seed(config.seed)
    tag = _resolve_tag(config)
    dataset_tag = _resolve_dataset_tag(config, tag=tag)

    train_loader = DataLoader(
        Subset(dataset, train_idx.tolist()),
        batch_size=batch_size or len(train_idx),
        shuffle=True,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx.tolist()),
        batch_size=len(val_idx),
        shuffle=False,
    )

    sample = next(iter(train_loader))
    n_in = sample["input"].shape[-1]
    n_out = sample["target"].shape[-1]
    model = build_rnn_from_config(config, n_in, n_out, device, model=model)
    _project_excitatory_readout(model)
    if log_pv_som_init and config.verbose and hasattr(model, "measure_pv_som_init_stats"):
        pv_stats = model.measure_pv_som_init_stats()
        print(
            "EI init | "
            f"gain_mean={pv_stats['gain_mean']:.4f} "
            f"sub_ratio={pv_stats['subtraction_ratio']:.4f} "
            f"(target={pv_stats['som_target_ratio']:.4f})",
            flush=True,
        )
    if (
        config.init_dale_excitatory_readout
        and _hidden_population_for_dale(model) is not None
        and config.task_loss != "null_readout"
        and not config.freeze_readout
    ):
        _ensure_nonzero_readout(model, config.w_norm_target)
        _project_excitatory_readout(model)
    if config.alpha_per_unit_jitter > 0:
        init_per_unit_heterogeneity(
            model,
            config.seed,
            use_recurrent_noise=False,
            alpha_jitter=config.alpha_per_unit_jitter,
        )
    if config.hidden_baseline_r > 0:
        init_hidden_baseline_rates(model, config.hidden_baseline_r, config.seed)
    elif config.hidden_baseline_x > 0:
        init_hidden_baseline(model, config.hidden_baseline_x)
    if (
        config.j_spectral_radius_init is not None
        and not config.resume
        and config.initial_checkpoint is None
    ):
        sr_before, sr_after = _rescale_j_spectral_radius(model, float(config.j_spectral_radius_init))
        if config.verbose:
            print(
                f"J spectral radius rescale: {sr_before:.4f} -> {sr_after:.4f} "
                f"(target={float(config.j_spectral_radius_init):g})",
                flush=True,
            )
    if config.initial_checkpoint is not None:
        ckpt = Path(config.initial_checkpoint)
        load_state_dict_checkpoint(model, ckpt)
        if config.verbose:
            print(f"Loaded initial_checkpoint={ckpt}", flush=True)
    loss_fn = SussilloLoss(
        model=model,
        alpha=config.alpha,
        beta=config.beta,
        gamma=config.gamma,
        task_loss=config.task_loss,
        soft_dtw_gamma=config.soft_dtw_gamma,
        soft_dtw_band=config.soft_dtw_band,
        soft_dtw_subsample=config.soft_dtw_subsample,
        soft_dtw_move_only=config.soft_dtw_move_only,
        fr_floor=config.fr_floor,
        fr_floor_weight=config.fr_floor_weight,
        prep_fr_floor=config.prep_fr_floor,
        prep_fr_weight=config.prep_fr_weight,
        prep_null_weight=config.prep_null_weight,
        w_norm_target=config.w_norm_target,
        w_norm_weight=config.w_norm_weight,
    )
    if config.task_loss == "null_readout" or config.freeze_readout:
        _freeze_readout(model)
    elif config.prep_null_weight > 0 or config.w_norm_weight > 0 or config.project_w_norm:
        _ensure_nonzero_readout(model, config.w_norm_target)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=config.lr,
    )

    if config.checkpoint is not None:
        config.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    cca_checkpoint = _resolve_cca_checkpoint(config)
    if not config.resume:
        remove_stale_checkpoint(
            config.checkpoint,
            expected_hidden=config.hidden_size,
            verbose=config.verbose,
        )
        remove_stale_checkpoint(
            cca_checkpoint,
            expected_hidden=config.hidden_size,
            verbose=config.verbose,
        )
    elif config.checkpoint is None or not config.checkpoint.is_file():
        raise FileNotFoundError(
            "resume=True requires an existing checkpoint at config.checkpoint"
        )

    if config.verbose:
        dale_mode = architecture_label(config)
        tau_msg = f"tau={config.tau}"
        if config.tau_leak is not None and config.tau_leak != config.tau:
            tau_msg = f"tau_drive={config.tau} tau_leak={config.tau_leak}"
        print(
            f"Training {config.label} on {device} | in={n_in} out={n_out} "
            f"| {config.epochs} epochs | hidden={config.hidden_size} | {tau_msg} | lr={config.lr} "
            f"| alpha={config.alpha} beta={config.beta} gamma={config.gamma} | task={config.task_loss}"
            + (
                f" soft_dtw_gamma={config.soft_dtw_gamma}"
                f" band={config.soft_dtw_band} subsample={config.soft_dtw_subsample}"
                f" move_only={config.soft_dtw_move_only}"
                if config.task_loss == "soft_dtw"
                else ""
            )
            + (
                f" fr_floor={config.fr_floor}" if config.task_loss == "null_readout" else ""
            )
            + (
                f" | prep_fr_w={config.prep_fr_weight:g} prep_null_w={config.prep_null_weight:g}"
                f" w_norm_tgt={config.w_norm_target}"
                if (config.prep_fr_weight > 0 or config.prep_null_weight > 0 or config.project_w_norm)
                else ""
            )
            + f" | arch={dale_mode}"
        )

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_since_improvement = 0
    window_min_val = float("inf")
    window_val_ckpt_saved = False
    window_val_ckpt_save_epoch = -1
    train_hist: list[float] = []
    epoch_records: list[dict[str, float | int]] = []
    cca_trace: list[dict[str, float | int]] = []
    cca_events = None
    cca_rollout_path = _resolve_cca_rollout_path(config)
    best_cca_tight = float("-inf")
    best_cca_epoch = -1
    best_cca_val_mse = float("inf")
    ever_healthy = False
    aborted_collapsed = False
    cca_mse_threshold_reached = False
    if config.cca_interval_epochs is not None:
        if config.cca_interval_epochs < 1:
            raise ValueError(f"cca_interval_epochs must be >= 1; got {config.cca_interval_epochs}")
        from drnn.constants import BEH_PATH
        from drnn.data.generation import load_event

        if config.cca_events_path is not None:
            cca_events = pd.read_csv(config.cca_events_path)
            cca_events["condition"] = cca_events["condition"].astype(int)
        else:
            cca_events = load_event(BEH_PATH)
        if len(cca_events) != len(dataset):
            raise ValueError(
                f"events ({len(cca_events)} trials) vs dataset ({len(dataset)} trials) misaligned"
            )
        if config.verbose:
            if (
                config.cca_interval_until_mse is not None
                and config.cca_mse_threshold is not None
            ):
                print(
                    f"CCA trace every {config.cca_interval_until_mse} epochs until "
                    f"val_mse<={config.cca_mse_threshold:g}, then every "
                    f"{config.cca_interval_epochs} vs NKT cortex"
                    + (f" | best_cca -> {cca_checkpoint}" if cca_checkpoint else "")
                )
            else:
                print(
                    f"CCA trace every {config.cca_interval_epochs} epochs vs NKT cortex"
                    + (f" | best_cca -> {cca_checkpoint}" if cca_checkpoint else "")
                )

    def _score_cca_trace(
        *,
        val_mse_for_cca: float,
        persistent_modes_for_cca: int,
        epoch_row: dict[str, float | int],
    ) -> str:
        nonlocal best_cca_tight, best_cca_epoch, best_cca_val_mse
        nonlocal cca_mse_threshold_reached

        if cca_events is None:
            return ""
        scheduling_best_val = min(best_val_loss, val_mse_for_cca)
        cca_interval = _effective_cca_interval(
            config,
            scheduling_best_val,
            persistent_modes=persistent_modes_for_cca,
        )
        cca_mse_threshold_reached = _cca_mse_threshold_notice(
            config,
            scheduling_best_val=scheduling_best_val,
            cca_mse_threshold_reached=cca_mse_threshold_reached,
            verbose=config.verbose,
        )
        if not _should_score_cca(epoch, config.epochs, cca_interval):
            return ""
        cca_scores = _score_cca_vs_nkt(
            model,
            dataset,
            cca_events,
            device,
            config.cca_batch_size,
        )
        epoch_row.update(cca_scores)
        cca_trace.append({"epoch": epoch, **cca_scores})
        best_cca_tight, best_cca_epoch, best_cca_val_mse, cca_msg = _maybe_save_best_cca(
            model,
            epoch,
            cca_scores,
            cca_checkpoint=cca_checkpoint,
            best_cca_tight=best_cca_tight,
            best_cca_epoch=best_cca_epoch,
            best_cca_val_mse=best_cca_val_mse,
            val_mse=val_mse_for_cca,
            persistent_modes=persistent_modes_for_cca,
            require_healthy_dynamics=config.require_healthy_dynamics,
            cca_mse_threshold=config.cca_mse_threshold,
            val_mse_for_threshold=scheduling_best_val,
        )
        if config.verbose and epoch % 10 != 0:
            cca_prefix = "CCA"
            print(
                f"Epoch {epoch:4d}/{config.epochs} | {cca_prefix}{cca_msg}",
                flush=True,
            )
        return cca_msg

    start_epoch = 0
    if config.resume:
        stored_best_val = load_val_checkpoint(model, config.checkpoint)
        resume_state = _load_resume_training_state(config.history_json_path)
        if resume_state is not None:
            start_epoch = int(resume_state["start_epoch"])
            train_hist = list(resume_state["train_hist"])
            epoch_records = list(resume_state["epoch_records"])
            cca_trace = list(resume_state["cca_trace"])
            best_cca_tight = float(resume_state["best_cca_tight"])
            best_cca_epoch = int(resume_state["best_cca_epoch"])
            best_cca_val_mse = float(resume_state["best_cca_val_mse"])
        if stored_best_val is not None:
            best_val_loss = float(stored_best_val)
        else:
            val_mse_ckpt, _, _ = _val_mse_and_modes(
                model, val_loader, device, loss_fn=loss_fn
            )
            best_val_loss = float(val_mse_ckpt)
        history_best = float(resume_state["best_val_mse"]) if resume_state is not None else float("inf")
        epochs_since_improvement = 0
        if config.enable_spike_revert:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ever_healthy = any(int(row.get("persistent_modes", 0)) >= 1 for row in epoch_records)
        if config.verbose:
            print(
                f"Resuming from epoch {start_epoch}/{config.epochs} "
                f"| tracked best_val_mse={best_val_loss:.6f} "
                f"| history best_val_mse={history_best:.6f}",
                flush=True,
            )
            if (
                resume_state is not None
                and np.isfinite(history_best)
                and history_best < best_val_loss - float(config.early_stopping_min_delta or 0.0)
            ):
                print(
                    "Checkpoint best_val_mse overrides history JSON "
                    "(history had a lower val from a different save).",
                    flush=True,
                )
        if start_epoch >= config.epochs:
            raise ValueError(
                f"Resume start epoch {start_epoch} >= epochs={config.epochs}; "
                "increase epochs in training config to continue."
            )

    for epoch in range(start_epoch, config.epochs):
        if config.verbose and epoch == 0 and config.task_loss == "soft_dtw":
            print("Epoch 0: running train/val pass (soft-DTW is slower than MSE)...", flush=True)
        if config.verbose and epoch == 0 and config.task_loss == "null_readout":
            print(
                f"Epoch 0: null readout (W/bz frozen at 0) | fr_floor={config.fr_floor}...",
                flush=True,
            )
        train_mse = _train_mse(
            model,
            train_loader,
            loss_fn,
            device,
            optimizer,
            project_w_norm=config.project_w_norm,
            w_norm_target=config.w_norm_target,
        )
        val_mse, persistent_modes, silent_stats = _val_mse_and_modes(
            model, val_loader, device, loss_fn=loss_fn
        )
        cca_msg = ""
        epoch_row: dict[str, float | int] = {
            "epoch": epoch,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "gamma": config.gamma,
            "persistent_modes": persistent_modes,
            **silent_stats,
        }
        cca_msg = _score_cca_trace(
            val_mse_for_cca=val_mse,
            persistent_modes_for_cca=persistent_modes,
            epoch_row=epoch_row,
        )
        train_hist.append(train_mse)
        if (
            config.task_loss == "null_readout"
            or config.prep_fr_weight > 0
            or config.prep_null_weight > 0
            or config.project_w_norm
        ):
            with torch.no_grad():
                r_sum = z_sum = n_r = n_z = 0.0
                r_all = 0.0
                n_all = 0
                for batch in val_loader:
                    inputs = batch["input"].to(device)
                    outputs, rates, _ = model(inputs)
                    r_all += float(rates.sum().cpu())
                    n_all += rates.numel()
                    if "go_index" in batch and (
                        config.prep_fr_weight > 0 or config.prep_null_weight > 0
                    ):
                        prep_mask = prep_mask_from_go_indices(
                            batch["go_index"].to(device), rates.shape[1], device=device
                        )
                        mask_f = prep_mask.to(dtype=rates.dtype).unsqueeze(-1)
                        r_sum += float((rates * mask_f).sum().cpu())
                        z_sum += float((outputs.abs() * mask_f).sum().cpu())
                        n_r += float(mask_f.expand_as(rates).sum().cpu())
                        n_z += float(mask_f.expand_as(outputs).sum().cpu())
                epoch_row["mean_r"] = r_all / max(n_all, 1)
                if n_r > 0:
                    epoch_row["mean_r_prep"] = r_sum / n_r
                if n_z > 0:
                    epoch_row["mean_abs_z_prep"] = z_sum / n_z
                if hasattr(model, "W"):
                    epoch_row["w_norm"] = float(readout_frobenius_norm(model).cpu())
        epoch_records.append(epoch_row)

        if persistent_modes >= 1:
            ever_healthy = True
        if (
            config.abort_unhealthy_after is not None
            and config.require_healthy_dynamics
            and not ever_healthy
            and epoch >= config.abort_unhealthy_after
        ):
            if config.verbose:
                print(
                    f"Abort collapsed run at epoch {epoch} | modes=0",
                    flush=True,
                )
            aborted_collapsed = True
            break

        min_delta = float(config.early_stopping_min_delta or 0.0)
        val_improving = _val_loss_improved(val_mse, best_val_loss, min_delta)
        healthy = persistent_modes >= 1
        should_save = val_improving and (healthy or not config.require_healthy_dynamics)

        if val_improving:
            best_val_loss = val_mse
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        save_msg = ""
        if should_save:
            best_train_loss = min(best_train_loss, train_mse)
            if config.enable_spike_revert:
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if config.checkpoint is not None:
                save_val_checkpoint(model, config.checkpoint, best_val_mse=best_val_loss)
            save_msg = f"[SAVED val={best_val_loss:.6f}]"
            if not config.require_healthy_dynamics and not healthy:
                save_msg = save_msg.replace("]", f" modes={persistent_modes}]")
        elif val_improving and config.require_healthy_dynamics and not healthy:
            save_msg = f"[SKIP collapsed modes={persistent_modes}]"

        window_min_val = min(window_min_val, float(val_mse))
        if should_save and config.checkpoint is not None:
            window_val_ckpt_saved = True
            window_val_ckpt_save_epoch = epoch

        revert_val = best_val_loss
        revert_state = best_state
        if (
            config.enable_spike_revert
            and revert_state is not None
            and np.isfinite(revert_val)
            and val_mse > revert_val * config.spike_factor
        ):
            model.load_state_dict(revert_state)
            optimizer.param_groups[0]["lr"] *= 0.5
            save_msg += f" [SPIKE REVERT lr={optimizer.param_groups[0]['lr']:.2e}]"

        log_every = 1 if config.task_loss in ("soft_dtw", "null_readout") else 10
        if config.verbose and epoch % log_every == 0:
            if config.task_loss == "null_readout":
                mean_r = float(epoch_row.get("mean_r", 0.0))
                print(
                    f"Epoch {epoch:4d}/{config.epochs} | modes={persistent_modes} | "
                    f"mean_r={mean_r:.4f} | fr_floor_loss train={train_mse:.6f} val={val_mse:.6f}"
                    f"{cca_msg} {save_msg}",
                    flush=True,
                )
            else:
                prep_msg = ""
                if config.prep_fr_weight > 0 or config.prep_null_weight > 0 or config.project_w_norm:
                    prep_msg = (
                        f" | r_prep={float(epoch_row.get('mean_r_prep', float('nan'))):.3f}"
                        f" |z|_prep={float(epoch_row.get('mean_abs_z_prep', float('nan'))):.4f}"
                        f" ||W||={float(epoch_row.get('w_norm', float('nan'))):.3f}"
                    )
                silent_msg = ""
                if "n_silent_exc" in epoch_row:
                    silent_msg = (
                        f" | silent_E={epoch_row['n_silent_exc']}/{epoch_row.get('n_exc', '?')}"
                    )
                elif "n_silent" in epoch_row:
                    silent_msg = f" | silent={epoch_row['n_silent']}/{epoch_row.get('n_units', '?')}"
                interval_parts: list[str] = []
                if log_every > 1:
                    if window_min_val < float(val_mse) - 1e-12:
                        interval_parts.append(f"10ep_min={window_min_val:.6f}")
                    if (
                        window_val_ckpt_saved
                        and window_val_ckpt_save_epoch >= 0
                        and window_val_ckpt_save_epoch != epoch
                    ):
                        interval_parts.append(f"ckpt@{window_val_ckpt_save_epoch}")
                interval_msg = f" | {' '.join(interval_parts)}" if interval_parts else ""
                print(
                    f"Epoch {epoch:4d}/{config.epochs} | modes={persistent_modes} | "
                    f"train={train_mse:.6f} val={val_mse:.6f} best={best_val_loss:.6f}"
                    f"{interval_msg}{silent_msg}{prep_msg}{cca_msg} {save_msg}",
                    flush=True,
                )
                if log_every > 1:
                    window_min_val = float("inf")
                    window_val_ckpt_saved = False
                    window_val_ckpt_save_epoch = -1

        if (
            config.early_stopping_patience is not None
            and epochs_since_improvement >= config.early_stopping_patience
        ):
            if config.verbose:
                print(
                    f"Early stopping after {epoch + 1} epochs | "
                    f"no val improvement for {config.early_stopping_patience} epochs"
                )
            break

    if (
        cca_events is not None
        and not aborted_collapsed
        and (not cca_trace or cca_trace[-1]["epoch"] != epoch)
        and _should_score_cca(
            epoch,
            config.epochs,
            _effective_cca_interval(
                config,
                best_val_loss,
                persistent_modes=persistent_modes,
            ),
        )
    ):
        cca_scores = _score_cca_vs_nkt(
            model,
            dataset,
            cca_events,
            device,
            config.cca_batch_size,
        )
        cca_trace.append({"epoch": epoch, **cca_scores})
        if epoch_records and epoch_records[-1]["epoch"] == epoch:
            epoch_records[-1].update(cca_scores)
        best_cca_tight, best_cca_epoch, best_cca_val_mse, cca_save_msg = _maybe_save_best_cca(
            model,
            epoch,
            cca_scores,
            cca_checkpoint=cca_checkpoint,
            best_cca_tight=best_cca_tight,
            best_cca_epoch=best_cca_epoch,
            best_cca_val_mse=best_cca_val_mse,
            val_mse=val_mse,
            persistent_modes=persistent_modes,
            require_healthy_dynamics=config.require_healthy_dynamics,
        )
        if config.verbose:
            print(
                f"Epoch {epoch:4d}/{config.epochs} | final CCA{cca_save_msg}",
                flush=True,
            )

    report_val_mse = best_val_loss
    report_cca_tight = best_cca_tight
    report_cca_epoch = best_cca_epoch
    report_cca_val_mse = best_cca_val_mse
    if config.history_path is not None:
        config.history_path.parent.mkdir(parents=True, exist_ok=True)
        history_arrays: dict[str, np.ndarray] = {
            "train_mse": np.array(train_hist),
            "val_mse": np.array([row["val_mse"] for row in epoch_records]),
            "gamma": np.array([row["gamma"] for row in epoch_records]),
            "persistent_modes": np.array([row["persistent_modes"] for row in epoch_records]),
        }
        for key in (
            "dale_wrong_frac",
            "dale_pure_col_frac",
            "dale_sign_penalty",
            "dale_proj_rel_err",
            "n_silent",
            "n_silent_exc",
        ):
            if epoch_records and any(key in row for row in epoch_records):
                history_arrays[key] = np.array(
                    [float(row[key]) if key in row else float("nan") for row in epoch_records],
                    dtype=float,
                )
        np.savez(config.history_path, **history_arrays)
    save_history_json(
        config.history_json_path,
        tag=tag,
        best_val_mse=report_val_mse,
        config=config,
        epochs=epoch_records,
        cca_trace=cca_trace or None,
        best_cca_tight_mean=report_cca_tight if report_cca_epoch >= 0 else None,
        best_cca_epoch=report_cca_epoch if report_cca_epoch >= 0 else None,
        best_cca_val_mse=report_cca_val_mse if report_cca_epoch >= 0 else None,
        cca_checkpoint=cca_checkpoint,
        cca_rollout_path=cca_rollout_path,
    )

    if config.rollout_path is not None and config.checkpoint is not None and config.checkpoint.exists():
        load_rollout_weights(
            model,
            config.checkpoint,
            best_state,
            verbose=config.verbose,
            label="val",
        )
        save_rollout_npz(
            config.rollout_path,
            model=model,
            dataset=dataset,
            train_idx=train_idx,
            val_idx=val_idx,
            device=device,
            batch_size=max(1, min(256, len(train_idx))),
            metadata={"tag": tag, "hidden_size": config.hidden_size},
        )
    elif config.rollout_path is not None and config.verbose:
        print(f"Rollout skipped — missing checkpoint at {config.checkpoint}")

    from drnn.data.dataloader import save_aligned_rollout_views
    from drnn.data.rates import Rates

    def _rollout_align_events(n_trials: int) -> pd.DataFrame | None:
        if config.cca_events_path is None or not config.cca_events_path.is_file():
            return None
        events = pd.read_csv(config.cca_events_path)
        if len(events) != n_trials:
            if config.verbose:
                print(
                    f"Skipped aligned rollout views — events ({len(events)}) "
                    f"!= rollout trials ({n_trials})"
                )
            return None
        return events

    if (
        cca_rollout_path is not None
        and cca_checkpoint is not None
        and cca_checkpoint.exists()
    ):
        cca_loaded = False
        if cca_checkpoint.exists():
            try:
                load_state_dict_checkpoint(model, cca_checkpoint)
                cca_loaded = True
            except RuntimeError as exc:
                if config.verbose:
                    print(
                        f"Best-CCA rollout skipped — could not load checkpoint "
                        f"({cca_checkpoint}): {exc}",
                        flush=True,
                    )
        if cca_loaded:
            save_rollout_npz(
                cca_rollout_path,
                model=model,
                dataset=dataset,
                train_idx=train_idx,
                val_idx=val_idx,
                device=device,
                batch_size=max(1, min(256, len(train_idx))),
                metadata={"tag": tag, "hidden_size": config.hidden_size},
            )
            cca_rates = Rates.from_rollout_npz(
                tag,
                rollout_path=cca_rollout_path,
                dataset_tag=dataset_tag,
            )
            align_events = _rollout_align_events(cca_rates.trials_first("rates").shape[0])
            if align_events is not None:
                save_aligned_rollout_views(cca_rates, events=align_events)
            if config.verbose:
                print(f"Saved best-CCA rollout -> {cca_rollout_path}")
    elif cca_rollout_path is not None and config.verbose and cca_checkpoint is not None:
        print(f"Best-CCA rollout skipped — missing checkpoint at {cca_checkpoint}")

    if (
        cca_checkpoint is None or not cca_checkpoint.exists()
    ) and config.rollout_path is not None and config.rollout_path.exists():
        mse_rates = Rates.from_rollout_npz(
            tag,
            rollout_path=config.rollout_path,
            dataset_tag=dataset_tag,
        )
        align_events = _rollout_align_events(mse_rates.trials_first("rates").shape[0])
        if align_events is not None:
            save_aligned_rollout_views(mse_rates, events=align_events)

    if config.verbose:
        print(f"\nDone. Best val MSE: {report_val_mse:.6f}")
        if report_cca_epoch >= 0:
            print(
                f"Best CCA: {report_cca_tight:.4f} at epoch {report_cca_epoch} "
                f"(val_mse={report_cca_val_mse:.6f})"
                + (f" -> {cca_checkpoint}" if cca_checkpoint else "")
            )
    return {
        "best_val_mse": report_val_mse,
        "best_cca_tight_mean": report_cca_tight if report_cca_epoch >= 0 else None,
        "best_cca_epoch": report_cca_epoch if report_cca_epoch >= 0 else None,
        "best_cca_val_mse": report_cca_val_mse if report_cca_epoch >= 0 else None,
        "checkpoint": str(config.checkpoint) if config.checkpoint else None,
        "cca_checkpoint": str(cca_checkpoint) if cca_checkpoint else None,
        "cca_rollout_path": str(cca_rollout_path) if cca_rollout_path else None,
        "history_path": str(config.history_path) if config.history_path else None,
        "history_json_path": str(config.history_json_path) if config.history_json_path else None,
        "rollout_path": str(config.rollout_path) if config.rollout_path else None,
    }


def train_sussillo_rnn(
    dataset: Any,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    config: SussilloTrainConfig,
    batch_size: int | None = None,
    model: torch.nn.Module | None = None,
) -> dict:
    """Train a standard (non-EI) Sussillo RNN."""
    return run_rnn_training(
        dataset,
        train_idx,
        val_idx,
        device,
        config,
        batch_size=batch_size,
        model=model,
        log_pv_som_init=False,
    )


def standard_config_fields(config: StandardTrainConfig) -> dict[str, object]:
    return {f.name: getattr(config, f.name) for f in fields(StandardTrainConfig) if hasattr(config, f.name)}


def ei_train_config(config: EITrainConfig) -> SussilloTrainConfig:
    full = to_sussillo_config(
        StandardTrainConfig(**standard_config_fields(config)),
        dale_pv_som=True,
        excitatory_fraction=config.excitatory_fraction,
        pv_fraction_of_inhibitory=config.pv_fraction_of_inhibitory,
        e_to_e_init_connection_prob=config.e_to_e_init_connection_prob,
        e_to_e_init_min_degree=config.e_to_e_init_min_degree,
        allow_som_to_som_recurrent=config.allow_som_to_som_recurrent,
        allow_self_recurrent=config.allow_self_recurrent,
        pv_divisive=config.pv_divisive,
        recurrent_block_init_probs=config.recurrent_block_init_probs,
        recurrent_init=config.recurrent_init,
        j_spectral_radius_init=config.j_spectral_radius_init,
    )
    full.label = config.label
    return full


def train_ei_rnn(
    dataset,
    train_idx,
    val_idx,
    device,
    config: EITrainConfig,
    batch_size: int | None = None,
) -> dict:
    """Train the E / PV / SOM EI RNN."""
    return run_rnn_training(
        dataset,
        train_idx,
        val_idx,
        device,
        ei_train_config(config),
        batch_size=batch_size,
        log_pv_som_init=True,
    )