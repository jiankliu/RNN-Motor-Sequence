"""Shared helpers for I dose-response and class-wide I scale."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn

from drnn.data.rates import Rates
from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    DR_CONDITION_IDS,
    PREP_WINDOW_S,
    UNTIL_GO_SEEDS,
    RolloutCheckpoint,
    rnn_rollout_checkpoint_path,
    rnn_run_dir,
    seed_run_dir,
)
from drnn.models import build_rnn_from_config
from drnn.models.sussillo_trainer import (
    StandardTrainConfig,
    SussilloTrainConfig,
    load_state_dict_checkpoint,
    to_sussillo_config,
)
from drnn.models.velocity_runs import GRID_CELLS, GridCell, build_grid_dataset
from drnn.utils import DISRUPTION_FAMILY_STYLE

EXPERIMENT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DATA_DIR = EXPERIMENT_DIR / "data"


def figure_svg_path(tag: str, stem: str) -> Path:
    """Output SVG for a model tag (PCA EI keeps legacy short filenames)."""
    if tag in ("velocity_ei_until_go", "velocity_pca_ei_short_until_go"):
        return EXPERIMENT_DIR / f"{stem}.svg"
    if tag in ("velocity_ei_cue_until_go", "velocity_cue_ei_short_until_go"):
        return EXPERIMENT_DIR / f"{stem}_cue.svg"
    return EXPERIMENT_DIR / f"{stem}_{tag}.svg"


_FIG6_H2_EXISTS_DIR = EXPERIMENT_DIR.parent / "fig6_h2_exists"
if str(_FIG6_H2_EXISTS_DIR) not in sys.path:
    sys.path.insert(0, str(_FIG6_H2_EXISTS_DIR))
from fit_h1_h2 import fit_h2_window  # noqa: E402

TAGS: tuple[str, ...] = (
    "velocity_pca_ei_short_until_go",
    "velocity_cue_ei_short_until_go",
)
ALL_TAGS: tuple[str, ...] = (
    *TAGS,
    "velocity_ei_until_go",
    "velocity_ei_cue_until_go",
    "emg_ei_until_go",
)
RNN_SEEDS: tuple[int, ...] = tuple(UNTIL_GO_SEEDS)
DEFAULT_CHECKPOINT: RolloutCheckpoint = "mse"
# Train/val split and perturbation RNG. Model identity is RunRef.seed.
SEED = 43

K_VALUES: tuple[int, ...] = (1, 2, 3, 4, 5)
DECODE_K_VALUES: tuple[int, ...] = K_VALUES
DECODE_RANDOM_REPEATS: int = 20
TOP_H2_LOAD_ALIASES: frozenset[str] = frozenset({"high_h2", "top_h2_load", "top_r2_mul"})

TRAIN_FRACTION = 0.8
BATCH_SIZE = 64

I_SCALE_CELLS: tuple[str, ...] = ("pv", "som", "e")
I_SCALE_PATHS: tuple[str, ...] = ("j", "p")
I_SCALE_ALPHAS: tuple[float, ...] = (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15)
I_SCALE_ALPHAS_PERTURB: tuple[float, ...] = tuple(a for a in I_SCALE_ALPHAS if abs(a - 1.0) > 1e-12)
I_SCALE_MSE_MAX_RATIO = 2.0


@dataclass(frozen=True)
class SilenceFamily:
    name: str
    pool: str
    cut: str
    ranked: bool
    label: str


SILENCE_FAMILIES: tuple[SilenceFamily, ...] = (
    SilenceFamily("random", "i", "j", False, "random I (baseline)"),
    SilenceFamily("high_h2", "i", "j", True, "top H2 I"),
    SilenceFamily("e", "e", "j", False, "E"),
    SilenceFamily("pv_divisive", "pv", "p", False, "PV divisive"),
    SilenceFamily("som", "som", "j", False, "SOM"),
)
FAMILY_BY_NAME: dict[str, SilenceFamily] = {f.name: f for f in SILENCE_FAMILIES}
REPEAT_FAMILIES: tuple[SilenceFamily, ...] = tuple(f for f in SILENCE_FAMILIES if not f.ranked)
RANKED_FAMILIES: tuple[SilenceFamily, ...] = tuple(f for f in SILENCE_FAMILIES if f.ranked)
SELECTION_STRATEGIES: tuple[str, ...] = tuple(f.name for f in SILENCE_FAMILIES)
FAMILY_STYLE: dict[str, dict[str, str]] = {
    name: dict(style) for name, style in DISRUPTION_FAMILY_STYLE.items()
}


@dataclass(frozen=True)
class AnalysisSpec:
    output_tag: str
    dataset_tag: str
    label: str


ANALYSIS_SPECS: dict[str, AnalysisSpec] = {
    "velocity_pca_ei_short_until_go": AnalysisSpec(
        "velocity_pca_ei_short_until_go", "velocity_rnn", "Velocity PCA EI short until_go"
    ),
    "velocity_cue_ei_short_until_go": AnalysisSpec(
        "velocity_cue_ei_short_until_go", "velocity_rnn", "Velocity cue EI short until_go"
    ),
    "velocity_ei_until_go": AnalysisSpec(
        "velocity_ei_until_go", "velocity_rnn", "Velocity until_go EI"
    ),
    "velocity_ei_cue_until_go": AnalysisSpec(
        "velocity_ei_cue_until_go", "velocity_rnn", "Velocity EI cue until_go"
    ),
    "emg_ei_until_go": AnalysisSpec(
        "emg_ei_until_go", "emg_rnn", "EMG EI until_go"
    ),
}


@dataclass(frozen=True)
class DoseCondition:
    k: int
    strategy: str
    repeat: int | None = None

    @property
    def slug(self) -> str:
        if self.k == 0:
            return "baseline"
        strategy = _resolve_selection_strategy(self.strategy)
        slug = f"k{self.k}_{strategy}"
        if self.repeat is not None:
            slug = f"{slug}_r{self.repeat:02d}"
        return slug


@dataclass(frozen=True)
class ScaleCondition:
    cell: str
    alpha: float
    k: int = 0
    strategy: str = ""
    path: str = "j"

    @property
    def slug(self) -> str:
        alpha_s = f"{self.alpha:.2f}".replace(".", "p")
        stem = f"{self.cell}_{self.path}_a{alpha_s}" if self.cell == "pv" else f"{self.cell}_a{alpha_s}"
        if self.k > 0:
            strategy = self.strategy or "random"
            return f"{stem}_k{self.k}_{strategy}"
        return stem


def resolve_cell(tag: str) -> GridCell:
    for cell in GRID_CELLS:
        if cell.output_tag == tag:
            return cell
    raise ValueError(f"No grid cell for tag {tag!r}")


def analysis_spec(tag: str | RunRef) -> AnalysisSpec:
    key = tag.tag if isinstance(tag, RunRef) else tag
    if key not in ANALYSIS_SPECS:
        raise ValueError(f"Unknown tag {key!r}")
    return ANALYSIS_SPECS[key]


@dataclass(frozen=True)
class RunRef:
    """One until_go EI run: tag, optional seed, checkpoint (default CCA)."""

    tag: str
    seed: int | None = None
    checkpoint: str = DEFAULT_CHECKPOINT

    @property
    def data_dir(self) -> Path:
        if self.seed is None:
            return EXPERIMENT_DATA_DIR / self.tag
        return EXPERIMENT_DATA_DIR / self.tag / self.checkpoint / f"seed_{self.seed:04d}"

    @property
    def run_dir(self) -> Path:
        if self.seed is not None:
            return seed_run_dir(self.tag, self.seed)
        return _legacy_run_dir(self.tag)

    @property
    def label(self) -> str:
        if self.seed is None:
            return f"{self.tag} {self.checkpoint}"
        return f"{self.tag} seed_{self.seed:04d} {self.checkpoint}"


def coerce_run(
    tag: str | RunRef,
    *,
    seed: int | None = None,
    checkpoint: str | None = None,
) -> RunRef:
    if isinstance(tag, RunRef):
        return tag
    return RunRef(tag=tag, seed=seed, checkpoint=checkpoint or DEFAULT_CHECKPOINT)


def add_seed_cli(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="RNN seeds (default: seed 44)",
    )
    parser.add_argument(
        "--checkpoint",
        choices=("cca", "mse"),
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=None,
        help=f"k ladder (default: {list(K_VALUES)})",
    )


def add_run_cli(parser: argparse.ArgumentParser, *, tag_required: bool = False) -> None:
    parser.add_argument(
        "--tag",
        choices=list(ALL_TAGS),
        required=tag_required,
        default=None if tag_required else None,
        help=f"Single model tag (default: all in TAGS: {list(TAGS)})",
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        choices=list(ALL_TAGS),
        default=None,
        help=f"Multiple tags (overrides --tag). Default: {list(TAGS)}",
    )
    add_seed_cli(parser)


def runs_from_cli(args: argparse.Namespace) -> list[RunRef]:
    if getattr(args, "tag", None):
        tags = [args.tag]
    elif getattr(args, "tags", None):
        tags = list(args.tags)
    else:
        tags = list(TAGS)
    checkpoint = getattr(args, "checkpoint", DEFAULT_CHECKPOINT)
    seeds = tuple(args.seeds) if getattr(args, "seeds", None) is not None else RNN_SEEDS
    return [RunRef(tag=t, seed=int(s), checkpoint=checkpoint) for t in tags for s in seeds]


def k_values_from_cli(args: argparse.Namespace) -> tuple[int, ...]:
    if getattr(args, "k_values", None):
        return tuple(int(k) for k in args.k_values)
    return K_VALUES


def add_repeat_cli(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repeats", type=int, default=DECODE_RANDOM_REPEATS)
    parser.add_argument(
        "--families",
        nargs="+",
        choices=list(family_names()),
        default=None,
        help="Random-repeat families (default: all non-ranked).",
    )
    parser.add_argument("--decode-seed", type=int, default=0)
    parser.add_argument("--save-rollouts", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")


def families_from_cli(args: argparse.Namespace) -> tuple[SilenceFamily, ...]:
    if getattr(args, "families", None):
        families = tuple(resolve_family(name) for name in args.families)
        return tuple(f for f in families if not f.ranked)
    return REPEAT_FAMILIES


def family_names() -> tuple[str, ...]:
    return tuple(f.name for f in SILENCE_FAMILIES)


def resolve_family(name: str) -> SilenceFamily:
    key = _resolve_selection_strategy(name)
    if key not in FAMILY_BY_NAME:
        raise ValueError(f"Unknown silence family {name!r}")
    return FAMILY_BY_NAME[key]


def tag_data_dir(tag: str | RunRef) -> Path:
    return coerce_run(tag).data_dir


def dose_dir(tag: str | RunRef) -> Path:
    return tag_data_dir(tag) / "dose_response"


def aggregate_dose_dir(tag: str | RunRef) -> Path:
    """Tag-root folder for seed-mean SVGs."""
    key = tag.tag if isinstance(tag, RunRef) else tag
    return EXPERIMENT_DATA_DIR / key / "dose_response"


def i_scale_dir(tag: str | RunRef) -> Path:
    return tag_data_dir(tag) / "i_scale"


def i_scale_rollout_path(tag: str | RunRef, condition: ScaleCondition) -> Path:
    return i_scale_dir(tag) / f"rollout_{condition.slug}.npz"


def i_scale_h2_path(tag: str | RunRef, condition: ScaleCondition) -> Path:
    return i_scale_dir(tag) / f"h2_{condition.slug}.npz"


def _legacy_run_dir(tag: str) -> Path:
    """Tag-root ``c_outputs/{tag}/``, or the first seed dir that has history."""
    base = rnn_run_dir(tag)
    if (base / f"{tag}_history.json").is_file():
        return base
    seed_dirs = sorted(base.glob("seed_*"))
    for seed_dir in seed_dirs:
        if (seed_dir / f"{tag}_history.json").is_file():
            return seed_dir
    return base


def resolve_run_dir(tag: str | RunRef) -> Path:
    return coerce_run(tag).run_dir


def checkpoint_path(tag: str | RunRef) -> Path:
    run = coerce_run(tag)
    run_dir = run.run_dir
    names = ("best_cca.pth", f"best_{run.tag}.pth") if run.checkpoint == "cca" else (f"best_{run.tag}.pth",)
    for name in names:
        path = run_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing checkpoint under {run_dir}")


def baseline_regression_path(tag: str | RunRef) -> Path:
    run = coerce_run(tag)
    analysis = run.run_dir / "analysis"
    names = (
        "regression_full_cca.npz",
        "regression_cca.npz",
        "regression_full.npz",
    )
    if run.checkpoint != "cca":
        names = ("regression_full.npz", "regression_cca.npz")
    for name in names:
        path = analysis / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing baseline regression under {analysis}")


def history_json_path(tag: str | RunRef) -> Path:
    run = coerce_run(tag)
    path = run.run_dir / f"{run.tag}_history.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing history JSON: {path}")
    return path


def _sussillo_config_from_history(tag: str | RunRef) -> SussilloTrainConfig:
    meta = json.loads(history_json_path(tag).read_text(encoding="utf-8"))
    cfg = meta["config"]
    kwargs: dict[str, Any] = {
        "hidden_size": int(cfg["hidden_size"]),
        "tau": float(cfg["tau"]),
        "seed": int(cfg.get("seed", SEED)),
    }
    if cfg.get("tau_leak") is not None:
        kwargs["tau_leak"] = float(cfg["tau_leak"])
    base = StandardTrainConfig(**kwargs)
    return to_sussillo_config(
        base,
        dale_pv_som=True,
        excitatory_fraction=float(cfg.get("excitatory_fraction", 0.8)),
        pv_fraction_of_inhibitory=float(cfg.get("pv_fraction_of_inhibitory", 0.5)),
    )


def load_pv_som_model(
    tag: str | RunRef,
    *,
    checkpoint: Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, Any, SussilloTrainConfig]:
    """Load trained PV/SOM model, trial dataset, and training config."""
    run = coerce_run(tag)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cell = resolve_cell(run.tag)
    config = _sussillo_config_from_history(run)
    dataset, _ = build_grid_dataset(cell)
    sample = dataset[0]
    n_in = int(sample["input"].shape[-1])
    n_out = int(sample["target"].shape[-1])
    ckpt = checkpoint or checkpoint_path(run)
    model = build_rnn_from_config(config, n_in, n_out, device)
    load_state_dict_checkpoint(model, ckpt)
    model.eval()
    return model, dataset, config


def random_repeat_seed(repeat: int) -> int:
    return SEED + 10_000 + int(repeat)


def dose_random_repeats_dir(tag: str | RunRef) -> Path:
    return dose_dir(tag) / "random_repeats"


def dose_rollout_path(tag: str | RunRef, condition: DoseCondition) -> Path:
    return dose_dir(tag) / f"rollout_{condition.slug}.npz"


def resolve_dose_rollout_path(tag: str | RunRef, condition: DoseCondition) -> Path:
    """Return rollout path, including legacy top_r2_mul filenames."""
    primary = dose_rollout_path(tag, condition)
    if primary.is_file():
        return primary
    if _resolve_selection_strategy(condition.strategy) == "high_h2":
        for alias in sorted(TOP_H2_LOAD_ALIASES):
            legacy = dose_dir(tag) / f"rollout_k{condition.k}_{alias}.npz"
            if legacy.is_file():
                return legacy
    return primary


def baseline_h2_path(tag: str | RunRef) -> Path:
    return dose_dir(tag) / "h2_baseline.npz"


def h2_npz_has_baseline_mask(path: Path) -> bool:
    """True when cached H2 was fit with a fixed cue-on baseline ``active_mask``."""
    if not path.is_file():
        return False
    with np.load(path) as data:
        return "active_mask" in data.files


def dose_h2_path(tag: str | RunRef, condition: DoseCondition) -> Path:
    if condition.repeat is not None:
        return dose_random_repeats_dir(tag) / f"h2_{condition.slug}.npz"
    return dose_dir(tag) / f"h2_{condition.slug}.npz"


def resolve_dose_h2_path(tag: str | RunRef, condition: DoseCondition) -> Path:
    primary = dose_h2_path(tag, condition)
    if primary.is_file():
        return primary
    if _resolve_selection_strategy(condition.strategy) == "high_h2":
        for alias in sorted(TOP_H2_LOAD_ALIASES):
            legacy = dose_dir(tag) / f"h2_k{condition.k}_{alias}.npz"
            if legacy.is_file():
                return legacy
    return primary


def _resolve_selection_strategy(strategy: str) -> str:
    if strategy in TOP_H2_LOAD_ALIASES:
        return "high_h2"
    if strategy in FAMILY_BY_NAME:
        return strategy
    raise ValueError(f"Unknown selection strategy {strategy!r}")


DalePerturbationMode = Literal[
    "baseline",
    "zero_i_out",
    "zero_i_act",
    "scale_i_out",
    "scale_e_out",
    "scale_pv_divisive",
    "zero_e_out",
    "zero_e_act",
    "control_e_out",
]


def inhibitory_mask(model: nn.Module) -> torch.Tensor:
    if hasattr(model, "unit_population"):
        return model.unit_population <= 0
    if hasattr(model, "neuron_sign"):
        return model.neuron_sign < 0
    if hasattr(model, "sign_matrix"):
        return model.sign_matrix[0] < 0
    raise TypeError(f"Model {type(model).__name__} has no Dale neuron_sign / sign_matrix")


def excitatory_mask(model: nn.Module) -> torch.Tensor:
    return ~inhibitory_mask(model)


def pv_mask(model: nn.Module) -> torch.Tensor:
    if hasattr(model, "pv_mask"):
        return model.pv_mask
    raise TypeError(f"Model {type(model).__name__} has no pv_mask buffer")


def som_mask(model: nn.Module) -> torch.Tensor:
    if hasattr(model, "som_mask"):
        return model.som_mask
    raise TypeError(f"Model {type(model).__name__} has no som_mask buffer")


class ZeroMaskedActivitySussilloRNN(nn.Module):
    """Wrap a Sussillo RNN and zero selected hidden units before recurrence."""

    def __init__(self, base: nn.Module, unit_mask: torch.Tensor) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("unit_mask", unit_mask.clone())

    @property
    def effective_J(self) -> torch.Tensor:
        return self.base.effective_J

    def forward(self, inputs, initial_state=None):
        batch_size, seq_len, _ = inputs.size()
        base = self.base
        hidden_size = base.hidden_size

        if initial_state is None:
            x = torch.randn(batch_size, hidden_size, device=inputs.device) * 0.1
        else:
            x = initial_state

        z_history, r_history, x_history = [], [], []
        j = self.effective_J
        masked = self.unit_mask

        for t in range(seq_len):
            u_t = inputs[:, t, :]
            r_prev = torch.where(x < 0, torch.zeros_like(x), torch.tanh(x))
            r_prev = r_prev.clone()
            r_prev[:, masked] = 0.0
            recurrent = torch.mm(r_prev, j.t())
            external = torch.mm(u_t, base.B.t())
            x = base.integrate_hidden(x, recurrent + external + base.bx)
            r_new = torch.where(x < 0, torch.zeros_like(x), torch.tanh(x))
            z = torch.mm(r_new, base.W.t()) + base.bz
            z_history.append(z.unsqueeze(1))
            r_history.append(r_new.unsqueeze(1))
            x_history.append(x.unsqueeze(1))

        return (
            torch.cat(z_history, dim=1),
            torch.cat(r_history, dim=1),
            torch.cat(x_history, dim=1),
        )


def _inv_softplus_value(y: float) -> torch.Tensor:
    y_t = torch.tensor(y, dtype=torch.float32).clamp(min=1e-8)
    return torch.log(torch.expm1(y_t))


def apply_dale_perturbation(
    model: nn.Module,
    mode: DalePerturbationMode,
    *,
    seed: int = 43,
    silenced_units: Sequence[int] | torch.Tensor | None = None,
    scale_factor: float = 1.0,
) -> nn.Module:
    """Return a perturbed copy (or activity wrapper) for inference rollouts."""
    if mode == "baseline":
        return model

    inh = inhibitory_mask(model)
    exc = excitatory_mask(model)
    if silenced_units is not None:
        unit_idx = torch.as_tensor(list(silenced_units), dtype=torch.long, device=inh.device)
        if unit_idx.numel() == 0:
            raise ValueError("silenced_units must be non-empty when provided")
        if mode in ("zero_e_out", "zero_e_act"):
            if not torch.all(exc[unit_idx]):
                bad = unit_idx[~exc[unit_idx]].tolist()
                raise ValueError(f"silenced_units must be excitatory; got non-E indices {bad}")
        elif mode == "scale_pv_divisive":
            pv = pv_mask(model)
            if not torch.all(pv[unit_idx]):
                bad = unit_idx[~pv[unit_idx]].tolist()
                raise ValueError(f"silenced_units must be PV; got non-PV indices {bad}")
        elif mode in ("zero_i_out", "zero_i_act", "scale_i_out"):
            if not torch.all(inh[unit_idx]):
                bad = unit_idx[~inh[unit_idx]].tolist()
                raise ValueError(f"silenced_units must be inhibitory; got non-I indices {bad}")
        elif mode == "scale_e_out":
            if not torch.all(exc[unit_idx]):
                bad = unit_idx[~exc[unit_idx]].tolist()
                raise ValueError(f"silenced_units must be excitatory; got non-E indices {bad}")
        else:
            raise ValueError(f"silenced_units is not valid for mode {mode!r}")
        act_mask = torch.zeros(model.hidden_size, dtype=torch.bool, device=inh.device)
        act_mask[unit_idx] = True
    else:
        unit_idx = None
        act_mask = inh

    if mode == "zero_i_act":
        return ZeroMaskedActivitySussilloRNN(model, act_mask)
    if mode == "zero_e_act":
        mask = act_mask if silenced_units is not None else excitatory_mask(model)
        return ZeroMaskedActivitySussilloRNN(model, mask)

    perturbed = deepcopy(model)
    inh = inhibitory_mask(perturbed)
    exc = excitatory_mask(perturbed)

    with torch.no_grad():
        if mode == "zero_i_out":
            cols = unit_idx if unit_idx is not None else torch.where(inh)[0]
            if hasattr(perturbed, "J"):
                perturbed.J.data[:, cols] = 0.0
            elif hasattr(perturbed, "W_raw"):
                perturbed.W_raw.data[:, cols] = _inv_softplus_value(0.0)
            else:
                raise TypeError(f"Cannot zero I outgoing weights on {type(perturbed).__name__}")
        elif mode == "zero_e_out":
            cols = unit_idx if unit_idx is not None else torch.where(exc)[0]
            if hasattr(perturbed, "J"):
                perturbed.J.data[:, cols] = 0.0
            elif hasattr(perturbed, "W_raw"):
                perturbed.W_raw.data[:, cols] = _inv_softplus_value(0.0)
            else:
                raise TypeError(f"Cannot zero E outgoing weights on {type(perturbed).__name__}")
        elif mode == "control_e_out":
            if silenced_units is not None:
                raise ValueError("silenced_units applies to inhibitory modes only")
            exc_idx = torch.where(exc)[0]
            n_inh = int(inh.sum().item())
            if n_inh == 0 or exc_idx.numel() < n_inh:
                raise ValueError("Not enough excitatory units for matched control lesion")
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            perm = torch.randperm(exc_idx.numel(), generator=gen)[:n_inh]
            pick = exc_idx[perm.to(device=exc_idx.device)]
            if hasattr(perturbed, "J"):
                perturbed.J.data[:, pick] = 0.0
            elif hasattr(perturbed, "W_raw"):
                perturbed.W_raw.data[:, pick] = _inv_softplus_value(0.0)
        elif mode == "scale_i_out":
            if scale_factor <= 0:
                raise ValueError(f"scale_i_out requires scale_factor > 0, got {scale_factor}")
            cols = unit_idx if unit_idx is not None else torch.where(inh)[0]
            if hasattr(perturbed, "J"):
                perturbed.J.data[:, cols] = perturbed.J.data[:, cols] * scale_factor
            elif hasattr(perturbed, "W_raw"):
                raw = perturbed.W_raw.data[:, cols]
                scaled = torch.nn.functional.softplus(raw) * scale_factor
                perturbed.W_raw.data[:, cols] = torch.log(torch.expm1(scaled.clamp(min=1e-8)))
            else:
                raise TypeError(f"Cannot scale I outgoing weights on {type(perturbed).__name__}")
        elif mode == "scale_e_out":
            if scale_factor <= 0:
                raise ValueError(f"scale_e_out requires scale_factor > 0, got {scale_factor}")
            cols = unit_idx if unit_idx is not None else torch.where(exc)[0]
            if hasattr(perturbed, "J"):
                perturbed.J.data[:, cols] = perturbed.J.data[:, cols] * scale_factor
            elif hasattr(perturbed, "W_raw"):
                raw = perturbed.W_raw.data[:, cols]
                scaled = torch.nn.functional.softplus(raw) * scale_factor
                perturbed.W_raw.data[:, cols] = torch.log(torch.expm1(scaled.clamp(min=1e-8)))
            else:
                raise TypeError(f"Cannot scale E outgoing weights on {type(perturbed).__name__}")
        elif mode == "scale_pv_divisive":
            if scale_factor < 0:
                raise ValueError(
                    f"scale_pv_divisive requires scale_factor >= 0, got {scale_factor}"
                )
            if not hasattr(perturbed, "pv_mask") or not hasattr(perturbed, "J"):
                raise TypeError(
                    f"scale_pv_divisive requires EIRNN with J, got {type(perturbed).__name__}"
                )
            cols = (
                unit_idx
                if unit_idx is not None
                else torch.where(perturbed.pv_mask)[0]
            )
            if cols.numel() == 0:
                raise ValueError("scale_pv_divisive requires at least one PV unit")
            perturbed.J.data[:, cols] = perturbed.J.data[:, cols] * scale_factor
        else:
            raise ValueError(f"Unknown perturbation mode {mode!r}")

    return perturbed


def pool_mask(model: torch.nn.Module, pool: str) -> torch.Tensor:
    if pool == "i":
        return inhibitory_mask(model)
    if pool == "e":
        return excitatory_mask(model)
    if pool == "pv":
        return pv_mask(model)
    if pool == "som":
        return som_mask(model)
    raise ValueError(f"Unknown pool {pool!r}")


def apply_family(
    model: torch.nn.Module,
    units: torch.Tensor,
    family: SilenceFamily,
    *,
    seed: int = SEED,
) -> torch.nn.Module:
    """Cut one pathway on the selected units."""
    if family.cut == "p":
        return apply_dale_perturbation(
            model,
            "scale_pv_divisive",
            silenced_units=units,
            scale_factor=0.0,
            seed=seed,
        )
    mode = "zero_e_out" if family.pool == "e" else "zero_i_out"
    return apply_dale_perturbation(model, mode, silenced_units=units, seed=seed)


def select_units_for_family(
    model: torch.nn.Module,
    k: int,
    tag: str | RunRef,
    family: SilenceFamily | str,
    *,
    seed: int = SEED,
) -> torch.Tensor:
    """Pick k units from the family pool (random or ranked by H2 load)."""
    if isinstance(family, str):
        family = resolve_family(family)
    mask = pool_mask(model, family.pool)
    idx = torch.where(mask)[0]
    if idx.numel() < k:
        raise ValueError(f"Requested k={k} {family.pool} units but pool has {idx.numel()}")
    if not family.ranked:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        perm = torch.randperm(idx.numel(), generator=gen)[:k]
        pick = idx[perm.to(device=idx.device)]
        return pick.sort().values
    h2_path = ensure_baseline_h2(tag)
    with np.load(h2_path) as h2_data:
        h2_load = np.asarray(h2_data["h2_load"], dtype=np.float64)
        if "active_mask" in h2_data.files:
            active = np.asarray(h2_data["active_mask"], dtype=bool)
            h2_load = np.where(active, h2_load, -np.inf)
    scores = h2_load[idx.cpu().numpy()]
    order = np.argsort(scores)[::-1][:k].copy()
    return idx[torch.as_tensor(order, device=idx.device, dtype=torch.long)].sort().values


def select_inhibitory_units_for_dose(
    model: torch.nn.Module,
    k: int,
    tag: str | RunRef,
    *,
    strategy: str = "high_h2",
    seed: int = SEED,
) -> torch.Tensor:
    """Pick k units for a dose family (legacy name)."""
    return select_units_for_family(model, k, tag, strategy, seed=seed)


def baseline_cue_on_active_mask(run: RunRef) -> np.ndarray:
    """Fixed mask from the unperturbed seed rollout (cue-on whole trial > ACTIVE_MEAN_RATE_MIN).

    Same rule as ``b_h2_exists`` RNN sliding H2: one mask per seed, reused for every perturbation.
    """
    path = _baseline_rollout_path(run)
    rates = np.asarray(np.load(path)["rates"], dtype=np.float64)
    if rates.ndim != 3:
        raise ValueError(f"expected rollout rates (n_trials, n_time, n_units), got {rates.shape}")
    return rates.mean(axis=(0, 1)) > float(ACTIVE_MEAN_RATE_MIN)


def ensure_baseline_h2(tag: str | RunRef) -> Path:
    """Fit pooled prep H2 on the baseline rollout; cache under dose_response/."""
    run = coerce_run(tag)
    path = baseline_h2_path(run)
    if path.is_file():
        with np.load(path) as data:
            if "active_mask" in data.files:
                return path
    spec = analysis_spec(run.tag)
    rollout_path = _baseline_rollout_path(run)
    if not rollout_path.is_file():
        raise FileNotFoundError(f"Missing baseline rollout: {rollout_path}")
    return run_h2_for_rollout(
        rollout_path,
        path,
        run=run,
        dataset_tag=spec.dataset_tag,
    )


def run_h2_for_rollout(
    rollout_path: Path,
    out_path: Path,
    *,
    run: RunRef,
    dataset_tag: str,
    window: tuple[float, float] = PREP_WINDOW_S,
) -> Path:
    """Pooled prep-window nested H2 fit on a rollout (vectorized, fast)."""
    base = Rates.from_rollout(
        dataset_tag,
        rollout_path=rollout_path,
        dr_condition_ids=DR_CONDITION_IDS,
    )
    trial_prep = base.prep_window(window_s=window)
    active_mask = trial_prep.active_mask
    if active_mask is None:
        active_mask = baseline_cue_on_active_mask(run)
    n_units_prep = int(trial_prep.binned_trials.shape[0])
    if active_mask.shape[0] != n_units_prep:
        raise ValueError(
            f"baseline active_mask n_units={active_mask.size} != prep rates n_units={n_units_prep}"
        )
    snapshot = fit_h2_window(trial_prep, active_mask=active_mask)
    pooled = snapshot["pooled"]
    h2_load = np.linalg.norm(np.column_stack([pooled["a2"], pooled["b2"]]), axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        h2_load=np.asarray(h2_load, dtype=np.float64),
        delta_adj_r2=np.asarray(pooled["delta_adj_r2"], dtype=np.float64),
        amp2=np.asarray(pooled["amp2"], dtype=np.float64),
        adj_r2_full=np.asarray(pooled["adj_r2_full"], dtype=np.float64),
        a2=np.asarray(pooled["a2"], dtype=np.float64),
        b2=np.asarray(pooled["b2"], dtype=np.float64),
        active_mask=np.asarray(active_mask, dtype=bool),
        n_active=int(active_mask.sum()),
        active_mean_rate_min=float(ACTIVE_MEAN_RATE_MIN),
        active_mask_rule="cue_on_whole_trial_baseline",
        n_trials=int(snapshot["n_trials"]),
        n_units=int(snapshot["n_units"]),
        window_s=np.asarray(window, dtype=np.float64),
    )
    return out_path


def summarize_h2(
    h2_path: Path,
    *,
    rollout_path: Path | None = None,
    targets: np.ndarray | None = None,
) -> dict[str, float]:
    data = np.load(h2_path)
    h2_load = np.asarray(data["h2_load"], dtype=np.float64)
    delta_adj_r2 = np.asarray(data["delta_adj_r2"], dtype=np.float64)
    amp2 = np.asarray(data["amp2"], dtype=np.float64)
    use = np.isfinite(h2_load) & np.isfinite(delta_adj_r2) & np.isfinite(amp2)
    if "active_mask" in data.files:
        use &= np.asarray(data["active_mask"], dtype=bool)
    out: dict[str, float] = {
        "prep_mean_h2_load": float(np.nanmean(h2_load[use])),
        "prep_mean_delta_adj_r2": float(np.nanmean(delta_adj_r2[use])),
        "prep_mean_amp2": float(np.nanmean(amp2[use])),
    }
    if rollout_path is not None and rollout_path.is_file():
        rollout = np.load(rollout_path)
        preds = np.asarray(rollout["predictions"], dtype=np.float64)
        rates = np.asarray(rollout["rates"], dtype=np.float64)
        out["mean_rate"] = float(rates.mean())
        if targets is None and "targets" in rollout.files:
            targets = np.asarray(rollout["targets"], dtype=np.float64)
        if targets is not None:
            out["task_mse"] = float(np.mean((preds - targets) ** 2))
    return out


def load_dose_baseline_stats(tag: str | RunRef) -> dict[str, float]:
    run = coerce_run(tag)
    h2_path = ensure_baseline_h2(run)
    rollout_path = _baseline_rollout_path(run)
    targets = None
    if rollout_path.is_file():
        rollout = np.load(rollout_path)
        if "targets" in rollout.files:
            targets = np.asarray(rollout["targets"], dtype=np.float64)
    if targets is None:
        _, dataset, _ = load_pv_som_model(run, device=torch.device("cpu"))
        targets = dataset.targets.numpy()
    return summarize_h2(
        h2_path,
        rollout_path=rollout_path if rollout_path.is_file() else None,
        targets=targets,
    )


def summarize_with_deltas(
    stats: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    row = dict(stats)
    delta_keys = (
        "prep_mean_h2_load",
        "prep_mean_delta_adj_r2",
        "prep_mean_amp2",
        "task_mse",
        "mean_rate",
    )
    for key in delta_keys:
        if key in stats and key in baseline:
            row[f"delta_{key}"] = stats[key] - baseline[key]
    return row


def scale_decode_summary_path(run: RunRef) -> Path:
    return i_scale_dir(run) / "decode_vs_alpha_scale.json"


def iter_decode_summaries(
    tag: str,
    *,
    seeds: tuple[int, ...] = RNN_SEEDS,
    checkpoint: str = DEFAULT_CHECKPOINT,
    source: str = "dose",
) -> list[tuple[RunRef, dict[str, Any]]]:
    loaded: list[tuple[RunRef, dict[str, Any]]] = []
    for seed in seeds:
        run = RunRef(tag=tag, seed=seed, checkpoint=checkpoint)
        if source == "scale":
            path = scale_decode_summary_path(run)
        else:
            path = dose_dir(run) / f"decode_vs_k_{source}.json"
        if not path.is_file():
            continue
        loaded.append((run, json.loads(path.read_text(encoding="utf-8"))))
    return loaded


def iter_dose_summaries(
    tag: str,
    *,
    seeds: tuple[int, ...] = RNN_SEEDS,
    checkpoint: str = DEFAULT_CHECKPOINT,
) -> list[tuple[RunRef, dict[str, Any]]]:
    loaded: list[tuple[RunRef, dict[str, Any]]] = []
    for seed in seeds:
        run = RunRef(tag=tag, seed=seed, checkpoint=checkpoint)
        try:
            loaded.append((run, load_or_rebuild_dose_summary(run)))
        except FileNotFoundError:
            continue
    return loaded


def dose_conditions(
    *,
    include_baseline: bool = False,
    ranked_only: bool = True,
    k_values: tuple[int, ...] | None = None,
) -> list[DoseCondition]:
    out: list[DoseCondition] = []
    if include_baseline:
        out.append(DoseCondition(k=0, strategy=""))
    ks = k_values or K_VALUES
    families = RANKED_FAMILIES if ranked_only else SILENCE_FAMILIES
    for k in ks:
        for family in families:
            out.append(DoseCondition(k=k, strategy=family.name))
    return out


def _baseline_rollout_path(spec_or_run: AnalysisSpec | RunRef | str) -> Path:
    if isinstance(spec_or_run, AnalysisSpec):
        run = RunRef(tag=spec_or_run.output_tag)
        tag = spec_or_run.output_tag
    else:
        run = coerce_run(spec_or_run)
        tag = run.tag
    path = rnn_rollout_checkpoint_path(tag, checkpoint=run.checkpoint, run_dir=run.run_dir)
    if path.is_file():
        return path
    raise FileNotFoundError(f"Missing baseline rollout: {path}")


def write_dose_summary(tag: str | RunRef, rows: list[dict[str, Any]]) -> Path:
    run = coerce_run(tag)
    out = dose_dir(run) / "summary.json"
    payload = {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "prep_window": list(PREP_WINDOW_S),
        "conditions": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_dose_summary(tag: str | RunRef) -> dict[str, Any]:
    path = dose_dir(tag) / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dose summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_random_repeat_row(
    tag: str | RunRef,
    k: int,
    family: str = "random",
) -> dict[str, Any] | None:
    family = _resolve_selection_strategy(family)
    base = dose_random_repeats_dir(tag)
    rows: list[dict[str, Any]] = []
    for path in sorted(base.glob(f"metrics_k{k}_{family}_r*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        summary_path = base / "summary_dose.json"
        if summary_path.is_file():
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            rows = [
                r
                for r in payload.get("conditions", [])
                if int(r.get("k", -1)) == k and _resolve_selection_strategy(str(r.get("strategy", ""))) == family
            ]
    if not rows:
        return None
    keys = (
        "prep_mean_h2_load",
        "prep_mean_delta_adj_r2",
        "prep_mean_amp2",
        "mean_rate",
        "task_mse",
        "delta_prep_mean_h2_load",
        "delta_prep_mean_delta_adj_r2",
        "delta_prep_mean_amp2",
        "delta_mean_rate",
        "delta_task_mse",
    )
    out: dict[str, Any] = {
        "tag": getattr(tag, "tag", tag),
        "seed": getattr(tag, "seed", None),
        "k": k,
        "strategy": family,
        "slug": f"k{k}_{family}",
        "silenced_units": [],
    }
    for key in keys:
        vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
        if vals:
            out[key] = float(np.mean(vals))
    return out


def rebuild_dose_summary(tag: str | RunRef) -> dict[str, Any]:
    """Build summary.json from cached H2 files and random-repeat metrics."""
    run = coerce_run(tag)
    h2_base = baseline_h2_path(run)
    if not h2_base.is_file():
        raise FileNotFoundError(f"Missing baseline H2: {h2_base}")
    baseline = summarize_h2(h2_base)
    rows: list[dict[str, Any]] = [
        {
            "tag": run.tag,
            "seed": run.seed,
            "rnn_checkpoint": run.checkpoint,
            "k": 0,
            "strategy": "baseline",
            "slug": "baseline",
            "silenced_units": [],
            **baseline,
            **{f"delta_{k}": 0.0 for k in baseline if k.startswith("prep_") or k in ("task_mse", "mean_rate")},
        }
    ]
    for condition in dose_conditions(ranked_only=False):
        family = resolve_family(condition.strategy) if condition.strategy else None
        if family is not None and not family.ranked:
            row = _mean_random_repeat_row(run, condition.k, family.name)
            if row is not None:
                rows.append(row)
            continue
        h2_path = resolve_dose_h2_path(run, condition)
        if not h2_path.is_file():
            continue
        rollout = resolve_dose_rollout_path(run, condition)
        stats = summarize_h2(
            h2_path,
            rollout_path=rollout if rollout.is_file() else None,
        )
        row = summarize_with_deltas(stats, baseline)
        row.update(
            {
                "tag": run.tag,
                "seed": run.seed,
                "rnn_checkpoint": run.checkpoint,
                "k": condition.k,
                "strategy": condition.strategy,
                "slug": condition.slug,
                "silenced_units": [],
            }
        )
        rows.append(row)
    if len(rows) <= 1:
        raise FileNotFoundError(f"No dose conditions for {run.label}")
    write_dose_summary(run, rows)
    return load_dose_summary(run)


def load_or_rebuild_dose_summary(tag: str | RunRef) -> dict[str, Any]:
    path = dose_dir(tag) / "summary.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return rebuild_dose_summary(tag)


def scale_class_conditions() -> list[ScaleCondition]:
    out: list[ScaleCondition] = []
    for cell in I_SCALE_CELLS:
        paths = ("p",) if cell == "pv" else ("j",)
        for path in paths:
            for alpha in I_SCALE_ALPHAS_PERTURB:
                out.append(ScaleCondition(cell=cell, alpha=alpha, k=0, strategy="", path=path))
    return out


def select_units_for_scale(
    model: torch.nn.Module,
    tag: str | RunRef,
    condition: ScaleCondition,
    *,
    seed: int = SEED,
) -> torch.Tensor:
    if condition.k <= 0:
        mask = pool_mask(model, condition.cell)
        return torch.where(mask)[0].sort().values
    family = resolve_family(condition.strategy)
    return select_units_for_family(model, condition.k, tag, family, seed=seed)


def apply_scale_to_model(
    model: torch.nn.Module,
    units: torch.Tensor,
    condition: ScaleCondition,
    *,
    seed: int = SEED,
) -> torch.nn.Module:
    if condition.path == "p":
        return apply_dale_perturbation(
            model,
            "scale_pv_divisive",
            silenced_units=units,
            scale_factor=condition.alpha,
            seed=seed,
        )
    mode = "scale_e_out" if condition.cell == "e" else "scale_i_out"
    return apply_dale_perturbation(
        model,
        mode,
        silenced_units=units,
        scale_factor=condition.alpha,
        seed=seed,
    )


def row_scale_path(row: dict[str, Any]) -> str:
    return str(row.get("path") or "j")


def baseline_task_mse_from_rows(rows: list[dict[str, Any]]) -> float:
    for row in rows:
        if abs(float(row.get("alpha", -1)) - 1.0) < 1e-9 and row.get("task_mse") is not None:
            return float(row["task_mse"])
    raise ValueError("No α=1 task MSE in rows")


def row_passes_mse_gate(
    row: dict[str, Any],
    baseline_mse: float,
    *,
    max_ratio: float = I_SCALE_MSE_MAX_RATIO,
) -> bool:
    mse = row.get("task_mse")
    if mse is None or not np.isfinite(float(mse)):
        return False
    return float(mse) <= max_ratio * float(baseline_mse)


def write_i_scale_summary(tag: str | RunRef, rows: list[dict[str, Any]]) -> Path:
    run = coerce_run(tag)
    out = i_scale_dir(run) / "summary.json"
    payload = {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "prep_window": list(PREP_WINDOW_S),
        "cells": list(I_SCALE_CELLS),
        "paths": list(I_SCALE_PATHS),
        "alphas": list(I_SCALE_ALPHAS),
        "mse_max_ratio": I_SCALE_MSE_MAX_RATIO,
        "conditions": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_i_scale_summary(tag: str | RunRef) -> dict[str, Any]:
    path = i_scale_dir(tag) / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing i_scale summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def iter_i_scale_summaries(
    tag: str,
    *,
    seeds: tuple[int, ...] = RNN_SEEDS,
    checkpoint: str = DEFAULT_CHECKPOINT,
) -> list[tuple[RunRef, dict[str, Any]]]:
    loaded: list[tuple[RunRef, dict[str, Any]]] = []
    for seed in seeds:
        run = RunRef(tag=tag, seed=seed, checkpoint=checkpoint)
        try:
            loaded.append((run, load_i_scale_summary(run)))
        except FileNotFoundError:
            continue
    return loaded
