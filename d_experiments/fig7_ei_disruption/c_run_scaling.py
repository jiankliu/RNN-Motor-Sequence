"""Block-wise recurrent J scaling — ``uv run python c_run_scaling.py`` (no plotting)."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import numpy as np
import torch
import torch.nn as nn

from common import (  # noqa: E402
    BATCH_SIZE,
    DEFAULT_CHECKPOINT,
    I_SCALE_MSE_MAX_RATIO,
    PREP_WINDOW_S,
    RNN_SEEDS,
    SEED,
    TAGS,
    TRAIN_FRACTION,
    RunRef,
    add_run_cli,
    analysis_spec,
    baseline_cue_on_active_mask,
    checkpoint_path,
    coerce_run,
    load_dose_baseline_stats,
    load_pv_som_model,
    row_passes_mse_gate,
    runs_from_cli,
    summarize_h2,
    summarize_with_deltas,
)
from drnn.constants import ACTIVE_MEAN_RATE_MIN, CONDITION_IDS, DR_CONDITION_IDS
from drnn.data.rates import Rates
from fit_h1_h2 import fit_h2_window
from drnn.data import split_indices
from drnn.models.sussillo_trainer import save_rollout_npz

# ---------------------------------------------------------------------------
# Block-wise scaling settings (edit here)
# ---------------------------------------------------------------------------
MODEL = TAGS[0]
SEEDS = RNN_SEEDS
RNN_CHECKPOINT = DEFAULT_CHECKPOINT
MODE = "all"
SKIP_EXISTING = True
SKIP_DECODE = True

BLOCK_NAMES: tuple[str, ...] = (
    "e_to_e",
    "e_to_pv",
    "e_to_som",
    "pv_to_e",
    "pv_to_pv",
    "pv_to_som",
    "som_to_e",
    "som_to_pv",
    "som_to_som",
)

BLOCK_SPECS: dict[str, tuple[str, str]] = {
    "e_to_e": ("e", "e"),
    "e_to_pv": ("pv", "e"),
    "e_to_som": ("som", "e"),
    "pv_to_e": ("e", "pv"),
    "pv_to_pv": ("pv", "pv"),
    "pv_to_som": ("som", "pv"),
    "som_to_e": ("e", "som"),
    "som_to_pv": ("pv", "som"),
    "som_to_som": ("som", "som"),
}

SCALING_ALPHAS: tuple[float, ...] = (0.95, 1.0, 1.05)
SCALING_ALPHAS_PERTURB: tuple[float, ...] = tuple(
    a for a in SCALING_ALPHAS if abs(a - 1.0) > 1e-12
)
SCALING_MSE_MAX_RATIO = I_SCALE_MSE_MAX_RATIO


@dataclass(frozen=True)
class BlockScaleCondition:
    block: str
    alpha: float

    @property
    def slug(self) -> str:
        alpha_s = f"{self.alpha:.2f}".replace(".", "p")
        return f"{self.block}_a{alpha_s}"


def _population_mask(model: nn.Module, pool: str) -> torch.Tensor:
    if pool == "e":
        if hasattr(model, "e_mask"):
            return model.e_mask
        raise TypeError(f"Model {type(model).__name__} has no e_mask")
    if pool == "pv":
        return model.pv_mask
    if pool == "som":
        return model.som_mask
    raise ValueError(f"Unknown pool {pool!r}")


def block_masks(model: nn.Module, block: str) -> tuple[torch.Tensor, torch.Tensor]:
    if block not in BLOCK_SPECS:
        raise ValueError(f"Unknown block {block!r}; expected one of {BLOCK_NAMES}")
    post_pool, pre_pool = BLOCK_SPECS[block]
    return _population_mask(model, post_pool), _population_mask(model, pre_pool)


def apply_block_scale(model: nn.Module, condition: BlockScaleCondition) -> nn.Module:
    if abs(condition.alpha - 1.0) < 1e-12:
        return model
    if condition.alpha <= 0:
        raise ValueError(f"block scale requires alpha > 0, got {condition.alpha}")
    post_mask, pre_mask = block_masks(model, condition.block)
    perturbed = deepcopy(model)
    if not hasattr(perturbed, "J"):
        raise TypeError(f"block scale requires J on {type(perturbed).__name__}")
    if not hasattr(perturbed, "weight_mask"):
        raise TypeError(f"block scale requires weight_mask on {type(perturbed).__name__}")

    post_idx = torch.where(post_mask)[0]
    pre_idx = torch.where(pre_mask)[0]
    n_post, n_pre = int(post_idx.numel()), int(pre_idx.numel())
    if n_post == 0 or n_pre == 0:
        return perturbed

    rr = post_idx.unsqueeze(1).expand(n_post, n_pre)
    cc = pre_idx.unsqueeze(0).expand(n_post, n_pre)
    wm = perturbed.weight_mask
    with torch.no_grad():
        block = wm[rr, cc]
        scaled = perturbed.J.data[rr, cc] * condition.alpha
        perturbed.J.data[rr, cc] = torch.where(block, scaled, perturbed.J.data[rr, cc])
    return perturbed


@dataclass(frozen=True)
class BlockDeltaCondition:
    block: str
    delta: float

    @property
    def slug(self) -> str:
        dslug = f"{self.delta:.3g}".replace(".", "p").replace("-", "m")
        return f"{self.block}_d{dslug}"


def apply_block_delta(model: nn.Module, condition: BlockDeltaCondition) -> nn.Module:
    """Add ``delta`` to masked edges in one Dale block (+Δ weakens inhibition on negative J)."""
    if abs(condition.delta) < 1e-15:
        return model
    post_mask, pre_mask = block_masks(model, condition.block)
    perturbed = deepcopy(model)
    if not hasattr(perturbed, "J"):
        raise TypeError(f"block delta requires J on {type(perturbed).__name__}")
    if not hasattr(perturbed, "weight_mask"):
        raise TypeError(f"block delta requires weight_mask on {type(perturbed).__name__}")

    post_idx = torch.where(post_mask)[0]
    pre_idx = torch.where(pre_mask)[0]
    n_post, n_pre = int(post_idx.numel()), int(pre_idx.numel())
    if n_post == 0 or n_pre == 0:
        return perturbed

    rr = post_idx.unsqueeze(1).expand(n_post, n_pre)
    cc = pre_idx.unsqueeze(0).expand(n_post, n_pre)
    wm = perturbed.weight_mask
    with torch.no_grad():
        block = wm[rr, cc]
        perturbed.J.data[rr, cc] = torch.where(
            block,
            perturbed.J.data[rr, cc] + float(condition.delta),
            perturbed.J.data[rr, cc],
        )
    return perturbed


def scaling_dir(tag: str | RunRef) -> Path:
    return coerce_run(tag).data_dir / "scaling"


def scaling_rollout_path(tag: str | RunRef, condition: BlockScaleCondition) -> Path:
    return scaling_dir(tag) / f"rollout_{condition.slug}.npz"


def scaling_h2_path(tag: str | RunRef, condition: BlockScaleCondition) -> Path:
    return scaling_dir(tag) / f"h2_{condition.slug}.npz"


def scaling_conditions() -> list[BlockScaleCondition]:
    return [
        BlockScaleCondition(block=block, alpha=alpha)
        for block in BLOCK_NAMES
        for alpha in SCALING_ALPHAS_PERTURB
    ]


def write_scaling_summary(tag: str | RunRef, rows: list[dict[str, Any]]) -> Path:
    run = coerce_run(tag)
    out = scaling_dir(run) / "summary.json"
    payload = {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "prep_window": list(PREP_WINDOW_S),
        "blocks": list(BLOCK_NAMES),
        "alphas": list(SCALING_ALPHAS),
        "mse_max_ratio": SCALING_MSE_MAX_RATIO,
        "conditions": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_scaling_summary(tag: str | RunRef) -> dict[str, Any]:
    path = scaling_dir(tag) / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing scaling summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def iter_scaling_summaries(
    tag: str,
    *,
    seeds: tuple[int, ...] = RNN_SEEDS,
    checkpoint: str = DEFAULT_CHECKPOINT,
) -> list[tuple[RunRef, dict[str, Any]]]:
    loaded: list[tuple[RunRef, dict[str, Any]]] = []
    for seed in seeds:
        run = RunRef(tag=tag, seed=seed, checkpoint=checkpoint)
        try:
            loaded.append((run, load_scaling_summary(run)))
        except FileNotFoundError:
            continue
    return loaded


def _run_rollout(
    tag: str | RunRef,
    condition: BlockScaleCondition,
    *,
    device: torch.device,
) -> Path:
    model, dataset, config = load_pv_som_model(tag, device=device)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, SEED)
    model = apply_block_scale(model, condition)
    rollout_path = scaling_rollout_path(tag, condition)
    rollout_path.parent.mkdir(parents=True, exist_ok=True)
    save_rollout_npz(
        rollout_path,
        model=model,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        device=device,
        batch_size=BATCH_SIZE,
        metadata={
            "tag": analysis_spec(tag).dataset_tag,
            "hidden_size": config.hidden_size,
            "perturbation": condition.slug,
            "block": condition.block,
            "scale_factor": condition.alpha,
        },
    )
    return rollout_path


def _run_h2(tag: str | RunRef, condition: BlockScaleCondition) -> Path:
    """Prep H2 on rollout; use 18-condition ids (short until_go), not ALL_CONDITION_IDS."""
    rollout_path = scaling_rollout_path(tag, condition)
    out_path = scaling_h2_path(tag, condition)
    if not rollout_path.is_file():
        raise FileNotFoundError(f"Missing rollout: {rollout_path}")
    run = coerce_run(tag)
    dataset_tag = analysis_spec(tag).dataset_tag
    window = PREP_WINDOW_S
    base = Rates.from_rollout(
        dataset_tag,
        rollout_path=rollout_path,
        condition_ids=CONDITION_IDS,
        dr_condition_ids=DR_CONDITION_IDS,
    )
    trial_prep = base.prep_window(window_s=window)
    active_mask = trial_prep.active_mask
    if active_mask is None:
        active_mask = baseline_cue_on_active_mask(run)
    n_units_prep = int(trial_prep.binned_trials.shape[0])
    if active_mask.shape[0] != n_units_prep:
        raise ValueError(
            f"active_mask n_units={active_mask.size} != prep rates n_units={n_units_prep}"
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


def run_condition(
    tag: str | RunRef,
    condition: BlockScaleCondition,
    *,
    mode: str,
    device: torch.device,
) -> dict[str, Any]:
    if abs(condition.alpha - 1.0) < 1e-12:
        raise ValueError("α=1 is intact; use baseline stats, do not re-roll")

    if mode in ("rollouts", "all"):
        _run_rollout(tag, condition, device=device)
        print(f"  rollout -> {scaling_rollout_path(tag, condition)}")

    if mode in ("h2", "all"):
        h2_path = _run_h2(tag, condition)
        print(f"  h2 -> {h2_path}")

    _, dataset, _ = load_pv_som_model(tag, device=torch.device("cpu"))
    targets = dataset.targets.numpy()
    stats = summarize_h2(
        scaling_h2_path(tag, condition),
        rollout_path=scaling_rollout_path(tag, condition),
        targets=targets,
    )
    baseline = load_dose_baseline_stats(tag)
    row = summarize_with_deltas(stats, baseline)
    run = coerce_run(tag)
    row.update(
        {
            "tag": run.tag,
            "seed": run.seed,
            "rnn_checkpoint": run.checkpoint,
            "block": condition.block,
            "alpha": condition.alpha,
            "slug": condition.slug,
            "checkpoint": str(checkpoint_path(tag)),
        }
    )
    return row


def _baseline_rows(tag: str | RunRef) -> list[dict[str, Any]]:
    stats = load_dose_baseline_stats(tag)
    deltas = {
        f"delta_{k}": 0.0
        for k in stats
        if k.startswith("prep_") or k in ("task_mse", "mean_rate")
    }
    run = coerce_run(tag)
    rows: list[dict[str, Any]] = []
    for block in BLOCK_NAMES:
        condition = BlockScaleCondition(block=block, alpha=1.0)
        rows.append(
            {
                "tag": run.tag,
                "seed": run.seed,
                "rnn_checkpoint": run.checkpoint,
                "block": block,
                "alpha": 1.0,
                "slug": condition.slug,
                **stats,
                **deltas,
            }
        )
    return rows


def _merge_rows(existing: list[dict[str, Any]], new_row: dict[str, Any]) -> list[dict[str, Any]]:
    slug = new_row["slug"]
    out = [r for r in existing if r.get("slug") != slug]
    out.append(new_row)
    out.sort(key=lambda r: (r.get("block", ""), r.get("alpha", 0)))
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_run_cli(parser)
    parser.add_argument(
        "--mode",
        choices=("all", "rollouts", "h2"),
        default=MODE,
    )
    parser.add_argument("--skip-existing", action="store_true", default=SKIP_EXISTING)
    parser.add_argument("--skip-decode", action="store_true", default=SKIP_DECODE)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = runs_from_cli(args)
    conditions = scaling_conditions()

    for run in runs:
        print(f"\n{'=' * 60}\n{run.label}\n{'=' * 60}")
        rows: list[dict[str, Any]] = []
        try:
            rows = list(load_scaling_summary(run).get("conditions", []))
        except FileNotFoundError:
            pass

        for baseline in _baseline_rows(run):
            rows = _merge_rows(rows, baseline)
        write_scaling_summary(run, rows)
        print(f"baseline α=1.0 | α={list(SCALING_ALPHAS)}")

        for condition in conditions:
            h2_path = scaling_h2_path(run, condition)
            if args.skip_existing and h2_path.is_file():
                print(f"SKIP {condition.slug} (exists)")
                continue
            print(f"\n--- {condition.slug} ---")
            row = run_condition(run, condition, mode=args.mode, device=device)
            rows = _merge_rows(rows, row)
            write_scaling_summary(run, rows)
            base_mse = next(
                r["task_mse"]
                for r in rows
                if abs(float(r.get("alpha", -1)) - 1.0) < 1e-9 and r.get("task_mse") is not None
            )
            ok = row_passes_mse_gate(row, float(base_mse), max_ratio=SCALING_MSE_MAX_RATIO)
            print(
                f"  ΔH2 load={row.get('delta_prep_mean_h2_load', float('nan')):+.4f}  "
                f"Δtask_mse={row.get('delta_task_mse', float('nan')):+.4f}  "
                f"mse_gate={'pass' if ok else 'FAIL'}"
            )

        if not args.skip_decode:
            print("Decode summary not implemented for block-wise scaling (use --skip-decode).")


if __name__ == "__main__":
    main()
