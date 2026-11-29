#!/usr/bin/env python3
"""Additive ΔJ per Dale block → prep H₂ load (short until_go tags).

``uv run python h_run_block_delta_h2.py --tag velocity_cue_ei_short_until_go --run-seed 44 --delta 0.01``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXPERIMENT_DIR = Path(__file__).resolve().parent
_EXPERIMENTS = EXPERIMENT_DIR.parent
_FIG8 = _EXPERIMENTS / "fig8_dynamics_regime"
_TM = _FIG8 / "tuning_modulation"
_FIG7 = _EXPERIMENTS / "fig7_ei_disruption"
_FIG6 = _EXPERIMENTS / "fig6_h2_exists"
_FIG6_ARCHIVE = _FIG6 / "archive_scripts"
for _p in (_FIG6_ARCHIVE, _FIG7, _FIG6, _FIG8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (  # noqa: E402  fig7
    BATCH_SIZE,
    I_SCALE_MSE_MAX_RATIO,
    PREP_WINDOW_S,
    SEED,
    TRAIN_FRACTION,
    RunRef,
    add_run_cli,
    baseline_cue_on_active_mask,
    checkpoint_path,
    coerce_run,
    load_dose_baseline_stats,
    load_pv_som_model,
    row_passes_mse_gate,
    summarize_h2,
    summarize_with_deltas,
)
from c_run_scaling import (  # noqa: E402
    BLOCK_NAMES,
    BlockDeltaCondition,
    BlockScaleCondition,
    apply_block_delta,
    apply_block_scale,
)
from drnn.constants import ACTIVE_MEAN_RATE_MIN, DR_CONDITION_IDS, DT, GO_COMPARE_PRE_S
from drnn.data import split_indices
from drnn.data.data_utils import relative_time_axis
from drnn.data.rates import Rates
from drnn.data.rnn_dataset import build_trial_dataset_for_tag
from drnn.models.sussillo_trainer import save_rollout_npz
from fit_h1_h2 import fit_h2_window  # noqa: E402

if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))
import importlib.util

_tm_spec = importlib.util.spec_from_file_location("tm_common", _TM / "common.py")
if _tm_spec is None or _tm_spec.loader is None:
    raise ImportError("tuning_modulation common.py")
_tm = importlib.util.module_from_spec(_tm_spec)
_tm_spec.loader.exec_module(_tm)
block_delta_dir = _tm.block_delta_dir
block_delta_h2_path = _tm.block_delta_h2_path
block_delta_rollout_path = _tm.block_delta_rollout_path
block_delta_summary_path = _tm.block_delta_summary_path
block_scale_h2_path = _tm.block_scale_h2_path
block_scale_rollout_path = _tm.block_scale_rollout_path
block_scale_summary_path = _tm.block_scale_summary_path

from fig8_common import iter_runs_from_args  # noqa: E402


def _normalize_run(run: RunRef) -> RunRef:
    """Same fig7 ``RunRef`` type as ``load_dose_baseline_stats`` (avoid dual-module isinstance)."""
    tag = run.tag.tag if isinstance(run.tag, RunRef) else str(run.tag)
    return RunRef(tag=tag, seed=int(run.seed), checkpoint=str(run.checkpoint))


def _summarize_existing_block(
    run: RunRef,
    block: str,
    delta: float,
    baseline_stats: dict[str, float],
) -> dict[str, Any]:
    condition = BlockDeltaCondition(block=block, delta=delta)
    _, dataset, _ = load_pv_som_model(coerce_run(run), device=torch.device("cpu"))
    stats = summarize_h2(
        block_delta_h2_path(run, block, delta),
        rollout_path=block_delta_rollout_path(run, block, delta),
        targets=dataset.targets.numpy(),
    )
    row = summarize_with_deltas(stats, baseline_stats)
    row.update(
        {
            "tag": run.tag,
            "seed": run.seed,
            "rnn_checkpoint": run.checkpoint,
            "block": block,
            "delta_j": delta,
            "slug": condition.slug,
            "checkpoint": str(checkpoint_path(run)),
            "rollout_path": str(block_delta_rollout_path(run, block, delta)),
            "h2_path": str(block_delta_h2_path(run, block, delta)),
        }
    )
    base_mse = float(baseline_stats["task_mse"])
    row["passes_mse_gate"] = row_passes_mse_gate(
        row, base_mse, max_ratio=I_SCALE_MSE_MAX_RATIO
    )
    return row


def _run_rollout(
    run: RunRef,
    condition: BlockDeltaCondition,
    *,
    device: torch.device,
) -> Path:
    model, dataset, _config = load_pv_som_model(coerce_run(run), device=device)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, SEED)
    model = apply_block_delta(model, condition)
    rollout_path = block_delta_rollout_path(run, condition.block, condition.delta)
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
            "tag": run.tag,
            "perturbation": condition.slug,
            "block": condition.block,
            "delta_j": condition.delta,
        },
    )
    return rollout_path


def _run_scale_rollout(
    run: RunRef,
    condition: BlockScaleCondition,
    *,
    device: torch.device,
    scale: float,
) -> Path:
    model, dataset, _config = load_pv_som_model(coerce_run(run), device=device)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, SEED)
    model = apply_block_scale(model, condition)
    rollout_path = block_scale_rollout_path(run, condition.block, scale)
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
            "tag": run.tag,
            "perturbation": condition.slug,
            "block": condition.block,
            "scale": scale,
            "alpha": condition.alpha,
        },
    )
    return rollout_path


_GO_CACHE: dict[str, np.ndarray] = {}


def _go_indices(tag: str) -> np.ndarray:
    cached = _GO_CACHE.get(tag)
    if cached is None:
        dataset, _ = build_trial_dataset_for_tag(tag)
        cached = np.asarray(dataset.go_indices, dtype=np.int32)
        _GO_CACHE[tag] = cached
    return cached


def _prep_rates_view(tag: str, rollout_path: Path, window: tuple[float, float]):
    """Go-aligned prep-window rates for ``fit_h2_window`` (no softnorm)."""
    with np.load(rollout_path) as rollout:
        cue_rates = np.asarray(rollout["rates"], dtype=np.float64)
        conditions = np.asarray(rollout["conditions"], dtype=int)
    aligner = Rates.__new__(Rates)
    aligner.align = "go"
    aligned, _go = aligner._align_cue_on(cue_rates, _go_indices(tag))
    time_axis = relative_time_axis(aligned.shape[1], window_pre_s=GO_COMPARE_PRE_S, dt_s=DT)
    t_mask = (time_axis >= window[0]) & (time_axis <= window[1])
    if not np.any(t_mask):
        raise ValueError(f"No samples in prep window {window}")
    trial_mean = aligned[:, t_mask, :].mean(axis=1)
    view = type("PrepRates", (), {})()
    view.binned_trials = trial_mean.T[:, :, None]
    view.trial_conditions = conditions
    view.dr_cond_ids = tuple(int(c) for c in DR_CONDITION_IDS)
    view.active_mask = None
    return view


def _run_h2(
    run: RunRef,
    condition: BlockDeltaCondition | BlockScaleCondition,
    *,
    rollout_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    if rollout_path is None:
        rollout_path = block_delta_rollout_path(run, condition.block, condition.delta)
    if out_path is None:
        out_path = block_delta_h2_path(run, condition.block, condition.delta)
    if not rollout_path.is_file():
        raise FileNotFoundError(f"Missing rollout: {rollout_path}")
    window = PREP_WINDOW_S
    trial_prep = _prep_rates_view(run.tag, rollout_path, window)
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


def run_block(
    run: RunRef,
    block: str,
    delta: float,
    *,
    mode: str,
    device: torch.device,
    baseline_stats: dict[str, float],
) -> dict[str, Any]:
    condition = BlockDeltaCondition(block=block, delta=delta)
    if mode in ("rollouts", "all"):
        path = _run_rollout(run, condition, device=device)
        print(f"  rollout -> {path}")
    if mode in ("h2", "all"):
        h2_path = _run_h2(run, condition)
        print(f"  h2 -> {h2_path}")

    _, dataset, _ = load_pv_som_model(coerce_run(run), device=torch.device("cpu"))
    targets = dataset.targets.numpy()
    stats = summarize_h2(
        block_delta_h2_path(run, block, delta),
        rollout_path=block_delta_rollout_path(run, block, delta),
        targets=targets,
    )
    row = summarize_with_deltas(stats, baseline_stats)
    row.update(
        {
            "tag": run.tag,
            "seed": run.seed,
            "rnn_checkpoint": run.checkpoint,
            "block": block,
            "delta_j": delta,
            "slug": condition.slug,
            "checkpoint": str(checkpoint_path(run)),
            "rollout_path": str(block_delta_rollout_path(run, block, delta)),
            "h2_path": str(block_delta_h2_path(run, block, delta)),
        }
    )
    base_mse = float(baseline_stats["task_mse"])
    row["passes_mse_gate"] = row_passes_mse_gate(
        row, base_mse, max_ratio=I_SCALE_MSE_MAX_RATIO
    )
    return row


def write_summary(run: RunRef, delta: float, rows: list[dict[str, Any]], baseline: dict[str, Any]) -> Path:
    out = block_delta_summary_path(run)
    merged = list(rows)
    if out.is_file():
        try:
            prev = json.loads(out.read_text()).get("conditions", [])
            merged = [
                r
                for r in prev
                if abs(float(r.get("delta_j", delta)) - delta) >= 1e-9
            ] + merged
            merged.sort(key=lambda r: (r.get("block", ""), float(r.get("delta_j", 0.0))))
        except json.JSONDecodeError:
            pass
    payload = {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "delta_j": delta,
        "prep_window": list(PREP_WINDOW_S),
        "blocks": list(BLOCK_NAMES),
        "mse_max_ratio": I_SCALE_MSE_MAX_RATIO,
        "baseline": baseline,
        "conditions": merged,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def _merge_row(rows: list[dict[str, Any]], new_row: dict[str, Any]) -> list[dict[str, Any]]:
    slug = new_row["slug"]
    out = [r for r in rows if r.get("slug") != slug]
    out.append(new_row)
    out.sort(key=lambda r: r.get("block", ""))
    return out


def _print_ranked(rows: list[dict[str, Any]], *, delta_j: float) -> None:
    gated = [
        r
        for r in rows
        if r.get("passes_mse_gate")
        and abs(float(r.get("delta_j", delta_j)) - delta_j) < 1e-9
    ]
    gated.sort(key=lambda r: float(r.get("delta_prep_mean_h2_load", float("-inf"))), reverse=True)
    print("\nRanked Δ mean H2 load (MSE-gated):")
    print(f"{'block':>12} {'d_load':>10} {'d_dadjR2':>10} {'d_mse':>10} gate")
    for r in gated:
        print(
            f"{r['block']:>12} "
            f"{r.get('delta_prep_mean_h2_load', float('nan')):>+10.5f} "
            f"{r.get('delta_prep_mean_delta_adj_r2', float('nan')):>+10.5f} "
            f"{r.get('delta_task_mse', float('nan')):>+10.5f} "
            f"{'ok' if r.get('passes_mse_gate') else 'fail'}"
        )


def run_scale_block(
    run: RunRef,
    block: str,
    scale: float,
    *,
    mode: str,
    device: torch.device,
    baseline_stats: dict[str, float],
) -> dict[str, Any]:
    """Multiply one Dale block by ``1 + scale``. ``scale`` is a signed fraction."""
    condition = BlockScaleCondition(block=block, alpha=1.0 + float(scale))
    rollout_path = block_scale_rollout_path(run, block, scale)
    h2_path = block_scale_h2_path(run, block, scale)
    if mode in ("rollouts", "all"):
        path = _run_scale_rollout(run, condition, device=device, scale=scale)
        print(f"  rollout -> {path}")
    if mode in ("h2", "all"):
        written = _run_h2(run, condition, rollout_path=rollout_path, out_path=h2_path)
        print(f"  h2 -> {written}")

    _, dataset, _ = load_pv_som_model(coerce_run(run), device=torch.device("cpu"))
    stats = summarize_h2(h2_path, rollout_path=rollout_path, targets=dataset.targets.numpy())
    row = summarize_with_deltas(stats, baseline_stats)
    row.update(
        {
            "tag": run.tag,
            "seed": run.seed,
            "rnn_checkpoint": run.checkpoint,
            "block": block,
            "scale": float(scale),
            "alpha": condition.alpha,
            "slug": f"{block}_s{scale:.3g}".replace(".", "p").replace("-", "m"),
            "checkpoint": str(checkpoint_path(run)),
            "rollout_path": str(rollout_path),
            "h2_path": str(h2_path),
        }
    )
    base_mse = float(baseline_stats["task_mse"])
    row["passes_mse_gate"] = row_passes_mse_gate(row, base_mse, max_ratio=I_SCALE_MSE_MAX_RATIO)
    return row


def write_scale_summary(
    run: RunRef,
    scale: float,
    rows: list[dict[str, Any]],
    baseline: dict[str, Any],
) -> Path:
    out = block_scale_summary_path(run)
    merged = list(rows)
    if out.is_file():
        try:
            prev = json.loads(out.read_text()).get("conditions", [])
            merged = [
                r
                for r in prev
                if abs(float(r.get("scale", scale)) - scale) >= 1e-9
            ] + merged
            merged.sort(key=lambda r: (r.get("block", ""), float(r.get("scale", 0.0))))
        except json.JSONDecodeError:
            pass
    payload = {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "scale": scale,
        "prep_window": list(PREP_WINDOW_S),
        "blocks": list(BLOCK_NAMES),
        "mse_max_ratio": I_SCALE_MSE_MAX_RATIO,
        "perturbation": "J * (1 + scale) on one Dale block",
        "baseline": baseline,
        "conditions": merged,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def _run_scale_main(args: argparse.Namespace, blocks: tuple[str, ...], device: torch.device) -> None:
    for raw in iter_runs_from_args(args):
        run = _normalize_run(raw)
        baseline_stats = load_dose_baseline_stats(run)
        baseline_payload = {k: baseline_stats[k] for k in baseline_stats if not k.startswith("_")}
        for scale in args.scales:
            scale = float(scale)
            print(f"\n{'=' * 60}\n{run.label}  scale={scale:+.3g}\n{'=' * 60}")
            rows: list[dict[str, Any]] = []
            summary_path = block_scale_summary_path(run)
            if summary_path.is_file() and not args.force:
                try:
                    prev = json.loads(summary_path.read_text()).get("conditions", [])
                    rows = [r for r in prev if abs(float(r.get("scale", scale)) - scale) < 1e-9]
                except json.JSONDecodeError:
                    rows = []
            for block in blocks:
                if block not in BLOCK_NAMES:
                    raise ValueError(f"Unknown block {block!r}")
                h2_path = block_scale_h2_path(run, block, scale)
                if args.skip_existing and h2_path.is_file() and not args.force:
                    print(f"SKIP {block} scale={scale:+.3g}")
                    continue
                print(f"\n--- {block} scale={scale:+.3g} ---")
                row = run_scale_block(
                    run,
                    block,
                    scale,
                    mode=args.mode,
                    device=device,
                    baseline_stats=baseline_stats,
                )
                rows = _merge_row(rows, row)
                write_scale_summary(run, scale, rows, baseline_payload)
                ok = row.get("passes_mse_gate")
                print(
                    f"  ΔH2 load={row.get('delta_prep_mean_h2_load', float('nan')):+.5f}  "
                    f"ΔadjR²={row.get('delta_prep_mean_delta_adj_r2', float('nan')):+.5f}  "
                    f"gate={'pass' if ok else 'FAIL'}"
                )
            if rows:
                write_scale_summary(run, scale, rows, baseline_payload)
                print(f"\nWrote {block_scale_summary_path(run)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_cli(parser)
    parser.add_argument("--run-seed", type=int, default=None)
    parser.add_argument("--delta", type=float, default=0.01)
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=None,
        help="Signed fractions. Each block is multiplied by 1+scale. Example: 0.01 -0.01.",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "rollouts", "h2"),
        default="all",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--blocks", nargs="*", default=None, help="Subset of block names")
    args = parser.parse_args()
    if getattr(args, "run_seed", None) is not None:
        args.seeds = [int(args.run_seed)]

    blocks = tuple(args.blocks) if args.blocks else BLOCK_NAMES
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.scales:
        _run_scale_main(args, blocks, device)
        return

    for raw in iter_runs_from_args(args):
        run = _normalize_run(raw)
        print(f"\n{'=' * 60}\n{run.label}  ΔJ={args.delta}\n{'=' * 60}")
        baseline_stats = load_dose_baseline_stats(run)
        baseline_payload = {k: baseline_stats[k] for k in baseline_stats if not k.startswith("_")}
        rows: list[dict[str, Any]] = []
        if block_delta_summary_path(run).is_file() and not args.force:
            try:
                prev = json.loads(block_delta_summary_path(run).read_text()).get("conditions", [])
                rows = [
                    r
                    for r in prev
                    if abs(float(r.get("delta_j", args.delta)) - args.delta) < 1e-9
                ]
            except json.JSONDecodeError:
                rows = []

        for block in blocks:
            if block not in BLOCK_NAMES:
                raise ValueError(f"Unknown block {block!r}")
            h2_path = block_delta_h2_path(run, block, args.delta)
            if args.skip_existing and h2_path.is_file() and not args.force:
                print(f"SKIP {block} (h2 exists; refresh summary row)")
                row = _summarize_existing_block(run, block, args.delta, baseline_stats)
                rows = _merge_row(rows, row)
                continue
            print(f"\n--- {block} ΔJ={args.delta} ---")
            row = run_block(
                run,
                block,
                args.delta,
                mode=args.mode,
                device=device,
                baseline_stats=baseline_stats,
            )
            rows = _merge_row(rows, row)
            write_summary(run, args.delta, rows, baseline_payload)
            ok = row.get("passes_mse_gate")
            print(
                f"  ΔH2 load={row.get('delta_prep_mean_h2_load', float('nan')):+.5f}  "
                f"ΔadjR²={row.get('delta_prep_mean_delta_adj_r2', float('nan')):+.5f}  "
                f"gate={'pass' if ok else 'FAIL'}"
            )

        write_summary(run, args.delta, rows, baseline_payload)
        print(f"\nWrote {block_delta_summary_path(run)}")
        _print_ranked(rows, delta_j=args.delta)


if __name__ == "__main__":
    main()
