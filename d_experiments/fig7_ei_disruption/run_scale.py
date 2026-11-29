"""Scale PV / SOM outgoing weights by α — ``uv run python run_scale.py`` (no plotting)."""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import torch

from common import (  # noqa: E402
    BATCH_SIZE,
    DEFAULT_CHECKPOINT,
    I_SCALE_ALPHAS,
    I_SCALE_CELLS,
    RNN_SEEDS,
    SEED,
    TAGS,
    TRAIN_FRACTION,
    RunRef,
    ScaleCondition,
    add_run_cli,
    analysis_spec,
    apply_scale_to_model,
    checkpoint_path,
    coerce_run,
    i_scale_h2_path,
    i_scale_rollout_path,
    load_dose_baseline_stats,
    load_i_scale_summary,
    load_pv_som_model,
    row_passes_mse_gate,
    run_h2_for_rollout,
    runs_from_cli,
    scale_class_conditions,
    select_units_for_scale,
    summarize_h2,
    summarize_with_deltas,
    write_i_scale_summary,
)
from drnn.data import split_indices
from drnn.models.sussillo_trainer import save_rollout_npz

# plot_scale imported lazily in main() for decode summaries (avoids heavy import at startup)

# ---------------------------------------------------------------------------
# Settings (edit here)
# ---------------------------------------------------------------------------
MODEL = TAGS[0]
SEEDS = RNN_SEEDS
RNN_CHECKPOINT = DEFAULT_CHECKPOINT
MODE = "all"
SKIP_EXISTING = True
DECODE_SEED = 0
SKIP_DECODE = False


def _run_rollout(
    tag,
    condition: ScaleCondition,
    *,
    device: torch.device,
) -> tuple[Path, list[int]]:
    model, dataset, config = load_pv_som_model(tag, device=device)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, SEED)
    picked_t = select_units_for_scale(model, tag, condition, seed=SEED)
    scaled_units = picked_t.cpu().tolist()
    model = apply_scale_to_model(model, picked_t, condition, seed=SEED)
    rollout_path = i_scale_rollout_path(tag, condition)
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
            "cell": condition.cell,
            "path": condition.path,
            "scale_factor": condition.alpha,
            "scaled_units": scaled_units,
            "k": condition.k,
            "strategy": condition.strategy or "all_class",
        },
    )
    return rollout_path, scaled_units


def _run_h2(tag, condition: ScaleCondition) -> Path:
    rollout_path = i_scale_rollout_path(tag, condition)
    if not rollout_path.is_file():
        raise FileNotFoundError(f"Missing rollout: {rollout_path}")
    return run_h2_for_rollout(
        rollout_path,
        i_scale_h2_path(tag, condition),
        run=coerce_run(tag),
        dataset_tag=analysis_spec(tag).dataset_tag,
    )


def run_condition(
    tag,
    condition: ScaleCondition,
    *,
    mode: str,
    device: torch.device,
) -> dict:
    if abs(condition.alpha - 1.0) < 1e-12:
        raise ValueError("α=1 is intact; use the baseline CCA rollout, do not re-roll")
    scaled_units: list[int] = []
    if mode in ("rollouts", "all"):
        _, scaled_units = _run_rollout(tag, condition, device=device)
        print(f"  rollout -> {i_scale_rollout_path(tag, condition)}  n={len(scaled_units)}")

    if mode in ("h2", "all"):
        h2_path = _run_h2(tag, condition)
        print(f"  h2 -> {h2_path}")

    _, dataset, _ = load_pv_som_model(tag, device=torch.device("cpu"))
    targets = dataset.targets.numpy()
    stats = summarize_h2(
        i_scale_h2_path(tag, condition),
        rollout_path=i_scale_rollout_path(tag, condition),
        targets=targets,
    )
    baseline = load_dose_baseline_stats(tag)
    row = summarize_with_deltas(stats, baseline)
    row.update(
        {
            "tag": getattr(tag, "tag", tag),
            "seed": getattr(tag, "seed", None),
            "rnn_checkpoint": getattr(tag, "checkpoint", None),
            "cell": condition.cell,
            "path": condition.path,
            "alpha": condition.alpha,
            "k": condition.k,
            "strategy": condition.strategy or "all_class",
            "slug": condition.slug,
            "scaled_units": scaled_units,
            "checkpoint": str(checkpoint_path(tag)),
        }
    )
    return row


def _baseline_rows(tag) -> list[dict]:
    stats = load_dose_baseline_stats(tag)
    deltas = {
        f"delta_{k}": 0.0
        for k in stats
        if k.startswith("prep_") or k in ("task_mse", "mean_rate")
    }
    rows = []
    for cell in I_SCALE_CELLS:
        paths = ("p",) if cell == "pv" else ("j",)
        for path in paths:
            condition = ScaleCondition(cell=cell, alpha=1.0, k=0, strategy="", path=path)
            rows.append(
                {
                    "tag": getattr(tag, "tag", tag),
                    "seed": getattr(tag, "seed", None),
                    "rnn_checkpoint": getattr(tag, "checkpoint", None),
                    "cell": cell,
                    "path": path,
                    "alpha": 1.0,
                    "k": 0,
                    "strategy": "all_class",
                    "slug": condition.slug,
                    "scaled_units": [],
                    **stats,
                    **deltas,
                }
            )
    return rows


def _merge_rows(existing: list[dict], new_row: dict) -> list[dict]:
    slug = new_row["slug"]
    out = [r for r in existing if r.get("slug") != slug]
    out.append(new_row)
    out.sort(
        key=lambda r: (
            r.get("cell", ""),
            r.get("path", "j"),
            r.get("alpha", 0),
            r.get("k", 0),
            r.get("strategy", ""),
        )
    )
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_run_cli(parser)
    parser.add_argument(
        "--mode",
        choices=("all", "rollouts", "h2"),
        default="all",
    )
    parser.add_argument("--skip-existing", action="store_true", default=SKIP_EXISTING)
    parser.add_argument("--skip-decode", action="store_true", default=SKIP_DECODE)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = runs_from_cli(args)
    conditions = list(scale_class_conditions())

    for run in runs:
        print(f"\n{'=' * 60}\n{run.label}\n{'=' * 60}")
        rows: list[dict] = []
        try:
            rows = list(load_i_scale_summary(run).get("conditions", []))
        except FileNotFoundError:
            pass

        for baseline in _baseline_rows(run):
            rows = _merge_rows(rows, baseline)
        write_i_scale_summary(run, rows)
        print(f"baseline α=1.0 | α={list(I_SCALE_ALPHAS)}")

        for condition in conditions:
            h2_path = i_scale_h2_path(run, condition)
            if args.skip_existing and h2_path.is_file():
                print(f"SKIP {condition.slug} (exists)")
                continue
            print(f"\n--- {condition.slug} ---")
            row = run_condition(run, condition, mode=MODE, device=device)
            rows = _merge_rows(rows, row)
            write_i_scale_summary(run, rows)
            base_mse = next(
                r["task_mse"]
                for r in rows
                if abs(float(r.get("alpha", -1)) - 1.0) < 1e-9 and r.get("task_mse") is not None
            )
            ok = row_passes_mse_gate(row, float(base_mse))
            print(
                f"  ΔH2 load={row.get('delta_prep_mean_h2_load', float('nan')):+.4f}  "
                f"Δtask_mse={row.get('delta_task_mse', float('nan')):+.4f}  "
                f"mse_gate={'pass' if ok else 'FAIL'}"
            )

        if not args.skip_decode:
            from plot_scale import compute_scale_decode_summary, write_scale_decode_summary

            print("\n--- scale decode summary ---")
            payload = compute_scale_decode_summary(run, seed=DECODE_SEED)
            path = write_scale_decode_summary(run, payload)
            print(f"Wrote {path} ({len(payload.get('conditions', []))} conditions)")


if __name__ == "__main__":
    main()
