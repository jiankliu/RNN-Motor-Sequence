"""Dose ladder + random repeats + decode — ``uv run python run_dose.py`` (no plotting)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import torch

from common import (  # noqa: E402
    BATCH_SIZE,
    DoseCondition,
    SilenceFamily,
    SEED,
    TRAIN_FRACTION,
    RunRef,
    add_repeat_cli,
    add_run_cli,
    analysis_spec,
    apply_family,
    checkpoint_path,
    coerce_run,
    dose_conditions,
    dose_h2_path,
    dose_rollout_path,
    families_from_cli,
    h2_npz_has_baseline_mask,
    k_values_from_cli,
    load_dose_baseline_stats,
    load_or_rebuild_dose_summary,
    load_pv_som_model,
    resolve_dose_rollout_path,
    resolve_family,
    run_h2_for_rollout,
    runs_from_cli,
    select_units_for_family,
    summarize_h2,
    summarize_with_deltas,
    write_dose_summary,
)
from dose_random_repeats import run_all_random_repeats  # noqa: E402
from drnn.data import split_indices
from drnn.models.sussillo_trainer import save_rollout_npz
from plot_dose import compute_decode_summary, write_decode_summary  # noqa: E402


def _run_rollout(
    tag,
    condition: DoseCondition,
    *,
    device: torch.device,
) -> tuple[Path, list[int]]:
    model, dataset, config = load_pv_som_model(tag, device=device)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, SEED)
    silenced: list[int] = []
    if condition.k > 0:
        family = resolve_family(condition.strategy)
        picked_t = select_units_for_family(model, condition.k, tag, family, seed=SEED)
        silenced = picked_t.cpu().tolist()
        model = apply_family(model, picked_t, family, seed=SEED)
    rollout_path = dose_rollout_path(tag, condition)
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
            "silenced_units": silenced,
            "k": condition.k,
            "strategy": condition.strategy,
        },
    )
    return rollout_path, silenced


def _run_h2(tag, condition: DoseCondition) -> Path:
    rollout_path = resolve_dose_rollout_path(tag, condition)
    if not rollout_path.is_file():
        raise FileNotFoundError(f"Missing rollout: {rollout_path}")
    return run_h2_for_rollout(
        rollout_path,
        dose_h2_path(tag, condition),
        run=coerce_run(tag),
        dataset_tag=analysis_spec(tag).dataset_tag,
    )


def run_condition(
    tag,
    condition: DoseCondition,
    *,
    mode: str,
    device: torch.device,
) -> dict:
    if condition.k == 0:
        raise ValueError("Use baseline paths for k=0")

    silenced: list[int] = []
    if mode in ("rollouts", "all"):
        _, silenced = _run_rollout(tag, condition, device=device)
        print(f"  rollout -> {dose_rollout_path(tag, condition)}  silenced={silenced}")

    if mode in ("h2", "all"):
        h2_path = _run_h2(tag, condition)
        print(f"  h2 -> {h2_path}")

    _, dataset, _ = load_pv_som_model(tag, device=torch.device("cpu"))
    targets = dataset.targets.numpy()
    stats = summarize_h2(
        dose_h2_path(tag, condition),
        rollout_path=resolve_dose_rollout_path(tag, condition),
        targets=targets,
    )
    baseline = load_dose_baseline_stats(tag)
    row = summarize_with_deltas(stats, baseline)
    row.update(
        {
            "tag": getattr(tag, "tag", tag),
            "seed": getattr(tag, "seed", None),
            "rnn_checkpoint": getattr(tag, "checkpoint", None),
            "k": condition.k,
            "strategy": condition.strategy,
            "slug": condition.slug,
            "silenced_units": silenced,
            "checkpoint": str(checkpoint_path(tag)),
        }
    )
    return row


def _baseline_row(tag) -> dict:
    stats = load_dose_baseline_stats(tag)
    return {
        "tag": getattr(tag, "tag", tag),
        "seed": getattr(tag, "seed", None),
        "rnn_checkpoint": getattr(tag, "checkpoint", None),
        "k": 0,
        "strategy": "baseline",
        "slug": "baseline",
        "silenced_units": [],
        **stats,
        **{f"delta_{k}": 0.0 for k in stats if k.startswith("prep_") or k in ("task_mse", "mean_rate")},
    }


def _merge_rows(existing: list[dict], new_row: dict) -> list[dict]:
    slug = new_row["slug"]
    out = [r for r in existing if r.get("slug") != slug]
    out.append(new_row)
    out.sort(key=lambda r: (r.get("k", 0), r.get("strategy", "")))
    return out


def _ladder_mode_for_condition(
    run: RunRef,
    condition: DoseCondition,
    *,
    default_mode: str,
    skip_existing: bool,
) -> tuple[bool, str]:
    """Return (skip entirely, mode for run_condition)."""
    rollout = resolve_dose_rollout_path(run, condition)
    h2_path = dose_h2_path(run, condition)
    if not skip_existing:
        return False, default_mode
    if rollout.is_file() and h2_npz_has_baseline_mask(h2_path):
        return True, default_mode
    if rollout.is_file():
        return False, "h2"
    return False, default_mode


def run_dose_for_seed(
    run: RunRef,
    *,
    k_values: tuple[int, ...],
    mode: str,
    skip_existing: bool,
    skip_ladder: bool,
    skip_random: bool,
    skip_decode: bool,
    n_repeats: int,
    families: tuple[SilenceFamily, ...],
    decode_seed: int,
    save_rollout: bool,
    device: torch.device,
) -> None:
    print(f"\n{'=' * 60}\n{run.label} | dose pipeline\n{'=' * 60}")
    rows: list[dict] = []
    try:
        rows = list(load_or_rebuild_dose_summary(run).get("conditions", []))
    except FileNotFoundError:
        pass

    baseline = _baseline_row(run)
    rows = _merge_rows(rows, baseline)
    write_dose_summary(run, rows)
    print(f"baseline prep mean H2 load={baseline['prep_mean_h2_load']:.4f}")

    if not skip_ladder:
        for condition in dose_conditions(k_values=k_values):
            skip, run_mode = _ladder_mode_for_condition(
                run, condition, default_mode=mode, skip_existing=skip_existing
            )
            if skip:
                print(f"SKIP {condition.slug}")
                continue
            if run_mode == "h2":
                print(f"\n--- {condition.slug} (refresh H2) ---")
            else:
                print(f"\n--- {condition.slug} ---")
            row = run_condition(run, condition, mode=run_mode, device=device)
            rows = _merge_rows(rows, row)
            write_dose_summary(run, rows)
            print(
                f"  ΔH2 load={row.get('delta_prep_mean_h2_load', float('nan')):+.4f}  "
                f"Δtask_mse={row.get('delta_task_mse', float('nan')):+.4f}"
            )

    if not skip_random:
        print(
            f"\n--- class-pathway repeats k={list(k_values)} "
            f"n={n_repeats} families={[f.name for f in families]} ---"
        )
        run_all_random_repeats(
            run,
            n_repeats=n_repeats,
            k_values=k_values,
            families=families,
            device=device,
            decode_seed=decode_seed,
            save_rollout=save_rollout,
            skip_existing=skip_existing,
        )

    if not skip_decode:
        print("\n--- decode summary ---")
        payload = compute_decode_summary(run, seed=decode_seed, k_values=k_values)
        path = write_decode_summary(run, payload)
        print(f"Wrote {path}")


def build_parser(*, random_only: bool = False) -> argparse.ArgumentParser:
    if random_only:
        description = "Random within-class repeats only (no dose ladder or decode JSON)."
    else:
        description = "Dose ladder, random within-class repeats, and decode summaries."
    parser = argparse.ArgumentParser(description=description)
    add_run_cli(parser, tag_required=random_only)
    add_repeat_cli(parser)
    if not random_only:
        parser.add_argument(
            "--mode",
            choices=("all", "rollouts", "h2"),
            default="all",
            help="Ladder: rollouts only, H2 only, or both (default all).",
        )
        parser.add_argument("--skip-ladder", action="store_true", help="Skip ranked dose ladder.")
        parser.add_argument("--skip-random", action="store_true", help="Skip random within-class repeats.")
        parser.add_argument("--skip-decode", action="store_true", help="Skip decode summary JSON.")
    return parser


def main(*, random_only: bool = False) -> None:
    args = build_parser(random_only=random_only).parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k_values = k_values_from_cli(args)
    families = families_from_cli(args)
    skip_ladder = random_only or bool(getattr(args, "skip_ladder", False))
    skip_random = False if random_only else bool(args.skip_random)
    skip_decode = random_only or bool(getattr(args, "skip_decode", False))
    mode = "all" if random_only else args.mode

    for run in runs_from_cli(args):
        run_dose_for_seed(
            run,
            k_values=k_values,
            mode=mode,
            skip_existing=args.skip_existing,
            skip_ladder=skip_ladder,
            skip_random=skip_random,
            skip_decode=skip_decode,
            n_repeats=args.repeats,
            families=families,
            decode_seed=args.decode_seed,
            save_rollout=args.save_rollouts,
            device=device,
        )


if __name__ == "__main__":
    main()
