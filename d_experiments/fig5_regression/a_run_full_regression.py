#!/usr/bin/env python3
"""Fit Wang four-model regression on conditions 1–18 (DR fit 7–18).

NKT → ``c_outputs/nkt/analysis/regression.npz``
RNN seed → ``c_outputs/{folder}/seed_XXXX/analysis/regression_full[_cca].npz``

Example::

    uv run python d_experiments/fig5_regression/a_run_full_regression.py \\
        --nkt --models cue pca cue_ei pca_ei --checkpoints mse
"""

from __future__ import annotations

import argparse
from pathlib import Path

from drnn.analysis.regression import (
    REG_SAMPLE_FS,
    prep_softn,
    run_regression_onfr,
    save_regression_full_fits,
)
from drnn.constants import (
    COMPARE_FOLDER_BY_TAG,
    COMPARE_RATES_PANELS,
    OUTPUTS_DIR,
    SEEDS,
    RolloutCheckpoint,
    rnn_rollout_checkpoint_path,
    seed_run_dir,
)
from drnn.data.rates import Rates, RatesSourceTag

RNN_MODEL_TAGS: tuple[RatesSourceTag, ...] = tuple(
    tag for tag, _folder, _label in COMPARE_RATES_PANELS if tag != "nkt"
)

STEM_BY_CHECKPOINT: dict[RolloutCheckpoint, str] = {
    "mse": "regression_full",
    "cca": "regression_full_cca",
}


def _nkt_fits_path() -> Path:
    return OUTPUTS_DIR / "nkt" / "analysis" / "regression.npz"


def _seed_fits_path(folder: str, seed: int, *, checkpoint: RolloutCheckpoint) -> Path:
    stem = STEM_BY_CHECKPOINT[checkpoint]
    return seed_run_dir(folder, seed) / "analysis" / f"{stem}.npz"


def _prep_from_rates(rates: Rates):
    return prep_softn(
        rates.rates,
        rates.trial_conditions,
        layout="trials_first",
        sample_fs=REG_SAMPLE_FS,
        condition_ids=rates.condition_ids,
        dr_condition_ids=rates.dr_cond_ids,
    )


def run_nkt(*, n_jobs: int, skip_existing: bool) -> Path | None:
    fits_path = _nkt_fits_path()
    if skip_existing and fits_path.is_file():
        print(f"SKIP nkt: exists {fits_path}")
        return fits_path

    print("\n[nkt] conditions 1–18, DR fit 7–18")
    rates = Rates(
        "nkt",
        align="mo",
        dr_range="7-18",
        softnorm=False,
        non_silent=False,
    )
    prep = _prep_from_rates(rates)
    print(
        f"  fr_stack {prep.fr_stack.shape} | DR {prep.dr_cond_ids[0]}–{prep.dr_cond_ids[-1]} "
        f"(n={len(prep.dr_cond_ids)})"
    )
    reg = run_regression_onfr(prep, n_jobs=n_jobs, run_permutation=False)
    fits_path.parent.mkdir(parents=True, exist_ok=True)
    save_regression_full_fits(reg, fits_path)
    print(f"  fits -> {fits_path}")
    return fits_path


def run_rnn_model(
    model: RatesSourceTag,
    seed: int,
    *,
    checkpoint: RolloutCheckpoint,
    n_jobs: int,
    skip_existing: bool,
) -> Path | None:
    folder = COMPARE_FOLDER_BY_TAG[model]
    rollout_path = rnn_rollout_checkpoint_path(
        folder, checkpoint=checkpoint, run_dir=seed_run_dir(folder, seed)
    )
    if not rollout_path.is_file():
        print(f"SKIP {folder} seed_{seed:04d} {checkpoint}: missing {rollout_path.name}")
        return None

    fits_path = _seed_fits_path(folder, seed, checkpoint=checkpoint)
    if skip_existing and fits_path.is_file():
        print(f"SKIP {folder} seed_{seed:04d} {checkpoint}: exists {fits_path.name}")
        return fits_path

    label = "MSE" if checkpoint == "mse" else "CCA"
    print(f"\n[{folder}] seed_{seed:04d} | {label} | conditions 1–18")
    rates = Rates(
        model,
        seed=seed,
        align="mo",
        dr_range="7-18",
        checkpoint=checkpoint,
        softnorm=False,
        non_silent=False,
    )
    prep = _prep_from_rates(rates)
    print(
        f"  fr_stack {prep.fr_stack.shape} | DR {prep.dr_cond_ids[0]}–{prep.dr_cond_ids[-1]} "
        f"(n={len(prep.dr_cond_ids)})"
    )
    reg = run_regression_onfr(prep, n_jobs=n_jobs, run_permutation=False)
    fits_path.parent.mkdir(parents=True, exist_ok=True)
    save_regression_full_fits(reg, fits_path)
    print(f"  fits -> {fits_path}")
    return fits_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nkt", action="store_true", help="Fit recorded NKT")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=RNN_MODEL_TAGS,
        default=[],
        help="RNN short tags (cue, pca, cue_ei, pca_ei)",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        choices=("mse", "cca"),
        default=["mse"],
    )
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    args = parser.parse_args()

    if not args.nkt and not args.models:
        parser.error("Pass --nkt and/or --models")

    checkpoints: tuple[RolloutCheckpoint, ...] = tuple(args.checkpoints)
    seeds = tuple(args.seeds)

    if args.nkt:
        run_nkt(n_jobs=args.n_jobs, skip_existing=args.skip_existing)

    for model in args.models:
        print(f"\n{'=' * 60}\n{COMPARE_FOLDER_BY_TAG[model]} ({len(seeds)} seeds)\n{'=' * 60}")
        for seed in seeds:
            for checkpoint in checkpoints:
                run_rnn_model(
                    model,
                    seed,
                    checkpoint=checkpoint,
                    n_jobs=args.n_jobs,
                    skip_existing=args.skip_existing,
                )


if __name__ == "__main__":
    main()
