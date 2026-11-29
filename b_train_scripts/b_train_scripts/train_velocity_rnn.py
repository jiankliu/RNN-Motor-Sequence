#!/usr/bin/env python3
"""Train velocity standard (non-EI) RNN with cue or PCA input (short_until_go).

Output tags match existing checkpoints:
  --input-mode pca -> velocity_pca_short_until_go
  --input-mode cue -> velocity_cue_short_until_go

Example (repo root):
  uv run python b_train_scripts/b_train_scripts/train_velocity_rnn.py \\
    --input-mode pca --seed 44 \\
    --run-dir c_outputs/velocity_pca_short_until_go/seed_0044
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from drnn.models import CCA_INTERVAL_EPOCHS, EARLY_STOPPING_MIN_DELTA
from drnn.models.velocity_runs import run_standard_rnn_training
from drnn.utils.run_log import attach_run_log

OUTPUT_TAGS = {
    "pca": "velocity_pca_short_until_go",
    "cue": "velocity_cue_short_until_go",
}

HIDDEN_SIZE = 200
EPOCHS = 5000
LR = 2e-4
ALPHA = 1.0
BETA = 0.01
GAMMA = 0.001
TAU = 0.05
EARLY_STOPPING_PATIENCE = 300
SEED = 44


def task_hparams(
    *,
    hidden_size: int,
    epochs: int,
    lr: float,
    early_stopping_patience: int | None,
    early_stopping_min_delta: float,
    alpha: float,
    beta: float,
    gamma: float,
    enable_spike_revert: bool,
) -> dict[str, Any]:
    return {
        "hidden_size": hidden_size,
        "epochs": epochs,
        "lr": lr,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "tau": TAU,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "enable_spike_revert": enable_spike_revert,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-mode",
        choices=("pca", "cue"),
        required=True,
        help="PCA velocity input or sin/cos cue input",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--cca-interval", type=int, default=CCA_INTERVAL_EPOCHS)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
    )
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=EARLY_STOPPING_MIN_DELTA,
    )
    parser.add_argument(
        "--no-spike-revert",
        action="store_true",
        help="Disable spike-revert stabilisation during training",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    early_stopping_patience: int | None
    if args.no_early_stopping:
        early_stopping_patience = None
    else:
        early_stopping_patience = args.early_stopping_patience

    output_tag = OUTPUT_TAGS[args.input_mode]
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    attach_run_log(run_dir)

    print(f"=== Train standard RNN | input={args.input_mode} tag={output_tag} ===")
    print(
        f"seed={args.seed} epochs={args.epochs} lr={args.lr} "
        f"alpha={args.alpha} beta={args.beta} gamma={args.gamma} "
        f"spike_revert={not args.no_spike_revert}"
    )
    run_standard_rnn_training(
        target="velocity",
        input_mode=args.input_mode,
        seed=args.seed,
        output_tag=output_tag,
        run_dir=run_dir,
        cca_interval=args.cca_interval,
        enable_spike_revert=not args.no_spike_revert,
        resume=args.resume,
        hparams=task_hparams(
            hidden_size=args.hidden_size,
            epochs=args.epochs,
            lr=args.lr,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            enable_spike_revert=not args.no_spike_revert,
        ),
    )
    print(f"Finished -> {run_dir}/")


if __name__ == "__main__":
    main()
