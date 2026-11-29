#!/usr/bin/env python3
"""Train velocity EI RNN (cue or PCA input, short_until_go).

Bernoulli sparse E→E at init; other recurrent blocks dense at init.
Half PV / half SOM among inhibitory units; decoupled PV divisive drive (``g * E + SOM``).
SOM→SOM on by default; pass ``--no-som-to-som`` to block it.

Example (repo root):
  uv run python b_train_scripts/b_train_scripts/train_velocity_ei.py \\
    --input-mode cue --seed 44 \\
    --run-dir c_outputs/velocity_cue_ei_short_until_go/<SUB>/seed_0044
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from drnn.models import CCA_INTERVAL_EPOCHS
from drnn.models.velocity_runs import run_ei_grid_training
from drnn.utils.run_log import attach_run_log

OUTPUT_TAGS = {
    "cue": "velocity_cue_ei_short_until_go",
    "pca": "velocity_pca_ei_short_until_go",
}

# Finalized EI architecture (cue and PCA share these).
HIDDEN_SIZE = 200
EXCITATORY_FRACTION = 0.6
PV_FRACTION_OF_INHIBITORY = 0.5
E_TO_E_INIT_CONNECTION_PROB = 0.3
ALLOW_SELF_RECURRENT_DEFAULT = False

TAU = 0.05
TAU_LEAK = 0.05
EARLY_STOPPING_MIN_DELTA = 1e-4


@dataclass(frozen=True)
class _RegDefaults:
    seed: int
    lr: float
    alpha: float
    beta: float
    gamma: float
    epochs: int
    early_stopping_patience: int


REG_DEFAULTS: dict[Literal["cue", "pca"], _RegDefaults] = {
    "cue": _RegDefaults(
        seed=44,
        lr=5e-4,
        alpha=1e-2,
        beta=8e-4,
        gamma=0.0,
        epochs=3000,
        early_stopping_patience=600,
    ),
    "pca": _RegDefaults(
        seed=44,
        lr=5e-4,
        alpha=1e-3,
        beta=1e-2,
        gamma=0.0,
        epochs=3000,
        early_stopping_patience=600,
    ),
}


def task_hparams(
    *,
    hidden_size: int,
    epochs: int,
    lr: float,
    tau_leak: float,
    early_stopping_patience: int | None,
    early_stopping_min_delta: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> dict[str, Any]:
    return {
        "hidden_size": hidden_size,
        "epochs": epochs,
        "lr": lr,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "tau": TAU,
        "tau_leak": tau_leak,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
    }


def _parse_input_mode(argv: list[str]) -> Literal["cue", "pca"]:
    for i, arg in enumerate(argv):
        if arg == "--input-mode" and i + 1 < len(argv):
            mode = argv[i + 1]
            if mode in ("cue", "pca"):
                return mode  # type: ignore[return-value]
            raise SystemExit(f"invalid --input-mode: {mode}")
    raise SystemExit("--input-mode is required (cue or pca)")


def main() -> None:
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        input_mode: Literal["cue", "pca"] = "cue"
    else:
        input_mode = _parse_input_mode(sys.argv[1:])
    reg = REG_DEFAULTS[input_mode]

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Defaults shown with --help are the cue-EI settings. PCA-EI uses different lr/alpha/beta; pass --input-mode pca to use those.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-mode",
        choices=("cue", "pca"),
        required=True,
        help="PCA velocity input or sin/cos cue input",
    )
    parser.add_argument("--seed", type=int, default=reg.seed)
    parser.add_argument("--epochs", type=int, default=reg.epochs)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--lr", type=float, default=reg.lr)
    parser.add_argument("--alpha", type=float, default=reg.alpha)
    parser.add_argument("--beta", type=float, default=reg.beta)
    parser.add_argument("--gamma", type=float, default=reg.gamma)
    parser.add_argument("--tau-leak", type=float, default=TAU_LEAK)
    parser.add_argument("--cca-interval", type=int, default=CCA_INTERVAL_EPOCHS)
    parser.add_argument(
        "--pv-fraction-of-inhibitory",
        type=float,
        default=PV_FRACTION_OF_INHIBITORY,
    )
    parser.add_argument(
        "--excitatory-fraction",
        type=float,
        default=EXCITATORY_FRACTION,
    )
    parser.add_argument("--e-to-e-init-prob", type=float, default=E_TO_E_INIT_CONNECTION_PROB)
    parser.add_argument(
        "--no-e-to-e-min-degree",
        action="store_true",
        help="Do not force ≥1 E→E in/out per E unit after sparse init",
    )
    parser.add_argument(
        "--j-spectral-radius-init",
        type=float,
        default=None,
        help="After full EI init, scale J so max |eigenvalue| equals this (fresh runs only).",
    )
    parser.add_argument(
        "--no-pv-divisive",
        action="store_true",
        help="PV subtractive only (additive J[:, PV]); no divisive gain 1/(1+u).",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=reg.early_stopping_patience,
    )
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=EARLY_STOPPING_MIN_DELTA,
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--no-som-to-som",
        action="store_true",
        help="Zero SOM→SOM recurrent connections at init (structural mask).",
    )
    parser.add_argument(
        "--no-self-recurrent",
        action="store_true",
        help="Zero diagonal J[i,i] autapses at init (structural mask).",
    )
    parser.add_argument(
        "--self-recurrent",
        action="store_true",
        help="Allow autapses (overrides default no autapses).",
    )
    args = parser.parse_args()

    if args.self_recurrent and args.no_self_recurrent:
        parser.error("use at most one of --self-recurrent and --no-self-recurrent")

    if args.self_recurrent:
        allow_self_recurrent = True
    elif args.no_self_recurrent:
        allow_self_recurrent = False
    else:
        allow_self_recurrent = ALLOW_SELF_RECURRENT_DEFAULT

    early_stopping_patience: int | None
    if args.no_early_stopping:
        early_stopping_patience = None
    else:
        early_stopping_patience = args.early_stopping_patience

    output_tag = OUTPUT_TAGS[args.input_mode]
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    attach_run_log(run_dir)

    allow_som_to_som = not args.no_som_to_som
    print(f"=== Train EI RNN | input={args.input_mode} tag={output_tag} ===")
    print(
        f"excitatory_fraction={args.excitatory_fraction} "
        f"pv_fraction_of_inhibitory={args.pv_fraction_of_inhibitory} "
        f"e_to_e_init_connection_prob={args.e_to_e_init_prob} "
        f"allow_som_to_som_recurrent={allow_som_to_som} "
        f"allow_self_recurrent={allow_self_recurrent} "
        f"j_spectral_radius_init={args.j_spectral_radius_init} "
        f"pv_divisive={not args.no_pv_divisive} "
        f"alpha={args.alpha} beta={args.beta} gamma={args.gamma}"
    )
    run_ei_grid_training(
        target="velocity",
        input_mode=args.input_mode,
        seed=args.seed,
        output_tag=output_tag,
        run_dir=run_dir,
        cca_interval=args.cca_interval,
        pv_fraction_of_inhibitory=args.pv_fraction_of_inhibitory,
        excitatory_fraction=args.excitatory_fraction,
        require_healthy_dynamics=False,
        enable_spike_revert=False,
        e_to_e_init_connection_prob=args.e_to_e_init_prob,
        e_to_e_init_min_degree=not args.no_e_to_e_min_degree,
        allow_som_to_som_recurrent=allow_som_to_som,
        allow_self_recurrent=allow_self_recurrent,
        pv_divisive=not args.no_pv_divisive,
        j_spectral_radius_init=args.j_spectral_radius_init,
        initial_checkpoint=None,
        resume=args.resume,
        hparams=task_hparams(
            hidden_size=args.hidden_size,
            epochs=args.epochs,
            lr=args.lr,
            tau_leak=args.tau_leak,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
        ),
    )
    print(f"Finished -> {run_dir}/")


if __name__ == "__main__":
    main()
