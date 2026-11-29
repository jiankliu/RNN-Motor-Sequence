#!/usr/bin/env python3
"""Cue-input single-trial fig1: input + velocity prediction (no EMG panel).

Writes SVGs under ``fig1_schematics/RNN_trials_cue/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

FIG1_DIR = Path(__file__).resolve().parent
if str(FIG1_DIR) not in sys.path:
    sys.path.insert(0, str(FIG1_DIR))

from plot_single_trial_input_target_pred import plot_single_trial_input_target_pred

from drnn.constants import CANONICAL_SEED, EXPERIMENTS_DIR

CUE_TRIALS_DIR = EXPERIMENTS_DIR / "fig1_schematics" / "RNN_trials_cue"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", type=int, default=10, help="Wang condition ID (1-18)")
    parser.add_argument(
        "--trial-pos",
        type=int,
        default=0,
        help="0-based trial index within the condition",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=CANONICAL_SEED,
        help="Rollout seed under c_outputs/{tag}/seed_XXXX/",
    )
    parser.add_argument(
        "--split",
        default="all",
        choices=("all", "train", "val", "test"),
        help="Rollout split",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CUE_TRIALS_DIR,
        help="Output directory for SVG files",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = (
        args.out_dir
        / f"single_trial_input_target_pred_c{args.condition:02d}_t{args.trial_pos}.svg"
    )
    plot_single_trial_input_target_pred(
        condition_id=args.condition,
        trial_pos=args.trial_pos,
        split=args.split,
        input_mode="cue",
        seed=args.seed,
        include_emg_panel=False,
        figure_title=None,
        save_path=out,
        show=False,
    )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
