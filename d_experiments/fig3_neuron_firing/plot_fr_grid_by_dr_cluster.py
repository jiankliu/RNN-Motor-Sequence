#!/usr/bin/env python3
"""Condition-average FR grid sorted by DR PSTH k-means cluster (seeded velocity RNNs)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")

from drnn.constants import (
    COMPARE_LABEL_BY_FOLDER,
    COMPARE_RATES_PANELS,
    COMPARE_TAG_BY_FOLDER,
    RolloutCheckpoint,
    seed_run_dir,
)
from drnn.data.rates import RatesSourceTag
from nkt_fr_plots import nkt_plot_data_from_mo_rates, plot_neurons_across_conditions_grid

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from a_plot_dr_kmeans_heatmap import _load_plot_data, dr_kmeans_clustering

DEFAULT_FOLDERS: tuple[str, ...] = tuple(
    folder for tag, folder, _label in COMPARE_RATES_PANELS if tag != "nkt"
)

_GRID_FR_NAME = "fr_across_conditions_grid_by_cluster.svg"
DEFAULT_RUN_SEED = 44
DEFAULT_CHECKPOINT: RolloutCheckpoint = "mse"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tags",
        nargs="+",
        default=list(DEFAULT_FOLDERS),
        help="Model output tags (default: all four short_until_go velocity variants)",
    )
    parser.add_argument(
        "--run-seed",
        type=int,
        default=DEFAULT_RUN_SEED,
        help=f"Training seed for rollouts (default: {DEFAULT_RUN_SEED})",
    )
    parser.add_argument(
        "--checkpoint",
        choices=("mse", "cca"),
        default=DEFAULT_CHECKPOINT,
        help=f"Rollout checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument("--k", type=int, default=6, help="Number of k-means clusters (default: 6)")
    parser.add_argument("--seed", type=int, default=0, help="K-means random seed")
    parser.add_argument("--ncols", type=int, default=10, help="Subplot columns")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Single output path (only valid with exactly one --tags entry)",
    )
    args = parser.parse_args()

    tags = list(args.tags)
    unknown = set(tags) - set(DEFAULT_FOLDERS)
    if unknown:
        raise SystemExit(f"Unknown --tags: {sorted(unknown)}")
    if args.out is not None and len(tags) != 1:
        raise SystemExit("--out requires exactly one --tags entry")

    for folder in tags:
        short = cast(RatesSourceTag, COMPARE_TAG_BY_FOLDER[folder])
        prep = _load_plot_data(
            short,
            seed=args.run_seed,
            checkpoint=args.checkpoint,
        )
        labels, order, _psth_z, _centroids = dr_kmeans_clustering(
            prep,
            n_clusters=args.k,
            seed=args.seed,
        )
        data = nkt_plot_data_from_mo_rates(prep)
        cluster_labels = {int(i): int(labels[i]) for i in range(len(labels))}
        neuron_indices = [int(i) for i in order]
        label = COMPARE_LABEL_BY_FOLDER[folder]
        title = (
            f"{label} | seed_{args.run_seed:04d} | {args.checkpoint} | "
            f"cluster-sorted FR grid | k={args.k} DR PSTH clusters | "
            f"{len(neuron_indices)} units"
        )
        if args.out is not None:
            out_path = args.out
        else:
            run_dir = seed_run_dir(folder, args.run_seed)
            out_path = run_dir / "figures" / _GRID_FR_NAME
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plot_neurons_across_conditions_grid(
            data,
            neuron_indices,
            out_path,
            title=title,
            ncols=args.ncols,
            cluster_labels=cluster_labels,
            show=False,
        )
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
