#!/usr/bin/env python3
"""Plots for mechanism decomposition JSON/NPZ outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from common import (  # noqa: E402
    RunRef,
    add_run_cli,
    coerce_run,
    iter_runs_from_args,
    mechanism_json_path,
    mechanism_npz_path,
)


def plot_reconstruction(
    npz_path: Path,
    json_path: Path,
    out_path: Path,
) -> None:
    data = np.load(npz_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    dg = data["delta_G"].reshape(-1)
    c_div = data["C_div"].reshape(-1)
    c_sub = data["C_sub"].reshape(-1)
    c_erec = data["C_erec"].reshape(-1)
    i_int = data["I_int"].reshape(-1)

    labels = ["|ΔG| full", "|C_div|", "|C_sub|", "|C_erec|", "|I_int|"]
    vals = [
        np.linalg.norm(dg[np.isfinite(dg)]),
        np.linalg.norm(c_div[np.isfinite(c_div)]),
        np.linalg.norm(c_sub[np.isfinite(c_sub)]),
        np.linalg.norm(c_erec[np.isfinite(c_erec)]),
        np.linalg.norm(i_int[np.isfinite(i_int)]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, vals, color=["#333333", "#56b0ad", "#7b4f8e", "#e89c3c", "#999999"])
    axes[0].set_ylabel("Pooled L2 norm")
    axes[0].set_title(f"Decomposition ({meta.get('target')} Δbx={meta.get('delta_bx')})")
    axes[0].tick_params(axis="x", rotation=25)

    pred = c_div + c_sub + c_erec + i_int
    m = np.isfinite(dg) & np.isfinite(pred)
    axes[1].scatter(dg[m], pred[m], s=8, alpha=0.5, c="#333333")
    lims = [min(dg[m].min(), pred[m].min()), max(dg[m].max(), pred[m].max())]
    axes[1].plot(lims, lims, "k--", lw=0.8)
    axes[1].set_xlabel("ΔG full (per cond × E)")
    axes[1].set_ylabel("C_div + C_sub + C_erec + I_int")
    axes[1].set_title("Reconstruction")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_delta_g_scatter(npz_path: Path, out_path: Path) -> None:
    data = np.load(npz_path)
    g_b = data["G_base"].reshape(-1)
    g_m = data["G_mod"].reshape(-1)
    m = np.isfinite(g_b) & np.isfinite(g_m)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(g_b[m], g_m[m], s=10, alpha=0.45)
    lims = [min(g_b[m].min(), g_m[m].min()), max(g_b[m].max(), g_m[m].max())]
    ax.plot(lims, lims, "k--", lw=0.8)
    ax.set_xlabel("G base")
    ax.set_ylabel("G mod")
    ax.set_title("Stimulus gain: mod vs base")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_cli(parser)
    parser.add_argument("--run-seed", type=int, default=44)
    parser.add_argument("--target", choices=("som", "pv"), default="som")
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--conditions", default="sr")
    parser.add_argument("--readout", default="exec")
    args = parser.parse_args()
    if args.run_seed is not None:
        args.seeds = [args.run_seed]
    for run in iter_runs_from_args(args):
        run = coerce_run(run)
        jp = mechanism_json_path(
            run,
            target=args.target,
            delta=args.delta,
            conditions=args.conditions,
            readout=args.readout,
        )
        npz = mechanism_npz_path(jp)
        if not npz.is_file():
            print(f"Missing {npz}")
            continue
        tag = run.tag
        stem = f"mechanism_{tag}_seed{run.seed:04d}_{args.target}_d{args.delta:.3g}".replace(".", "p")
        plot_reconstruction(npz, jp, EXPERIMENT_DIR / f"{stem}_reconstruction.png")
        plot_delta_g_scatter(npz, EXPERIMENT_DIR / f"{stem}_gain_scatter.png")
        print(f"Wrote plots for {run.label} {args.target}")


if __name__ == "__main__":
    main()
