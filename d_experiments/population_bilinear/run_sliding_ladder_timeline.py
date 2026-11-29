#!/usr/bin/env python3
"""Sliding-window drop-one ladder timeline (Wang 18, GO/MO).

Example::

    uv run python d_experiments/population_bilinear/run_sliding_ladder_timeline.py
    uv run python d_experiments/population_bilinear/run_sliding_ladder_timeline.py --fast
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from drnn.analysis.binding.population_joint_ladder import (
    LADDER_BLOCKS,
    run_sliding_ladder_timeline,
)
from drnn.analysis.binding.wang18_prep_loaders import (
    load_wang18_sliding_prep_nkt,
    load_wang18_sliding_prep_rollout,
)
from drnn.constants import GO_COMPARE_POST_S, GO_COMPARE_PRE_S, MO_POST_S, MO_PRE_S, OUTPUTS_DIR, UNTIL_GO_SEEDS

EXPERIMENT_DIR = Path(__file__).resolve().parent
NKT_OUT = EXPERIMENT_DIR / "data" / "nkt" / "sliding_ladder_timeline"


def _parse_seeds(spec: str) -> tuple[int, ...]:
    if spec == "43-52":
        return UNTIL_GO_SEEDS
    return tuple(int(p.strip()) for p in spec.split(",") if p.strip())


def _window_for_align(align: str) -> tuple[float, float]:
    if align.lower() == "go":
        return (-GO_COMPARE_PRE_S, GO_COMPARE_POST_S)
    return (-MO_PRE_S, MO_POST_S)


def _ci95(rows: list[list[float]]) -> list[list[float]]:
    """rows: list of curves (each seed), same length."""
    arr = np.asarray(rows, dtype=np.float64)
    lo = np.nanpercentile(arr, 2.5, axis=0)
    hi = np.nanpercentile(arr, 97.5, axis=0)
    return [lo.tolist(), hi.tolist()]


def _aggregate_block_curves(summaries: list[dict[str, Any]], key: str) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(summaries)}
    if not summaries:
        return out
    out["bin_time"] = summaries[0]["bin_time"]
    for block in LADDER_BLOCKS:
        curves = [s[key][block] for s in summaries]
        arr = np.asarray(curves, dtype=np.float64)
        out[block] = {
            "mean": np.nanmean(arr, axis=0).tolist(),
            "ci95": _ci95(curves),
        }
    return out


def _aggregate_scalar_curve(summaries: list[dict[str, Any]], key: str) -> dict[str, Any]:
    curves = [s[key] for s in summaries]
    arr = np.asarray(curves, dtype=np.float64)
    return {
        "n": len(summaries),
        "bin_time": summaries[0]["bin_time"],
        "mean": np.nanmean(arr, axis=0).tolist(),
        "ci95": _ci95(curves),
    }


def run_one(
    *,
    source: Literal["nkt", "rnn"],
    tag: str,
    seed: int | None,
    align: str,
    window_s: tuple[float, float],
    bin_width_ms: float,
    bin_step_ms: float,
    n_boot: int,
    trial_seed: int,
    checkpoint: str,
) -> dict[str, Any]:
    if source == "nkt":
        prep = load_wang18_sliding_prep_nkt(
            align=align,  # type: ignore[arg-type]
            window_s=window_s,
            bin_width_ms=bin_width_ms,
            bin_step_ms=bin_step_ms,
        )
        meta = {"source": "nkt", "align": align}
    else:
        assert seed is not None
        prep = load_wang18_sliding_prep_rollout(
            tag,
            seed,
            checkpoint=checkpoint,  # type: ignore[arg-type]
            align=align,  # type: ignore[arg-type]
            window_s=window_s,
            bin_width_ms=bin_width_ms,
            bin_step_ms=bin_step_ms,
        )
        meta = {"source": "rnn", "tag": tag, "seed": seed, "checkpoint": checkpoint, "align": align}
    timeline = run_sliding_ladder_timeline(prep, n_boot=n_boot, trial_seed=trial_seed)
    ss = timeline["ss_cond"]
    return {
        **meta,
        "window_s": list(window_s),
        "bin_width_ms": bin_width_ms,
        "bin_step_ms": bin_step_ms,
        "n_boot": n_boot,
        "trial_seed": trial_seed,
        **timeline,
        "ss_cond_mean": float(np.nanmean(ss)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="velocity_pca_short_until_go")
    parser.add_argument("--seeds", default="43-52")
    parser.add_argument("--checkpoint", default="mse", choices=("mse", "cca"))
    parser.add_argument("--align", default="GO,MO", help="GO, MO, or GO,MO")
    parser.add_argument("--bin-width", type=float, default=100.0)
    parser.add_argument("--bin-step", type=float, default=20.0)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--nkt-boot-seeds", type=int, default=20, help="Trial subsamples for NKT CI")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--source", default="both", choices=("nkt", "rnn", "both"))
    parser.add_argument("--plot", action="store_true", default=True, help="Write figures after compute")
    parser.add_argument("--no-plot", action="store_false", dest="plot")
    args = parser.parse_args()

    n_boot = 50 if args.fast else args.n_boot
    seeds = _parse_seeds(args.seeds)
    if args.fast:
        seeds = tuple(list(seeds)[:3])
    aligns = [a.strip().lower() for a in args.align.split(",") if a.strip()]

    out_root = OUTPUTS_DIR / args.tag / "analysis" / "sliding_ladder_timeline"
    out_root.mkdir(parents=True, exist_ok=True)
    aggregate: dict[str, Any] = {"tag": args.tag, "alignments": {}}

    for align in aligns:
        window_s = _window_for_align(align)
        block: dict[str, Any] = {"window_s": list(window_s)}

        if args.source in ("nkt", "both"):
            nkt_runs = [
                run_one(
                    source="nkt",
                    tag=args.tag,
                    seed=None,
                    align=align,
                    window_s=window_s,
                    bin_width_ms=args.bin_width,
                    bin_step_ms=args.bin_step,
                    n_boot=n_boot,
                    trial_seed=k,
                    checkpoint=args.checkpoint,
                )
                for k in range(args.nkt_boot_seeds if not args.fast else 5)
            ]
            nkt_path = NKT_OUT / f"{align}_timeline.json"
            nkt_path.parent.mkdir(parents=True, exist_ok=True)
            nkt_path.write_text(json.dumps(nkt_runs[0], indent=2) + "\n", encoding="utf-8")
            block["nkt"] = {
                "path": str(nkt_path),
                "shares_pct": _aggregate_block_curves(nkt_runs, "shares_pct"),
                "noise_p95": _aggregate_block_curves(nkt_runs, "noise_p95"),
                "ss_cond": _aggregate_scalar_curve(nkt_runs, "ss_cond"),
            }

        if args.source in ("rnn", "both"):
            rnn_runs = [
                run_one(
                    source="rnn",
                    tag=args.tag,
                    seed=seed,
                    align=align,
                    window_s=window_s,
                    bin_width_ms=args.bin_width,
                    bin_step_ms=args.bin_step,
                    n_boot=n_boot,
                    trial_seed=0,
                    checkpoint=args.checkpoint,
                )
                for seed in seeds
            ]
            for row in rnn_runs:
                p = out_root / align / f"seed_{row['seed']:04d}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            block["rnn"] = {
                "seeds": list(seeds),
                "shares_pct": _aggregate_block_curves(rnn_runs, "shares_pct"),
                "noise_p95": _aggregate_block_curves(rnn_runs, "noise_p95"),
                "ss_cond": _aggregate_scalar_curve(rnn_runs, "ss_cond"),
            }

        aggregate["alignments"][align] = block

    agg_path = out_root / "aggregate.json"
    agg_path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {agg_path}")

    if args.plot:
        import sys

        sys.path.insert(0, str(EXPERIMENT_DIR))
        from plot_sliding_ladder_timeline import plot_aggregate

        for align in aligns:
            fig_path = out_root / "figures" / f"sliding_ladder_{align}"
            plot_aggregate(aggregate["alignments"][align], fig_path, title=f"{args.tag} {align.upper()}")
            print(f"Wrote {fig_path}.png")


if __name__ == "__main__":
    main()
