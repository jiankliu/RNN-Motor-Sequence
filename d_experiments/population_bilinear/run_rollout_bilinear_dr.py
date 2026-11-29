#!/usr/bin/env python3
"""Fit DR population bilinear model on Wang-18 prep rollouts.

Second angle uses ``theta21`` (MovDir2) from ``condition_map.csv``, via
``dr_condition_angles`` in ``population_bilinear.py``.

Example::

    uv run python d_experiments/population_bilinear/run_rollout_bilinear_dr.py \\
        --tag velocity_pca_short_until_go
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from drnn.analysis.binding.population_bilinear import (
    dr_condition_angles,
    fit_population_bilinear_dr,
)
from drnn.analysis.binding.wang18_prep_loaders import (
    load_wang18_trial_prep_rollout,
    wang18_condition_means,
)
from drnn.constants import OUTPUTS_DIR, UNTIL_GO_SEEDS, seed_run_dir


def _parse_seeds(spec: str) -> tuple[int, ...]:
    if spec == "43-52":
        return UNTIL_GO_SEEDS
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return tuple(out)


def _summary_from_fit(cond_ids: np.ndarray, result: dict[str, Any]) -> dict[str, Any]:
    _dr_ids, t1, t2 = dr_condition_angles(cond_ids)
    return {
        "dr_cond_ids": [int(x) for x in result["dr_cond_ids"]],
        "theta1_deg": np.rad2deg(t1).tolist(),
        "theta21_deg": np.rad2deg(t2).tolist(),
        "r2_cv_add": float(result["r2_cv_add"]),
        "r2_cv_mul": float(result["r2_cv_mul"]),
        "delta_r2_cv": float(result["delta_r2_cv"]),
        "mult_var_frac": float(result["mult_var_frac"]),
        "r2_train_add": float(result["r2_train_add"]),
        "r2_train_mul": float(result["r2_train_mul"]),
        "n_units": int(result["population_dr"].shape[1]),
        "ridge_alpha": result["ridge_alpha"],
    }


def fit_seed(
    tag: str,
    seed: int,
    *,
    checkpoint: str,
    window_s: tuple[float, float],
    ridge_alpha: float | None,
) -> dict[str, Any]:
    prep = load_wang18_trial_prep_rollout(
        tag,
        seed=seed,
        checkpoint=checkpoint,  # type: ignore[arg-type]
        window_s=window_s,
    )
    cond_ids, population = wang18_condition_means(prep)
    fit = fit_population_bilinear_dr(cond_ids, population, ridge_alpha=ridge_alpha)
    return {
        "tag": tag,
        "seed": seed,
        "checkpoint": checkpoint,
        "window_s": list(window_s),
        "population_bilinear": _summary_from_fit(cond_ids, fit),
    }


def aggregate_seed_summaries(summaries: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = (
        "r2_cv_add",
        "r2_cv_mul",
        "delta_r2_cv",
        "mult_var_frac",
        "r2_train_add",
        "r2_train_mul",
    )
    stacks: dict[str, list[float]] = {k: [] for k in keys}
    for row in summaries:
        pb = row["population_bilinear"]
        for k in keys:
            stacks[k].append(float(pb[k]))
    out: dict[str, dict[str, float]] = {}
    for k, vals in stacks.items():
        if not vals:
            continue
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="velocity_pca_short_until_go")
    parser.add_argument("--seeds", default="43-52")
    parser.add_argument("--checkpoint", default="mse", choices=("mse", "cca"))
    parser.add_argument("--window-pre", type=float, default=-0.4)
    parser.add_argument("--window-post", type=float, default=0.0)
    parser.add_argument("--ridge-alpha", type=float, default=None)
    args = parser.parse_args()

    window_s = (args.window_pre, args.window_post)
    seeds = _parse_seeds(args.seeds)
    ridge_alpha = args.ridge_alpha

    summaries: list[dict[str, Any]] = []
    for seed in seeds:
        out_dir = seed_run_dir(args.tag, seed) / "analysis" / "population_bilinear"
        try:
            summary = fit_seed(
                args.tag,
                seed,
                checkpoint=args.checkpoint,
                window_s=window_s,
                ridge_alpha=ridge_alpha,
            )
        except FileNotFoundError as exc:
            print(f"Skip seed {seed}: {exc}")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "metrics.json"
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {out_path}")
        summaries.append(summary)

    if summaries:
        agg = {
            "tag": args.tag,
            "checkpoint": args.checkpoint,
            "window_s": list(window_s),
            "theta21_definition": "MovDir2 (condition_map theta21)",
            "seeds": [s["seed"] for s in summaries],
            "aggregate": aggregate_seed_summaries(summaries),
        }
        agg_path = OUTPUTS_DIR / args.tag / "analysis" / "population_bilinear" / "seed_aggregate.json"
        agg_path.parent.mkdir(parents=True, exist_ok=True)
        agg_path.write_text(json.dumps(agg, indent=2) + "\n")
        print(f"Wrote {agg_path}")


if __name__ == "__main__":
    main()
