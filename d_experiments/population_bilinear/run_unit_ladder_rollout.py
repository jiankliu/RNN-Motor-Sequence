#!/usr/bin/env python3
"""Per-unit joint ladder (M4 vs M1 / M4 vs M2) on Wang-18 prep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from drnn.analysis.binding.population_joint_ladder import (
    angles_for_condition_ids,
    condition_mean_matrix,
)
from drnn.analysis.binding.unit_joint_ladder import summarize_unit_ladder_json
from drnn.analysis.binding.wang18_prep_loaders import (
    load_wang18_trial_prep_nkt,
    load_wang18_trial_prep_rollout,
)
from drnn.constants import OUTPUTS_DIR, UNTIL_GO_SEEDS, seed_run_dir

EXPERIMENT_DIR = Path(__file__).resolve().parent
NKT_OUT = EXPERIMENT_DIR / "data" / "nkt"


def _parse_seeds(spec: str) -> tuple[int, ...]:
    if spec == "43-52":
        return UNTIL_GO_SEEDS
    return tuple(int(p.strip()) for p in spec.split(",") if p.strip())


def _ci95(vals: list[float]) -> list[float]:
    a = np.asarray(vals, dtype=np.float64)
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("rnn", "nkt"), default="rnn")
    parser.add_argument("--tag", default="velocity_pca_short_until_go")
    parser.add_argument("--seeds", default="43-52")
    parser.add_argument("--checkpoint", default="mse", choices=("mse", "cca"))
    parser.add_argument("--second-angle", choices=("theta21", "theta2"), default="theta21")
    parser.add_argument("--window-pre", type=float, default=-0.4)
    parser.add_argument("--window-post", type=float, default=0.0)
    args = parser.parse_args()
    window_s = (args.window_pre, args.window_post)

    if args.source == "nkt":
        prep = load_wang18_trial_prep_nkt(window_s=window_s)
        cond_ids, Y = condition_mean_matrix(prep)
        theta1, theta2 = angles_for_condition_ids(cond_ids, second_angle=args.second_angle)
        summary = summarize_unit_ladder_json(Y, theta1, theta2)
        summary.update(
            {
                "source": "nkt",
                "second_angle": args.second_angle,
                "window_s": list(window_s),
            }
        )
        NKT_OUT.mkdir(parents=True, exist_ok=True)
        out = NKT_OUT / "unit_ladder_metrics.json"
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {out}")
        return

    summaries: list[dict[str, Any]] = []
    for seed in _parse_seeds(args.seeds):
        try:
            prep = load_wang18_trial_prep_rollout(
                args.tag,
                seed=seed,
                checkpoint=args.checkpoint,  # type: ignore[arg-type]
                window_s=window_s,
            )
        except FileNotFoundError as exc:
            print(f"Skip seed {seed}: {exc}")
            continue
        cond_ids, Y = condition_mean_matrix(prep)
        theta1, theta2 = angles_for_condition_ids(cond_ids, second_angle=args.second_angle)
        row = summarize_unit_ladder_json(Y, theta1, theta2)
        row.update(
            {
                "source": "rnn",
                "tag": args.tag,
                "seed": seed,
                "checkpoint": args.checkpoint,
                "second_angle": args.second_angle,
                "window_s": list(window_s),
            }
        )
        out_dir = seed_run_dir(args.tag, seed) / "analysis" / "unit_joint_ladder"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "metrics.json"
        path.write_text(json.dumps(row, indent=2) + "\n")
        print(f"Wrote {path}")
        summaries.append(row)

    if summaries:
        keys = ("frac_nonadditive_fdr", "frac_joint_beyond_h2marg_fdr", "frac_nonadditive_raw", "frac_joint_beyond_h2marg_raw")
        agg: dict[str, Any] = {
            "tag": args.tag,
            "second_angle": args.second_angle,
            "seeds": [s["seed"] for s in summaries],
        }
        for k in keys:
            vals = [float(s[k]) for s in summaries]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "ci95": _ci95(vals)}
        agg_path = OUTPUTS_DIR / args.tag / "analysis" / "unit_joint_ladder" / "seed_aggregate.json"
        agg_path.parent.mkdir(parents=True, exist_ok=True)
        agg_path.write_text(json.dumps(agg, indent=2) + "\n")
        print(f"Wrote {agg_path}")


if __name__ == "__main__":
    main()
