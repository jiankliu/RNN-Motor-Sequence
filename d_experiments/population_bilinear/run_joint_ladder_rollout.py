#!/usr/bin/env python3
"""Run population joint ladder on Wang-18 prep (RNN rollouts or NKT).

Example::

    uv run python d_experiments/population_bilinear/run_joint_ladder_rollout.py \\
        --tag velocity_pca_short_until_go
    uv run python d_experiments/population_bilinear/run_joint_ladder_rollout.py --source nkt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from drnn.analysis.binding.population_joint_ladder import (
    angles_for_condition_ids,
    balanced_trial_tensor,
    condition_mean_matrix,
    run,
)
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
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return tuple(out)


def _scalar_aggregate(summaries: list[dict[str, Any]], path: str) -> dict[str, float]:
    """Collect float at dotted path, e.g. dR2.H2marg->rel."""
    vals: list[float] = []
    for row in summaries:
        cur: Any = row
        for key in path.split("."):
            cur = cur[key]
        vals.append(float(cur))
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def _ci95(vals: list[float]) -> list[float]:
    a = np.asarray(vals, dtype=np.float64)
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def _pair_aggregate(summaries: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = [float(s[key][0]) for s in summaries]
    pvals = [float(s[key][1]) for s in summaries]
    return {
        "dR2_mean": float(np.mean(vals)),
        "dR2_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "p_mean": float(np.mean(pvals)),
        "p_median": float(np.median(pvals)),
        "n": len(vals),
    }


def _fit_prep(
    prep: Any,
    *,
    window_s: tuple[float, float],
    n_perm: int,
    trial_seed: int,
    meta: dict[str, Any],
    second_angle: str,
) -> dict[str, Any]:
    cond_ids, Y = condition_mean_matrix(prep)
    theta1, theta21 = angles_for_condition_ids(cond_ids, second_angle=second_angle)  # type: ignore[arg-type]
    trials = balanced_trial_tensor(prep, seed=trial_seed)
    result = run(Y, theta1, theta21, trials=trials, n_perm=n_perm)
    return {
        **meta,
        "window_s": list(window_s),
        "second_angle": second_angle,
        "n_units": int(Y.shape[1]),
        "n_trials_per_cond": int(trials.shape[0]),
        **result,
    }


def fit_nkt(
    *,
    window_s: tuple[float, float],
    n_perm: int,
    trial_seed: int,
    second_angle: str,
) -> dict[str, Any]:
    prep = load_wang18_trial_prep_nkt(window_s=window_s)
    return _fit_prep(
        prep,
        window_s=window_s,
        n_perm=n_perm,
        trial_seed=trial_seed,
        meta={"source": "nkt"},
        second_angle=second_angle,
    )


def fit_seed(
    tag: str,
    seed: int,
    *,
    checkpoint: str,
    window_s: tuple[float, float],
    n_perm: int,
    trial_seed: int,
    second_angle: str,
) -> dict[str, Any]:
    prep = load_wang18_trial_prep_rollout(
        tag,
        seed=seed,
        checkpoint=checkpoint,  # type: ignore[arg-type]
        window_s=window_s,
    )
    return _fit_prep(
        prep,
        window_s=window_s,
        n_perm=n_perm,
        trial_seed=trial_seed,
        meta={"source": "rnn", "tag": tag, "seed": seed, "checkpoint": checkpoint},
        second_angle=second_angle,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("rnn", "nkt"), default="rnn")
    parser.add_argument("--tag", default="velocity_pca_short_until_go")
    parser.add_argument("--seeds", default="43-52")
    parser.add_argument("--checkpoint", default="mse", choices=("mse", "cca"))
    parser.add_argument("--window-pre", type=float, default=-0.4)
    parser.add_argument("--window-post", type=float, default=0.0)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--fast", action="store_true", help="Use n_perm=200")
    parser.add_argument("--trial-seed", type=int, default=0)
    parser.add_argument("--second-angle", choices=("theta21", "theta2"), default="theta21")
    args = parser.parse_args()
    n_perm = 200 if args.fast else args.n_perm
    window_s = (args.window_pre, args.window_post)
    seeds = _parse_seeds(args.seeds)

    if args.source == "nkt":
        summary = fit_nkt(
            window_s=window_s,
            n_perm=n_perm,
            trial_seed=args.trial_seed,
            second_angle=args.second_angle,
        )
        NKT_OUT.mkdir(parents=True, exist_ok=True)
        out_path = NKT_OUT / "metrics.json"
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {out_path}")
        return

    summaries: list[dict[str, Any]] = []
    for seed in seeds:
        out_dir = seed_run_dir(args.tag, seed) / "analysis" / "population_joint_ladder"
        try:
            summary = fit_seed(
                args.tag,
                seed,
                checkpoint=args.checkpoint,
                window_s=window_s,
                n_perm=n_perm,
                trial_seed=args.trial_seed,
                second_angle=args.second_angle,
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
        def _scalar_ci(path: str) -> dict[str, Any]:
            vals = []
            for row in summaries:
                cur: Any = row
                for key in path.split("."):
                    cur = cur[key]
                vals.append(float(cur))
            base = _scalar_aggregate(summaries, path)
            base["ci95"] = _ci95(vals)
            return base

        joint_dr2_vals = [
            float(s["residual_share"]["joint_delta_r2"]) for s in summaries
        ]
        agg = {
            "tag": args.tag,
            "checkpoint": args.checkpoint,
            "window_s": list(window_s),
            "second_angle": args.second_angle,
            "n_perm": n_perm,
            "seeds": [s["seed"] for s in summaries],
            "dR2": {k: _scalar_ci(f"dR2.{k}") for k in summaries[0]["dR2"]},
            "joint_delta_r2_h2marg_to_rel": {
                "mean": float(np.mean(joint_dr2_vals)),
                "std": float(np.std(joint_dr2_vals, ddof=1)),
                "ci95": _ci95(joint_dr2_vals),
            },
            "residual_share_of_h2marg": _scalar_ci("residual_share.share_of_h2marg_residual"),
            "residual_share_ratio_vs_chance": _scalar_ci("residual_share.share_ratio_vs_chance"),
            "phase_null_p_empirical": _scalar_ci("phase_null.p_empirical"),
            "noise_joint": _pair_aggregate(summaries, "noise_joint"),
            "noise_sum": _pair_aggregate(summaries, "noise_sum"),
            "spec_joint": _pair_aggregate(summaries, "spec_joint"),
            "spec_sum": _pair_aggregate(summaries, "spec_sum"),
            "phase_concentration": _scalar_aggregate(summaries, "phase_concentration"),
            "joint_participation_ratio": _scalar_aggregate(
                summaries, "subspace.joint_participation_ratio"
            ),
        }
        agg_path = OUTPUTS_DIR / args.tag / "analysis" / "population_joint_ladder" / "seed_aggregate.json"
        agg_path.parent.mkdir(parents=True, exist_ok=True)
        agg_path.write_text(json.dumps(agg, indent=2) + "\n")
        print(f"Wrote {agg_path}")


if __name__ == "__main__":
    main()
