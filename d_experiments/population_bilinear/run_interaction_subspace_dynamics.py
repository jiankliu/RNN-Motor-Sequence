#!/usr/bin/env python3
"""Model-free interaction subspace timeline (+ optional ladder comparison).

Example::

    uv run python d_experiments/population_bilinear/run_interaction_subspace_dynamics.py --mode both
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from drnn.analysis.binding.interaction_subspace_dynamics import (
    ladder_combination_basis,
    robustness_vs_ladder,
    run_model_free_timeline,
)
from drnn.analysis.binding.population_joint_ladder import (
    angles_for_condition_ids,
    condition_mean_time_tensor,
    run_sliding_ladder_timeline,
)
from drnn.analysis.binding.wang18_prep_loaders import (
    load_wang18_sliding_prep_nkt,
    load_wang18_sliding_prep_rollout,
)
from drnn.constants import GO_COMPARE_POST_S, GO_COMPARE_PRE_S, MO_POST_S, MO_PRE_S, OUTPUTS_DIR, UNTIL_GO_SEEDS

EXPERIMENT_DIR = Path(__file__).resolve().parent
NKT_OUT = EXPERIMENT_DIR / "data" / "nkt" / "interaction_subspace"


def _parse_seeds(spec: str) -> tuple[int, ...]:
    if spec == "43-52":
        return UNTIL_GO_SEEDS
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return tuple(out)


def _window_for_align(align: str) -> tuple[float, float]:
    if align.lower() == "go":
        return (-GO_COMPARE_PRE_S, GO_COMPARE_POST_S)
    return (-MO_PRE_S, MO_POST_S)


def _ci95(curves: list[list[float]]) -> list[list[float]]:
    arr = np.asarray(curves, dtype=np.float64)
    return [np.nanpercentile(arr, 2.5, axis=0).tolist(), np.nanpercentile(arr, 97.5, axis=0).tolist()]


def _aggregate_curve(runs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    curves = [r[key] for r in runs]
    arr = np.asarray(curves, dtype=np.float64)
    return {
        "n": len(runs),
        "bin_time": runs[0]["bin_time"],
        "mean": np.nanmean(arr, axis=0).tolist(),
        "ci95": _ci95(curves),
    }


def run_contrasts_one(
    prep: Any,
    *,
    k: int,
    def_window_s: tuple[float, float],
    n_boot: int,
    trial_seed: int,
    ladder_timeline: dict[str, Any] | None,
) -> dict[str, Any]:
    out = run_model_free_timeline(
        prep,
        k=k,
        def_window_s=def_window_s,
        n_boot=n_boot,
        trial_seed=trial_seed,
    )
    if ladder_timeline is not None:
        cond_ids, Yt = condition_mean_time_tensor(prep)
        theta1, theta21 = angles_for_condition_ids(cond_ids)
        bin_time = np.asarray(out["bin_time"], dtype=np.float64)
        def_mask = (bin_time >= def_window_s[0]) & (bin_time <= def_window_s[1])
        U_c = np.asarray(out["subspace_U"], dtype=np.float64)
        U_l = ladder_combination_basis(Yt, theta1, theta21, def_mask, k=k)
        comb_share = ladder_timeline["shares_pct"]["combination"]
        out["robustness"] = robustness_vs_ladder(
            U_c,
            U_l,
            np.asarray(out["occupancy"]),
            comb_share,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("contrasts", "ladder", "both"), default="both")
    parser.add_argument("--source", default="both", choices=("nkt", "rnn", "both"))
    parser.add_argument("--tag", default="velocity_pca_short_until_go")
    parser.add_argument("--seeds", default="43-52")
    parser.add_argument("--checkpoint", default="mse", choices=("mse", "cca"))
    parser.add_argument("--align", default="go", help="go or mo (single alignment per run)")
    parser.add_argument("--bin-width", type=float, default=100.0)
    parser.add_argument("--bin-step", type=float, default=20.0)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--def-pre", type=float, default=-0.4)
    parser.add_argument("--def-post", type=float, default=0.0)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no-plot", action="store_false", dest="plot")
    args = parser.parse_args()

    n_boot = 50 if args.fast else args.n_boot
    seeds = _parse_seeds(args.seeds)
    if args.fast:
        seeds = tuple(list(seeds)[:3])
    align = args.align.strip().lower()
    window_s = _window_for_align(align)
    def_window_s = (args.def_pre, args.def_post)

    out_root = OUTPUTS_DIR / args.tag / "analysis" / "interaction_subspace"
    aggregate: dict[str, Any] = {
        "tag": args.tag,
        "align": align,
        "mode": args.mode,
        "k": args.k,
        "def_window_s": list(def_window_s),
    }

    def load_prep(source: Literal["nkt", "rnn"], seed: int | None) -> Any:
        if source == "nkt":
            return load_wang18_sliding_prep_nkt(
                align=align,  # type: ignore[arg-type]
                window_s=window_s,
                bin_width_ms=args.bin_width,
                bin_step_ms=args.bin_step,
            )
        assert seed is not None
        return load_wang18_sliding_prep_rollout(
            args.tag,
            seed,
            checkpoint=args.checkpoint,  # type: ignore[arg-type]
            align=align,  # type: ignore[arg-type]
            window_s=window_s,
            bin_width_ms=args.bin_width,
            bin_step_ms=args.bin_step,
        )

    contrast_runs: list[dict[str, Any]] = []
    ladder_runs: list[dict[str, Any]] = []

    if args.source in ("nkt", "both"):
        prep = load_prep("nkt", None)
        ladder_tl = None
        if args.mode in ("ladder", "both"):
            ladder_tl = run_sliding_ladder_timeline(prep, n_boot=n_boot, trial_seed=0)
            ladder_runs.append({**ladder_tl, "source": "nkt"})
        if args.mode in ("contrasts", "both"):
            row = run_contrasts_one(
                prep,
                k=args.k,
                def_window_s=def_window_s,
                n_boot=n_boot,
                trial_seed=0,
                ladder_timeline=ladder_tl,
            )
            row["source"] = "nkt"
            contrast_runs.append(row)
            NKT_OUT.mkdir(parents=True, exist_ok=True)
            (NKT_OUT / f"{align}_contrasts.json").write_text(json.dumps(row, indent=2) + "\n")
        if ladder_tl is not None:
            (NKT_OUT / f"{align}_ladder.json").write_text(json.dumps(ladder_runs[-1], indent=2) + "\n")

    if args.source in ("rnn", "both"):
        for seed in seeds:
            prep = load_prep("rnn", seed)
            ladder_tl = None
            if args.mode in ("ladder", "both"):
                ladder_tl = run_sliding_ladder_timeline(prep, n_boot=n_boot, trial_seed=0)
                ladder_row = {**ladder_tl, "source": "rnn", "seed": seed, "tag": args.tag}
                ladder_runs.append(ladder_row)
                p = out_root / align / f"seed_{seed:04d}_ladder.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(ladder_row, indent=2) + "\n")
            if args.mode in ("contrasts", "both"):
                row = run_contrasts_one(
                    prep,
                    k=args.k,
                    def_window_s=def_window_s,
                    n_boot=n_boot,
                    trial_seed=0,
                    ladder_timeline=ladder_tl,
                )
                row.update({"source": "rnn", "seed": seed, "tag": args.tag})
                contrast_runs.append(row)
                p = out_root / align / f"seed_{seed:04d}_contrasts.json"
                p.write_text(json.dumps(row, indent=2) + "\n")

    if contrast_runs:
        aggregate["contrasts"] = {
            "occupancy": _aggregate_curve(contrast_runs, "occupancy"),
            "contrast_energy": _aggregate_curve(contrast_runs, "contrast_energy"),
            "noise_occupancy_p95": _aggregate_curve(contrast_runs, "noise_occupancy_p95"),
        }
        if "robustness" in contrast_runs[0]:
            rob = contrast_runs
            aggregate["robustness"] = {
                "mean_principal_angle_deg": {
                    "mean": float(np.mean([r["robustness"]["mean_principal_angle_deg"] for r in rob])),
                },
                "occupancy_combination_corr": {
                    "mean": float(np.mean([r["robustness"]["occupancy_combination_corr"] for r in rob])),
                    "values": [r["robustness"]["occupancy_combination_corr"] for r in rob],
                },
            }
    if ladder_runs:
        aggregate["ladder"] = {
            "combination_share_pct": _aggregate_curve(
                [{"bin_time": r["bin_time"], "occupancy": r["shares_pct"]["combination"]} for r in ladder_runs],
                "occupancy",
            ),
        }

    agg_path = out_root / f"aggregate_{align}.json"
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    agg_path.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(f"Wrote {agg_path}")

    if args.plot and contrast_runs:
        import sys

        sys.path.insert(0, str(EXPERIMENT_DIR))
        from plot_interaction_subspace import plot_aggregate

        fig_path = out_root / "figures" / f"interaction_{align}"
        plot_aggregate(aggregate, fig_path, title=f"{args.tag} {align.upper()}")
        print(f"Wrote {fig_path}.png")


if __name__ == "__main__":
    main()
