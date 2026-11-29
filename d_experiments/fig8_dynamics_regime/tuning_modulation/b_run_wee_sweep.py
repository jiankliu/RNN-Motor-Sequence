#!/usr/bin/env python3
"""Sweep e_to_e block scale; modulation regression + ISN label per alpha."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

EXPERIMENT_DIR = Path(__file__).resolve().parent
_FIG8 = EXPERIMENT_DIR.parent
_FIG7 = _FIG8.parent / "fig7_ei_disruption"
for _p in (EXPERIMENT_DIR, _FIG8, _FIG7):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (  # noqa: E402
    DEFAULT_WEE_ALPHAS,
    PerturbTarget,
    PrefFit,
    ReadoutKind,
    RunRef,
    add_run_cli,
    coerce_run,
    iter_runs_from_args,
    wee_json_path,
)
from fig8_common import load_pv_som_model  # noqa: E402
from isn_analysis import assess_isn  # noqa: E402
from modulation_core import reference_hidden_state, run_modulation_analysis  # noqa: E402

from c_run_scaling import BlockScaleCondition, apply_block_scale  # noqa: E402


def run_wee_sweep(
    run: RunRef,
    *,
    target: PerturbTarget,
    delta: float,
    alphas: tuple[float, ...],
    conditions: str,
    readout: ReadoutKind,
    pref_fit: PrefFit,
    force: bool = False,
) -> dict[str, Any]:
    out_path = wee_json_path(run, target=target, delta=delta)
    if out_path.is_file() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, dataset, _ = load_pv_som_model(coerce_run(run), device=device)

    rows: list[dict[str, Any]] = []
    ref_cid: int | None = None

    for alpha in alphas:
        model = base_model if abs(alpha - 1.0) < 1e-12 else apply_block_scale(
            deepcopy(base_model),
            BlockScaleCondition(block="e_to_e", alpha=float(alpha)),
        )
        model.eval()
        result = run_modulation_analysis(
            model,
            dataset,
            condition_set=conditions,  # type: ignore[arg-type]
            readout=readout,
            target=target,
            delta=delta,
            pref_fit=pref_fit,
            device=device,
        )
        if ref_cid is None:
            ref_cid = int(result["reference_condition_id"])
        x_ref = reference_hidden_state(model, dataset, ref_cid, readout, device)
        isn = assess_isn(model, x_ref)
        rows.append(
            {
                "e_to_e_alpha": float(alpha),
                "slope": result["ols_pooled"]["slope"],
                "intercept": result["ols_pooled"]["intercept"],
                "modulation_class": result["modulation_class"],
                "isn_label": isn["classification"]["label"],
                "paradoxical_pv": isn["paradoxical_test"].get("paradoxical_pv"),
                "w_ee_gt_inv_b_e": isn["gain_inequality"].get("w_ee_gt_inv_b_e"),
            }
        )
        print(
            f"  alpha={alpha:.2f}  class={result['modulation_class']}  "
            f"ISN={isn['classification']['label']}  intercept={result['ols_pooled']['intercept']:.4f}"
        )

    payload = {
        "tag": run.tag,
        "seed": run.seed,
        "checkpoint": run.checkpoint,
        "perturbation_target": target,
        "perturbation_delta_bx": float(delta),
        "conditions": conditions,
        "readout": readout,
        "reference_condition_id": ref_cid,
        "alphas": list(alphas),
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_cli(parser)
    parser.add_argument("--run-seed", type=int, default=None)
    parser.add_argument("--target", choices=("som", "pv"), default="som")
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--conditions", choices=("sr", "dr7-18", "all36"), default="sr")
    parser.add_argument("--readout", choices=("exec", "prep", "peak"), default="exec")
    parser.add_argument("--pref-fit", choices=("argmax", "cosine"), default="cosine")
    parser.add_argument("--wee-alphas", nargs="+", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.run_seed is not None:
        args.seeds = [int(args.run_seed)]
    alphas = tuple(args.wee_alphas) if args.wee_alphas else DEFAULT_WEE_ALPHAS
    for run in iter_runs_from_args(args):
        print(run.label)
        run_wee_sweep(
            run,
            target=args.target,
            delta=args.delta,
            alphas=alphas,
            conditions=args.conditions,
            readout=args.readout,
            pref_fit=args.pref_fit,
            force=args.force,
        )


if __name__ == "__main__":
    main()
