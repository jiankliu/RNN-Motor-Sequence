#!/usr/bin/env python3
"""Empirical tuning modulation: baseline vs fixed SOM/PV bx bump (task conditions).

``uv run python a_run_modulation.py --tag velocity_cue_ei_short_until_go --run-seed 44 --target som --delta 0.1``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))
_FIG8 = EXPERIMENT_DIR.parent
if str(_FIG8) not in sys.path:
    sys.path.insert(0, str(_FIG8))

from common import (  # noqa: E402
    ConditionSet,
    PerturbTarget,
    PrefFit,
    ReadoutKind,
    RunRef,
    add_run_cli,
    coerce_run,
    iter_runs_from_args,
    modulation_json_path,
    modulation_npz_path,
)
from fig8_common import load_pv_som_model  # noqa: E402
from modulation_core import run_modulation_analysis  # noqa: E402


def _json_payload(result: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in result.items() if k != "arrays"}
    return out


def analyze_run(
    run: RunRef,
    *,
    target: PerturbTarget,
    delta: float,
    conditions: ConditionSet,
    readout: ReadoutKind,
    pref_fit: PrefFit,
    force: bool = False,
) -> dict[str, Any]:
    json_path = modulation_json_path(run, target=target, delta=delta, conditions=conditions, readout=readout)
    if json_path.is_file() and not force:
        return json.loads(json_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, dataset, _config = load_pv_som_model(coerce_run(run), device=device)
    model.eval()

    result = run_modulation_analysis(
        model,
        dataset,
        condition_set=conditions,
        readout=readout,
        target=target,
        delta=delta,
        pref_fit=pref_fit,
        device=device,
    )
    arrays = result.pop("arrays")
    payload = _json_payload(result)
    payload["tag"] = run.tag
    payload["seed"] = run.seed
    payload["checkpoint"] = run.checkpoint

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    npz_path = modulation_npz_path(json_path)
    np.savez(
        npz_path,
        R_base=arrays["R_base"],
        R_mod=arrays["R_mod"],
        angles_rad=arrays["angles_rad"],
        theta_pref_rad=arrays["theta_pref_rad"],
        condition_ids=np.asarray(payload["condition_ids"], dtype=np.int32),
        x_reference=arrays["x_reference"],
    )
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
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if getattr(args, "run_seed", None) is not None:
        args.seeds = [int(args.run_seed)]
    runs = iter_runs_from_args(args)
    for run in runs:
        out = analyze_run(
            run,
            target=args.target,
            delta=args.delta,
            conditions=args.conditions,
            readout=args.readout,
            pref_fit=args.pref_fit,
            force=args.force,
        )
        print(
            f"{run.label}: class={out['modulation_class']}  "
            f"slope={out['ols_pooled']['slope']:.4f}  "
            f"intercept={out['ols_pooled']['intercept']:.4f}"
        )


if __name__ == "__main__":
    main()
