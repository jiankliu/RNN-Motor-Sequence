#!/usr/bin/env python3
"""Discriminative gain-modulation decomposition (fixed-factor hybrids).

``uv run python e_run_mechanism.py --tag velocity_pca_ei_short_until_go --run-seed 44 --target som --delta 0.1``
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
    ReadoutKind,
    RunRef,
    add_run_cli,
    coerce_run,
    iter_runs_from_args,
    mechanism_json_path,
    mechanism_npz_path,
)
from fig8_common import load_pv_som_model  # noqa: E402
from mechanism_metrics import DEFAULT_EPS, local_stimulus_gain_check, run_mechanism_decomposition  # noqa: E402
from modulation_core import reference_hidden_state  # noqa: E402


def _serialize(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, np.ndarray):
            continue
        if isinstance(v, dict):
            out[k] = _serialize(v) if any(isinstance(x, np.ndarray) for x in v.values()) else v
        else:
            out[k] = v
    return out


def analyze_run(
    run: RunRef,
    *,
    target: PerturbTarget,
    delta: float,
    conditions: ConditionSet,
    readout: ReadoutKind,
    eps: float,
    max_trials: int | None,
    force: bool = False,
) -> dict[str, Any]:
    json_path = mechanism_json_path(
        run, target=target, delta=delta, conditions=conditions, readout=readout
    )
    if json_path.is_file() and not force:
        return json.loads(json_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, dataset, _ = load_pv_som_model(coerce_run(run), device=device)
    model.eval()

    result = run_mechanism_decomposition(
        model,
        dataset,
        condition_set=conditions,
        target=target,
        delta=delta,
        device=device,
        readout=readout,
        eps=eps,
        max_trials_per_condition=max_trials,
    )

    cids = result["condition_ids"]
    ref_j = int(np.nanargmax(np.nanmean(result["R_base"], axis=1)))
    ref_cid = int(cids[ref_j])
    x_ref = reference_hidden_state(model, dataset, ref_cid, readout, device)
    local = local_stimulus_gain_check(model, x_ref, eps=1e-3)

    arrays = {
        k: result[k]
        for k in (
            "G_base",
            "G_mod",
            "delta_G",
            "R_base",
            "R_mod",
            "C_div",
            "C_sub",
            "C_erec",
            "C_comb_div_sub",
            "I_int",
        )
        if k in result
    }
    meta = _serialize(result)
    meta["tag"] = run.tag
    meta["seed"] = run.seed
    meta["checkpoint"] = run.checkpoint
    meta["max_trials_per_condition"] = max_trials
    meta["reference_condition_id"] = ref_cid
    meta["local_gain_check"] = local

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    npz_path = mechanism_npz_path(json_path)
    np.savez(npz_path, **arrays, condition_ids=np.asarray(cids, dtype=np.int32))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_cli(parser)
    parser.add_argument("--run-seed", type=int, default=None)
    parser.add_argument("--target", choices=("som", "pv"), default="som")
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--conditions", choices=("sr", "dr7-18", "all36"), default="sr")
    parser.add_argument("--readout", choices=("exec", "prep", "peak"), default="exec")
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS)
    parser.add_argument("--max-trials", type=int, default=None, help="Cap trials per condition (debug)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if getattr(args, "run_seed", None) is not None:
        args.seeds = [int(args.run_seed)]
    for run in iter_runs_from_args(args):
        out = analyze_run(
            run,
            target=args.target,
            delta=args.delta,
            conditions=args.conditions,
            readout=args.readout,
            eps=args.eps,
            max_trials=args.max_trials,
            force=args.force,
        )
        v = out["verdict"]
        print(
            f"{run.label} target={args.target} delta={args.delta}: "
            f"verdict={v['verdict']}  frac_C_div={v.get('frac_C_div', float('nan')):.3f}  "
            f"frac_C_sub={v.get('frac_C_sub', float('nan')):.3f}  "
            f"frac_rec={v.get('frac_rec_pool', float('nan')):.3f}"
        )


if __name__ == "__main__":
    main()
