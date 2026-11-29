#!/usr/bin/env python3
"""Hash canonical RNN datasets for regression checks after data-layer refactors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

_CHECK_DIR = Path(__file__).resolve().parent
DEFAULT_BASELINE = _CHECK_DIR / "data_layer_baseline.json"


def _array_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr).tobytes()).hexdigest()


def _dataset_entry(name: str, dataset) -> dict[str, str]:
    inputs = dataset.inputs.numpy() if hasattr(dataset.inputs, "numpy") else np.asarray(dataset.inputs)
    targets = dataset.targets.numpy() if hasattr(dataset.targets, "numpy") else np.asarray(dataset.targets)
    return {
        "name": name,
        "inputs": _array_hash(inputs),
        "targets": _array_hash(targets),
        "conditions": _array_hash(np.asarray(dataset.conditions)),
        "go_indices": _array_hash(np.asarray(dataset.go_indices)),
        "n_trials": str(len(dataset)),
    }


def collect_hashes() -> dict[str, dict]:
    from drnn.data.rnn_dataset import (
        _TAG_DATASET_KWARGS,
        build_nkt36_rollout_dataset,
        build_trial_dataset,
        tag_dataset_kwargs,
    )

    out: dict[str, dict] = {}
    for tag in sorted(_TAG_DATASET_KWARGS):
        kw = dict(_TAG_DATASET_KWARGS[tag])
        ds, _ = build_trial_dataset(**kw, verbose=False)
        out[f"tag:{tag}"] = _dataset_entry(tag, ds)

    # Sweep suffix resolution
    sample = next(iter(_TAG_DATASET_KWARGS))
    kw = tag_dataset_kwargs(f"{sample}_a1_b2")
    ds, _ = build_trial_dataset(**kw, verbose=False)
    out[f"tag_suffix:{sample}"] = _dataset_entry(f"{sample}_a1_b2", ds)

    for mode in ("pca", "cue"):
        ds, _ = build_nkt36_rollout_dataset(input_mode=mode, n_out=4)
        out[f"nkt36:{mode}"] = _dataset_entry(f"nkt36_{mode}", ds)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()

    hashes = collect_hashes()
    if args.write_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote baseline ({len(hashes)} cases) -> {args.baseline}")
        return

    if not args.baseline.is_file():
        raise SystemExit(
            f"Missing {args.baseline}. Run with --write-baseline first."
        )
    expected = json.loads(args.baseline.read_text(encoding="utf-8"))
    failed = []
    for key, exp in expected.items():
        if key not in hashes:
            failed.append(f"{key}: missing in current run")
            continue
        cur = hashes[key]
        for field in ("inputs", "targets", "conditions", "go_indices"):
            if cur.get(field) != exp.get(field):
                failed.append(f"{key}.{field}: mismatch")
    for key in hashes:
        if key not in expected:
            failed.append(f"{key}: new case not in baseline")
    if failed:
        raise SystemExit("Baseline mismatch:\n" + "\n".join(failed))
    print(f"OK: {len(hashes)} cases match {args.baseline}")


if __name__ == "__main__":
    main()
