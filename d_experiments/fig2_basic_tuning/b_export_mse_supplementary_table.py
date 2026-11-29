#!/usr/bin/env python3
"""Export supplementary tables for Fig. 2 panel (a) validation MSE."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np

from a_plot_mse_tuning import (
    CHECKPOINT,
    FIG_SEED,
    MODEL_SERIES,
    load_validation_readout,
    trial_mse,
)
from drnn.constants import SR_CONDITION_IDS

OUT_DIR = _SCRIPT_DIR
DR_CCW_IDS = tuple(range(7, 13))
DR_CW_IDS = tuple(range(13, 19))


def _condition_group(cid: int) -> str:
    if cid in SR_CONDITION_IDS:
        return "SR"
    if cid in DR_CCW_IDS:
        return "DR CCW"
    if cid in DR_CW_IDS:
        return "DR CW"
    raise ValueError(f"unknown condition id {cid}")


def _tex_escape(text: str) -> str:
    return text.replace("_", r"\_")


def _mean_sd(values: np.ndarray) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("empty trial MSE array")
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return float(v.mean()), sd


TABLE_DECIMALS = 2


def _fmt_pm(mean: float, sd: float, decimals: int = TABLE_DECIMALS) -> str:
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"


def main() -> None:
    seed = FIG_SEED

    readouts = {
        label: load_validation_readout(long_tag, seed)
        for long_tag, label in MODEL_SERIES
    }
    ref_preds, ref_targets, ref_conditions = readouts[MODEL_SERIES[0][1]]
    cond_ids = [int(c) for c in sorted(np.unique(ref_conditions))]
    model_labels = [label for _, label in MODEL_SERIES]

    target_var_by_cond: dict[int, float] = {}
    for cid in cond_ids:
        mask = ref_conditions == cid
        target_var_by_cond[cid] = float(np.var(ref_targets[mask]))

    per_cond_rows: list[dict[str, str | int | float]] = []
    for cid in cond_ids:
        row: dict[str, str | int | float] = {
            "condition": cid,
            "group": _condition_group(cid),
            "target_var": target_var_by_cond[cid],
        }
        for label in model_labels:
            preds, targets, conditions = readouts[label]
            mask = conditions == cid
            mean, sd = _mean_sd(trial_mse(preds[mask], targets[mask]))
            row[f"{label}_mean"] = mean
            row[f"{label}_sd"] = sd
            row[f"{label}_mean_sd"] = _fmt_pm(mean, sd)
        per_cond_rows.append(row)

    overall_rows: list[dict[str, str | float]] = []
    for label in model_labels:
        preds, targets, _ = readouts[label]
        mean, sd = _mean_sd(trial_mse(preds, targets))
        overall_rows.append(
            {
                "model": label,
                "overall_val_mse_mean": mean,
                "overall_val_mse_sd": sd,
                "overall_val_mse_mean_sd": _fmt_pm(mean, sd),
            }
        )

    stem = f"supplementary_table_mse_val_seed{seed:04d}"
    table_path = OUT_DIR / f"{stem}.csv"
    fieldnames = ["condition", "group", "target_var"]
    for label in model_labels:
        fieldnames.extend([f"{label}_mean", f"{label}_sd", f"{label}_mean_sd"])
    with table_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in per_cond_rows:
            w.writerow({k: row[k] for k in fieldnames})

    overall_path = OUT_DIR / f"{stem}_overall.csv"
    with overall_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "overall_val_mse_mean",
                "overall_val_mse_sd",
                "overall_val_mse_mean_sd",
            ],
        )
        w.writeheader()
        for row in overall_rows:
            w.writerow(
                {
                    "model": row["model"],
                    "overall_val_mse_mean": f"{row['overall_val_mse_mean']:.{TABLE_DECIMALS}f}",
                    "overall_val_mse_sd": f"{row['overall_val_mse_sd']:.{TABLE_DECIMALS}f}",
                    "overall_val_mse_mean_sd": row["overall_val_mse_mean_sd"],
                }
            )

    tex_path = OUT_DIR / f"{stem}.tex"
    col_spec = "clc" + "c" * len(model_labels)
    header_models = " & ".join(_tex_escape(l) for l in model_labels)
    tex_lines = [
        "% Per-condition validation MSE (Fig. 2a). export_mse_supplementary_table.py",
        f"% Validation split; seed: {seed}; checkpoint: {CHECKPOINT}",
        "\\begin{table}[ht]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Validation velocity MSE by condition and model (mean $\\pm$ SD across "
        "validation trials in each condition). "
        f"MSE checkpoint; seed {seed}. "
        "Overall validation MSE (all validation trials): "
        + "; ".join(
            f"{_tex_escape(r['model'])} ${r['overall_val_mse_mean_sd']}$"
            for r in overall_rows
        )
        + ".}",
        "\\label{tab:supp_mse_validation}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        f"Condition & Group & Target var. & {header_models} \\\\",
        "\\midrule",
    ]
    for row in per_cond_rows:
        mse_cells = " & ".join(row[f"{l}_mean_sd"] for l in model_labels)
        tex_lines.append(
            f"{row['condition']} & {row['group']} & {row['target_var']:.{TABLE_DECIMALS}f} & {mse_cells} \\\\"
        )
    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"Wrote {table_path}")
    print(f"Wrote {overall_path}")
    print(f"Wrote {tex_path}")
    print("\nOverall validation MSE by model (mean ± SD across validation trials):")
    for row in overall_rows:
        print(f"  {row['model']}: {row['overall_val_mse_mean_sd']}")


if __name__ == "__main__":
    main()
