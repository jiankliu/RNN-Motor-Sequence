"""Core condition × E rate matrices and modulation analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from drnn.data.dataloader import CONDITION_DF

from common import (
    ConditionSet,
    PerturbTarget,
    PrefFit,
    ReadoutKind,
    TAU_INTERCEPT,
    TAU_SLOPE,
    condition_ids_for,
    readout_window_s,
)
from empirical_prefs import preferred_directions
from perturbation import bx_bump
from readout import hidden_midpoint_state, scalar_readout
from regression import classify_modulation, pooled_ols


def angles_for_conditions(condition_ids: tuple[int, ...]) -> np.ndarray:
    angles = []
    for cid in condition_ids:
        theta1 = int(CONDITION_DF.at[int(cid), "theta1"])
        angles.append(np.deg2rad(theta1))
    return np.asarray(angles, dtype=np.float64)


@torch.no_grad()
def condition_rate_matrix(
    model: torch.nn.Module,
    dataset,
    condition_ids: tuple[int, ...],
    readout: ReadoutKind,
    device: torch.device,
) -> tuple[np.ndarray, list[int]]:
    """Return ``(n_cond, n_E)`` mean rates and trial counts per condition."""
    exc = model.e_mask.detach().cpu().numpy()
    n_e = int(exc.sum())
    n_cond = len(condition_ids)
    r_mat = np.zeros((n_cond, n_e), dtype=np.float64)
    counts: list[int] = []

    conditions = np.asarray(dataset.conditions, dtype=np.int32)
    for j, cid in enumerate(condition_ids):
        trial_idx = np.flatnonzero(conditions == int(cid))
        counts.append(int(trial_idx.size))
        if trial_idx.size == 0:
            r_mat[j] = np.nan
            continue
        acc = np.zeros(n_e, dtype=np.float64)
        for ti in trial_idx:
            sample = dataset[int(ti)]
            inp = sample["input"].unsqueeze(0).to(device)
            go = int(sample["go_index"])
            _, r_hist, _ = model(inp)
            r_e = r_hist[0, :, exc].detach().cpu().numpy()
            acc += scalar_readout(r_e, go, readout)
        r_mat[j] = acc / trial_idx.size
    return r_mat, counts


@torch.no_grad()
def reference_hidden_state(
    model: torch.nn.Module,
    dataset,
    condition_id: int,
    readout: ReadoutKind,
    device: torch.device,
) -> np.ndarray:
    conditions = np.asarray(dataset.conditions, dtype=np.int32)
    trial_idx = np.flatnonzero(conditions == int(condition_id))
    if trial_idx.size == 0:
        raise ValueError(f"No trials for condition {condition_id}")
    ti = int(trial_idx[0])
    sample = dataset[int(ti)]
    inp = sample["input"].unsqueeze(0).to(device)
    go = int(sample["go_index"])
    return hidden_midpoint_state(model, inp, go, readout)


def run_modulation_analysis(
    model: torch.nn.Module,
    dataset,
    *,
    condition_set: ConditionSet,
    readout: ReadoutKind,
    target: PerturbTarget,
    delta: float,
    pref_fit: PrefFit,
    device: torch.device,
) -> dict[str, Any]:
    condition_ids = condition_ids_for(condition_set)
    angles = angles_for_conditions(condition_ids)

    r_base, counts = condition_rate_matrix(model, dataset, condition_ids, readout, device)
    prefs = preferred_directions(r_base, angles, method=pref_fit)

    with bx_bump(model, target, delta):
        r_mod, counts_mod = condition_rate_matrix(
            model, dataset, condition_ids, readout, device
        )

    ols = pooled_ols(r_base, r_mod, min_base=0.0)
    mod_class = classify_modulation(
        ols["slope"],
        ols["intercept"],
        tau_s=TAU_SLOPE,
        tau_i=TAU_INTERCEPT,
    )

    ref_j = int(np.nanargmax(np.nanmean(r_base, axis=1)))
    ref_cid = int(condition_ids[ref_j])
    x_ref = reference_hidden_state(model, dataset, ref_cid, readout, device)

    theta1_deg = [int(CONDITION_DF.at[cid, "theta1"]) for cid in condition_ids]

    return {
        "condition_set": condition_set,
        "condition_ids": list(condition_ids),
        "theta1_deg": theta1_deg,
        "n_trials_per_condition": counts,
        "readout": readout,
        "readout_window_s": list(readout_window_s(readout)),
        "perturbation_target": target,
        "perturbation_delta_bx": float(delta),
        "pref_fit": pref_fit,
        "regression_tolerances": {"tau_slope": TAU_SLOPE, "tau_intercept": TAU_INTERCEPT},
        "R_base_shape": list(r_base.shape),
        "R_mod_shape": list(r_mod.shape),
        "ols_pooled": ols,
        "modulation_class": mod_class,
        "reference_condition_id": ref_cid,
        "theta_pref_summary": {
            "n_finite": int(np.isfinite(prefs["theta_pref_rad"]).sum()),
            "method": pref_fit,
        },
        "arrays": {
            "R_base": r_base,
            "R_mod": r_mod,
            "angles_rad": angles,
            "theta_pref_rad": prefs["theta_pref_rad"],
            "x_reference": x_ref,
        },
    }
