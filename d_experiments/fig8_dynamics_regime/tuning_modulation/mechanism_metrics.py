"""Stimulus gain, decomposition contributions, and verdict logic."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import torch

from common import ConditionSet, PerturbTarget, ReadoutKind, condition_ids_for
from mechanism_forward import (
    DriveTrajectories,
    HybridMode,
    RateClamp,
    batched_gain_readouts,
    exec_readout_from_traj,
    rollout_record_drives,
)

ReadoutKindLit = Literal["exec", "prep", "peak"]

DEFAULT_EPS = 0.02
PRIMARY_FRAC = 0.70
SECONDARY_FRAC = 0.30
COSINE_THRESH = 0.7

HYBRID_MODES_GAIN = (
    HybridMode.FULL_BASE,
    HybridMode.FULL_MOD,
    HybridMode.DIV_ONLY,
    HybridMode.SUB_ONLY,
    HybridMode.E_ONLY,
    HybridMode.COMB_DIV_SUB,
)


@torch.no_grad()
def estimate_G_vector(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    go_index: int,
    *,
    mode: HybridMode,
    traj_base: DriveTrajectories,
    traj_mod: DriveTrajectories,
    bx_mode_for_full: Literal["base", "mod"],
    target: PerturbTarget,
    delta: float,
    eps: float = DEFAULT_EPS,
    readout: ReadoutKindLit = "exec",
) -> np.ndarray:
    """Finite-difference stimulus gain per E unit for one trial."""
    amp_hi = 1.0 + eps
    if mode == HybridMode.FULL_BASE:
        r_lo = exec_readout_from_traj(model, traj_base, go_index, readout).numpy()
        r_hi = hybrid_rollout_readout(
            model,
            inputs,
            mode=HybridMode.FULL_BASE,
            traj_base=traj_base,
            traj_mod=traj_mod,
            amp=amp_hi,
            go_index=go_index,
            readout=readout,
        ).numpy()
    elif mode == HybridMode.FULL_MOD:
        r_lo = exec_readout_from_traj(model, traj_mod, go_index, readout).numpy()
        r_hi = hybrid_rollout_readout(
            model,
            inputs,
            mode=HybridMode.FULL_MOD,
            traj_base=traj_base,
            traj_mod=traj_mod,
            amp=amp_hi,
            go_index=go_index,
            readout=readout,
        ).numpy()
    else:
        r_lo = hybrid_rollout_readout(
            model,
            inputs,
            mode=mode,
            traj_base=traj_base,
            traj_mod=traj_mod,
            amp=1.0,
            go_index=go_index,
            readout=readout,
        ).numpy()
        r_hi = hybrid_rollout_readout(
            model,
            inputs,
            mode=mode,
            traj_base=traj_base,
            traj_mod=traj_mod,
            amp=amp_hi,
            go_index=go_index,
            readout=readout,
        ).numpy()
    return (r_hi - r_lo) / eps


def _pooled_norm(v: np.ndarray) -> float:
    x = v[np.isfinite(v)]
    if x.size == 0:
        return float("nan")
    return float(np.linalg.norm(x))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    aa, bb = a[m], b[m]
    na, nb = np.linalg.norm(aa), np.linalg.norm(bb)
    if na < 1e-14 or nb < 1e-14:
        return float("nan")
    return float(np.dot(aa, bb) / (na * nb))


def classify_verdict(
    delta_g_full: np.ndarray,
    c_div: np.ndarray,
    c_sub: np.ndarray,
    c_erec: np.ndarray,
    i_int: np.ndarray,
    *,
    div_only_delta_g: np.ndarray | None = None,
) -> dict[str, Any]:
    dg = _pooled_norm(delta_g_full)
    nd = _pooled_norm(c_div)
    ns = _pooled_norm(c_sub)
    ni = _pooled_norm(i_int)
    ner = _pooled_norm(c_erec)
    rec_pool = _pooled_norm(i_int + c_erec)

    def frac(x: float) -> float:
        if not math.isfinite(dg) or dg < 1e-14:
            return float("nan")
        return x / dg

    cos_div = (
        _cosine(delta_g_full, div_only_delta_g)
        if div_only_delta_g is not None
        else float("nan")
    )

    verdict = "mixed_not_identifiable"
    if math.isfinite(dg) and dg >= 1e-14:
        if (
            frac(nd) >= PRIMARY_FRAC
            and frac(ns) < SECONDARY_FRAC
            and frac(ni) < SECONDARY_FRAC
            and (not math.isfinite(cos_div) or cos_div >= COSINE_THRESH)
        ):
            verdict = "primarily_H_div"
        elif frac(ns) >= PRIMARY_FRAC and frac(nd) < SECONDARY_FRAC and frac(ni) < SECONDARY_FRAC:
            verdict = "primarily_H_sub"
        elif frac(rec_pool) >= PRIMARY_FRAC:
            verdict = "primarily_H_rec"
        elif frac(nd) >= SECONDARY_FRAC and frac(ns) >= SECONDARY_FRAC:
            verdict = "mixed_H_div_H_sub"

    return {
        "verdict": verdict,
        "norm_delta_g_full": dg,
        "frac_C_div": frac(nd),
        "frac_C_sub": frac(ns),
        "frac_C_erec": frac(ner),
        "frac_I_int": frac(ni),
        "frac_rec_pool": frac(rec_pool),
        "cosine_delta_g_div_only": cos_div,
        "thresholds": {
            "primary_frac": PRIMARY_FRAC,
            "secondary_frac": SECONDARY_FRAC,
            "cosine_thresh": COSINE_THRESH,
        },
    }


@torch.no_grad()
def condition_trajectories(
    model: torch.nn.Module,
    dataset,
    condition_id: int,
    *,
    target: PerturbTarget,
    delta: float,
    device: torch.device,
    readout: ReadoutKindLit = "exec",
    max_trials: int | None = None,
) -> tuple[DriveTrajectories, DriveTrajectories]:
    conditions = np.asarray(dataset.conditions, dtype=np.int32)
    trial_idx = np.flatnonzero(conditions == int(condition_id))
    if trial_idx.size == 0:
        raise ValueError(f"No trials for condition {condition_id}")
    if max_trials is not None:
        trial_idx = trial_idx[: max_trials]

    base_list: list[DriveTrajectories] = []
    mod_list: list[DriveTrajectories] = []
    for ti in trial_idx:
        sample = dataset[int(ti)]
        inp = sample["input"].unsqueeze(0).to(device)
        go = int(sample["go_index"])
        base_list.append(
            rollout_record_drives(
                model,
                inp,
                bx_mode="base",
                target=target,
                delta=delta,
                amp=1.0,
                go_index=go,
                readout=readout,
            )
        )
        mod_list.append(
            rollout_record_drives(
                model,
                inp,
                bx_mode="mod",
                target=target,
                delta=delta,
                amp=1.0,
                go_index=go,
                readout=readout,
            )
        )
    return average_trajectories(base_list), average_trajectories(mod_list)


@torch.no_grad()
def run_mechanism_decomposition(
    model: torch.nn.Module,
    dataset,
    *,
    condition_set: ConditionSet,
    target: PerturbTarget,
    delta: float,
    device: torch.device,
    readout: ReadoutKind = "exec",
    eps: float = DEFAULT_EPS,
    max_trials_per_condition: int | None = None,
) -> dict[str, Any]:
    """Per-condition mean G and decomposition vectors over E units."""
    cids = condition_ids_for(condition_set)
    n_e = int(model.e_mask.sum().item())

    G_base = np.full((len(cids), n_e), np.nan)
    G_mod = np.full((len(cids), n_e), np.nan)
    R_base = np.full((len(cids), n_e), np.nan)
    R_mod = np.full((len(cids), n_e), np.nan)
    G_hybrid: dict[str, np.ndarray] = {m.value: np.full((len(cids), n_e), np.nan) for m in HYBRID_MODES_GAIN}

    phi_prime_base: list[float] = []
    phi_prime_mod: list[float] = []

    for j, cid in enumerate(cids):
        conditions = np.asarray(dataset.conditions, dtype=np.int32)
        trial_idx = np.flatnonzero(conditions == int(cid))
        if max_trials_per_condition is not None:
            trial_idx = trial_idx[: max_trials_per_condition]

        exc = model.e_mask.detach().cpu().numpy()
        acc_base = np.zeros(n_e)
        acc_mod = np.zeros(n_e)
        acc_h: dict[str, np.ndarray] = {k: np.zeros(n_e) for k in G_hybrid}
        acc_r_base = np.zeros(n_e)
        acc_r_mod = np.zeros(n_e)
        n = 0
        phi_b_acc: float | None = None
        phi_m_acc: float | None = None

        for ti in trial_idx:
            sample = dataset[int(ti)]
            inp = sample["input"].unsqueeze(0).to(device)
            go = int(sample["go_index"])
            tb = rollout_record_drives(
                model, inp, bx_mode="base", target=target, delta=delta, go_index=go, readout=readout
            )
            tm = rollout_record_drives(
                model, inp, bx_mode="mod", target=target, delta=delta, go_index=go, readout=readout
            )
            if phi_b_acc is None:
                from readout import window_bins

                t0, t1 = window_bins(go, tb.r.shape[0], readout)
                xb = tb.x[t0:t1][:, exc].mean(axis=0)
                xm = tm.x[t0:t1][:, exc].mean(axis=0)
                phi_b = np.where(xb >= 0, 1.0 - np.tanh(xb) ** 2, 0.0)
                phi_m = np.where(xm >= 0, 1.0 - np.tanh(xm) ** 2, 0.0)
                phi_b_acc = float(np.mean(phi_b))
                phi_m_acc = float(np.mean(phi_m))
            acc_r_base += exec_readout_from_traj(model, tb, go, readout).numpy()
            acc_r_mod += exec_readout_from_traj(model, tm, go, readout).numpy()
            gains = batched_gain_readouts(
                model,
                inp,
                traj_base=tb,
                traj_mod=tm,
                go_index=go,
                readout=readout,
                eps=eps,
            )
            acc_base += (gains[HybridMode.FULL_BASE.value][1] - gains[HybridMode.FULL_BASE.value][0]) / eps
            acc_mod += (gains[HybridMode.FULL_MOD.value][1] - gains[HybridMode.FULL_MOD.value][0]) / eps
            for mode in HYBRID_MODES_GAIN:
                if mode in (HybridMode.FULL_BASE, HybridMode.FULL_MOD):
                    continue
                lo, hi = gains[mode.value]
                acc_h[mode.value] += (hi - lo) / eps
            n += 1

        if n == 0:
            continue
        G_base[j] = acc_base / n
        G_mod[j] = acc_mod / n
        R_base[j] = acc_r_base / n
        R_mod[j] = acc_r_mod / n
        if phi_b_acc is not None and phi_m_acc is not None:
            phi_prime_base.append(phi_b_acc)
            phi_prime_mod.append(phi_m_acc)
        for k in acc_h:
            G_hybrid[k][j] = acc_h[k] / n

    delta_g = G_mod - G_base
    c_div = G_hybrid[HybridMode.DIV_ONLY.value] - G_base
    c_sub = G_hybrid[HybridMode.SUB_ONLY.value] - G_base
    c_erec = G_hybrid[HybridMode.E_ONLY.value] - G_base
    c_comb = G_hybrid[HybridMode.COMB_DIV_SUB.value] - G_base
    i_int = delta_g - (c_div + c_sub + c_erec)
    div_only_dg = G_hybrid[HybridMode.DIV_ONLY.value] - G_base

    pooled = {
        "delta_g_full": float(np.nanmean(delta_g)),
        "delta_r": float(np.nanmean(R_mod - R_base)),
    }
    verdict = classify_verdict(
        delta_g.reshape(-1),
        c_div.reshape(-1),
        c_sub.reshape(-1),
        c_erec.reshape(-1),
        i_int.reshape(-1),
        div_only_delta_g=div_only_dg.reshape(-1),
    )

    interaction_nonadditive = float(
        np.nanmean(
            np.abs(
                c_comb - (c_div + c_sub),
            )
        )
    )

    clamp_metrics = _rate_clamp_gain_fraction(
        model,
        dataset,
        cids=cids,
        target=target,
        delta=delta,
        device=device,
        readout=readout,
        eps=eps,
        delta_g=delta_g,
        max_trials_per_condition=3,
    )

    return {
        "condition_ids": list(cids),
        "target": target,
        "delta_bx": float(delta),
        "eps_stimulus": eps,
        "stimulus_scale_note": "prep window if exec task input norm < 1e-8",
        "G_base": G_base,
        "G_mod": G_mod,
        "delta_G": delta_g,
        "R_base": R_base,
        "R_mod": R_mod,
        "C_div": c_div,
        "C_sub": c_sub,
        "C_erec": c_erec,
        "C_comb_div_sub": c_comb,
        "I_int": i_int,
        "G_hybrid": G_hybrid,
        "phi_prime_exec_mean_base": phi_prime_base,
        "phi_prime_exec_mean_mod": phi_prime_mod,
        "pooled_summary": pooled,
        "interaction_abs_comb_minus_sum": interaction_nonadditive,
        "clamp_metrics": clamp_metrics,
        "verdict": verdict,
    }


@torch.no_grad()
def _rate_clamp_gain_fraction(
    model: torch.nn.Module,
    dataset,
    *,
    cids: tuple[int, ...] | list[int],
    target: PerturbTarget,
    delta: float,
    device: torch.device,
    readout: ReadoutKindLit,
    eps: float,
    delta_g: np.ndarray,
    max_trials_per_condition: int,
) -> dict[str, float]:
    """Fraction of ‖ΔG‖ removed when mod I rates are clamped to baseline (sampled trials)."""
    clamp = RateClamp(
        som_from_base=(target == "som"),
        pv_from_base=(target == "pv"),
    )
    conditions = np.asarray(dataset.conditions, dtype=np.int32)
    n_e = int(model.e_mask.sum().item())
    dg_clamp_rows: list[np.ndarray] = []
    for cid in cids:
        trial_idx = np.flatnonzero(conditions == int(cid))[:max_trials_per_condition]
        for ti in trial_idx:
            sample = dataset[int(ti)]
            inp = sample["input"].unsqueeze(0).to(device)
            go = int(sample["go_index"])
            tb = rollout_record_drives(
                model, inp, bx_mode="base", target=target, delta=delta, go_index=go, readout=readout
            )
            tm_c = rollout_record_drives(
                model,
                inp,
                bx_mode="mod",
                target=target,
                delta=delta,
                go_index=go,
                readout=readout,
                rate_clamp=clamp,
                base_traj=tb,
            )
            gains = batched_gain_readouts(
                model, inp, traj_base=tb, traj_mod=tm_c, go_index=go, readout=readout, eps=eps
            )
            lo, hi = gains[HybridMode.FULL_MOD.value]
            g_mod_c = (hi - lo) / eps
            lo_b, hi_b = gains[HybridMode.FULL_BASE.value]
            g_base = (hi_b - lo_b) / eps
            dg_clamp_rows.append(g_mod_c - g_base)
    if not dg_clamp_rows:
        return {"frac_delta_g_remaining_after_clamp": float("nan"), "n_samples": 0}
    dg_c = np.mean(np.stack(dg_clamp_rows, axis=0), axis=0)
    dg_cond = np.nanmean(delta_g, axis=0)
    m = np.isfinite(dg_c) & np.isfinite(dg_cond)
    n_full = float(np.linalg.norm(dg_cond[m]))
    n_clamp = float(np.linalg.norm(dg_c[m]))
    frac_rem = float(n_clamp / n_full) if n_full > 1e-14 else float("nan")
    return {
        "frac_delta_g_remaining_after_clamp": frac_rem,
        "n_samples": len(dg_clamp_rows),
    }


def local_stimulus_gain_check(
    model: torch.nn.Module,
    x_mean: np.ndarray,
    *,
    eps: float = 1e-3,
) -> dict[str, float]:
    """One-step proxy: d r_E / d (task input scale) at fixed x (diagnostic)."""
    import sys
    from pathlib import Path

    fig8 = Path(__file__).resolve().parent.parent
    if str(fig8) not in sys.path:
        sys.path.insert(0, str(fig8))
    from ei_dynamics import ei_step
    from isn_analysis import rate_gain_dx

    device = next(model.parameters()).device
    x0 = torch.tensor(x_mean, dtype=torch.float32, device=device, requires_grad=True)
    n_in = model.B.shape[1]
    u = torch.zeros(n_in, device=device, requires_grad=True)
    exc = model.e_mask

    def r_e_sum(u_in: torch.Tensor) -> torch.Tensor:
        x1 = ei_step(model, x0.detach(), u_in.unsqueeze(0)).squeeze(0)
        r = model.rectified_rate(x1.unsqueeze(0)).squeeze(0)
        return r[exc].sum()

    try:
        grad = torch.autograd.functional.jacobian(r_e_sum, u).detach().cpu().numpy()
        gain_proxy = float(np.linalg.norm(grad))
    except RuntimeError:
        gain_proxy = float("nan")
    b_e = rate_gain_dx(model, x0.detach()).squeeze(0)[exc].mean().item()
    return {"one_step_drE_du_norm": gain_proxy, "mean_phi_prime_E": float(b_e)}
