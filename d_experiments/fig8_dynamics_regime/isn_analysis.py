"""ISN vs non-ISN checks at a hidden-state operating point (Tsodyks-style paradoxical test)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ei_dynamics import ei_step


def rate_gain_dx(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Diagonal gain dr/dx for rectified tanh (zero if x < 0)."""
    return torch.where(x < 0, torch.zeros_like(x), 1.0 - torch.tanh(x) ** 2)


@torch.no_grad()
def _steady_state(
    model: torch.nn.Module,
    x0: torch.Tensor,
    u: torch.Tensor,
    *,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x0.clone()
    for _ in range(steps):
        x = ei_step(model, x, u)
    return x, model.rectified_rate(x)


@torch.no_grad()
def paradoxical_pv_response(
    model: torch.nn.Module,
    x0: torch.Tensor,
    *,
    u: torch.Tensor | None = None,
    pv_bx_delta: float = 0.1,
    steady_steps: int = 1500,
) -> dict[str, Any]:
    """Clamp task input; bump ``bx`` on PV only; ISN if mean PV rate falls (Tsodyks paradox)."""
    device = x0.device
    if u is None:
        u = torch.zeros(x0.shape[0], model.B.shape[1], device=device, dtype=x0.dtype)
    pv_mask = model.pv_mask
    if not bool(pv_mask.any()):
        return {
            "applicable": False,
            "reason": "no_pv_units",
        }

    bx_pv = model.bx[pv_mask].clone()
    try:
        _, r_base = _steady_state(model, x0, u, steps=steady_steps)
        r_pv_base = float(r_base[:, pv_mask].mean().item())

        model.bx.data[pv_mask] = bx_pv + float(pv_bx_delta)
        _, r_pert = _steady_state(model, x0, u, steps=steady_steps)
        r_pv_pert = float(r_pert[:, pv_mask].mean().item())
    finally:
        model.bx.data[pv_mask] = bx_pv

    delta_r = r_pv_pert - r_pv_base
    paradoxical = delta_r < 0.0
    return {
        "applicable": True,
        "pv_bx_delta": float(pv_bx_delta),
        "steady_steps": int(steady_steps),
        "r_pv_baseline": r_pv_base,
        "r_pv_after_pv_drive_bump": r_pv_pert,
        "delta_r_pv": float(delta_r),
        "paradoxical_pv": bool(paradoxical),
    }


def w_ee_gain_inequality(
    model: torch.nn.Module,
    x_operating: np.ndarray,
) -> dict[str, Any]:
    """Population mean E→E weight vs 1/b_E (Methods-style ISN gain condition)."""
    device = next(model.parameters()).device
    x = torch.tensor(x_operating, dtype=torch.float32, device=device).unsqueeze(0)
    exc = model.e_mask.detach().cpu().numpy()
    j = model.effective_J.detach().cpu().numpy()
    b = rate_gain_dx(model, x).squeeze(0).detach().cpu().numpy()

    j_ee = j[np.ix_(exc, exc)]
    w_ee_mean = float(np.mean(np.abs(j_ee)))
    b_e_mean = float(np.mean(b[exc]))
    inv_b_e = float(1.0 / (b_e_mean + 1e-12))
    w_ee_gt_inv_b_e = w_ee_mean > inv_b_e
    return {
        "w_ee_mean_abs": w_ee_mean,
        "b_e_mean_dr_dx": b_e_mean,
        "inv_b_e_mean": inv_b_e,
        "w_ee_gt_inv_b_e": bool(w_ee_gt_inv_b_e),
        "w_ee_times_b_e": float(w_ee_mean * b_e_mean),
    }


def continuous_linearization_spectrum(
    model: torch.nn.Module,
    x_operating: np.ndarray,
) -> dict[str, Any]:
    """Continuous-time proxy J ≈ −I/τ_leak + (W diag(b))/τ (ignores divisive PV cross-terms)."""
    device = next(model.parameters()).device
    x = torch.tensor(x_operating, dtype=torch.float32, device=device)
    h = model.hidden_size
    b = rate_gain_dx(model, x).detach().cpu().numpy()
    w = model.effective_J.detach().cpu().numpy()
    tau = float(model.tau)
    tau_leak = float(model.tau_leak)
    jac = (-np.eye(h) / tau_leak) + (w * b[np.newaxis, :]) / tau
    eigs = np.linalg.eigvals(jac)
    order = np.argsort(-np.real(eigs))
    top = eigs[order[:6]]
    n_unstable = int(np.sum(eigs.real > 0))
    return {
        "note": "linear_rate_proxy; PV divisive coupling omitted",
        "n_unstable_re": n_unstable,
        "top_eigenvalues": [
            {"real": float(z.real), "imag": float(z.imag)} for z in top
        ],
    }


def classify_isn(
    paradox: dict[str, Any],
    gain: dict[str, Any],
    *,
    paradoxical_margin: float = 1e-4,
) -> dict[str, Any]:
    if not paradox.get("applicable", False):
        label = "n/a"
        reason = paradox.get("reason", "not_applicable")
    elif paradox["paradoxical_pv"]:
        label = "ISN"
        reason = "paradoxical_pv_response"
    elif paradox["delta_r_pv"] > paradoxical_margin:
        label = "non-ISN"
        reason = "pv_rate_increases_with_direct_pv_drive"
    else:
        label = "ambiguous"
        reason = "small_paradoxical_response"

    return {
        "label": label,
        "reason": reason,
        "paradoxical_pv": paradox.get("paradoxical_pv"),
        "w_ee_gt_inv_b_e": gain.get("w_ee_gt_inv_b_e"),
        "gain_consistent_with_isn": bool(
            gain.get("w_ee_gt_inv_b_e") and paradox.get("paradoxical_pv")
        ),
    }


def assess_isn(
    model: torch.nn.Module,
    x_operating: np.ndarray,
    *,
    pv_bx_delta: float = 0.1,
    steady_steps: int = 1500,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    x0 = torch.tensor(x_operating, dtype=torch.float32, device=device).unsqueeze(0)
    paradox = paradoxical_pv_response(
        model,
        x0,
        pv_bx_delta=pv_bx_delta,
        steady_steps=steady_steps,
    )
    gain = w_ee_gain_inequality(model, x_operating)
    lin = continuous_linearization_spectrum(model, x_operating)
    classification = classify_isn(paradox, gain)
    return {
        "classification": classification,
        "paradoxical_test": paradox,
        "gain_inequality": gain,
        "continuous_linearization": lin,
        "operating_point": "mean_hidden_5_10s_post_go_u0",
    }
