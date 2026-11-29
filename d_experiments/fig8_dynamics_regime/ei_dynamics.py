"""EI RNN step and Jacobian helpers (aligned with compare_checkpoint_dynamics)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from drnn.models.ei_rnn import ei_hidden_step


def ei_step(model: torch.nn.Module, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """One hidden update. Same step as ``EIRNN.forward``."""
    return ei_hidden_step(model, x, u)


@torch.no_grad()
def autonomous_rates(
    model: torch.nn.Module,
    x0: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Rectified rates ``(batch, n_steps, hidden)`` with ``u=0``."""
    device = x0.device
    batch, _ = x0.shape
    n_in = model.B.shape[1]
    u = torch.zeros(batch, n_in, device=device, dtype=x0.dtype)
    x = x0
    chunks: list[torch.Tensor] = []
    for _ in range(n_steps):
        x = ei_step(model, x, u)
        chunks.append(model.rectified_rate(x).unsqueeze(1))
    return torch.cat(chunks, dim=1)


def jacobian_at_state(
    model: torch.nn.Module,
    x_mean: np.ndarray,
    *,
    u_zero: bool = True,
) -> np.ndarray:
    device = next(model.parameters()).device
    n_in = model.B.shape[1]
    x0 = torch.tensor(x_mean, dtype=torch.float32, device=device).requires_grad_(True)
    u = torch.zeros(1, n_in, device=device)

    def f(inp: torch.Tensor) -> torch.Tensor:
        return ei_step(model, inp.unsqueeze(0), u if u_zero else u).squeeze(0)

    jac = torch.autograd.functional.jacobian(f, x0)
    return jac.detach().cpu().numpy()


def linear_stats(jac: np.ndarray) -> dict[str, Any]:
    eigs = np.linalg.eigvals(jac)
    sr = float(np.max(np.abs(eigs)))
    persistent = int(np.sum(eigs.real > -5))
    oscillatory = int(np.sum((eigs.real > -5) & (np.abs(eigs.imag) > 0.1)))
    order = np.argsort(-np.abs(eigs))
    top = eigs[order[:8]]
    return {
        "spectral_radius": sr,
        "n_persistent": persistent,
        "n_oscillatory": oscillatory,
        "top_eigenvalues": [
            {"real": float(z.real), "imag": float(z.imag), "abs": float(abs(z))} for z in top
        ],
    }


@torch.no_grad()
def estimate_lyapunov_exponent(
    model: torch.nn.Module,
    x0: torch.Tensor,
    *,
    n_steps: int,
    renorm: int,
    n_replicates: int,
    eps: float = 1e-4,
) -> float:
    """Benettin-style largest Lyapunov exponent (mean over replicates)."""
    device = x0.device
    n_in = model.B.shape[1]
    u = torch.zeros(1, n_in, device=device, dtype=x0.dtype)
    exps: list[float] = []
    for rep in range(n_replicates):
        torch.manual_seed(10_000 + rep)
        direction = torch.randn_like(x0)
        direction = direction / (direction.norm() + 1e-12)
        x = x0.clone()
        x_pert = x0 + eps * direction
        log_sum = 0.0
        n_renorms = 0
        for step in range(n_steps):
            x = ei_step(model, x, u)
            x_pert = ei_step(model, x_pert, u)
            if (step + 1) % renorm == 0:
                delta = x_pert - x
                dist = delta.norm().item()
                if dist < 1e-14:
                    break
                log_sum += np.log(dist / eps)
                n_renorms += 1
                direction = delta / (dist + 1e-12)
                x_pert = x + eps * direction
        if n_renorms == 0:
            exps.append(0.0)
        else:
            dt = float(getattr(model, "dt", 0.01))
            exps.append(log_sum / (n_renorms * renorm * dt))
    return float(np.mean(exps))
