"""Sussillo CTRNN model and standard-RNN training entry."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def init_hidden_baseline(model: nn.Module, baseline_x: float) -> None:
    """Scalar ``bx`` and trial ``x`` (legacy; prefer :func:`init_hidden_baseline_rates`)."""
    if baseline_x <= 0 or not hasattr(model, "bx"):
        return
    with torch.no_grad():
        model.bx.data.fill_(float(baseline_x))
    model.hidden_baseline_x = float(baseline_x)
    if "hidden_baseline_x0" in getattr(model, "_buffers", {}):
        del model._buffers["hidden_baseline_x0"]


def init_hidden_baseline_rates(
    model: nn.Module,
    target_rate: float,
    seed: int,
    *,
    rate_spread: float = 0.5,
) -> None:
    """Per-unit ``bx`` and ``x0`` so initial outputs ``r_i = tanh(x_i)`` are small and positive.

    Each unit draws ``r_i`` uniformly in ``[rate_spread * target_rate, target_rate]``, then
    sets ``x_i = atanh(r_i)`` and ``bx_i = x_i`` so rectification does not zero rates at ``t=0``.
    """
    if target_rate <= 0 or not hasattr(model, "bx"):
        return
    n = int(model.hidden_size)
    gen = torch.Generator().manual_seed(int(seed))
    r_hi = min(float(target_rate), 0.95)
    r_lo = max(r_hi * float(rate_spread), 1e-4)
    r0 = r_lo + (r_hi - r_lo) * torch.rand(n, generator=gen)
    x0 = torch.atanh(r0.clamp(max=0.99))
    device = model.bx.device
    dtype = model.bx.dtype
    x0 = x0.to(device=device, dtype=dtype)
    with torch.no_grad():
        model.bx.data.copy_(x0)
    model.register_buffer("hidden_baseline_x0", x0)
    model.hidden_baseline_x = 0.0


def init_per_unit_heterogeneity(
    model: nn.Module,
    seed: int,
    *,
    use_recurrent_noise: bool,
    alpha_jitter: float,
) -> None:
    """Seed fixed per-unit alpha multipliers and recurrent noise scales."""
    if not hasattr(model, "hidden_size"):
        return
    n = int(model.hidden_size)
    if alpha_jitter > 0:
        g_drive = torch.Generator().manual_seed(int(seed))
        g_leak = torch.Generator().manual_seed(int(seed) + 1)
        model.alpha_drive_mult.copy_(torch.exp(float(alpha_jitter) * torch.randn(n, generator=g_drive)))
        model.alpha_leak_mult.copy_(torch.exp(float(alpha_jitter) * torch.randn(n, generator=g_leak)))
    else:
        model.alpha_drive_mult.fill_(1.0)
        model.alpha_leak_mult.fill_(1.0)
    if use_recurrent_noise:
        g_noise = torch.Generator().manual_seed(int(seed) + 2)
        model.recurrent_noise_sigma.copy_(torch.abs(torch.randn(n, generator=g_noise)))
    else:
        model.recurrent_noise_sigma.fill_(1.0)


class SussilloRNN(nn.Module):
    """CTRNN with rectified tanh activation — standard (non-Dale) recurrent network."""

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        dt=0.01,
        tau=0.05,
        tau_leak: float | None = None,
        g=1.5,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.dt = dt
        self.tau = tau
        self.tau_leak = tau if tau_leak is None else float(tau_leak)
        if self.tau <= 0 or self.tau_leak <= 0:
            raise ValueError(f"tau and tau_leak must be > 0; got tau={tau}, tau_leak={self.tau_leak}")

        scale = g / np.sqrt(hidden_size)
        self._init_recurrent(hidden_size, scale)
        self._init_input(hidden_size, input_size)
        self.bx = nn.Parameter(torch.zeros(hidden_size))
        self.W = nn.Parameter(torch.zeros(output_size, hidden_size) * (1.0 / np.sqrt(hidden_size)))
        self.bz = nn.Parameter(torch.zeros(output_size))
        self.recurrent_noise_level = 0.0
        self.register_buffer("recurrent_noise_sigma", torch.ones(hidden_size))
        self.register_buffer("alpha_drive_mult", torch.ones(hidden_size))
        self.register_buffer("alpha_leak_mult", torch.ones(hidden_size))
        self.hidden_baseline_x = 0.0

    def initial_hidden_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        x0 = getattr(self, "hidden_baseline_x0", None)
        if x0 is not None:
            return x0.unsqueeze(0).expand(batch_size, -1).to(device)
        baseline = float(getattr(self, "hidden_baseline_x", 0.0))
        if baseline > 0:
            return torch.full((batch_size, self.hidden_size), baseline, device=device)
        return torch.randn(batch_size, self.hidden_size, device=device) * 0.1

    def _init_recurrent(self, hidden_size: int, scale: float) -> None:
        self.J = nn.Parameter(torch.randn(hidden_size, hidden_size) * scale)

    def _init_input(self, hidden_size: int, input_size: int) -> None:
        self.B = nn.Parameter(torch.randn(hidden_size, input_size) * (1.0 / np.sqrt(input_size)))

    @property
    def effective_J(self) -> torch.Tensor:
        return self.J

    @property
    def alpha_drive(self) -> float:
        """Integration rate for recurrent / external drive (1/tau)."""
        return self.dt / self.tau

    @property
    def alpha_leak(self) -> float:
        """Integration rate for the leak toward zero (-x/tau_leak)."""
        return self.dt / self.tau_leak

    @property
    def alpha(self) -> float:
        """Backward-compatible alias for ``alpha_drive``."""
        return self.alpha_drive

    def rectified_rate(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x < 0, torch.zeros_like(x), torch.tanh(x))

    def task_readout(self, r: torch.Tensor) -> torch.Tensor:
        """Task output ``z``; Dale models read out excitatory hidden units only."""
        pop = getattr(self, "unit_population", None)
        if pop is not None:
            exc = pop > 0
            return torch.mm(r[:, exc], self.W[:, exc].t()) + self.bz
        if hasattr(self, "neuron_sign"):
            exc = self.neuron_sign > 0
            return torch.mm(r[:, exc], self.W[:, exc].t()) + self.bz
        return torch.mm(r, self.W.t()) + self.bz

    def _inject_recurrent_noise(self, drive: torch.Tensor) -> torch.Tensor:
        level = float(getattr(self, "recurrent_noise_level", 0.0))
        if level <= 0.0 or not self.training:
            return drive
        if not hasattr(self, "recurrent_noise_sigma"):
            return drive
        return drive + level * self.recurrent_noise_sigma * torch.randn_like(drive)

    def integrate_hidden(self, x: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
        """One leaky-integrator step with optional decoupled leak vs drive time constants."""
        drive = self._inject_recurrent_noise(drive)
        alpha_leak = self.alpha_leak * self.alpha_leak_mult
        alpha_drive = self.alpha_drive * self.alpha_drive_mult
        return x + alpha_leak * (-x) + alpha_drive * drive

    def forward(self, inputs, initial_state=None):
        batch_size, seq_len, _ = inputs.size()

        if initial_state is None:
            x = self.initial_hidden_state(batch_size, inputs.device)
        else:
            x = initial_state

        z_history, r_history, x_history = [], [], []
        j = self.effective_J

        for t in range(seq_len):
            u_t = inputs[:, t, :]
            r_prev = self.rectified_rate(x)
            recurrent = torch.mm(r_prev, j.t())
            external = torch.mm(u_t, self.B.t())
            x = self.integrate_hidden(x, recurrent + external + self.bx)
            r_new = self.rectified_rate(x)
            z = self.task_readout(r_new)
            z_history.append(z.unsqueeze(1))
            r_history.append(r_new.unsqueeze(1))
            x_history.append(x.unsqueeze(1))

        return (
            torch.cat(z_history, dim=1),
            torch.cat(r_history, dim=1),
            torch.cat(x_history, dim=1),
        )

    def count_persistent_modes(
        self,
        x_state_sum: torch.Tensor,
        x_state_count: int,
    ) -> int:
        """Count Jacobian eigenmodes with Re(λ) > -5 at the mean hidden state."""
        device = x_state_sum.device
        mean_x = x_state_sum / max(x_state_count, 1)
        d_act_val = torch.where(mean_x < 0, torch.zeros_like(mean_x), 1.0 - torch.tanh(mean_x) ** 2)
        jacobian = -torch.eye(self.hidden_size, device=device) / self.tau_leak + (
            self.effective_J * d_act_val.unsqueeze(0)
        ) / self.tau
        eigs = torch.linalg.eigvals(jacobian.detach().float().cpu())
        return int(torch.sum(eigs.real > -5.0).item())


StandardRNN = SussilloRNN


def train_standard_rnn(
    dataset,
    train_idx,
    val_idx,
    device,
    config,
    batch_size=None,
):
    """Train a standard (non-Dale) RNN."""
    from .sussillo_trainer import SussilloTrainConfig, to_sussillo_config, train_sussillo_rnn

    return train_sussillo_rnn(
        dataset,
        train_idx,
        val_idx,
        device,
        to_sussillo_config(config),
        batch_size=batch_size,
    )


__all__ = [
    "SussilloRNN",
    "StandardRNN",
    "init_hidden_baseline",
    "init_hidden_baseline_rates",
    "init_per_unit_heterogeneity",
    "train_standard_rnn",
]
