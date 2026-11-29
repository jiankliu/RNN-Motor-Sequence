"""Task MSE or soft-DTW plus Sussillo-style L2, firing-rate, and Jacobian regularizers."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

TaskLossName = Literal["mse", "move_mse", "soft_dtw", "null_readout"]


def soft_dtw_batch(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 1.0,
    band: int | None = 20,
    subsample: int = 1,
    go_indices: torch.Tensor | None = None,
    move_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched soft-DTW for (B, T, C). Returns mean loss and per-trial loss."""
    if outputs.shape != targets.shape:
        raise ValueError(
            f"soft_dtw_batch expects matching shapes, got {outputs.shape} vs {targets.shape}"
        )
    if subsample < 1:
        raise ValueError(f"subsample must be >= 1; got {subsample}")
    if move_only:
        if go_indices is None:
            raise ValueError("move_only soft-DTW requires go_indices")
        start = int(go_indices.max().item())
        outputs = outputs[:, start:, :]
        targets = targets[:, start:, :]
    if subsample > 1:
        outputs = outputs[:, ::subsample, :]
        targets = targets[:, ::subsample, :]

    batch_size, t_len, _ = outputs.shape
    if batch_size == 0 or t_len == 0:
        zero = outputs.new_zeros(())
        return zero, zero.reshape(0)

    diff = outputs.unsqueeze(2) - targets.unsqueeze(1)
    dist = (diff ** 2).sum(dim=-1)
    inf = 1e10
    r = torch.full(
        (batch_size, t_len + 2, t_len + 2),
        inf,
        device=outputs.device,
        dtype=outputs.dtype,
    )
    r[:, 0, 0] = 0.0
    for i in range(1, t_len + 1):
        if band is None:
            j_lo, j_hi = 1, t_len
        else:
            j_lo = max(1, i - band)
            j_hi = min(t_len, i + band)
        for j in range(j_lo, j_hi + 1):
            r0 = -r[:, i - 1, j - 1] / gamma
            r1 = -r[:, i - 1, j] / gamma
            r2 = -r[:, i, j - 1] / gamma
            rmax = torch.maximum(torch.maximum(r0, r1), r2)
            rsum = torch.exp(r0 - rmax) + torch.exp(r1 - rmax) + torch.exp(r2 - rmax)
            softmin = -gamma * (torch.log(rsum) + rmax)
            r[:, i, j] = dist[:, i - 1, j - 1] + softmin
    per_trial = r[:, t_len, t_len] / t_len
    return per_trial.mean(), per_trial


def soft_dtw_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Differentiable soft-DTW between (T, C) trajectories; returns cost / T."""
    mean, _ = soft_dtw_batch(x.unsqueeze(0), y.unsqueeze(0), gamma=gamma)
    return mean


def l2_input_output_weights(model: nn.Module) -> torch.Tensor:
    """R_L2: mean squared input/output weights B and W (or dual-path readout)."""
    b = model.B.reshape(-1)
    if hasattr(model, "W"):
        w = model.W.reshape(-1)
    elif hasattr(model, "W_add"):
        parts = [model.W_add.reshape(-1)]
        if hasattr(model, "W_k") and model.W_k.numel() > 0:
            parts.append(model.W_k.reshape(-1))
        w = torch.cat(parts)
    else:
        raise AttributeError("Model has no readout weights for L2 regularization")
    return torch.cat((b, w)).pow(2).mean()


def firing_rate_penalty(rates: torch.Tensor) -> torch.Tensor:
    """R_FR: mean squared firing rate over batch, time, and units."""
    return torch.mean(rates ** 2)


def firing_rate_floor_penalty(rates: torch.Tensor, r_min: float) -> torch.Tensor:
    """Penalize rates below ``r_min`` (encourages sustained internal activity)."""
    return torch.relu(float(r_min) - rates).pow(2).mean()


def prep_mask_from_go_indices(
    go_indices: torch.Tensor,
    n_time: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Boolean (B, T) mask with True for timesteps strictly before go."""
    go = go_indices.to(device=device if device is not None else go_indices.device).long()
    t = torch.arange(n_time, device=go.device)
    return t.unsqueeze(0) < go.unsqueeze(1)


def move_mask_from_go_indices(
    go_indices: torch.Tensor,
    n_time: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Boolean (B, T) mask with True for timesteps at or after go."""
    go = go_indices.to(device=device if device is not None else go_indices.device).long()
    t = torch.arange(n_time, device=go.device)
    return t.unsqueeze(0) >= go.unsqueeze(1)


def move_mse_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    go_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """MSE on movement period only (t >= go_index per trial)."""
    move_mask = move_mask_from_go_indices(go_indices, outputs.shape[1], device=outputs.device)
    sq_error = (outputs - targets).pow(2)
    mask_f = move_mask.to(dtype=outputs.dtype).unsqueeze(-1)
    task_num = (sq_error * mask_f).sum()
    task_den = float(mask_f.expand_as(outputs).sum().clamp_min(1.0).item())
    task = task_num / max(task_den, 1.0)
    return task, task_num, task_den


def masked_mean_sq(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``x**2`` over entries selected by broadcastable ``mask``."""
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    mask_f = mask.to(dtype=x.dtype)
    den = mask_f.sum().clamp_min(1.0)
    return (x.pow(2) * mask_f).sum() / den


def prep_fr_floor_loss(
    rates: torch.Tensor,
    prep_mask: torch.Tensor,
    r_min: float,
) -> torch.Tensor:
    """Prep-only floor: penalize ``r < r_min`` on prep timesteps."""
    while prep_mask.ndim < rates.ndim:
        prep_mask = prep_mask.unsqueeze(-1)
    deficit = torch.relu(float(r_min) - rates)
    mask_f = prep_mask.to(dtype=rates.dtype)
    den = mask_f.sum().clamp_min(1.0)
    return (deficit.pow(2) * mask_f).sum() / den


def prep_null_readout_loss(outputs: torch.Tensor, prep_mask: torch.Tensor) -> torch.Tensor:
    """Penalize nonzero readout on prep timesteps (encourage ``r`` in null(W))."""
    return masked_mean_sq(outputs, prep_mask)


def readout_frobenius_norm(model: nn.Module) -> torch.Tensor:
    """``||W||_F`` for the linear readout."""
    if not hasattr(model, "W"):
        raise AttributeError("Model has no W readout for norm constraint")
    return torch.linalg.norm(model.W)


def readout_norm_penalty(model: nn.Module, target_norm: float) -> torch.Tensor:
    """Soft penalty ``(||W||_F - target)^2`` to block trivial ``W → 0``."""
    return (readout_frobenius_norm(model) - float(target_norm)).pow(2)


def rectified_tanh_derivative(x_states: torch.Tensor, rates: torch.Tensor) -> torch.Tensor:
    """r' for rectified tanh: 0 if x < 0, else 1 - r^2."""
    return torch.where(x_states < 0, torch.zeros_like(x_states), 1.0 - rates ** 2)

def jacobian_penalty(model: nn.Module, x_states: torch.Tensor, rates: torch.Tensor) -> torch.Tensor:
    """R_J (simplified): mean over trials, time, and units of sum_k J_kl^2 (r'_l)^2."""
    r_prime = rectified_tanh_derivative(x_states, rates)
    j = model.effective_J if hasattr(model, "effective_J") else model.J
    j_sq_col_sum = (j ** 2).sum(dim=0)
    return (r_prime ** 2 * j_sq_col_sum[None, None, :]).mean()


def dale_sign_penalty(j: torch.Tensor, neuron_sign: torch.Tensor) -> torch.Tensor:
    """Penalize recurrent weights on the wrong side of presynaptic E/I signs."""
    exc_mask = neuron_sign > 0
    wrong_exc = torch.clamp(j[:, exc_mask], max=0.0)
    wrong_inh = torch.clamp(j[:, ~exc_mask], min=0.0)
    return (wrong_exc.pow(2).sum() + wrong_inh.pow(2).sum()) / j.numel()


def dale_sign_violation_stats(j: torch.Tensor, neuron_sign: torch.Tensor) -> dict[str, float]:
    """Summarize how far recurrent J is from strict Dale's law."""
    exc_mask = neuron_sign > 0
    wrong_exc = j[:, exc_mask] < 0
    wrong_inh = j[:, ~exc_mask] > 0
    n_wrong = int(wrong_exc.sum().item() + wrong_inh.sum().item())
    n_total = j.numel()

    pure_cols = 0
    hidden_size = int(neuron_sign.numel())
    for col in range(hidden_size):
        if neuron_sign[col] > 0:
            pure_cols += int((j[:, col] >= 0).all().item())
        else:
            pure_cols += int((j[:, col] <= 0).all().item())

    j_proj = j.clone()
    j_proj[:, exc_mask] = torch.clamp(j[:, exc_mask], min=0.0)
    j_proj[:, ~exc_mask] = torch.clamp(j[:, ~exc_mask], max=0.0)
    j_norm = torch.linalg.norm(j.detach())
    if float(j_norm) > 0:
        proj_err = torch.linalg.norm(j_proj - j) / j_norm
    else:
        proj_err = j.new_zeros(())

    return {
        "dale_wrong_frac": n_wrong / max(n_total, 1),
        "dale_pure_col_frac": pure_cols / max(hidden_size, 1),
        "dale_sign_penalty": float(dale_sign_penalty(j, neuron_sign).detach().cpu()),
        "dale_proj_rel_err": float(proj_err.detach().cpu()),
    }


class SussilloLoss(nn.Module):
    """Task loss + optional prep FR floor / null-readout / W-norm + Sussillo regs."""

    def __init__(
        self,
        model: nn.Module,
        alpha: float = 0.0,
        beta: float = 0.0,
        gamma: float = 0.0,
        *,
        task_loss: TaskLossName = "mse",
        soft_dtw_gamma: float = 1.0,
        soft_dtw_band: int | None = 20,
        soft_dtw_subsample: int = 2,
        soft_dtw_move_only: bool = True,
        fr_floor: float = 0.15,
        fr_floor_weight: float = 1.0,
        prep_fr_floor: float = 0.15,
        prep_fr_weight: float = 0.0,
        prep_null_weight: float = 0.0,
        w_norm_target: float | None = None,
        w_norm_weight: float = 0.0,
    ):
        super().__init__()
        self.model = model
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.task_loss = task_loss
        self.soft_dtw_gamma = soft_dtw_gamma
        self.soft_dtw_band = soft_dtw_band
        self.soft_dtw_subsample = soft_dtw_subsample
        self.soft_dtw_move_only = soft_dtw_move_only
        self.fr_floor = fr_floor
        self.fr_floor_weight = fr_floor_weight
        self.prep_fr_floor = prep_fr_floor
        self.prep_fr_weight = prep_fr_weight
        self.prep_null_weight = prep_null_weight
        self.w_norm_target = w_norm_target
        self.w_norm_weight = w_norm_weight

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        rates: torch.Tensor,
        x_states: torch.Tensor | None = None,
        *,
        go_indices: torch.Tensor | None = None,
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        
        if self.task_loss == "mse":
            raw_error = outputs - targets
            sq_error = raw_error ** 2
            task_num = sq_error.sum()
            task_den = float(sq_error.numel())
            task = task_num / task_den
        elif self.task_loss == "move_mse":
            if go_indices is None:
                raise ValueError("move_mse requires go_indices")
            task, task_num, task_den = move_mse_loss(outputs, targets, go_indices)
        elif self.task_loss == "soft_dtw":
            task, per_trial = soft_dtw_batch(
                outputs,
                targets,
                gamma=self.soft_dtw_gamma,
                band=self.soft_dtw_band,
                subsample=self.soft_dtw_subsample,
                go_indices=go_indices,
                move_only=self.soft_dtw_move_only,
            )
            task_num = per_trial.sum()
            task_den = float(outputs.shape[0])
        elif self.task_loss == "null_readout":
            deficit = torch.relu(float(self.fr_floor) - rates)
            task = self.fr_floor_weight * (deficit ** 2).mean()
            task_num = (deficit ** 2).sum()
            task_den = float(deficit.numel())
        else:
            raise ValueError(f"Unknown task_loss={self.task_loss!r}")

        # setting up regularisation coefficient
        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta
        gamma = self.gamma if gamma is None else gamma
        
        # computing regularisation
        r_l2 = l2_input_output_weights(self.model)
        r_fr = firing_rate_penalty(rates)
        r_j = (
            jacobian_penalty(self.model, x_states, rates)
            if gamma > 0 and x_states is not None
            else torch.tensor(0.0, device=outputs.device)
        )

        prep_fr = outputs.new_zeros(())
        prep_null = outputs.new_zeros(())
        w_norm_pen = outputs.new_zeros(())
        mean_r_prep = float("nan")
        mean_abs_z_prep = float("nan")
        w_norm = float(readout_frobenius_norm(self.model).detach().cpu()) if hasattr(self.model, "W") else float("nan")

        needs_prep = (self.prep_fr_weight > 0 or self.prep_null_weight > 0) and self.task_loss != "null_readout"
        if needs_prep:
            if go_indices is None:
                raise ValueError("prep FR/null losses require go_indices")
            prep_mask = prep_mask_from_go_indices(go_indices, rates.shape[1], device=rates.device)
            if self.prep_fr_weight > 0:
                prep_fr = prep_fr_floor_loss(rates, prep_mask, self.prep_fr_floor)
            if self.prep_null_weight > 0:
                prep_null = prep_null_readout_loss(outputs, prep_mask)
            with torch.no_grad():
                mask_f = prep_mask.to(dtype=rates.dtype).unsqueeze(-1)
                den_r = mask_f.expand_as(rates).sum().clamp_min(1.0)
                den_z = mask_f.expand_as(outputs).sum().clamp_min(1.0)
                mean_r_prep = float(((rates * mask_f).sum() / den_r).cpu())
                mean_abs_z_prep = float(((outputs.abs() * mask_f).sum() / den_z).cpu())

        if self.w_norm_weight > 0 and self.w_norm_target is not None and hasattr(self.model, "W"):
            w_norm_pen = readout_norm_penalty(self.model, self.w_norm_target)

        total = (
            task
            + alpha * r_l2
            + beta * r_fr
            + gamma * r_j
            + self.prep_fr_weight * prep_fr
            + self.prep_null_weight * prep_null
            + self.w_norm_weight * w_norm_pen
        )
        metrics = {
            "task_loss": float(task.detach().cpu()),
            "mean_r": float(rates.detach().mean().cpu()),
            "mean_r_prep": mean_r_prep,
            "mean_abs_z_prep": mean_abs_z_prep,
            "w_norm": w_norm,
            "prep_fr": float(prep_fr.detach().cpu()),
            "prep_null": float(prep_null.detach().cpu()),
            "w_norm_pen": float(w_norm_pen.detach().cpu()),
            "task_num": float(task_num.detach().cpu()) if torch.is_tensor(task_num) else float(task_num),
            "task_den": task_den,
            "mse": float(task.detach().cpu()) if self.task_loss == "mse" else float(task.detach().cpu()),
            "mse_num": float(task_num.detach().cpu()) if torch.is_tensor(task_num) else float(task_num),
            "mse_den": task_den,
            "r_l2": float(r_l2.detach().cpu()),
            "r_fr": float(r_fr.detach().cpu()),
            "r_j": float(r_j.detach().cpu()),
            "total": float(total.detach().cpu()),
        }
        return total, metrics