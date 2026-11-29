"""EI rollouts with fixed-factor hybrid drives and optional rate clamps."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import torch

from drnn.models.ei_rnn import divisive_pv_input
from readout import scalar_readout, window_bins

BxMode = Literal["base", "mod"]
PerturbTarget = Literal["som", "pv"]


class HybridMode(str, Enum):
    FULL_BASE = "full_base"
    FULL_MOD = "full_mod"
    DIV_ONLY = "div_only"
    SUB_ONLY = "sub_only"
    EXT_ONLY = "ext_only"
    E_ONLY = "e_only"
    COMB_DIV_SUB = "comb_div_sub"
    COMB_ALL_LINEAR = "comb_all_linear"


@dataclass
class DriveTrajectories:
    """Per-time-step drives from a full rollout (batch=1). Shapes ``(T, H)``."""

    e: torch.Tensor
    s: torch.Tensor
    g: torch.Tensor
    ext: torch.Tensor
    r: torch.Tensor
    x: torch.Tensor


@dataclass
class RateClamp:
    """Replace presynaptic rates with stored baseline trajectory when computing drives."""

    pv_from_base: bool = False
    som_from_base: bool = False


def _bx_for_mode(
    model: torch.nn.Module,
    mode: BxMode,
    target: PerturbTarget,
    delta: float,
) -> torch.Tensor:
    bx = model.bx.detach().clone()
    if mode == "mod" and delta != 0.0:
        mask = model.som_mask if target == "som" else model.pv_mask
        bx[mask] = bx[mask] + float(delta)
    return bx


def scale_task_input(
    inputs: torch.Tensor,
    go_index: int,
    *,
    amp: float,
    readout: Literal["exec", "prep", "peak"] = "exec",
) -> torch.Tensor:
    """Scale task input by ``amp`` in the stimulus window (see ``stimulus_window_bins``)."""
    if abs(amp - 1.0) < 1e-12:
        return inputs
    out = inputs.clone()
    t0, t1 = stimulus_window_bins(inputs, go_index, readout=readout)
    out[t0:t1] = out[t0:t1] * float(amp)
    return out


def stimulus_window_bins(
    inputs: torch.Tensor,
    go_index: int,
    *,
    readout: Literal["exec", "prep", "peak"] = "exec",
) -> tuple[int, int]:
    """Bins where task input scaling applies; falls back to prep if exec drive is ~0."""
    t0, t1 = window_bins(go_index, inputs.shape[0], readout)
    chunk = inputs[t0:t1]
    if chunk.numel() == 0 or float(chunk.norm()) < 1e-8:
        t0, t1 = window_bins(go_index, inputs.shape[0], "prep")
    return t0, t1


@torch.no_grad()
def compute_drives(
    model: torch.nn.Module,
    r_prev: torch.Tensor,
    u_task: torch.Tensor,
    bx: torch.Tensor,
    *,
    rate_clamp: RateClamp | None = None,
    base_r: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(e, s, g, ext)`` each ``(batch, H)``."""
    j = model.effective_J
    e_mask, pv_mask, som_mask = model.e_mask, model.pv_mask, model.som_mask
    has_pv, has_som = bool(pv_mask.any()), bool(som_mask.any())

    r_use = r_prev
    if rate_clamp is not None and base_r is not None:
        r_use = r_prev.clone()
        if rate_clamp.pv_from_base:
            r_use[:, pv_mask] = base_r[:, pv_mask]
        if rate_clamp.som_from_base:
            r_use[:, som_mask] = base_r[:, som_mask]

    exc_recurrent = torch.mm(r_use[:, e_mask], j[:, e_mask].t())
    external = torch.mm(u_task, model.B.t()) + bx.unsqueeze(0).expand(r_prev.shape[0], -1)
    som_drive = torch.mm(r_use[:, som_mask], j[:, som_mask].t()) if has_som else None

    if has_pv and model.pv_divisive:
        r_pv = r_use[:, pv_mask]
        pv_u = divisive_pv_input(j[:, pv_mask], r_pv)
        gain = 1.0 / (1.0 + pv_u.clamp(min=0.0))
        som_term = som_drive if som_drive is not None else torch.zeros_like(exc_recurrent)
        return exc_recurrent, som_term, gain, external

    exc_net = exc_recurrent
    if som_drive is not None:
        exc_net = exc_net + som_drive
    if has_pv and not model.pv_divisive:
        exc_net = exc_net + torch.mm(r_use[:, pv_mask], j[:, pv_mask].t())
    s = exc_net - exc_recurrent if som_drive is not None else torch.zeros_like(exc_recurrent)
    return exc_recurrent, s, torch.ones_like(exc_recurrent), external


def _mix_hybrid(
    mode: HybridMode,
    e_b: torch.Tensor,
    s_b: torch.Tensor,
    g_b: torch.Tensor,
    ext_b: torch.Tensor,
    e_m: torch.Tensor,
    s_m: torch.Tensor,
    g_m: torch.Tensor,
    ext_m: torch.Tensor,
) -> torch.Tensor:
    if mode == HybridMode.DIV_ONLY:
        return g_m * e_b + s_b + ext_b
    if mode == HybridMode.SUB_ONLY:
        return g_b * e_b + s_m + ext_b
    if mode == HybridMode.EXT_ONLY:
        return g_b * e_b + s_b + ext_m
    if mode == HybridMode.E_ONLY:
        return g_b * e_m + s_b + ext_b
    if mode == HybridMode.COMB_DIV_SUB:
        return g_m * e_b + s_m + ext_b
    if mode == HybridMode.COMB_ALL_LINEAR:
        return g_m * e_m + s_m + ext_m
    raise ValueError(f"Not a hybrid mix mode: {mode!r}")


def _stim_ext_delta(
    model: torch.nn.Module,
    u_t: torch.Tensor,
    amp: float,
    t: int,
    go_index: int,
    readout: Literal["exec", "prep", "peak"],
    inputs_1d: torch.Tensor,
) -> torch.Tensor:
    """Extra external drive from scaling task input in the stimulus window."""
    if abs(amp - 1.0) < 1e-12:
        return torch.zeros(model.hidden_size, device=u_t.device, dtype=u_t.dtype)
    t0, t1 = stimulus_window_bins(inputs_1d, go_index, readout=readout)
    if t < t0 or t >= t1:
        return torch.zeros(model.hidden_size, device=u_t.device, dtype=u_t.dtype)
    du = torch.mm((amp - 1.0) * u_t.unsqueeze(0), model.B.t()).squeeze(0)
    return du


@torch.no_grad()
def rollout_record_drives(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    bx_mode: BxMode,
    target: PerturbTarget,
    delta: float,
    amp: float = 1.0,
    go_index: int,
    readout: Literal["exec", "prep", "peak"] = "exec",
    rate_clamp: RateClamp | None = None,
    base_traj: DriveTrajectories | None = None,
) -> DriveTrajectories:
    """Full forward; record drives each step. ``inputs`` shape ``(1, T, n_in)``."""
    inp = scale_task_input(inputs[0], go_index, amp=amp, readout=readout).unsqueeze(0)
    bx = _bx_for_mode(model, bx_mode, target, delta).to(inp.device)
    seq_len = inp.shape[1]
    x = model.initial_hidden_state(1, inp.device)
    e_list: list[torch.Tensor] = []
    s_list: list[torch.Tensor] = []
    g_list: list[torch.Tensor] = []
    ext_list: list[torch.Tensor] = []
    r_list: list[torch.Tensor] = []
    x_list: list[torch.Tensor] = []

    for t in range(seq_len):
        r_prev = model.rectified_rate(x)
        u_t = inp[:, t, :]
        base_r = None if base_traj is None else base_traj.r[t : t + 1].to(x.device)
        e, s, g, ext = compute_drives(
            model,
            r_prev,
            u_t,
            bx,
            rate_clamp=rate_clamp,
            base_r=base_r,
        )
        h = g * e + s + ext
        x = model.integrate_hidden(x, h)
        r_new = model.rectified_rate(x)
        e_list.append(e[0].cpu())
        s_list.append(s[0].cpu())
        g_list.append(g[0].cpu())
        ext_list.append(ext[0].cpu())
        r_list.append(r_new[0].cpu())
        x_list.append(x[0].cpu())

    return DriveTrajectories(
        e=torch.stack(e_list),
        s=torch.stack(s_list),
        g=torch.stack(g_list),
        ext=torch.stack(ext_list),
        r=torch.stack(r_list),
        x=torch.stack(x_list),
    )


@torch.no_grad()
def hybrid_rollout_readout(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    mode: HybridMode,
    traj_base: DriveTrajectories,
    traj_mod: DriveTrajectories,
    amp: float = 1.0,
    go_index: int,
    readout: Literal["exec", "prep", "peak"] = "exec",
) -> torch.Tensor:
    """Exec-window E readout ``(n_E,)`` under hybrid or full recorded drives."""
    inp0 = inputs[0]
    seq_len = inp0.shape[0]
    x = model.initial_hidden_state(1, inputs.device)
    exc = model.e_mask.detach().cpu().numpy()
    rates: list[torch.Tensor] = []

    for t in range(seq_len):
        u_t = inp0[t : t + 1].to(x.device)
        stim = _stim_ext_delta(model, u_t.squeeze(0), amp, t, go_index, readout, inp0)

        if mode == HybridMode.FULL_BASE:
            h = traj_base.g[t : t + 1].to(x.device) * traj_base.e[t : t + 1].to(x.device)
            h = h + traj_base.s[t : t + 1].to(x.device) + traj_base.ext[t : t + 1].to(x.device)
            h = h + stim.unsqueeze(0)
        elif mode == HybridMode.FULL_MOD:
            h = traj_mod.g[t : t + 1].to(x.device) * traj_mod.e[t : t + 1].to(x.device)
            h = h + traj_mod.s[t : t + 1].to(x.device) + traj_mod.ext[t : t + 1].to(x.device)
            h = h + stim.unsqueeze(0)
        else:
            e_b = traj_base.e[t : t + 1].to(x.device)
            s_b = traj_base.s[t : t + 1].to(x.device)
            g_b = traj_base.g[t : t + 1].to(x.device)
            ext_b = traj_base.ext[t : t + 1].to(x.device)
            e_m = traj_mod.e[t : t + 1].to(x.device)
            s_m = traj_mod.s[t : t + 1].to(x.device)
            g_m = traj_mod.g[t : t + 1].to(x.device)
            ext_m = traj_mod.ext[t : t + 1].to(x.device)
            h = _mix_hybrid(mode, e_b, s_b, g_b, ext_b, e_m, s_m, g_m, ext_m)
            if mode == HybridMode.EXT_ONLY:
                h = h + stim.unsqueeze(0)
            elif mode in (HybridMode.DIV_ONLY, HybridMode.SUB_ONLY, HybridMode.E_ONLY, HybridMode.COMB_DIV_SUB):
                h = h + stim.unsqueeze(0)
            else:
                h = h + stim.unsqueeze(0)
        x = model.integrate_hidden(x, h)
        rates.append(model.rectified_rate(x)[0].cpu())

    r_t = torch.stack(rates)
    r_e = r_t[:, exc].numpy()
    return torch.tensor(scalar_readout(r_e, go_index, readout))


@torch.no_grad()
def exec_readout_from_traj(
    model: torch.nn.Module,
    traj: DriveTrajectories,
    go_index: int,
    readout: Literal["exec", "prep", "peak"] = "exec",
) -> torch.Tensor:
    exc = model.e_mask.detach().cpu().numpy()
    r_e = traj.r[:, exc].numpy()
    return torch.tensor(scalar_readout(r_e, go_index, readout))


@torch.no_grad()
def full_rollout_readout(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    bx_mode: BxMode,
    target: PerturbTarget,
    delta: float,
    amp: float,
    go_index: int,
    readout: Literal["exec", "prep", "peak"] = "exec",
    rate_clamp: RateClamp | None = None,
    base_traj: DriveTrajectories | None = None,
) -> torch.Tensor:
    traj = rollout_record_drives(
        model,
        inputs,
        bx_mode=bx_mode,
        target=target,
        delta=delta,
        amp=amp,
        go_index=go_index,
        readout=readout,
        rate_clamp=rate_clamp,
        base_traj=base_traj,
    )
    exc = model.e_mask.detach().cpu().numpy()
    r_e = traj.r[:, exc].numpy()
    return torch.tensor(scalar_readout(r_e, go_index, readout))


def average_trajectories(trajs: list[DriveTrajectories]) -> DriveTrajectories:
    if not trajs:
        raise ValueError("empty trajectory list")
    return DriveTrajectories(
        e=torch.stack([t.e for t in trajs]).mean(0),
        s=torch.stack([t.s for t in trajs]).mean(0),
        g=torch.stack([t.g for t in trajs]).mean(0),
        ext=torch.stack([t.ext for t in trajs]).mean(0),
        r=torch.stack([t.r for t in trajs]).mean(0),
        x=torch.stack([t.x for t in trajs]).mean(0),
    )


_GAIN_MODES = (
    HybridMode.FULL_BASE,
    HybridMode.FULL_MOD,
    HybridMode.DIV_ONLY,
    HybridMode.SUB_ONLY,
    HybridMode.E_ONLY,
    HybridMode.COMB_DIV_SUB,
)


@torch.no_grad()
def batched_gain_readouts(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    traj_base: DriveTrajectories,
    traj_mod: DriveTrajectories,
    go_index: int,
    readout: Literal["exec", "prep", "peak"] = "exec",
    eps: float = 0.02,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each hybrid mode, return (readout at amp=1, readout at amp=1+eps) as numpy ``(n_E,)``."""
    inp0 = inputs[0]
    seq_len = inp0.shape[0]
    device = inputs.device
    n_modes = len(_GAIN_MODES)
    amps = (1.0, 1.0 + eps)
    n_batch = n_modes * len(amps)
    x0 = model.initial_hidden_state(1, device)
    x = x0.expand(n_batch, -1).clone()
    exc = model.e_mask.detach().cpu().numpy()

    mode_amp_index: list[tuple[HybridMode, float, int]] = []
    idx = 0
    for mode in _GAIN_MODES:
        for amp in amps:
            mode_amp_index.append((mode, amp, idx))
            idx += 1

    rate_rows: list[torch.Tensor] = []
    for t in range(seq_len):
        u_t = inp0[t].to(device)
        h_rows: list[torch.Tensor] = []
        for mode, amp, _ in mode_amp_index:
            stim = _stim_ext_delta(model, u_t, amp, t, go_index, readout, inp0)
            if mode == HybridMode.FULL_BASE:
                h = traj_base.g[t].to(device) * traj_base.e[t].to(device)
                h = h + traj_base.s[t].to(device) + traj_base.ext[t].to(device) + stim
            elif mode == HybridMode.FULL_MOD:
                h = traj_mod.g[t].to(device) * traj_mod.e[t].to(device)
                h = h + traj_mod.s[t].to(device) + traj_mod.ext[t].to(device) + stim
            else:
                e_b = traj_base.e[t : t + 1].to(device)
                s_b = traj_base.s[t : t + 1].to(device)
                g_b = traj_base.g[t : t + 1].to(device)
                ext_b = traj_base.ext[t : t + 1].to(device)
                e_m = traj_mod.e[t : t + 1].to(device)
                s_m = traj_mod.s[t : t + 1].to(device)
                g_m = traj_mod.g[t : t + 1].to(device)
                ext_m = traj_mod.ext[t : t + 1].to(device)
                h = _mix_hybrid(mode, e_b, s_b, g_b, ext_b, e_m, s_m, g_m, ext_m).squeeze(0)
                h = h + stim
            h_rows.append(h)
        h_batch = torch.stack(h_rows, dim=0)
        x = model.integrate_hidden(x, h_batch)
        rate_rows.append(model.rectified_rate(x).cpu())

    r_t = torch.stack(rate_rows)
    from readout import scalar_readout

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mode in _GAIN_MODES:
        i_lo = next(i for m, a, i in mode_amp_index if m == mode and abs(a - 1.0) < 1e-9)
        i_hi = next(i for m, a, i in mode_amp_index if m == mode and a > 1.0)
        r_e_lo = r_t[:, i_lo][:, exc].numpy()
        r_e_hi = r_t[:, i_hi][:, exc].numpy()
        out[mode.value] = (
            scalar_readout(r_e_lo, go_index, readout),
            scalar_readout(r_e_hi, go_index, readout),
        )
    return out
