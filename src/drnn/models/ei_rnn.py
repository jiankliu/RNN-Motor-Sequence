"""EI RNN: projected-Dale CTRNN with PV divisive gain and SOM subtractive inhibition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .sussillo_rnn import SussilloRNN


@dataclass(frozen=True)
class EIRecurrentBlockInitProbs:
    """Bernoulli keep probability per presynaptic→postsynaptic population block at init."""

    e_to_e: float | None = None
    pv_to_e: float | None = None
    pv_to_pv: float | None = None
    pv_to_som: float | None = None
    som_to_e: float | None = None
    som_to_pv: float | None = None
    e_to_pv: float | None = None
    e_to_som: float | None = None


def divisive_pv_input(j_pv: torch.Tensor, r_pv: torch.Tensor) -> torch.Tensor:
    """Divisive drive from negative PV columns: ``r @ (-J)_+^T``.

    ``j_pv`` is ``(post, n_pv)``. ``r_pv`` is ``(batch, n_pv)``.
    """
    return torch.mm(r_pv, (-j_pv).clamp(min=0.0).t())


def ei_hidden_step(model: torch.nn.Module, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """One EI hidden update. ``x`` is ``(batch, hidden)`` and ``u`` is ``(batch, n_in)``."""
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if u.dim() == 1:
        u = u.unsqueeze(0)
    j = model.effective_J
    e_mask, pv_mask, som_mask = model.e_mask, model.pv_mask, model.som_mask
    has_pv, has_som = bool(pv_mask.any()), bool(som_mask.any())
    r_prev = model.rectified_rate(x)
    exc_recurrent = torch.mm(r_prev[:, e_mask], j[:, e_mask].t())
    external = torch.mm(u, model.B.t()) + model.bx
    som_drive = torch.mm(r_prev[:, som_mask], j[:, som_mask].t()) if has_som else None
    if has_pv and model.pv_divisive:
        pv_u = divisive_pv_input(j[:, pv_mask], r_prev[:, pv_mask])
        gain = 1.0 / (1.0 + pv_u.clamp(min=0.0))
        som_term = som_drive if som_drive is not None else 0.0
        recurrent = gain * exc_recurrent + som_term + external
    else:
        exc_net = exc_recurrent
        if som_drive is not None:
            exc_net = exc_net + som_drive
        if has_pv and not model.pv_divisive:
            exc_net = exc_net + torch.mm(r_prev[:, pv_mask], j[:, pv_mask].t())
        recurrent = exc_net + external
    return model.integrate_hidden(x, recurrent)


class EIRNN(SussilloRNN):
    """E / PV / SOM Dale RNN.

    PV: divisive gain ``1/(1+u)``; pooling weights in ``J[:, PV]`` (<= 0).
    SOM: subtractive ``J[:, SOM]`` (no SOM→SOM).
    Divisive drive: ``h = g * e + s + ext`` (PV gain on E recurrent only; SOM not scaled by ``g``).
    ``conn_mask`` = allowed edges after init (fixed). ``weight_mask`` ⊆ ``conn_mask`` (prune turns edges off).
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        dt=0.01,
        tau=0.05,
        tau_leak: float | None = None,
        g=1.5,
        *,
        excitatory_fraction: float = 0.8,
        pv_fraction: float = 0.5,
        pv_gain_epsilon: float = 0.1,
        som_subtraction_ratio: float = 0.2,
        pv_divisive: bool = True,
        e_to_e_init_connection_prob: float | None = None,
        e_to_e_init_min_degree: bool = True,
        allow_som_to_som_recurrent: bool = False,
        allow_self_recurrent: bool = True,
        recurrent_block_init_probs: EIRecurrentBlockInitProbs | None = None,
        recurrent_init: str = "spectral",
    ):
        if recurrent_init not in ("spectral", "unit"):
            raise ValueError(f"recurrent_init must be 'spectral' or 'unit'; got {recurrent_init!r}")
        self.recurrent_init = recurrent_init
        self.e_to_e_init_connection_prob = e_to_e_init_connection_prob
        self.e_to_e_init_min_degree = e_to_e_init_min_degree
        self.allow_som_to_som_recurrent = allow_som_to_som_recurrent
        self.allow_self_recurrent = allow_self_recurrent
        self.recurrent_block_init_probs = recurrent_block_init_probs
        self.POP_EXC = 1.0
        self.POP_PV = -1.0
        self.POP_SOM = -2.0
        self.pv_fraction = pv_fraction
        self.excitatory_fraction = excitatory_fraction
        self.pv_gain_epsilon = pv_gain_epsilon
        self.som_subtraction_ratio = som_subtraction_ratio
        self.pv_divisive = pv_divisive

        super().__init__(input_size, hidden_size, output_size, dt=dt, tau=tau, tau_leak=tau_leak, g=g)
        self._finalize_pv_som_init(
            gain_epsilon=pv_gain_epsilon,
            som_subtraction_ratio=som_subtraction_ratio,
            x_scale=0.1,
        )

    # --- recurrent init (called from SussilloRNN.__init__) ---

    def _init_recurrent(self, hidden_size: int, scale: float) -> None:
        self.n_exc = int(round(self.hidden_size * self.excitatory_fraction))
        self.n_pv = int(round((self.hidden_size - self.n_exc) * self.pv_fraction))
        self.n_som = self.hidden_size - self.n_exc - self.n_pv
        self.ei_ratio = self.n_exc / max(self.n_pv + self.n_som, 1)

        population = torch.empty(self.hidden_size)
        perm = torch.randperm(self.hidden_size)
        population[perm[: self.n_exc]] = self.POP_EXC
        population[perm[self.n_exc : self.n_exc + self.n_pv]] = self.POP_PV
        population[perm[self.n_exc + self.n_pv :]] = self.POP_SOM

        self.register_buffer("unit_population", population)
        self.register_buffer("e_mask", population > 0)
        self.register_buffer("pv_mask", population == self.POP_PV)
        self.register_buffer("som_mask", population == self.POP_SOM)
        self.register_buffer("conn_mask", torch.ones(self.hidden_size, self.hidden_size, dtype=torch.bool))
        self.register_buffer("weight_mask", torch.ones(self.hidden_size, self.hidden_size, dtype=torch.bool))

        if self.recurrent_init == "unit":
            self.J = nn.Parameter(self._init_unit_dale_j(hidden_size))
        else:
            self.J = nn.Parameter(self._init_spectral_dale_j(hidden_size, scale, population))
        with torch.no_grad():
            self.J.data.mul_(self.weight_mask.to(self.J.dtype))
            block_e2e = (
                self.recurrent_block_init_probs is not None
                and self.recurrent_block_init_probs.e_to_e is not None
            )
            if self.e_to_e_init_connection_prob is not None and not block_e2e:
                self._apply_sparse_e_to_e_init(float(self.e_to_e_init_connection_prob))

    def _init_unit_dale_j(self, hidden_size: int) -> torch.Tensor:
        """+1 on E presynaptic columns, -1 on SOM; PV columns filled in ``_finalize_pv_som_init``."""
        j = torch.zeros(hidden_size, hidden_size)
        if self.e_mask.any():
            j[:, self.e_mask] = 1.0
        if self.som_mask.any():
            j[:, self.som_mask] = -1.0
        return j

    def _init_spectral_dale_j(
        self, hidden_size: int, scale: float, population: torch.Tensor
    ) -> torch.Tensor:
        exc = population > 0
        col_exc = exc.unsqueeze(0).expand(hidden_size, hidden_size)
        raw = torch.randn(hidden_size, hidden_size)
        j = torch.where(col_exc, raw.abs() * scale, -raw.abs() * (scale * self.ei_ratio))
        target_sr = scale * np.sqrt(hidden_size)
        sr = torch.linalg.eigvals(j).abs().max().item()
        if sr > 0:
            j = j * (target_sr / sr)
        return j

    def _ensure_e_to_e_min_degree(self, keep: torch.Tensor) -> torch.Tensor:
        """Force ≥1 outgoing and ≥1 incoming E→E edge per excitatory unit (in ``keep`` index space)."""
        n = int(keep.shape[0])
        if n == 0:
            return keep
        no_self = not self.allow_self_recurrent
        for i in range(n):
            if not bool(keep[i].any()):
                if no_self and n <= 1:
                    continue
                j = int(torch.randint(0, n, (1,), device=keep.device).item())
                if no_self:
                    while j == i and n > 1:
                        j = int(torch.randint(0, n, (1,), device=keep.device).item())
                keep[i, j] = True
        for j in range(n):
            if not bool(keep[:, j].any()):
                if no_self and n <= 1:
                    continue
                i = int(torch.randint(0, n, (1,), device=keep.device).item())
                if no_self:
                    while i == j and n > 1:
                        i = int(torch.randint(0, n, (1,), device=keep.device).item())
                keep[i, j] = True
        return keep

    def _apply_sparse_e_to_e_init(self, connection_prob: float) -> None:
        """Bernoulli E→E mask at init; each E unit keeps ≥1 in and ≥1 out E→E edge.

        Dropped edges stay off via ``weight_mask``.
        """
        self._apply_block_sparse_init(
            self.e_mask,
            self.e_mask,
            connection_prob,
            enforce_e_to_e_min_degree=self.e_to_e_init_min_degree,
        )

    def _apply_block_sparse_init(
        self,
        post_mask: torch.Tensor,
        pre_mask: torch.Tensor,
        connection_prob: float,
        *,
        enforce_e_to_e_min_degree: bool = False,
    ) -> None:
        if not (0.0 < connection_prob <= 1.0):
            raise ValueError(f"connection_prob must be in (0, 1]; got {connection_prob}")
        post_idx = torch.where(post_mask)[0]
        pre_idx = torch.where(pre_mask)[0]
        n_post, n_pre = int(post_idx.numel()), int(pre_idx.numel())
        if n_post == 0 or n_pre == 0:
            return
        keep = torch.rand(n_post, n_pre, device=self.J.device) < connection_prob
        if enforce_e_to_e_min_degree:
            keep = self._ensure_e_to_e_min_degree(keep)
        if not self.allow_self_recurrent:
            same_unit = post_idx.unsqueeze(1) == pre_idx.unsqueeze(0)
            keep = keep & ~same_unit
        rr = post_idx.unsqueeze(1).expand(n_post, n_pre)
        cc = pre_idx.unsqueeze(0).expand(n_post, n_pre)
        allowed = self.weight_mask[rr, cc]
        keep = keep & allowed
        self.J.data[rr, cc] *= keep.to(self.J.dtype)
        self.weight_mask[rr, cc] &= keep

    def _apply_recurrent_block_init_probs(self) -> None:
        probs = self.recurrent_block_init_probs
        if probs is None:
            return
        specs: list[tuple[float | None, torch.Tensor, torch.Tensor, bool]] = [
            (probs.e_to_e, self.e_mask, self.e_mask, True),
            (probs.pv_to_e, self.e_mask, self.pv_mask, False),
            (probs.pv_to_pv, self.pv_mask, self.pv_mask, False),
            (probs.pv_to_som, self.som_mask, self.pv_mask, False),
            (probs.som_to_e, self.e_mask, self.som_mask, False),
            (probs.som_to_pv, self.pv_mask, self.som_mask, False),
            (probs.e_to_pv, self.pv_mask, self.e_mask, False),
            (probs.e_to_som, self.som_mask, self.e_mask, False),
        ]
        for connection_prob, post_mask, pre_mask, min_degree in specs:
            if connection_prob is None:
                continue
            self._apply_block_sparse_init(
                post_mask,
                pre_mask,
                float(connection_prob),
                enforce_e_to_e_min_degree=min_degree and self.e_to_e_init_min_degree,
            )

    def _init_input(self, hidden_size: int, input_size: int) -> None:
        row_scale = 1.0 / np.sqrt(input_size)
        b = torch.zeros(self.hidden_size, input_size)
        if self.e_mask.any():
            b[self.e_mask] = torch.randn(int(self.e_mask.sum().item()), input_size) * row_scale
        if (~self.e_mask).any():
            b[~self.e_mask] = torch.randn(int((~self.e_mask).sum().item()), input_size) * row_scale * self.ei_ratio
        self.B = nn.Parameter(b)

    def _finalize_pv_som_init(
        self,
        *,
        gain_epsilon: float,
        som_subtraction_ratio: float,
        x_scale: float,
    ) -> None:
        """PV pooling init, SOM scale, structural masks; then freeze ``conn_mask``."""
        with torch.no_grad():
            # No SOM→SOM unless explicitly allowed (fixed before conn_mask freeze).
            if self.som_mask.any() and not self.allow_som_to_som_recurrent:
                som_idx = torch.where(self.som_mask)[0]
                self.weight_mask[som_idx[:, None], som_idx] = False
                self.J.data[som_idx[:, None], som_idx] = 0.0

            r_typical = float(self.rectified_rate(torch.tensor(x_scale)).item())

            # PV divisive pooling weights (negative columns; not additive recurrence).
            if self.pv_divisive and self.pv_mask.any():
                u_target = 1.0 / (1.0 - gain_epsilon) - 1.0
                n_pv = int(self.pv_mask.sum().item())
                val = u_target / max(n_pv * r_typical, 1e-8)
                self.J.data[:, self.pv_mask] = -val

            # Scale SOM→(E+PV) to target |s| vs |e| (SOM in net before PV gain at runtime).
            j, h = self.J, self.hidden_size
            dev, dt = j.device, j.dtype
            r = torch.full((h,), r_typical, device=dev, dtype=dt)
            u_in = torch.full((self.input_size,), 1.0 / np.sqrt(self.input_size), device=dev, dtype=dt)
            exc_recurrent = j[:, self.e_mask] @ r[self.e_mask]
            external = self.B @ u_in + self.bx
            som_recurrent = j[:, self.som_mask] @ r[self.som_mask] if self.som_mask.any() else None

            if som_recurrent is not None and self.som_mask.any():
                target_rows = ~self.som_mask
                numer = som_recurrent[target_rows].abs().mean()
                if float(numer.item()) > 0:
                    ref = exc_recurrent[target_rows].abs().mean().clamp(min=1e-8)
                    scale = (som_subtraction_ratio * ref) / numer
                    som_idx = torch.where(self.som_mask)[0]
                    target_idx = torch.where(target_rows)[0]
                    self.J.data[target_idx[:, None], som_idx] *= scale

            self._apply_recurrent_block_init_probs()
            if not self.allow_self_recurrent:
                self.weight_mask.fill_diagonal_(False)
                self.J.data.fill_diagonal_(0.0)
            self.conn_mask.copy_(self.weight_mask)

    def dale_sign_keep_mask(self, j: torch.Tensor) -> torch.Tensor:
        keep = torch.zeros_like(j)
        keep[:, self.e_mask] = (j[:, self.e_mask] > 0).to(j.dtype)
        keep[:, self.som_mask] = (j[:, self.som_mask] < 0).to(j.dtype)
        if self.pv_divisive:
            keep[:, self.pv_mask] = (j[:, self.pv_mask] <= 0).to(j.dtype)
        else:
            keep[:, self.pv_mask] = (j[:, self.pv_mask] < 0).to(j.dtype)
        return keep

    def measure_pv_som_init_stats(
        self,
        *,
        x_scale: float = 0.1,
        som_target_ratio: float | None = None,
    ) -> dict[str, float]:
        if som_target_ratio is None:
            som_target_ratio = self.som_subtraction_ratio
        j, h = self.J, self.hidden_size
        dev, dt = j.device, j.dtype
        r_typical = float(self.rectified_rate(torch.tensor(x_scale)).item())
        r = torch.full((h,), r_typical, device=dev, dtype=dt)
        u_in = torch.full((self.input_size,), 1.0 / np.sqrt(self.input_size), device=dev, dtype=dt)
        exc_recurrent = j[:, self.e_mask] @ r[self.e_mask]
        external = self.B @ u_in + self.bx
        som_recurrent = j[:, self.som_mask] @ r[self.som_mask] if self.som_mask.any() else torch.zeros(h, device=dev, dtype=dt)

        if self.pv_divisive and self.pv_mask.any():
            pv_u = divisive_pv_input(j[:, self.pv_mask], r[self.pv_mask].unsqueeze(0)).squeeze(0)
            gain = 1.0 / (1.0 + pv_u.clamp(min=0.0))
        else:
            gain = torch.ones(h, device=dev, dtype=dt)

        exc_abs = exc_recurrent.abs().mean().clamp(min=1e-8)
        som_abs = som_recurrent.abs().mean()
        if not self.pv_divisive and self.pv_mask.any():
            pv_recurrent = j[:, self.pv_mask] @ r[self.pv_mask]
            net = exc_recurrent + som_recurrent + pv_recurrent
            post_gain = net + external
        elif self.pv_divisive:
            post_gain = gain * exc_recurrent + som_recurrent + external
        else:
            net = exc_recurrent + som_recurrent
            post_gain = net + external
        return {
            "gain_mean": float(gain.mean().item()),
            "gain_std": float(gain.std(unbiased=False).item()),
            "subtraction_ratio": float(som_abs.item() / exc_abs.item()),
            "som_target_ratio": som_target_ratio,
            "exc_recurrent_mean_abs": float(exc_abs.item()),
            "drive_after_pv_mean_abs": float(post_gain.abs().mean().item()),
        }

    @torch.no_grad()
    def project_recurrent_weights(self) -> None:
        self.weight_mask &= self.conn_mask
        self.J.copy_(self.J.data * self.dale_sign_keep_mask(self.J.data))
        self.J.data.mul_(self.weight_mask.to(self.J.dtype))
        self.project_pv_weights()

    @torch.no_grad()
    def project_pv_weights(self) -> None:
        """Divisive and subtractive PV columns stay ``J[:, PV] <= 0``."""
        if self.pv_mask.any():
            self.J.data[:, self.pv_mask] = self.J.data[:, self.pv_mask].clamp(max=0.0)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._flip_legacy_positive_pv_columns()
        return result

    @torch.no_grad()
    def _flip_legacy_positive_pv_columns(self) -> None:
        """Old checkpoints store divisive PV columns as nonnegative."""
        if not self.pv_divisive or not bool(self.pv_mask.any()):
            return
        cols = self.J.data[:, self.pv_mask]
        if float(cols.sum().item()) > 0.0:
            self.J.data[:, self.pv_mask] = -cols

    def forward(self, inputs, initial_state=None):
        batch_size, seq_len, _ = inputs.size()
        x = self.initial_hidden_state(batch_size, inputs.device) if initial_state is None else initial_state
        z_history, r_history, x_history = [], [], []

        for t in range(seq_len):
            x = ei_hidden_step(self, x, inputs[:, t, :])
            r_new = self.rectified_rate(x)
            z_history.append(self.task_readout(r_new).unsqueeze(1))
            r_history.append(r_new.unsqueeze(1))
            x_history.append(x.unsqueeze(1))

        return torch.cat(z_history, dim=1), torch.cat(r_history, dim=1), torch.cat(x_history, dim=1)

__all__ = ["EIRNN", "EIRecurrentBlockInitProbs", "divisive_pv_input", "ei_hidden_step"]
