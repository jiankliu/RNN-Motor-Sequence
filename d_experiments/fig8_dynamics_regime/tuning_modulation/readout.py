"""Trial readout scalars for E units (go-relative windows on cue-on trials)."""

from __future__ import annotations

import numpy as np
import torch

from drnn.constants import DT, TUNING_EXEC_WIN_S, TUNING_PREP_WIN_S

from common import ReadoutKind


def window_bins(
    go_index: int,
    n_time: int,
    readout: ReadoutKind,
    *,
    dt_s: float = DT,
) -> tuple[int, int]:
    """Return ``[t0, t1)`` bin indices; windows are relative to go cue."""
    go_index = int(go_index)
    if readout == "prep":
        t0_s, t1_s = TUNING_PREP_WIN_S
    else:
        t0_s, t1_s = TUNING_EXEC_WIN_S
    t0 = go_index + int(round(t0_s / dt_s))
    t1 = go_index + int(round(t1_s / dt_s))
    t0 = max(0, min(t0, n_time))
    t1 = max(t0 + 1, min(t1, n_time))
    return t0, t1


def scalar_readout(
    rates_t_e: np.ndarray,
    go_index: int,
    readout: ReadoutKind,
) -> np.ndarray:
    """Mean or peak rate over window; ``rates_t_e`` is ``(n_time, n_E)``."""
    n_time = rates_t_e.shape[0]
    t0, t1 = window_bins(go_index, n_time, readout)
    chunk = rates_t_e[t0:t1]
    if readout == "peak":
        return chunk.max(axis=0)
    return chunk.mean(axis=0)


@torch.no_grad()
def hidden_midpoint_state(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    go_index: int,
    readout: ReadoutKind,
) -> np.ndarray:
    """Mean hidden state over the readout window (all units)."""
    _, _, x_hist = model(inputs)
    x = x_hist[0].detach().cpu().numpy()
    t0, t1 = window_bins(go_index, x.shape[0], readout)
    return x[t0:t1].mean(axis=0)
