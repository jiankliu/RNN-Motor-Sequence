"""Fixed bx bump on SOM or PV pools."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch

from common import PerturbTarget


@contextmanager
def bx_bump(model: torch.nn.Module, target: PerturbTarget, delta: float) -> Iterator[None]:
    if target == "som":
        mask = model.som_mask
    else:
        mask = model.pv_mask
    if not bool(mask.any()):
        raise ValueError(f"No units for perturbation target {target!r}")
    original = model.bx[mask].clone()
    try:
        model.bx.data[mask] = original + float(delta)
        yield
    finally:
        model.bx.data[mask] = original
