"""Restrict hidden-unit rate tensors to excitatory units (E/I Dale models)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


def _population_from_state(state: Any) -> np.ndarray | None:
    if not isinstance(state, dict):
        return None
    if "unit_population" not in state:
        return None
    t = state["unit_population"]
    if hasattr(t, "detach"):
        t = t.detach().cpu()
    return np.asarray(t, dtype=np.float64).ravel()


def excitatory_mask_from_checkpoint(checkpoint_path: Path) -> np.ndarray:
    """Boolean mask over hidden units (True = excitatory) from ``unit_population``."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    population = _population_from_state(state)
    if population is None:
        raise ValueError(
            f"Checkpoint has no unit_population (not an E/I model?): {path}"
        )
    return population > 0


def subset_rates_by_mask(rates: np.ndarray, unit_mask: np.ndarray) -> np.ndarray:
    """Keep only units where ``unit_mask`` is True (last axis of ``rates``)."""
    unit_mask = np.asarray(unit_mask, dtype=bool)
    if rates.ndim != 3:
        raise ValueError(f"rates must be (trials, time, units); got shape {rates.shape}")
    if unit_mask.shape != (rates.shape[2],):
        raise ValueError(
            f"unit_mask length {unit_mask.size} != n_units {rates.shape[2]}"
        )
    if not unit_mask.any():
        raise ValueError("unit_mask has no True entries")
    return rates[:, :, unit_mask]


def subset_rates_excitatory(rates: np.ndarray, exc_mask: np.ndarray) -> np.ndarray:
    """Keep only excitatory columns in the last axis of ``rates``."""
    return subset_rates_by_mask(rates, exc_mask)
