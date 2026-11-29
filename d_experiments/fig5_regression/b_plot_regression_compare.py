#!/usr/bin/env python3
"""Wang Fig. 5 regression compare from saved NPZs → ``reg_compare_7-18.svg``.

Columns: Recorded | Cue RNN | PCA RNN | Cue EI-RNN | PCA EI-RNN (seed 44 by default).
Fits: ``uv run python d_experiments/fig5_regression/a_run_full_regression.py --nkt --models ...``
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np

from drnn.analysis.regression import _prepare_regression_plot, plot_regression_compare
from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    COMPARE_RATES_PANELS,
    EXPERIMENTS_DIR,
    OUTPUTS_DIR,
    RolloutCheckpoint,
    seed_run_dir,
)
from drnn.data.rates import Rates, RatesSourceTag

OUT_DIR = EXPERIMENTS_DIR / "fig5_regression"
DEFAULT_OUT = OUT_DIR / "reg_compare_7-18.svg"
COMPARE_SEED = 44
COMPARE_LINEWIDTH_SCALE = 0.65
NKT_NPZ = OUTPUTS_DIR / "nkt" / "analysis" / "regression.npz"

STEM_BY_CHECKPOINT: dict[RolloutCheckpoint, str] = {
    "mse": "regression_full",
    "cca": "regression_full_cca",
}

RNN_PANELS: tuple[tuple[str, str, str], ...] = tuple(
    (tag, folder, label) for tag, folder, label in COMPARE_RATES_PANELS if tag != "nkt"
)


def _seed_npz(folder: str, seed: int, *, checkpoint: RolloutCheckpoint) -> Path:
    stem = STEM_BY_CHECKPOINT[checkpoint]
    return seed_run_dir(folder, seed) / "analysis" / f"{stem}.npz"


def _load_rates(
    source: RatesSourceTag,
    *,
    seed: int,
    checkpoint: RolloutCheckpoint,
) -> Rates:
    return Rates(
        source,
        seed=seed if source != "nkt" else None,
        align="mo",
        dr_range="7-18",
        checkpoint=checkpoint,
        softnorm=False,
        non_silent=False,
    )


def _unit_mean_rate(rates: np.ndarray) -> np.ndarray:
    """Mean over trials and time. ``rates`` is ``(n_trials, n_time, n_units)``."""
    rates = np.asarray(rates, dtype=np.float64)
    if rates.ndim != 3:
        raise ValueError(f"expected (n_trials, n_time, n_units), got {rates.shape}")
    return rates.mean(axis=(0, 1))


def _mask_plot_units(plot_data: dict[str, Any], keep: np.ndarray) -> dict[str, Any]:
    keep = np.asarray(keep, dtype=bool)
    n_units = int(next(iter(plot_data["arrays"].values())).shape[0])
    if keep.shape != (n_units,):
        raise ValueError(f"keep length {keep.size} != n_units {n_units}")
    if not np.any(keep):
        raise ValueError("no units passed mean-rate filter")
    out = dict(plot_data)
    out["arrays"] = {key: np.asarray(arr)[keep] for key, arr in plot_data["arrays"].items()}
    out["n_neurons"] = int(keep.sum())
    return out


def _filter_plot_data(
    plot_data: dict[str, Any],
    rates: np.ndarray,
    *,
    min_rate: float = ACTIVE_MEAN_RATE_MIN,
) -> tuple[dict[str, Any], int, int]:
    """Drop units with mean rate ≤ ``min_rate``. Returns (plot_data, n_kept, n_total)."""
    mean_rate = _unit_mean_rate(rates)
    n_total = int(mean_rate.size)
    keep = mean_rate > float(min_rate)
    return _mask_plot_units(plot_data, keep), int(keep.sum()), n_total


def _plot_data_for_seed(
    source: RatesSourceTag,
    folder: str,
    seed: int,
    *,
    checkpoint: RolloutCheckpoint,
    min_rate: float = ACTIVE_MEAN_RATE_MIN,
) -> dict[str, Any]:
    """Per-unit plot_data for one seed (rate filter, perm chance curves)."""
    npz_path = _seed_npz(folder, seed, checkpoint=checkpoint)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing {npz_path}")
    plot_data = _prepare_regression_plot(npz_path)
    prep = _load_rates(source, seed=seed, checkpoint=checkpoint)
    trial_rates = np.asarray(prep.rates, dtype=np.float64)
    n_rate = int(_unit_mean_rate(trial_rates).size)
    n_fit = int(next(iter(plot_data["arrays"].values())).shape[0])
    if n_rate != n_fit:
        raise ValueError(
            f"{folder} seed_{seed:04d}: rates n_units={n_rate} != regression n_units={n_fit}"
        )
    plot_data, n_kept, n_total = _filter_plot_data(plot_data, trial_rates, min_rate=min_rate)
    print(
        f"  {folder} seed_{seed:04d}: {n_kept}/{n_total} units "
        f"with mean rate > {min_rate:g}"
    )
    plot_data["n_neurons"] = n_kept
    return plot_data


def _trim_edge_bins(
    time_s: np.ndarray, curves: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Drop first and last time bins from curves ``(..., T)``."""
    if time_s.size < 3:
        raise ValueError(f"need ≥3 time bins to trim edges, got {time_s.size}")
    time_s = np.asarray(time_s, dtype=np.float64)[1:-1]
    trimmed = {
        key: np.asarray(arr, dtype=np.float64)[..., 1:-1] for key, arr in curves.items()
    }
    return time_s, trimmed


def _trim_chance_1d(
    chance: dict[str, np.ndarray], chance_se: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    return (
        {name: np.asarray(chance[name], dtype=np.float64)[1:-1] for name in chance},
        {name: np.asarray(chance_se[name], dtype=np.float64)[1:-1] for name in chance_se},
    )


def seed_average_plot_data(
    source: RatesSourceTag,
    folder: str,
    seed: int,
    *,
    checkpoint: RolloutCheckpoint = "mse",
    min_rate: float = ACTIVE_MEAN_RATE_MIN,
) -> dict[str, Any]:
    """Per-unit arrays for one seed (R² permutest + perm chance); RNN time edges trimmed."""
    plot_data = _plot_data_for_seed(
        source, folder, seed, checkpoint=checkpoint, min_rate=min_rate
    )
    time_s, arrays = _trim_edge_bins(plot_data["time_s"], plot_data["arrays"])
    chance, chance_se = _trim_chance_1d(plot_data["chance"], plot_data["chance_se"])
    return {
        "n_neurons": int(plot_data["n_neurons"]),
        "n_seeds": 1,
        "seeds": [seed],
        "time_s": time_s,
        "arrays": arrays,
        "chance": chance,
        "chance_se": chance_se,
        "band": "2se",
    }


def nkt_plot_data(
    *,
    min_rate: float = ACTIVE_MEAN_RATE_MIN,
) -> dict[str, Any]:
    npz_path = NKT_NPZ
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing NKT regression: {npz_path}")
    prep = _load_rates("nkt", seed=COMPARE_SEED, checkpoint="mse")
    trial_rates = np.asarray(prep.rates, dtype=np.float64)
    plot_data = _prepare_regression_plot(npz_path)
    n_rate = int(_unit_mean_rate(trial_rates).size)
    n_fit = int(np.load(npz_path)["r2_full"].shape[0])
    if n_rate != n_fit:
        raise ValueError(
            f"NKT rates n_units={n_rate} != regression n_units={n_fit} ({npz_path})"
        )
    plot_data, n_kept, n_total = _filter_plot_data(plot_data, trial_rates, min_rate=min_rate)
    plot_data["band"] = "2se"
    print(f"Recorded: {n_kept}/{n_total} units with mean rate > {min_rate:g}")
    return plot_data


def build_compare_sources(
    *,
    checkpoint: RolloutCheckpoint = "mse",
    seed: int = COMPARE_SEED,
    min_rate: float = ACTIVE_MEAN_RATE_MIN,
) -> list[tuple[str, object, slice | None]]:
    sources: list[tuple[str, object, slice | None]] = [
        ("Recorded", nkt_plot_data(min_rate=min_rate), None)
    ]
    for short_tag, folder, label in RNN_PANELS:
        plot_data = seed_average_plot_data(
            cast(RatesSourceTag, short_tag),
            folder,
            seed,
            checkpoint=checkpoint,
            min_rate=min_rate,
        )
        print(f"{label}: seed {plot_data['seeds'][0]}")
        sources.append((label, plot_data, None))
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-seed", type=int, default=COMPARE_SEED)
    parser.add_argument("--checkpoint", choices=("mse", "cca"), default="mse")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sources = build_compare_sources(checkpoint=args.checkpoint, seed=args.run_seed)
    plot_regression_compare(
        sources=sources,
        save_path=args.out,
        show=args.show,
        linewidth_scale=COMPARE_LINEWIDTH_SCALE,
    )
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
