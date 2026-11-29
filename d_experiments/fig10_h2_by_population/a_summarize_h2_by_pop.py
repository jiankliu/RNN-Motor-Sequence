#!/usr/bin/env python3
"""H2 load, delta adjusted R2, and within-class FDR for E, PV, and SOM.

Uses the Fig 6 per-neuron fits. Does not refit the networks.

``uv run python d_experiments/fig10_h2_by_population/a_summarize_h2_by_pop.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from drnn.data.rates import Rates

_FIG10 = Path(__file__).resolve().parent
_FIG6 = _FIG10.parent / "fig6_h2_exists"
_FIG7 = _FIG10.parent / "fig7_ei_disruption"
for _p in (_FIG6, _FIG7):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import RunRef, baseline_cue_on_active_mask, load_pv_som_model  # noqa: E402
from fit_h1_h2 import (  # noqa: E402
    ALPHA,
    _adj_r2,
    artifact_root,
    bh_fdr,
    f_test_h2_over_h1,
    h2_amplitude_phase,
    load_feature_npz,
    prep_features_path,
)

SOURCES: tuple[str, ...] = (
    "velocity_cue_ei_short_until_go",
    "velocity_pca_ei_short_until_go",
)
SEED = 44
POP_KEYS: tuple[str, ...] = ("e", "divisive", "subtractive")
DATA_DIR = _FIG10 / "data"
# Same pre-go window as the shaded band on Fig 10. Mean model rate, not Hz.
BASELINE_S: tuple[float, float] = (-0.4, 0.0)
# Small constant in the denominator. Model rates are order 0.1, not spikes/s.
BASELINE_EPS = 1e-3
# Drop neurons whose baseline rate is below this when averaging normalized load.
MIN_BASELINE = 0.02
SENSITIVITY_MIN_BASELINE: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05)
_BIN_WIDTH_SAMPLES = 20
_RATES_TAG = {
    "velocity_cue_ei_short_until_go": "cue_ei",
    "velocity_pca_ei_short_until_go": "pca_ei",
}


def _nested_from_stored(stored: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Nested H1 vs H1+H2 stats from a Fig 6 feature NPZ."""
    y = np.asarray(stored["population"], dtype=np.float64)
    y_h1 = np.asarray(stored["h1"], dtype=np.float64)
    y_full = np.asarray(stored["h1_h2"], dtype=np.float64)
    coef = np.asarray(stored["coef_H2"], dtype=np.float64)
    if y.shape != y_h1.shape or y.shape != y_full.shape:
        raise ValueError(
            f"prediction shapes {y.shape}, {y_h1.shape}, {y_full.shape} do not match"
        )
    if coef.shape != (7, y.shape[1]):
        raise ValueError(f"coef_H2 shape {coef.shape} != (7, {y.shape[1]})")
    a2 = coef[3]
    b2 = coef[4]
    amp2, phase2 = h2_amplitude_phase(a2, b2)
    h1 = {
        "residual_sum_sq": np.sum((y - y_h1) ** 2, axis=0),
        "adj_r2": _adj_r2(y, y_h1, n_params=5),
    }
    full = {
        "intercept": coef[0],
        "a1": coef[1],
        "b1": coef[2],
        "a2": a2,
        "b2": b2,
        "d1": coef[5],
        "e1": coef[6],
        "residual_sum_sq": np.sum((y - y_full) ** 2, axis=0),
        "adj_r2": _adj_r2(y, y_full, n_params=7),
        "amp2": amp2,
        "phase2": phase2,
        "h1_phase": np.arctan2(coef[2], coef[1]),
    }
    return f_test_h2_over_h1(h1, full, n_obs=int(y.shape[0]))


def _class_stats(pooled: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, float]:
    """Mean load, mean delta adjusted R2, and within-class BH-FDR."""
    n_active = int(np.sum(mask))
    if n_active == 0:
        return {
            "mean_h2_load": float("nan"),
            "mean_delta_adj_r2": float("nan"),
            "n_significant": 0.0,
            "n_active": 0.0,
            "frac_significant_fdr": float("nan"),
        }
    amp2 = np.asarray(pooled["amp2"], dtype=np.float64)[mask]
    delta = np.asarray(pooled["delta_adj_r2"], dtype=np.float64)[mask]
    p_value = np.asarray(pooled["p_value"], dtype=np.float64)[mask]
    reject, _p_fdr = bh_fdr(p_value, alpha=ALPHA)
    n_significant = int(np.sum(reject))
    return {
        "mean_h2_load": float(np.mean(amp2)),
        "mean_delta_adj_r2": float(np.mean(delta)),
        "n_significant": float(n_significant),
        "n_active": float(n_active),
        "frac_significant_fdr": float(n_significant / n_active),
    }


def kept_class_masks(run: RunRef) -> dict[str, np.ndarray]:
    """E, divisive (PV), and subtractive (SOM) masks on Fig 6 kept units.

    Fig 6 drops units with cue-on mean rate at or below the active cutoff.
    Stored coefficients follow that kept order.
    """
    model, _dataset, _config = load_pv_som_model(run, device=torch.device("cpu"))
    e_mask = np.asarray(model.e_mask.detach().cpu().numpy(), dtype=bool)
    pv_mask = np.asarray(model.pv_mask.detach().cpu().numpy(), dtype=bool)
    som_mask = np.asarray(model.som_mask.detach().cpu().numpy(), dtype=bool)
    if e_mask.shape != pv_mask.shape or e_mask.shape != som_mask.shape:
        raise ValueError("E, PV, and SOM masks have different lengths")
    covered = e_mask | pv_mask | som_mask
    if not np.all(covered):
        raise ValueError(f"{int((~covered).sum())} units are not E, PV, or SOM")
    if np.any(e_mask & pv_mask) or np.any(e_mask & som_mask) or np.any(pv_mask & som_mask):
        raise ValueError("E, PV, and SOM masks overlap")
    active = np.asarray(baseline_cue_on_active_mask(run), dtype=bool)
    if active.shape != e_mask.shape:
        raise ValueError(
            f"active mask length {active.shape[0]} != model units {e_mask.shape[0]}"
        )
    return {
        "e": e_mask[active],
        "divisive": pv_mask[active],
        "subtractive": som_mask[active],
    }


def _check_masks(masks: dict[str, np.ndarray], n_units: int, *, source: str) -> None:
    length = int(next(iter(masks.values())).shape[0])
    if length != n_units:
        raise ValueError(
            f"{source}: kept-unit mask length {length} != coef units {n_units}"
        )
    total = sum(int(masks[key].sum()) for key in POP_KEYS)
    if total != n_units:
        raise ValueError(f"{source}: class counts {total} != kept units {n_units}")


def _sliding_bin_paths(source: str, seed: int) -> list[Path]:
    root = artifact_root(source, run_seed=seed) / "features_dr718_sliding"
    paths = sorted(root.glob("bin_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No sliding feature NPZs in {root}")
    return paths


def _matched_ratio(y: np.ndarray, y_hat: np.ndarray) -> np.ndarray | None:
    """Per-neuron factor such that ``y = y_hat * ratio``, or None if the window mismatches."""
    den = np.sum(y_hat, axis=0)
    num = np.sum(y, axis=0)
    ratio = np.divide(num, den, out=np.full(y.shape[1], np.nan), where=np.abs(den) > 1e-8)
    pred = y_hat * ratio
    err = np.abs(y - pred)
    err[:, ~np.isfinite(ratio)] = 0.0
    if not np.isfinite(err).all() or float(np.max(err)) > 1e-6:
        return None
    return ratio


def _regression_scale(
    rt: np.ndarray,
    time_axis: np.ndarray,
    bin_paths: list[Path],
    active: np.ndarray,
) -> np.ndarray:
    """Map raw go-aligned rates onto the per-neuron scale used in the Fig 6 fits."""
    n_time = int(rt.shape[1])
    width = _BIN_WIDTH_SAMPLES
    if n_time < width:
        raise ValueError(f"aligned rates have {n_time} samples, bin width is {width}")
    centers = np.array(
        [float(time_axis[s : s + width].mean()) for s in range(n_time - width + 1)],
        dtype=np.float64,
    )
    ratios: list[np.ndarray] = []
    for path in bin_paths[::10]:
        stored = load_feature_npz(path)
        y = np.asarray(stored["population"], dtype=np.float64)
        t = float(np.asarray(stored["bin_time_s"]))
        start0 = int(np.argmin(np.abs(centers - t)))
        for start in range(max(0, start0 - 2), min(n_time - width, start0 + 2) + 1):
            y_hat = rt[:, start : start + width, :].mean(axis=1)[:, active]
            if y_hat.shape != y.shape:
                continue
            ratio = _matched_ratio(y, y_hat)
            if ratio is not None:
                ratios.append(ratio)
                break
    if not ratios:
        raise RuntimeError("No sliding bin matched the go-aligned rates")
    return np.nanmedian(np.stack(ratios, axis=0), axis=0)


def baseline_firing_rate(
    source: str,
    *,
    seed: int,
    active: np.ndarray,
    bin_paths: list[Path],
) -> np.ndarray:
    """Mean pre-go rate on the Fig 6 fit scale, one value per kept neuron.

    The average uses double-reach trials only, the same trials as the H2 fit.
    """
    tag = _RATES_TAG[source]
    rates = Rates(
        tag,  # type: ignore[arg-type]
        seed=seed,
        align="go",
        dr_range="7-18",
        softnorm=False,
        non_silent=False,
    )
    rt = np.asarray(rates.reach_trials("double"), dtype=np.float64)
    time_axis = np.asarray(rates.time_axis, dtype=np.float64)
    if rt.shape[2] != active.shape[0]:
        raise ValueError(
            f"{source}: rates n_units {rt.shape[2]} != active mask {active.shape[0]}"
        )
    scale = _regression_scale(rt, time_axis, bin_paths, active)
    t_mask = (time_axis >= BASELINE_S[0]) & (time_axis <= BASELINE_S[1])
    if int(t_mask.sum()) < 2:
        raise ValueError(f"Baseline window {BASELINE_S} has too few samples")
    raw = rt[:, t_mask, :].mean(axis=(0, 1))
    return raw[active] * scale


def _mean_normalized_load(
    amp2: np.ndarray,
    mask: np.ndarray,
    fr_base: np.ndarray,
    *,
    min_baseline: float,
) -> tuple[float, int]:
    """Mean of L_i / (FR_base + eps) for neurons in ``mask`` above ``min_baseline``."""
    use = mask & np.isfinite(fr_base) & (fr_base >= min_baseline)
    n_used = int(np.sum(use))
    if n_used == 0:
        return float("nan"), 0
    load = np.asarray(amp2, dtype=np.float64)[use] / (fr_base[use] + BASELINE_EPS)
    return float(np.mean(load)), n_used


def _print_prep(source: str, rows: dict[str, dict[str, float]]) -> None:
    print(f"[{source}] prep window")
    for key in POP_KEYS:
        row = rows[key]
        print(
            f"  {key:12s}  load={row['mean_h2_load']:.6f}  "
            f"norm={row['mean_h2_load_norm']:.4f}  "
            f"used={int(row['norm_n_used'])}/{int(row['n_active'])}  "
            f"delta_adj_r2={row['mean_delta_adj_r2']:.6f}  "
            f"sig={int(row['n_significant'])}/{int(row['n_active'])}"
        )


def _print_baseline(
    source: str,
    masks: dict[str, np.ndarray],
    fr_base: np.ndarray,
) -> None:
    print(
        f"[{source}] baseline {BASELINE_S[0]:.1f} to {BASELINE_S[1]:.1f} s, "
        f"eps={BASELINE_EPS:g}, plot threshold={MIN_BASELINE:g}"
    )
    for key in POP_KEYS:
        fr = fr_base[masks[key]]
        fr = fr[np.isfinite(fr)]
        if fr.size == 0:
            print(f"  {key:12s}  no finite baseline")
            continue
        print(
            f"  {key:12s}  n={fr.size}  median={float(np.median(fr)):.4f}  "
            f"p10={float(np.percentile(fr, 10)):.4f}  "
            f"p90={float(np.percentile(fr, 90)):.4f}"
        )


def summarize_source(source: str, *, seed: int = SEED) -> Path:
    """Write one NPZ of per-class timelines and prep-window scalars."""
    run = RunRef(tag=source, seed=seed, checkpoint="mse")
    masks = kept_class_masks(run)
    bin_paths = _sliding_bin_paths(source, seed)
    active = np.asarray(baseline_cue_on_active_mask(run), dtype=bool)
    fr_base = baseline_firing_rate(source, seed=seed, active=active, bin_paths=bin_paths)
    _print_baseline(source, masks, fr_base)
    n_bins = len(bin_paths)
    n_pop = len(POP_KEYS)
    bin_time_s = np.full(n_bins, np.nan, dtype=np.float64)
    mean_h2_load = np.full((n_bins, n_pop), np.nan, dtype=np.float64)
    mean_h2_load_norm = np.full((n_bins, n_pop), np.nan, dtype=np.float64)
    mean_delta_adj_r2 = np.full((n_bins, n_pop), np.nan, dtype=np.float64)
    frac_significant_fdr = np.full((n_bins, n_pop), np.nan, dtype=np.float64)
    n_significant = np.full((n_bins, n_pop), np.nan, dtype=np.float64)
    n_active = np.full(n_pop, np.nan, dtype=np.float64)
    norm_n_used = np.full(n_pop, np.nan, dtype=np.float64)

    for i, path in enumerate(bin_paths):
        stored = load_feature_npz(path)
        pooled = _nested_from_stored(stored)
        n_units = int(pooled["amp2"].shape[0])
        if i == 0:
            _check_masks(masks, n_units, source=source)
        bin_time_s[i] = float(np.asarray(stored["bin_time_s"]))
        for j, key in enumerate(POP_KEYS):
            stats = _class_stats(pooled, masks[key])
            norm, n_used = _mean_normalized_load(
                pooled["amp2"], masks[key], fr_base, min_baseline=MIN_BASELINE
            )
            mean_h2_load[i, j] = stats["mean_h2_load"]
            mean_h2_load_norm[i, j] = norm
            mean_delta_adj_r2[i, j] = stats["mean_delta_adj_r2"]
            frac_significant_fdr[i, j] = stats["frac_significant_fdr"]
            n_significant[i, j] = stats["n_significant"]
            n_active[j] = stats["n_active"]
            norm_n_used[j] = float(n_used)

    order = np.argsort(bin_time_s)
    bin_time_s = bin_time_s[order]
    mean_h2_load = mean_h2_load[order]
    mean_h2_load_norm = mean_h2_load_norm[order]
    mean_delta_adj_r2 = mean_delta_adj_r2[order]
    frac_significant_fdr = frac_significant_fdr[order]
    n_significant = n_significant[order]

    prep_stored = load_feature_npz(
        prep_features_path(source, dr_range="7-18", run_seed=seed)
    )
    prep_pooled = _nested_from_stored(prep_stored)
    _check_masks(masks, int(prep_pooled["amp2"].shape[0]), source=source)
    prep_rows = {key: _class_stats(prep_pooled, masks[key]) for key in POP_KEYS}
    for key in POP_KEYS:
        norm, n_used = _mean_normalized_load(
            prep_pooled["amp2"], masks[key], fr_base, min_baseline=MIN_BASELINE
        )
        prep_rows[key]["mean_h2_load_norm"] = norm
        prep_rows[key]["norm_n_used"] = float(n_used)
    _print_prep(source, prep_rows)

    n_thr = len(SENSITIVITY_MIN_BASELINE)
    prep_norm_by_thr = np.full((n_thr, n_pop), np.nan, dtype=np.float64)
    prep_n_used_by_thr = np.full((n_thr, n_pop), np.nan, dtype=np.float64)
    print(f"[{source}] sensitivity: prep mean normalized load by minimum baseline")
    for i_thr, thr in enumerate(SENSITIVITY_MIN_BASELINE):
        parts: list[str] = []
        for j, key in enumerate(POP_KEYS):
            norm, n_used = _mean_normalized_load(
                prep_pooled["amp2"], masks[key], fr_base, min_baseline=thr
            )
            prep_norm_by_thr[i_thr, j] = norm
            prep_n_used_by_thr[i_thr, j] = float(n_used)
            parts.append(f"{key}={norm:.3f} ({n_used}/{int(n_active[j])})")
        print(f"  min_baseline={thr:g}  " + "  ".join(parts))

    out = DATA_DIR / f"{source}_seed{seed:04d}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        source=np.asarray(source),
        seed=np.int64(seed),
        populations=np.asarray(POP_KEYS),
        bin_time_s=bin_time_s,
        mean_h2_load=mean_h2_load,
        mean_h2_load_norm=mean_h2_load_norm,
        norm_n_used=norm_n_used,
        fr_base=np.asarray(fr_base, dtype=np.float64),
        baseline_s=np.asarray(BASELINE_S, dtype=np.float64),
        baseline_eps=np.float64(BASELINE_EPS),
        min_baseline=np.float64(MIN_BASELINE),
        sensitivity_min_baseline=np.asarray(SENSITIVITY_MIN_BASELINE, dtype=np.float64),
        prep_mean_h2_load_norm_by_threshold=prep_norm_by_thr,
        prep_n_used_by_threshold=prep_n_used_by_thr,
        mean_delta_adj_r2=mean_delta_adj_r2,
        frac_significant_fdr=frac_significant_fdr,
        n_significant=n_significant,
        n_active=n_active,
        prep_mean_h2_load=np.asarray(
            [prep_rows[key]["mean_h2_load"] for key in POP_KEYS], dtype=np.float64
        ),
        prep_mean_h2_load_norm=np.asarray(
            [prep_rows[key]["mean_h2_load_norm"] for key in POP_KEYS], dtype=np.float64
        ),
        prep_mean_delta_adj_r2=np.asarray(
            [prep_rows[key]["mean_delta_adj_r2"] for key in POP_KEYS], dtype=np.float64
        ),
        prep_frac_significant_fdr=np.asarray(
            [prep_rows[key]["frac_significant_fdr"] for key in POP_KEYS], dtype=np.float64
        ),
        prep_n_significant=np.asarray(
            [prep_rows[key]["n_significant"] for key in POP_KEYS], dtype=np.float64
        ),
        prep_n_active=np.asarray(
            [prep_rows[key]["n_active"] for key in POP_KEYS], dtype=np.float64
        ),
    )
    print(f"Wrote {out}")
    return out


def main() -> None:
    for source in SOURCES:
        summarize_source(source, seed=SEED)


if __name__ == "__main__":
    main()
