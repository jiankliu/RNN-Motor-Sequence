#!/usr/bin/env python3
"""Martorell-style dynamical regime metrics for trained EI RNNs.

Caveats (phenotypic proxies, not full DMFT):
- Task-trained weights + post-go autonomous continuation differ from the paper's random networks.
- Divisive PV breaks a literal two-population DMFT map; block stats are exploratory.
- ISN tests use a Tsodyks-style PV ``bx`` bump; divisive PV is not the paper's subtractive I model.
- Labels are hypothesis-generating; tune thresholds after inspecting JSON for one seed.

``uv run python a_run_regime_metrics.py --run-seed 44 --tags velocity_pca_ei_short_until_go``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy.signal import hilbert

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from fig8_common import (  # noqa: E402
    ALL_TAGS,
    ANALYSIS_BINS,
    AUTONOMOUS_ANALYSIS_S,
    AUTONOMOUS_TOTAL_BINS,
    CLASSIFIER_VERSION,
    DEFAULT_CHECKPOINT,
    LYAPUNOV_RENORM,
    LYAPUNOV_REPLICATES,
    LYAPUNOV_STEPS,
    POST_GO_END_S,
    POST_GO_START_S,
    POST_MO_BINS,
    POST_MO_S,
    RunRef,
    add_run_cli,
    coerce_run,
    iter_runs_from_args,
    load_pv_som_model,
    metrics_json_path,
    metrics_npz_path,
)
from ei_dynamics import (  # noqa: E402
    autonomous_rates,
    ei_step,
    estimate_lyapunov_exponent,
    jacobian_at_state,
    linear_stats,
)
from isn_analysis import assess_isn  # noqa: E402
from drnn.constants import rnn_rollout_checkpoint_path  # noqa: E402
from drnn.data.rates import Rates  # noqa: E402

from weights_report import (  # noqa: E402
    CONN_THRESHOLD_DEFAULT,
    TOP_EIGS,
    _j_matrix,
    _spectrum_summary,
    _type_to_type_blocks,
)

RegimeLabel = Literal["Q", "AC", "PA", "STR", "UNCERTAIN"]

# --- martorell4_v1 thresholds (documented in output JSON) ---
M_Q = 0.02
Q_Q = 0.005
M_PA = 0.08
M_NEAR_ZERO = 0.04
Q_AC = 0.02
LYAP_CHAOS = 0.5
LYAP_STABLE = 0.05
R_STR = 0.35
FFT_PEAK_STR = 15.0


def classifier_thresholds() -> dict[str, float]:
    return {
        "M_Q": M_Q,
        "Q_Q": Q_Q,
        "M_PA": M_PA,
        "M_NEAR_ZERO": M_NEAR_ZERO,
        "Q_AC": Q_AC,
        "LYAP_CHAOS": LYAP_CHAOS,
        "LYAP_STABLE": LYAP_STABLE,
        "R_STR": R_STR,
        "FFT_PEAK_STR": FFT_PEAK_STR,
    }


def classify_regime(
    *,
    m_global: float,
    q_var: float,
    lyap: float,
    kuramoto_r: float,
    fft_peak_ratio: float,
) -> RegimeLabel:
    th = classifier_thresholds()
    low_m = m_global < th["M_Q"]
    low_q = q_var < th["Q_Q"]
    stable = lyap < th["LYAP_STABLE"]
    chaotic = lyap > th["LYAP_CHAOS"]
    structured = kuramoto_r > th["R_STR"] or fft_peak_ratio > th["FFT_PEAK_STR"]

    if structured:
        return "STR"
    if low_m and low_q and stable:
        return "Q"
    if m_global > th["M_PA"] and not chaotic:
        return "PA"
    if m_global < th["M_NEAR_ZERO"] and q_var > th["Q_AC"] and chaotic:
        return "AC"
    if chaotic and not structured:
        return "AC"
    if m_global > th["M_PA"]:
        return "PA"
    return "UNCERTAIN"


def _population_masks(model: torch.nn.Module) -> tuple[np.ndarray, np.ndarray]:
    pop = model.unit_population.detach().cpu().numpy()
    exc = pop > 0
    inh = ~exc
    return exc, inh


def _kuramoto_order(pop_mean: np.ndarray) -> float:
    """Order parameter R from Hilbert phase of a 1D mean rate trace."""
    if pop_mean.size < 8:
        return 0.0
    analytic = hilbert(pop_mean - pop_mean.mean())
    phases = np.angle(analytic)
    return float(np.abs(np.mean(np.exp(1j * phases))))


def _fft_peak_ratio(trace: np.ndarray, sample_hz: float) -> tuple[float, float]:
    if trace.size < 16:
        return 0.0, 0.0
    x = trace - trace.mean()
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_hz)
    if spec.size <= 1:
        return 0.0, 0.0
    spec[0] = 0.0
    idx = int(np.argmax(spec))
    peak = float(spec[idx])
    mean_spec = float(spec.mean()) + 1e-12
    return float(freqs[idx]), peak / mean_spec


def _mean_pairwise_corr(rates: np.ndarray, max_units: int = 80) -> float:
    """Mean off-diagonal correlation across units (time concatenated over trials)."""
    n_trials, n_time, n_units = rates.shape
    flat = rates.reshape(n_trials * n_time, n_units)
    if n_units > max_units:
        rng = np.random.default_rng(0)
        cols = rng.choice(n_units, size=max_units, replace=False)
        flat = flat[:, cols]
    c = np.corrcoef(flat, rowvar=False)
    if c.ndim < 2:
        return 0.0
    n = c.shape[0]
    off = c[np.triu_indices(n, k=1)]
    return float(np.nanmean(np.abs(off)))


def _block_proxies(type_blocks: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, stats in type_blocks.items():
        out[f"{name}_mean_abs"] = float(stats.get("mean_abs", 0.0))
    eee = out.get("e_to_e_mean_abs", 1e-12)
    pv_e = out.get("pv_to_e_mean_abs", 0.0)
    som_e = out.get("som_to_e_mean_abs", 0.0)
    out["inh_asymmetry_proxy"] = float((pv_e - som_e) / (eee + 1e-12))
    return out


def _phase_proxy_axes(j_fro: float, g: float, inh_asym: float, sr_j: float) -> dict[str, float]:
    return {
        "inv_gain_fro": float(1.0 / (max(g, 1e-6) * j_fro + 1e-12)),
        "spectral_radius_J": sr_j,
        "inh_asymmetry_proxy": inh_asym,
    }


def analyze_run(run: RunRef, *, force: bool = False) -> dict[str, Any]:
    out_json = metrics_json_path(run)
    if out_json.is_file() and not force:
        return json.loads(out_json.read_text(encoding="utf-8"))

    rollout_path = rnn_rollout_checkpoint_path(
        run.tag, checkpoint=run.checkpoint, run_dir=run.run_dir
    )
    if not rollout_path.is_file():
        raise FileNotFoundError(f"Missing rollout: {rollout_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = coerce_run(run)
    model, _dataset, config = load_pv_som_model(ckpt, device=device)
    model.eval()

    j = _j_matrix(model)
    pop = model.unit_population.detach().cpu().numpy()
    exc_mask = pop > 0
    spectrum = _spectrum_summary(j, TOP_EIGS)
    type_blocks = _type_to_type_blocks(j, model, exc_mask, CONN_THRESHOLD_DEFAULT)
    block_px = _block_proxies(type_blocks)
    g = float(getattr(model, "g", getattr(config, "g", 1.5)))
    j_fro = float(np.linalg.norm(j, ord="fro"))
    phase_px = _phase_proxy_axes(j_fro, g, block_px["inh_asymmetry_proxy"], spectrum["spectral_radius"])

    rates_obj = Rates.from_rollout_npz(run.tag, rollout_path=rollout_path)
    x_trials = rates_obj.trials_first("x")
    go = np.asarray(rates_obj.go_indices, dtype=np.int32)
    n_trials, n_time, _ = x_trials.shape
    sample_hz = float(rates_obj.sample_hz)

    exc_np, inh_np = _population_masks(model)
    x0_list: list[torch.Tensor] = []
    bridge_note = "autonomous_from_go"
    for i in range(n_trials):
        go_i = int(go[i])
        go_i = min(max(go_i, 0), n_time - 1)
        x0_list.append(torch.tensor(x_trials[i, go_i], dtype=torch.float32, device=device))
    x0 = torch.stack(x0_list, dim=0)

    with torch.no_grad():
        rates_all = autonomous_rates(model, x0, AUTONOMOUS_TOTAL_BINS)
    rates_np = rates_all.detach().cpu().numpy()
    t1 = POST_MO_BINS + ANALYSIS_BINS
    analysis = rates_np[:, POST_MO_BINS:t1, :]
    if analysis.shape[1] != ANALYSIS_BINS:
        raise RuntimeError(
            f"Analysis window has {analysis.shape[1]} bins; expected {ANALYSIS_BINS} "
            f"({POST_GO_START_S}–{POST_GO_END_S} s post-go)"
        )

    pop_mean_trials = analysis.mean(axis=2)
    pop_mean = pop_mean_trials.mean(axis=0)
    m_global = float(analysis.mean())
    m_e = float(analysis[:, :, exc_np].mean())
    m_i = float(analysis[:, :, inh_np].mean())
    q_var = float(np.mean(np.var(analysis, axis=1)))
    mean_corr = _mean_pairwise_corr(analysis)
    kuramoto_r = _kuramoto_order(pop_mean)
    peak_hz, fft_ratio = _fft_peak_ratio(pop_mean, sample_hz)

    u_zero = torch.zeros(x0.shape[0], model.B.shape[1], device=device)
    with torch.no_grad():
        x_seg = x0.clone()
        for _ in range(POST_MO_BINS):
            x_seg = ei_step(model, x_seg, u_zero)
        x_op_mean = x_seg.mean(dim=0).detach().cpu().numpy()
        x_lyap_start = x_seg[:1].clone()
        xs: list[np.ndarray] = []
        for step in range(POST_MO_BINS, AUTONOMOUS_TOTAL_BINS):
            x_seg = ei_step(model, x_seg, u_zero)
            if step < t1:
                xs.append(x_seg.detach().cpu().numpy())
        x_analysis_mean = np.mean(np.stack(xs, axis=0), axis=(0, 1))

    lyap = estimate_lyapunov_exponent(
        model,
        x_lyap_start,
        n_steps=LYAPUNOV_STEPS,
        renorm=LYAPUNOV_RENORM,
        n_replicates=LYAPUNOV_REPLICATES,
    )

    jac = jacobian_at_state(model, x_analysis_mean, u_zero=True)
    jac_stats = linear_stats(jac)

    isn_report = assess_isn(model, x_op_mean)

    regime = classify_regime(
        m_global=m_global,
        q_var=q_var,
        lyap=lyap,
        kuramoto_r=kuramoto_r,
        fft_peak_ratio=fft_ratio,
    )

    payload: dict[str, Any] = {
        "tag": run.tag,
        "seed": run.seed,
        "checkpoint": run.checkpoint,
        "run_dir": str(run.run_dir),
        "rollout_path": str(rollout_path),
        "classifier_version": CLASSIFIER_VERSION,
        "classifier_thresholds": classifier_thresholds(),
        "timing": {
            "post_go_window_s": [POST_GO_START_S, POST_GO_END_S],
            "post_mo_s": POST_MO_S,
            "analysis_s": AUTONOMOUS_ANALYSIS_S,
            "autonomous_total_s": POST_GO_END_S,
            "bridge": bridge_note,
            "n_trials": n_trials,
        },
        "regime": regime,
        "weights": {
            "spectrum_J": spectrum,
            "type_blocks": type_blocks,
            "block_proxies": block_px,
            "phase_proxy": phase_px,
            "g": g,
            "j_frobenius": j_fro,
        },
        "dynamics": {
            "m_global": m_global,
            "m_exc": m_e,
            "m_inh": m_i,
            "q_var": q_var,
            "mean_abs_pairwise_corr": mean_corr,
            "kuramoto_r": kuramoto_r,
            "fft_peak_hz": peak_hz,
            "fft_peak_ratio": fft_ratio,
            "lyapunov_exponent": lyap,
        },
        "jacobian_u0": jac_stats,
        "isn": isn_report,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    npz_path = metrics_npz_path(run)
    np.savez(
        npz_path,
        pop_mean_trace=pop_mean.astype(np.float64),
        analysis_rates=analysis.astype(np.float32),
        x_analysis_mean=x_analysis_mean.astype(np.float64),
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_cli(parser)
    parser.add_argument("--run-seed", type=int, default=None, help="Single RNN seed (overrides --seeds)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not getattr(args, "tag", None) and not getattr(args, "tags", None):
        args.tags = list(ALL_TAGS)
    runs = iter_runs_from_args(args)
    errors: list[str] = []
    for run in runs:
        try:
            result = analyze_run(run, force=args.force)
            isn_l = result["isn"]["classification"]["label"]
            print(
                f"{run.label}: regime={result['regime']}  ISN={isn_l}  "
                f"M={result['dynamics']['m_global']:.4f}  lyap={result['dynamics']['lyapunov_exponent']:.3f}"
            )
        except FileNotFoundError as exc:
            errors.append(f"{run.label}: {exc}")
            print(f"SKIP {run.label}: {exc}", file=sys.stderr)
        except Exception as exc:
            errors.append(f"{run.label}: {exc}")
            raise
    if errors and len(errors) == len(runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
