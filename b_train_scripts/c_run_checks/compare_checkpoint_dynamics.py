#!/usr/bin/env python3
"""Load MSE vs CCA checkpoints: recurrent J, Schur stats, prep/movement Jacobians."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from drnn.analysis.binding.schur_nonnormal import analyze_schur_nonnormal, schur_stats_to_dict
from drnn.analysis.excitatory_subset import excitatory_mask_from_checkpoint
from drnn.constants import resolve_output_tag_from_run_dir, rnn_artifact_in_run_dir
from drnn.models.ei_rnn import ei_hidden_step
from drnn.data.rates import Rates
from drnn.data.data_utils import mo_bin_index
from drnn.utils import save_figure

from weights_report import (
    CONN_THRESHOLD_DEFAULT,
    _j_matrix,
    _load_model,
    _spectrum_summary,
    _type_to_type_blocks,
    TOP_EIGS,
)


def _ei_step(model: torch.nn.Module, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """One hidden update. Same step as ``EIRNN.forward``."""
    return ei_hidden_step(model, x, u)


@torch.no_grad()
def _mean_hidden_states(
    x: np.ndarray,
    go_indices: np.ndarray,
    *,
    phase: str,
) -> np.ndarray:
    """Mean hidden x over trials for prep (cue→go) or movement (go→end)."""
    mo = mo_bin_index()
    states: list[np.ndarray] = []
    for i in range(x.shape[0]):
        go = int(go_indices[i])
        if phase == "prep":
            t0, t1 = 0, max(go, 1)
        elif phase == "movement":
            t0, t1 = max(go, mo), x.shape[1]
        else:
            raise ValueError(phase)
        if t1 <= t0:
            continue
        states.append(x[i, t0:t1].mean(axis=0))
    if not states:
        return np.zeros(x.shape[-1], dtype=np.float64)
    return np.stack(states, axis=0).mean(axis=0)


def _jacobian_at_state(model: torch.nn.Module, x_mean: np.ndarray, u_zero: bool = True) -> np.ndarray:
    device = next(model.parameters()).device
    h = model.hidden_size
    n_in = model.B.shape[1]
    x0 = torch.tensor(x_mean, dtype=torch.float32, device=device).unsqueeze(0)
    u = torch.zeros(1, n_in, device=device) if u_zero else torch.zeros(1, n_in, device=device)
    x0 = x0.requires_grad_(True)

    def f(inp: torch.Tensor) -> torch.Tensor:
        return _ei_step(model, inp.unsqueeze(0), u).squeeze(0)

    jac = torch.autograd.functional.jacobian(f, x0.squeeze(0))
    return jac.detach().cpu().numpy()


def _linear_stats(jac: np.ndarray, *, label: str) -> dict[str, Any]:
    eigs = np.linalg.eigvals(jac)
    sr = float(np.max(np.abs(eigs)))
    persistent = int(np.sum(eigs.real > -5))
    oscillatory = int(np.sum((eigs.real > -5) & (np.abs(eigs.imag) > 0.1)))
    order = np.argsort(-np.abs(eigs))
    top = eigs[order[:8]]
    return {
        "label": label,
        "spectral_radius": sr,
        "n_persistent": persistent,
        "n_oscillatory": oscillatory,
        "top_eigenvalues": [
            {"real": float(z.real), "imag": float(z.imag), "abs": float(abs(z))} for z in top
        ],
    }


def _plot_j_spectra(
    eigs_mse: np.ndarray,
    eigs_cca: np.ndarray,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(eigs_mse.real, eigs_mse.imag, s=12, alpha=0.5, c="#2166ac", label="MSE ckpt J")
    ax.scatter(eigs_cca.real, eigs_cca.imag, s=12, alpha=0.5, c="#b2182b", label="CCA ckpt J")
    mx = max(
        float(np.max(np.abs(eigs_mse.real))),
        float(np.max(np.abs(eigs_cca.real))),
        float(np.max(np.abs(eigs_mse.imag))),
        float(np.max(np.abs(eigs_cca.imag))),
        0.5,
    )
    ax.plot([-mx, mx], [-mx, mx], "k--", alpha=0.2, lw=0.8)
    ax.plot([-mx, mx], [mx, -mx], "k--", alpha=0.2, lw=0.8)
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    ax.axvline(0, color="k", lw=0.5, alpha=0.3)
    ax.set_xlabel("Re(λ)")
    ax.set_ylabel("Im(λ)")
    ax.set_title("Recurrent J eigenvalues (effective_J)")
    ax.legend()
    ax.set_aspect("equal", adjustable="box")
    save_figure(fig, save_path)
    plt.close(fig)


def _plot_jac_spectra(
    jac_mse: np.ndarray,
    jac_cca: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    em = np.linalg.eigvals(jac_mse)
    ec = np.linalg.eigvals(jac_cca)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(em.real, em.imag, s=14, alpha=0.55, c="#2166ac", label="MSE")
    ax.scatter(ec.real, ec.imag, s=14, alpha=0.55, c="#b2182b", label="CCA")
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    ax.axvline(0, color="k", lw=0.5, alpha=0.3)
    ax.axvline(1.0, color="gray", ls=":", alpha=0.5, label="unit circle")
    circ = plt.Circle((0, 0), 1.0, fill=False, color="gray", ls=":", alpha=0.5)
    ax.add_patch(circ)
    ax.set_xlabel("Re(λ) (discrete step)")
    ax.set_ylabel("Im(λ)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="box")
    save_figure(fig, save_path)
    plt.close(fig)


def analyze_run(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    tag = resolve_output_tag_from_run_dir(run_dir)
    mse_ckpt = rnn_artifact_in_run_dir(tag, "checkpoint", run_dir)
    cca_ckpt = run_dir / "best_cca.pth"
    device = torch.device("cpu")

    models: dict[str, Any] = {}
    for name, ckpt in (("mse", mse_ckpt), ("cca", cca_ckpt)):
        model = _load_model(run_dir, tag, ckpt, device)
        model.eval()
        j = _j_matrix(model)
        try:
            exc_mask = excitatory_mask_from_checkpoint(ckpt)
        except (ValueError, KeyError):
            pop = model.unit_population.detach().cpu().numpy()
            exc_mask = pop > 0
        schur = schur_stats_to_dict(analyze_schur_nonnormal(j, exc_mask))
        spectrum = _spectrum_summary(j, TOP_EIGS)
        type_blocks = _type_to_type_blocks(j, model, exc_mask, CONN_THRESHOLD_DEFAULT)
        models[name] = {
            "checkpoint": str(ckpt),
            "model": model,
            "J": j,
            "spectrum": spectrum,
            "schur": schur,
            "type_blocks": type_blocks,
        }

    j_mse = models["mse"]["J"]
    j_cca = models["cca"]["J"]
    delta_j = j_cca - j_mse
    j_diff = {
        "frobenius": float(np.linalg.norm(delta_j, ord="fro")),
        "rel_frobenius": float(np.linalg.norm(delta_j, ord="fro") / (np.linalg.norm(j_mse, ord="fro") + 1e-12)),
        "max_abs": float(np.max(np.abs(delta_j))),
    }

    eigs_mse = np.linalg.eigvals(j_mse)
    eigs_cca = np.linalg.eigvals(j_cca)

    roll_mse = Rates.from_rollout_npz(tag, rollout_path=run_dir / f"{tag}_rollout.npz")
    x = roll_mse.trials_first("x")
    go = np.asarray(roll_mse.go_indices, dtype=np.int32)
    mean_prep = _mean_hidden_states(x, go, phase="prep")
    mean_move = _mean_hidden_states(x, go, phase="movement")

    jac_stats: dict[str, Any] = {}
    jac_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for phase, x_mean in (("prep", mean_prep), ("movement", mean_move)):
        jac_stats[phase] = {}
        jm = _jacobian_at_state(models["mse"]["model"], x_mean)
        jc = _jacobian_at_state(models["cca"]["model"], x_mean)
        jac_arrays[phase] = (jm, jc)
        jac_stats[phase]["mse"] = _linear_stats(jm, label="mse")
        jac_stats[phase]["cca"] = _linear_stats(jc, label="cca")

    out_dir = run_dir / "analysis"
    fig_dir = run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    _plot_j_spectra(eigs_mse, eigs_cca, fig_dir / "recurrent_J_eigenvalues_mse_vs_cca.svg")
    _plot_jac_spectra(
        jac_arrays["prep"][0],
        jac_arrays["prep"][1],
        "Discrete Jacobian at mean prep state (u=0)",
        fig_dir / "recurrent_jacobian_prep_mse_vs_cca.svg",
    )
    _plot_jac_spectra(
        jac_arrays["movement"][0],
        jac_arrays["movement"][1],
        "Discrete Jacobian at mean movement state (u=0)",
        fig_dir / "recurrent_jacobian_movement_mse_vs_cca.svg",
    )

    report = {
        "run_dir": str(run_dir),
        "tag": tag,
        "J_difference": j_diff,
        "mse": {k: v for k, v in models["mse"].items() if k not in ("model", "J")},
        "cca": {k: v for k, v in models["cca"].items() if k not in ("model", "J")},
        "jacobian_discrete_u0": jac_stats,
        "mean_hidden_norm": {"prep": float(np.linalg.norm(mean_prep)), "movement": float(np.linalg.norm(mean_move))},
    }
    out_path = out_dir / "recurrent_dynamics_mse_vs_cca.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    report = analyze_run(args.run_dir)
    print(json.dumps(
        {
            "J_rel_fro_diff": report["J_difference"]["rel_frobenius"],
            "mse_spectral_radius_J": report["mse"]["spectrum"]["spectral_radius"],
            "cca_spectral_radius_J": report["cca"]["spectrum"]["spectral_radius"],
            "prep_jac_sr": {
                "mse": report["jacobian_discrete_u0"]["prep"]["mse"]["spectral_radius"],
                "cca": report["jacobian_discrete_u0"]["prep"]["cca"]["spectral_radius"],
            },
            "movement_jac_sr": {
                "mse": report["jacobian_discrete_u0"]["movement"]["mse"]["spectral_radius"],
                "cca": report["jacobian_discrete_u0"]["movement"]["cca"]["spectral_radius"],
            },
            "json": str(args.run_dir.resolve() / "analysis" / "recurrent_dynamics_mse_vs_cca.json"),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
