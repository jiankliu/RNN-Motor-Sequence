#!/usr/bin/env python3
"""Recurrent weight report: spectrum, Schur stats, per-unit and type-to-type connectivity."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch

from drnn.analysis.binding.schur_nonnormal import analyze_schur_nonnormal, schur_stats_to_dict
from drnn.analysis.excitatory_subset import excitatory_mask_from_checkpoint
from drnn.constants import resolve_output_tag_from_run_dir, rnn_artifact_in_run_dir
from drnn.models import build_rnn_from_config, load_state_dict_checkpoint
from drnn.models.sussillo_trainer import SussilloTrainConfig
from drnn.models.velocity_runs import build_grid_dataset

N_PCA = 6
TOP_EIGS = 8
CONN_THRESHOLD_DEFAULT = 1e-3

RolloutKind = Literal["mse", "cca"]

J_BLOCK_SPECS: list[tuple[str, str, str]] = [
    ("e_to_e", "e", "e"),
    ("e_to_pv", "pv", "e"),
    ("e_to_som", "som", "e"),
    ("pv_to_e", "e", "pv"),
    ("pv_to_pv", "pv", "pv"),
    ("pv_to_som", "som", "pv"),
    ("som_to_e", "e", "som"),
    ("som_to_pv", "pv", "som"),
    ("som_to_som", "som", "som"),
]

EI_BLOCK_SPECS: list[tuple[str, str, str]] = [
    ("e_to_e", "exc", "exc"),
    ("e_to_i", "inh", "exc"),
    ("i_to_e", "exc", "inh"),
    ("i_to_i", "inh", "inh"),
]


def _mask_for_pop(model: torch.nn.Module, kind: str) -> np.ndarray:
    pop = model.unit_population.detach().cpu().numpy()
    if kind == "e":
        return pop > 0
    if kind == "pv":
        return pop == model.POP_PV
    if kind == "som":
        return pop == model.POP_SOM
    raise ValueError(kind)


def _mask_ei_simple(exc_mask: np.ndarray, kind: str) -> np.ndarray:
    if kind == "exc":
        return exc_mask
    if kind == "inh":
        return ~exc_mask
    raise ValueError(kind)


def _block_mask_outer(post: np.ndarray, pre: np.ndarray) -> np.ndarray:
    return np.outer(post, pre)


def _block_mask_pvsom(model: torch.nn.Module, post_kind: str, pre_kind: str) -> np.ndarray:
    return _block_mask_outer(_mask_for_pop(model, post_kind), _mask_for_pop(model, pre_kind))


def _summarize_block(vals: np.ndarray, n_edges: int, threshold: float) -> dict[str, Any]:
    if vals.size == 0:
        return {
            "n_edges": 0,
            "n_above_threshold": 0,
            "fraction_above_threshold": 0.0,
            "abs_sum": 0.0,
            "mean_abs": 0.0,
            "median_abs": 0.0,
            "mean_signed": 0.0,
        }
    abs_v = np.abs(vals)
    n_above = int((abs_v >= threshold).sum())
    return {
        "n_edges": int(n_edges),
        "n_above_threshold": n_above,
        "fraction_above_threshold": float(n_above / n_edges) if n_edges else 0.0,
        "abs_sum": float(abs_v.sum()),
        "mean_abs": float(abs_v.mean()),
        "median_abs": float(np.median(abs_v)),
        "mean_signed": float(vals.mean()),
    }


def _type_to_type_blocks(
    j: np.ndarray,
    model: torch.nn.Module,
    exc_mask: np.ndarray | None,
    threshold: float,
) -> dict[str, Any]:
    blocks: dict[str, Any] = {}
    if hasattr(model, "unit_population"):
        for name, post_k, pre_k in J_BLOCK_SPECS:
            m = _block_mask_pvsom(model, post_k, pre_k)
            blocks[name] = _summarize_block(j[m], int(m.sum()), threshold)
        return blocks

    if exc_mask is None:
        return blocks
    for name, post_k, pre_k in EI_BLOCK_SPECS:
        m = _block_mask_outer(
            _mask_ei_simple(exc_mask, post_k),
            _mask_ei_simple(exc_mask, pre_k),
        )
        blocks[name] = _summarize_block(j[m], int(m.sum()), threshold)
    return blocks


def _resolve_cell(tag: str):
    from drnn.models.velocity_runs import GRID_CELLS

    for cell in GRID_CELLS:
        if tag == cell.output_tag or tag.startswith(f"{cell.output_tag}_"):
            return cell
    raise ValueError(f"Unknown tag {tag!r}")


def _config_from_history(hist: dict[str, Any] | None, cell) -> SussilloTrainConfig:
    field_names = {f.name for f in fields(SussilloTrainConfig)}
    raw = dict(hist.get("config", {})) if hist else {}
    payload = {k: v for k, v in raw.items() if k in field_names}
    if cell.arch == "ei" and not payload.get("dale_pv_som"):
        payload["dale_pv_som"] = True
    if "hidden_size" not in payload:
        payload["hidden_size"] = 200
    if "tau" not in payload:
        payload["tau"] = 0.05
    return SussilloTrainConfig(**payload)


def _load_model(run_dir: Path, tag: str, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    cell = _resolve_cell(tag)
    hist_path = rnn_artifact_in_run_dir(tag, "history_json", run_dir)
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else None
    config = _config_from_history(hist, cell)

    dataset, _ = build_grid_dataset(cell, n_pca_components=N_PCA)
    sample = dataset[0]
    n_in = int(sample["input"].shape[-1])
    n_out = int(sample["target"].shape[-1])
    model = build_rnn_from_config(config, n_in, n_out, device)
    load_state_dict_checkpoint(model, checkpoint)
    return model


def _j_matrix(model: torch.nn.Module) -> np.ndarray:
    j = model.effective_J if hasattr(model, "effective_J") else model.J
    return j.detach().cpu().numpy()


def _spectrum_summary(j: np.ndarray, top_k: int) -> dict[str, Any]:
    eigs = np.linalg.eigvals(j)
    order = np.argsort(-np.abs(eigs))
    top = eigs[order[:top_k]]
    sr = float(np.max(np.abs(eigs)))
    stable = int(np.sum(eigs.real < 0))
    unstable = int(np.sum(eigs.real > 0))
    return {
        "spectral_radius": sr,
        "frobenius_norm": float(np.linalg.norm(j, ord="fro")),
        "n_stable": stable,
        "n_unstable": unstable,
        "top_eigenvalues": [
            {"real": float(z.real), "imag": float(z.imag), "abs": float(abs(z))} for z in top
        ],
    }


def _per_unit_connectivity(j: np.ndarray, threshold: float) -> dict[str, Any]:
    abs_j = np.abs(j)
    out_deg = (abs_j >= threshold).sum(axis=1)
    in_deg = (abs_j >= threshold).sum(axis=0)
    out_strength = abs_j.sum(axis=1)
    in_strength = abs_j.sum(axis=0)
    hub_out = int(np.argmax(out_deg))
    hub_in = int(np.argmax(in_deg))
    return {
        "threshold": threshold,
        "out_degree_median": float(np.median(out_deg)),
        "in_degree_median": float(np.median(in_deg)),
        "out_degree_max": int(out_deg.max()),
        "in_degree_max": int(in_deg.max()),
        "hub_out_unit": hub_out,
        "hub_in_unit": hub_in,
        "out_strength_median": float(np.median(out_strength)),
        "in_strength_median": float(np.median(in_strength)),
    }


def _format_type_block_lines(type_blocks: dict[str, Any], threshold: float) -> list[str]:
    lines = [
        "",
        "== Neuron type → neuron type (post rows, pre columns) ==",
        f"threshold |J|: {threshold}",
    ]
    for name, stats in type_blocks.items():
        post, pre = name.split("_to_", 1)
        lines.append(
            f"  {post} → {pre}: edges={stats['n_edges']} "
            f"conn={stats['n_above_threshold']} ({stats['fraction_above_threshold']:.3g}) "
            f"|J| sum={stats['abs_sum']:.6g} mean={stats['mean_abs']:.6g} "
            f"median={stats['median_abs']:.6g} mean_signed={stats['mean_signed']:.6g}"
        )
    return lines


def _format_report(
    *,
    run_dir: Path,
    tag: str,
    checkpoint: Path,
    spectrum: dict[str, Any],
    schur: dict[str, Any],
    connectivity: dict[str, Any],
    type_blocks: dict[str, Any],
) -> str:
    lines = [
        f"run_dir: {run_dir}",
        f"tag: {tag}",
        f"checkpoint: {checkpoint}",
        "",
        "== Global J ==",
        f"spectral_radius: {spectrum['spectral_radius']:.6g}",
        f"frobenius_norm: {spectrum['frobenius_norm']:.6g}",
        f"eigenvalues stable (Re<0): {spectrum['n_stable']}",
        f"eigenvalues unstable (Re>0): {spectrum['n_unstable']}",
        "",
        "Top |lambda|:",
    ]
    for i, ev in enumerate(spectrum["top_eigenvalues"], start=1):
        lines.append(
            f"  {i}: {ev['real']:+.6g} {ev['imag']:+.6g}j  |λ|={ev['abs']:.6g}"
        )
    lines.extend(
        [
            "",
            "== Schur / non-normal ==",
            f"henrici_departure: {schur.get('henrici_departure', float('nan')):.6g}",
            f"feedforward_fro: {schur.get('feedforward_fro', float('nan')):.6g}",
            f"feedforward_ratio: {schur.get('feedforward_ratio', float('nan')):.6g}",
            f"diff_to_sum_ff_ratio: {schur.get('diff_to_sum_ff_ratio', float('nan')):.6g}",
            "",
            "== Per-unit connectivity ==",
            f"threshold: {connectivity['threshold']}",
            f"median out-degree: {connectivity['out_degree_median']:.2f}",
            f"median in-degree: {connectivity['in_degree_median']:.2f}",
            f"max out-degree: {connectivity['out_degree_max']} (unit {connectivity['hub_out_unit']})",
            f"max in-degree: {connectivity['in_degree_max']} (unit {connectivity['hub_in_unit']})",
            f"median |J| out-strength: {connectivity['out_strength_median']:.6g}",
            f"median |J| in-strength: {connectivity['in_strength_median']:.6g}",
        ]
    )
    if type_blocks:
        lines.extend(_format_type_block_lines(type_blocks, connectivity["threshold"]))
    return "\n".join(lines) + "\n"


def analyze_checkpoint_weights(
    run_dir: Path,
    checkpoint: Path,
    tag: str,
    *,
    conn_threshold: float,
    device: torch.device,
) -> dict[str, Any]:
    model = _load_model(run_dir, tag, checkpoint, device)
    j = _j_matrix(model)
    exc_mask: np.ndarray | None = None
    try:
        exc_mask = excitatory_mask_from_checkpoint(checkpoint)
    except (ValueError, KeyError):
        if hasattr(model, "unit_population"):
            exc_mask = _mask_for_pop(model, "e")

    spectrum = _spectrum_summary(j, TOP_EIGS)
    schur = schur_stats_to_dict(analyze_schur_nonnormal(j, exc_mask))
    connectivity = _per_unit_connectivity(j, conn_threshold)
    type_blocks = _type_to_type_blocks(j, model, exc_mask, conn_threshold)
    text = _format_report(
        run_dir=run_dir,
        tag=tag,
        checkpoint=checkpoint,
        spectrum=spectrum,
        schur=schur,
        connectivity=connectivity,
        type_blocks=type_blocks,
    )
    return {
        "checkpoint": str(checkpoint),
        "spectrum": spectrum,
        "schur": schur,
        "connectivity": connectivity,
        "type_blocks": type_blocks,
        "text": text,
    }


def _checkpoint_path(run_dir: Path, tag: str, kind: RolloutKind) -> Path:
    if kind == "mse":
        return rnn_artifact_in_run_dir(tag, "checkpoint", run_dir)
    return run_dir / "best_cca.pth"


def write_weights_reports(
    run_dir: Path,
    *,
    tag: str,
    kinds: Sequence[RolloutKind],
    conn_threshold: float,
    device: torch.device,
    out_txt: Path | None = None,
) -> None:
    ckpts: list[Path] = []
    for kind in kinds:
        path = _checkpoint_path(run_dir, tag, kind)
        if path.is_file():
            ckpts.append(path)
    if not ckpts:
        print(f"No checkpoints for weights report in {run_dir}")
        return

    text_parts: list[str] = []
    for ckpt in ckpts:
        rep = analyze_checkpoint_weights(
            run_dir, ckpt, tag, conn_threshold=conn_threshold, device=torch.device("cpu")
        )
        text_parts.append(f"--- {ckpt.name} ---\n{rep['text']}")

    full_text = "\n".join(text_parts)
    out_path = out_txt or (run_dir / "figures" / "recurrent_weights_report.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_text, encoding="utf-8")
    print(full_text)
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument(
        "--checkpoint",
        choices=("mse", "cca", "both"),
        default="both",
    )
    parser.add_argument("--conn-threshold", type=float, default=CONN_THRESHOLD_DEFAULT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    tag = args.tag or resolve_output_tag_from_run_dir(run_dir)
    kinds: tuple[RolloutKind, ...]
    if args.checkpoint == "both":
        kinds = ("mse", "cca")
    else:
        kinds = (args.checkpoint,)
    write_weights_reports(
        run_dir,
        tag=tag,
        kinds=kinds,
        conn_threshold=args.conn_threshold,
        device=torch.device("cpu"),
        out_txt=args.out,
    )


if __name__ == "__main__":
    main()
