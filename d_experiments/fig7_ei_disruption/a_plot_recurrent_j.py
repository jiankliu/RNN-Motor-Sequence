"""Plot recurrent J grouped by E / PV (divisive I) / SOM (subtractive I).

``uv run python plot_recurrent_j.py``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    RunRef,
    TAGS,
    figure_svg_path,
    load_pv_som_model,
)
from drnn.utils import CELLTYPE_COLORS, FIGURE_FONTSIZE, FIGURE_WIDTH_IN, figure_size, save_figure  # noqa: E402

# ---------------------------------------------------------------------------
# Settings (edit here)
# ---------------------------------------------------------------------------
MODEL = TAGS[0]
RNN_SEED = 44
RNN_CHECKPOINT = DEFAULT_CHECKPOINT
OUT: Path | None = None

POP_ORDER: tuple[tuple[str, str], ...] = (
    ("exc", "E"),
    ("pv", "divisive I"),
    ("som", "subtractive I"),
)
POP_COLORS = {
    "exc": CELLTYPE_COLORS["exc"],
    "pv": CELLTYPE_COLORS["pv"],
    "som": CELLTYPE_COLORS["som"],
}
STRIP_FRAC = 0.028
CMAP_VMAX_PERCENTILE = 99.0


def _population_mask(model: torch.nn.Module, kind: str) -> np.ndarray:
    pop = model.unit_population.detach().cpu().numpy()
    if kind == "exc":
        return pop > 0
    if kind == "pv":
        return pop == float(model.POP_PV)
    if kind == "som":
        return pop == float(model.POP_SOM)
    raise ValueError(kind)


def _grouped_permutation(model: torch.nn.Module) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    """Return unit indices sorted E → PV → SOM and (label, start, end) spans."""
    blocks: list[tuple[str, int, int]] = []
    indices: list[int] = []
    start = 0
    for kind, label in POP_ORDER:
        mask = _population_mask(model, kind)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        indices.extend(idx.tolist())
        end = start + idx.size
        blocks.append((label, start, end))
        start = end
    return np.asarray(indices, dtype=np.int64), blocks


def _j_numpy(model: torch.nn.Module) -> np.ndarray:
    j = model.J if hasattr(model, "J") else model.effective_J
    return j.detach().cpu().numpy()


def _masked_j(j: np.ndarray, model: torch.nn.Module) -> np.ndarray:
    out = j.astype(np.float64, copy=True)
    if hasattr(model, "weight_mask"):
        wm = model.weight_mask.detach().cpu().numpy()
        out = np.where(wm, out, np.nan)
    return out


def _symmetric_vlim(j: np.ndarray, percentile: float) -> float:
    finite = j[np.isfinite(j)]
    if finite.size == 0:
        return 1.0
    cap = float(np.percentile(np.abs(finite), percentile))
    return cap if cap > 0 else float(np.max(np.abs(finite)))


def _draw_population_strip(
    ax,
    blocks: list[tuple[str, int, int]],
    *,
    horizontal: bool,
    n: int,
) -> None:
    if n == 0:
        return
    label_to_kind = {label: kind for kind, label in POP_ORDER}
    for label, start, end in blocks:
        kind = label_to_kind[label]
        color = POP_COLORS[kind]
        if horizontal:
            ax.imshow(
                np.full((1, end - start), 0.0),
                extent=(start - 0.5, end - 0.5, 0, 1),
                aspect="auto",
                cmap=ListedColormap([color]),
                origin="lower",
                interpolation="nearest",
            )
        else:
            ax.imshow(
                np.full((end - start, 1), 0.0),
                extent=(0, 1, end - 0.5, start - 0.5),
                aspect="auto",
                cmap=ListedColormap([color]),
                origin="upper",
                interpolation="nearest",
            )
    if horizontal:
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, 1)
    else:
        ax.set_xlim(0, 1)
        ax.set_ylim(n - 0.5, -0.5)
    ax.axis("off")


def plot_recurrent_j_grouped(
    model: torch.nn.Module,
    *,
    title: str | None = None,
    vmax_percentile: float = CMAP_VMAX_PERCENTILE,
) -> plt.Figure:
    perm, blocks = _grouped_permutation(model)
    j = _masked_j(_j_numpy(model), model)[perm][:, perm]
    vlim = _symmetric_vlim(j, vmax_percentile)
    n = j.shape[0]

    strip_h = STRIP_FRAC
    fig = plt.figure(
        figsize=figure_size(6.5, width=FIGURE_WIDTH_IN),
    )
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[strip_h, 1.0 - strip_h],
        height_ratios=[strip_h, 1.0 - strip_h],
        wspace=0.02,
        hspace=0.02,
    )
    ax_j = fig.add_subplot(gs[1, 1])
    ax_top = fig.add_subplot(gs[0, 1], sharex=ax_j)
    ax_left = fig.add_subplot(gs[1, 0], sharey=ax_j)
    fig.add_subplot(gs[0, 0]).axis("off")

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#f0f0f0")
    im = ax_j.imshow(
        j,
        cmap=cmap,
        vmin=-vlim,
        vmax=vlim,
        aspect="equal",
        interpolation="nearest",
    )
    ax_j.set_xlabel("Presynaptic (source)", fontsize=FIGURE_FONTSIZE)
    ax_j.set_ylabel("Postsynaptic (target)", fontsize=FIGURE_FONTSIZE)
    if title:
        ax_j.set_title(title, fontsize=FIGURE_FONTSIZE)

    for _, start, end in blocks:
        if start > 0:
            ax_j.axhline(start - 0.5, color="black", linewidth=0.6, alpha=0.85)
            ax_j.axvline(start - 0.5, color="black", linewidth=0.6, alpha=0.85)
    ax_j.axhline(n - 0.5, color="black", linewidth=0.6, alpha=0.85)
    ax_j.axvline(n - 0.5, color="black", linewidth=0.6, alpha=0.85)

    tick_pos: list[float] = []
    tick_lab: list[str] = []
    for label, start, end in blocks:
        tick_pos.append((start + end) / 2.0)
        tick_lab.append(f"{label}\n(n={end - start})")
    ax_j.set_xticks(tick_pos, tick_lab, fontsize=FIGURE_FONTSIZE - 1)
    ax_j.set_yticks(tick_pos, tick_lab, fontsize=FIGURE_FONTSIZE - 1)
    ax_j.tick_params(length=0)

    _draw_population_strip(ax_top, blocks, horizontal=True, n=n)
    _draw_population_strip(ax_left, blocks, horizontal=False, n=n)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    plt.setp(ax_left.get_yticklabels(), visible=False)

    cbar = fig.colorbar(im, ax=ax_j, fraction=0.046, pad=0.02)
    cbar.set_label(r"$J_{ij}$ (masked edges hidden)", fontsize=FIGURE_FONTSIZE - 1)

    fig.subplots_adjust(left=0.14, right=0.90, top=0.92, bottom=0.16)
    return fig


def main(
    *,
    model_tag: str = MODEL,
    seed: int = RNN_SEED,
    checkpoint: str = RNN_CHECKPOINT,
    out_path: Path | None = OUT,
) -> None:
    run = RunRef(tag=model_tag, seed=seed, checkpoint=checkpoint)
    device = torch.device("cpu")
    model, _, _ = load_pv_som_model(run, device=device)
    if not hasattr(model, "unit_population"):
        raise TypeError(f"{model_tag} is not an EI PV/SOM model")

    title = run.label
    fig = plot_recurrent_j_grouped(model, title=title)
    dest = out_path or figure_svg_path(model_tag, "recurrent_j")
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, dest)
    plt.close(fig)
    print(f"Wrote {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", choices=list(TAGS), default=MODEL)
    parser.add_argument("--seed", type=int, default=RNN_SEED)
    parser.add_argument("--checkpoint", choices=("cca", "mse"), default=RNN_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    main(
        model_tag=args.tag,
        seed=args.seed,
        checkpoint=args.checkpoint,
        out_path=args.out,
    )
