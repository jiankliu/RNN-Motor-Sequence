"""NKT fig9: four H1/H2 components × θ1, θ21, joint, marginals.

``uv run python d_experiments/fig9_residual_decode/b_plot_nkt_residual_decode.py``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from drnn.constants import COMPARE_LABEL_BY_FOLDER, COMPARE_MODELS, PREP_WINDOW_S
from drnn.utils import DECODE_COLORS, FIGURE_WIDTH_IN, save_figure

_EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_ROOT = _EXPERIMENT_DIR / "data"
DEFAULT_OUT = _EXPERIMENT_DIR / "nkt_residual_decode_dr718.svg"
DEFAULT_ALL_OUT = _EXPERIMENT_DIR / "residual_decode_all_models_dr718.svg"
DEFAULT_RUN_SEED = 44

FONTSIZE = 8
TRACE_LW = 1.5
ACC_YLIM = (0.0, 1.0)
DEFAULT_SMOOTH_BINS = 5
THETA_CHANCE = 1.0 / 6.0
JOINT_CHANCE = 1.0 / 12.0
JOINT_ABOVE_MARGINAL_ALPHA = 0.01
JOINT_ABOVE_MARGINAL_N_PERM = 10000
JOINT_ABOVE_MARGINAL_SEED = 0

COMPONENTS: tuple[tuple[str, str], ...] = (
    ("h1", r"H$_1$"),
    ("h1_resid", r"H$_1$ residual"),
    ("h2", r"H$_2$"),
    ("h1_h2_resid", r"H$_1$+H$_2$ residual"),
)
TARGETS: tuple[tuple[str, str, str], ...] = (
    (r"$\theta_1$", "theta1_accuracy", "theta1"),
    (r"$\theta_{21}$", "theta21_accuracy", "theta21"),
    ("Joint", "joint_accuracy", "joint"),
    ("Marginals", "marginals_accuracy", "marginals"),
)


def _smooth_timeline(y: np.ndarray, window: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if window <= 1 or y.size < 3:
        return y
    w = int(window)
    if w % 2 == 0:
        w += 1
    kernel = np.full(w, 1.0 / w, dtype=np.float64)
    if np.all(np.isfinite(y)):
        return np.convolve(y, kernel, mode="same")
    mask = np.isfinite(y).astype(np.float64)
    num = np.convolve(np.nan_to_num(y, nan=0.0), kernel, mode="same")
    den = np.convolve(mask, kernel, mode="same")
    return np.where(den > 0, num / den, np.nan)


def _smooth_rows(y: np.ndarray, window: int) -> np.ndarray:
    """Moving average along the last axis. Same window rule as ``_smooth_timeline``."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        return _smooth_timeline(y, window)
    if window <= 1 or y.shape[1] < 3:
        return y
    if not np.all(np.isfinite(y)):
        return np.vstack([_smooth_timeline(row, window) for row in y])
    w = int(window)
    if w % 2 == 0:
        w += 1
    pad = w // 2
    padded = np.pad(y, ((0, 0), (pad, pad)))
    cumulative = np.cumsum(padded, axis=1)
    cumulative = np.pad(cumulative, ((0, 0), (1, 0)))
    return (cumulative[:, w:] - cumulative[:, :-w]) / w


def _joint_above_marginal_mask(path: Path, smooth_bins: int) -> np.ndarray | None:
    """One-sided sign-flip test: smoothed mean(joint − marginals) > 0.

    Each repeat keeps one sign for the whole time course. The p-value at a bin
    is the share of sign-flips whose smoothed mean difference is at least as
    large as the observed one. Bins with p < 0.01 are marked.
    """
    with np.load(path, allow_pickle=False) as data:
        if "joint_accuracy" not in data.files or "marginals_accuracy" not in data.files:
            return None
        joint = np.asarray(data["joint_accuracy"], dtype=np.float64)
        marg = np.asarray(data["marginals_accuracy"], dtype=np.float64)
    if joint.ndim != 2 or joint.shape != marg.shape or joint.shape[0] < 5:
        return None
    diff = joint - marg
    keep = np.any(np.isfinite(diff), axis=1)
    diff = diff[keep]
    if diff.shape[0] < 5:
        return None
    observed = _smooth_timeline(np.nanmean(diff, axis=0), smooth_bins)
    rng = np.random.default_rng(JOINT_ABOVE_MARGINAL_SEED)
    signs = rng.choice(
        np.array([-1.0, 1.0]),
        size=(JOINT_ABOVE_MARGINAL_N_PERM, diff.shape[0]),
    )
    null_mean = np.nanmean(signs[:, :, None] * diff[None, :, :], axis=1)
    null_smooth = _smooth_rows(null_mean, smooth_bins)
    n_ge = np.sum(null_smooth >= observed[None, :], axis=0)
    p_value = (1.0 + n_ge) / (JOINT_ABOVE_MARGINAL_N_PERM + 1.0)
    return p_value < JOINT_ABOVE_MARGINAL_ALPHA


def _mark_joint_above_marginal(ax: plt.Axes, t_s: np.ndarray, significant: np.ndarray) -> None:
    """Bar just above the top spine. Color matches the joint trace."""
    y_mark = np.where(significant, 1.025, np.nan)
    ax.plot(
        t_s,
        y_mark,
        color=DECODE_COLORS["joint"],
        lw=2.2,
        solid_capstyle="butt",
        clip_on=False,
        transform=ax.get_xaxis_transform(),
        zorder=6,
        label="_nolegend_",
    )


def _load_mean(path: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        t_s = np.asarray(data["bin_time_s"], dtype=np.float64)
        acc = np.asarray(data[key], dtype=np.float64)
    if acc.ndim != 2:
        raise ValueError(f"Expected repeats × bins in {path.name}:{key}, got {acc.shape}")
    return t_s, np.nanmean(acc, axis=0)


def _score_path(model: str, name: str, *, run_seed: int = DEFAULT_RUN_SEED) -> Path:
    root = DATA_ROOT / model
    if model != "nkt":
        root = root / f"seed_{run_seed:04d}"
    return root / f"sliding_decode_{name}.npz"


def _style_axis(ax: plt.Axes, *, ylabel: str, show_ylabel: bool) -> None:
    ax.axvspan(PREP_WINDOW_S[0], PREP_WINDOW_S[1], color="#f0f0f0", alpha=0.9, zorder=0)
    ax.axvline(0, color="gray", ls=":", lw=1, zorder=1)
    ax.axhline(THETA_CHANCE, color="0.55", ls=":", lw=0.8, zorder=1)
    ax.axhline(JOINT_CHANCE, color="0.55", ls="--", lw=0.8, zorder=1)
    ax.set_ylim(*ACC_YLIM)
    ax.tick_params(labelsize=FONTSIZE, length=2, width=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_ylabel:
        ax.set_ylabel(ylabel, fontsize=FONTSIZE)


def _plot_component(ax: plt.Axes, path: Path, *, smooth_bins: int) -> None:
    t_s = None
    for z, (_label, key, color_key) in enumerate(TARGETS):
        t_s, y = _load_mean(path, key)
        y = _smooth_timeline(y, smooth_bins)
        ax.plot(t_s, y, lw=TRACE_LW, color=DECODE_COLORS[color_key], zorder=2 + z)
    if t_s is None:
        raise RuntimeError(f"No targets plotted from {path}")
    significant = _joint_above_marginal_mask(path, smooth_bins)
    if significant is not None:
        _mark_joint_above_marginal(ax, t_s, significant)


def _legend_handles() -> list[Line2D]:
    handles = [
        Line2D([0], [0], color=DECODE_COLORS[color_key], lw=TRACE_LW, label=label)
        for label, _key, color_key in TARGETS
    ]
    handles.extend(
        [
            Line2D([0], [0], color="0.55", lw=0.8, ls=":", label=r"Chance $\theta$ (1/6)"),
            Line2D([0], [0], color="0.55", lw=0.8, ls="--", label="Chance joint (1/12)"),
            Line2D(
                [0],
                [0],
                color=DECODE_COLORS["joint"],
                lw=2.2,
                label="Joint > marginals",
            ),
        ]
    )
    return handles


def _missing_components(model: str, *, run_seed: int) -> list[str]:
    return [
        name
        for name, _label in COMPONENTS
        if not _score_path(model, name, run_seed=run_seed).is_file()
    ]


def plot_nkt_residual_decode(
    *,
    out_path: Path | None = None,
    smooth_bins: int = DEFAULT_SMOOTH_BINS,
    run_seed: int = DEFAULT_RUN_SEED,
) -> Path:
    out_path = out_path or DEFAULT_OUT
    missing = _missing_components("nkt", run_seed=run_seed)
    if missing:
        raise FileNotFoundError(
            "Missing residual-decode NPZs: "
            + ", ".join(missing)
            + "\nRun: uv run python d_experiments/supplement_residual_decode/a_run_nkt_residual_decode.py --jobs -1"
        )

    n_rows = len(COMPONENTS)
    fig_h = 1.35 * n_rows + 0.85
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(4.4, fig_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ri, (name, row_label) in enumerate(COMPONENTS):
        ax = axes[ri, 0]
        path = _score_path("nkt", name, run_seed=run_seed)
        _plot_component(ax, path, smooth_bins=smooth_bins)
        _style_axis(ax, ylabel=row_label, show_ylabel=True)
        if ri < n_rows - 1:
            ax.tick_params(labelbottom=False)
    axes[-1, 0].set_xlabel("Time rel. go (s)", fontsize=FONTSIZE)
    fig.legend(
        handles=_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.55, 0.995),
        ncol=3,
        frameon=False,
        fontsize=FONTSIZE,
    )
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.08, top=0.84, hspace=0.28)
    fig.supylabel("Balanced accuracy", fontsize=FONTSIZE, x=0.02)
    return save_figure(fig, out_path)


def plot_all_models(
    *,
    out_path: Path | None = None,
    smooth_bins: int = DEFAULT_SMOOTH_BINS,
    run_seed: int = DEFAULT_RUN_SEED,
) -> Path:
    out_path = out_path or DEFAULT_ALL_OUT
    missing = [
        f"{model}:{name}"
        for model in COMPARE_MODELS
        for name in _missing_components(model, run_seed=run_seed)
    ]
    if missing:
        raise FileNotFoundError(
            "Missing residual-decode NPZs:\n  "
            + "\n  ".join(missing[:12])
            + "\nRun: uv run python d_experiments/supplement_residual_decode/a_run_nkt_residual_decode.py --jobs -1"
        )

    models = list(COMPARE_MODELS)
    n_rows = len(COMPONENTS)
    n_cols = len(models)
    fig_h = 1.35 * n_rows + 0.85
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(FIGURE_WIDTH_IN, fig_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ri, (name, row_label) in enumerate(COMPONENTS):
        for ci, model in enumerate(models):
            ax = axes[ri, ci]
            path = _score_path(model, name, run_seed=run_seed)
            _plot_component(ax, path, smooth_bins=smooth_bins)
            _style_axis(ax, ylabel=row_label, show_ylabel=(ci == 0))
            if ci > 0:
                ax.tick_params(labelleft=False)
            if ri == 0:
                ax.set_title(COMPARE_LABEL_BY_FOLDER[model], fontsize=FONTSIZE, pad=3)
            if ri < n_rows - 1:
                ax.tick_params(labelbottom=False)
    for ax in axes[-1, :]:
        ax.set_xlabel("Time rel. go (s)", fontsize=FONTSIZE)
    fig.legend(
        handles=_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        fontsize=FONTSIZE,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.07, top=0.86, hspace=0.28, wspace=0.12)
    fig.supylabel("Balanced accuracy", fontsize=FONTSIZE, x=0.015)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot residual-subspace decode")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smooth-bins", type=int, default=DEFAULT_SMOOTH_BINS)
    parser.add_argument("--run-seed", type=int, default=DEFAULT_RUN_SEED)
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Write the 4×5 grid and redraw the NKT figure.",
    )
    args = parser.parse_args()
    if args.all_models:
        nkt_path = plot_nkt_residual_decode(
            out_path=DEFAULT_OUT,
            smooth_bins=args.smooth_bins,
            run_seed=args.run_seed,
        )
        grid_path = plot_all_models(
            out_path=args.out or DEFAULT_ALL_OUT,
            smooth_bins=args.smooth_bins,
            run_seed=args.run_seed,
        )
        print(nkt_path)
        print(grid_path)
        return
    path = plot_nkt_residual_decode(
        out_path=args.out or DEFAULT_OUT,
        smooth_bins=args.smooth_bins,
        run_seed=args.run_seed,
    )
    print(path)


if __name__ == "__main__":
    main()
