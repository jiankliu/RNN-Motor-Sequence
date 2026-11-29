#!/usr/bin/env python3
"""Single-trial RNN input, EMG/velocity targets, and RNN predictions (PCA or cue input)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from drnn.constants import (
    CANONICAL_SEED,
    EXPERIMENTS_DIR,
    RNN_ANCHOR,
    RNN_TAGS,
    rnn_rollout_checkpoint_path,
    seed_run_dir,
)
from drnn.data import build_trial_dataset
from drnn.data.rnn_dataset import build_trial_dataset_for_tag
from rnn_input_plots import (
    _plot_emg,
    _plot_input,
    _plot_target_with_pred,
    _rel_axis,
    event_rel_times,
)
from drnn.utils import GO_MARKER_SIZE, MO_LINEWIDTH, figure_size, finish_figure

CUE_FEATURE_LABELS = [
    r"$\sin(\theta_1)$",
    r"$\cos(\theta_1)$",
    r"$\sin(\theta_{21})$",
    r"$\cos(\theta_{21})$",
]

_INPUT_MODE_TAGS = {
    "pca": (RNN_TAGS[2],),
    "cue": (RNN_TAGS[0],),
}


def _rollout_tags_for_input_mode(input_mode: str) -> tuple[str, str]:
    """Return rollout tag(s) for EMG and velocity panels (same tag when only one is listed)."""
    tags = _INPUT_MODE_TAGS[input_mode]
    if len(tags) == 1:
        return tags[0], tags[0]
    return tags[0], tags[1]


FONTSIZE = 8
LINE_WIDTH = 1.2
STYLE_LEGEND_COLOR = "0.45"
TIME_SCALE_S = 0.5
TIME_SCALE_LABEL = "500 ms"
# Target size for fig1 single-trial panels (width, height) inches
FIGSIZE = figure_size(2.2, width=5.0)
FIGSIZE_INPUT_VEL = figure_size(1.32, width=2.3)
LEGEND_HANDLELENGTH = 0.85


def _line_legend_handle(handle: Line2D) -> Line2D:
    """Legend handle as a short line (not a filled swatch)."""
    marker = handle.get_marker()
    if marker not in (None, "", " ", "none", "None"):
        return handle
    lw = handle.get_linewidth()
    if lw is None or lw == 0:
        lw = LINE_WIDTH
    return Line2D(
        [0, 1],
        [0, 0],
        color=handle.get_color(),
        linestyle=handle.get_linestyle(),
        linewidth=lw,
        label=handle.get_label(),
    )


def _legend_rows_for_axes(
    axes, *, with_suptitle: bool = True
) -> list[tuple[list, list, float, int]]:
    """Build legend rows: input channels | target channels | style + events."""
    input_handles, input_labels = axes[0].get_legend_handles_labels()
    if len(axes) == 3:
        emg_handles, emg_labels = axes[1].get_legend_handles_labels()
        kin_handles, kin_labels = axes[2].get_legend_handles_labels()
    else:
        emg_handles, emg_labels = [], []
        kin_handles, kin_labels = axes[1].get_legend_handles_labels()
    channel_pairs = [
        (h, label)
        for h, label in zip(emg_handles + kin_handles, emg_labels + kin_labels)
        if label and not label.startswith("_")
    ]
    channel_labels = [
        "EMG" if label.startswith("EMG") else label for _, label in channel_pairs
    ]
    style_handles = [
        Line2D(
            [],
            [],
            color="black",
            lw=LINE_WIDTH,
            linestyle="-",
            label="Data",
        ),
        Line2D(
            [],
            [],
            color="black",
            lw=LINE_WIDTH,
            linestyle="--",
            label="Prediction",
        ),
    ]
    event_handles = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="black",
            markerfacecolor="black",
            linestyle="None",
            markersize=GO_MARKER_SIZE,
            label="Go Cue",
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="--",
            linewidth=MO_LINEWIDTH,
            label="MO",
        ),
    ]
    # One item per column so a row never wraps (Hold or MO left alone).
    input_y = 0.94 if with_suptitle else 0.99
    channel_y = 0.86 if with_suptitle else 0.91
    style_y = 0.78 if with_suptitle else 0.83
    return [
        (
            [_line_legend_handle(h) for h in input_handles],
            input_labels,
            input_y,
            max(len(input_labels), 1),
        ),
        (
            [_line_legend_handle(h) for h, _ in channel_pairs],
            channel_labels,
            channel_y,
            max(len(channel_labels), 1),
        ),
        (
            [_line_legend_handle(h) for h in style_handles] + event_handles,
            ["Data", "Prediction", "Go Cue", "MO"],
            style_y,
            4,
        ),
    ]


def _figure_legend_top(axes, *, with_suptitle: bool = True) -> float:
    """Axes top margin for stacked figure legends."""
    return 0.58 if with_suptitle else 0.64


def _stacked_figure_legends(
    fig,
    rows: list[tuple[list, list, float, int]],
    *,
    fontsize: int = FONTSIZE,
) -> None:
    """Stack legend rows without duplicating artists."""
    legend_kw = dict(
        loc="upper center",
        fontsize=fontsize,
        frameon=False,
        handlelength=LEGEND_HANDLELENGTH,
        handleheight=0.55,
        columnspacing=1.2,
        handletextpad=0.6,
    )
    for handles, labels, y, ncol in rows:
        fig.add_artist(
            Legend(
                fig,
                handles,
                labels,
                bbox_to_anchor=(0.5, y),
                bbox_transform=fig.transFigure,
                ncol=ncol,
                **legend_kw,
            )
        )


def _mark_go_mo(ax: plt.Axes, go: float, mo: float) -> None:
    """Mark go cue (black up-triangle) and movement onset (gray dashed line)."""
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot(
        go,
        0.0,
        clip_on=False,
        transform=trans,
        marker="^",
        color="black",
        markerfacecolor="black",
        markersize=GO_MARKER_SIZE,
        linestyle="None",
        zorder=6,
    )
    ax.axvline(
        x=mo,
        color="gray",
        linestyle="--",
        linewidth=MO_LINEWIDTH,
        alpha=0.85,
        zorder=2,
    )


def _add_time_scale(ax: plt.Axes, *, duration_s: float = TIME_SCALE_S) -> None:
    """Horizontal bar under the axes indicating ``duration_s`` of time."""
    xlim = ax.get_xlim()
    span = xlim[1] - xlim[0]
    x1 = xlim[1] - 0.04 * span
    x0 = x1 - duration_s
    if x0 < xlim[0]:
        x0 = xlim[0] + 0.04 * span
        x1 = x0 + duration_s
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    y = -0.06
    ax.plot(
        [x0, x1],
        [y, y],
        color="black",
        linewidth=2.0,
        solid_capstyle="butt",
        transform=trans,
        clip_on=False,
        zorder=6,
    )
    ax.text(
        0.5 * (x0 + x1),
        y - 0.04,
        TIME_SCALE_LABEL,
        transform=trans,
        ha="center",
        va="top",
        fontsize=FONTSIZE,
        color="black",
        clip_on=False,
        zorder=6,
    )


def _grid_tag(tag: str) -> str:
    return tag


class _RolloutBundle:
    """MSE rollout plus the dataset targets it was trained against."""

    def __init__(self, tag: str, seed: int):
        self.tag = tag
        run_dir = seed_run_dir(_grid_tag(tag), seed)
        rollout_path = rnn_rollout_checkpoint_path(tag, checkpoint="mse", run_dir=run_dir)
        if not rollout_path.is_file():
            raise FileNotFoundError(f"Missing rollout: {rollout_path}")
        with np.load(rollout_path) as rollout:
            self.predictions = np.asarray(rollout["predictions"], dtype=np.float64)
            self.conditions = np.asarray(rollout["conditions"], dtype=np.int32)
            self.train_idx = np.asarray(rollout["train_idx"], dtype=np.int32)
            self.val_idx = np.asarray(rollout["val_idx"], dtype=np.int32)
        dataset, _stats = build_trial_dataset_for_tag(tag)
        self.inputs = dataset.inputs.numpy()
        self.targets = dataset.targets.numpy()
        self.idx = np.asarray(dataset.trial_idx, dtype=np.int32)
        if self.predictions.shape[0] != self.targets.shape[0]:
            raise ValueError(
                f"{tag}: rollout trials {self.predictions.shape[0]} != "
                f"dataset trials {self.targets.shape[0]}"
            )

    def rollout_dict(self, split: str = "all") -> dict[str, np.ndarray]:
        if split == "all":
            sel = np.arange(self.conditions.shape[0])
        elif split == "train":
            sel = self.train_idx
        elif split == "val":
            sel = self.val_idx
        elif split == "test":
            sel = self.val_idx
        else:
            raise ValueError(f"Unknown split {split!r}")
        return {
            "inputs": self.inputs[sel],
            "targets": self.targets[sel],
            "predictions": self.predictions[sel],
            "conditions": self.conditions[sel],
            "idx": self.idx[sel],
        }


def _load_rollout_bundle_at_seed(tag: str, seed: int) -> _RolloutBundle:
    return _RolloutBundle(tag, seed)


def _try_load_rollout_bundle_at_seed(tag: str, seed: int):
    try:
        return _load_rollout_bundle_at_seed(tag, seed)
    except FileNotFoundError:
        return None


def _rollout_row_for_condition(
    conditions: np.ndarray,
    condition_id: int,
    trial_pos: int,
) -> int:
    trial_rows = np.where(conditions == condition_id)[0]
    if trial_rows.size == 0:
        raise ValueError(f"No rollout trials for condition {condition_id}")
    if not 0 <= trial_pos < trial_rows.size:
        raise ValueError(
            f"trial_pos must be in [0, {trial_rows.size - 1}] for condition {condition_id}, "
            f"got {trial_pos}"
        )
    return int(trial_rows[trial_pos])


def plot_single_trial_input_target_pred(
    *,
    condition_id: int,
    trial_pos: int,
    split: str = "all",
    input_mode: str = "pca",
    pca_fill: str = "until_go",
    seed: int = CANONICAL_SEED,
    emg_rollout: str = "require",
    include_emg_panel: bool = True,
    figure_title: str | None = None,
    save_path,
    show: bool = False,
) -> plt.Figure:
    """Plot one trial: RNN input | [EMG+pred] | velocity+pred."""
    if input_mode not in _INPUT_MODE_TAGS:
        raise ValueError(f"input_mode must be 'pca' or 'cue'; got {input_mode!r}")
    if emg_rollout not in ("require", "omit", "auto"):
        raise ValueError(f"emg_rollout must be 'require', 'omit', or 'auto'; got {emg_rollout!r}")
    emg_tag, vel_tag = _rollout_tags_for_input_mode(input_mode)
    input_ds, stats = build_trial_dataset(
        input_mode=input_mode,
        target="emg",
        verbose=False,
    )
    anchor = str(stats.get("anchor", RNN_ANCHOR))
    _, go_rel, mo_rel = event_rel_times(anchor)
    feature_labels = CUE_FEATURE_LABELS if input_mode == "cue" else None

    emg_bundle = None
    # Published models predict velocity. A matching EMG tag would redraw that
    # prediction in the EMG panel, so recorded EMG is plotted instead.
    if include_emg_panel and emg_tag != vel_tag:
        if emg_rollout == "omit":
            emg_bundle = None
        elif emg_rollout == "auto":
            emg_bundle = _try_load_rollout_bundle_at_seed(emg_tag, seed)
        else:
            emg_bundle = _load_rollout_bundle_at_seed(emg_tag, seed)
    kin_bundle = _load_rollout_bundle_at_seed(vel_tag, seed)
    kin_data = kin_bundle.rollout_dict(split=split)

    if include_emg_panel and emg_bundle is not None:
        emg_data = emg_bundle.rollout_dict(split=split)
        row = _rollout_row_for_condition(emg_data["conditions"], condition_id, trial_pos)
        kin_row = _rollout_row_for_condition(kin_data["conditions"], condition_id, trial_pos)
        if int(emg_data["idx"][row]) != int(kin_data["idx"][kin_row]):
            raise ValueError(
                f"EMG and kinematics rollouts disagree on trial idx for "
                f"cond {condition_id} trial_pos {trial_pos}"
            )
        dataset_idx = int(emg_data["idx"][row])
        time_n = emg_data["inputs"].shape[1]
    else:
        kin_row = _rollout_row_for_condition(kin_data["conditions"], condition_id, trial_pos)
        row = kin_row
        dataset_idx = int(kin_data["idx"][kin_row])
        time_n = kin_data["inputs"].shape[1]

    trial_idx = dataset_idx
    input_row = int(np.where(np.asarray(input_ds.conditions) == condition_id)[0][trial_pos])
    if int(input_ds.conditions[input_row]) != condition_id:
        raise ValueError(
            f"Input dataset trial mismatch for cond {condition_id} trial_pos {trial_pos}"
        )
    t = _rel_axis(time_n, float(stats["window_pre"]), float(stats["dt"]))
    go_t = float(go_rel[trial_idx])
    mo_t = float(mo_rel[trial_idx])
    plot_kw = dict(
        event_style="vlines",
        tick_labelsize=FONTSIZE,
        lw=LINE_WIDTH,
        cue_on=None,
        cue_off=None,
        go=None,
        mo=None,
    )

    ncols = 3 if include_emg_panel else 2
    figsize = FIGSIZE if include_emg_panel else FIGSIZE_INPUT_VEL
    fig, axes = plt.subplots(1, ncols, figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes)
    _plot_input(
        axes[0],
        t,
        input_ds.inputs.numpy()[input_row],
        None,
        viridis=True,
        feature_labels=feature_labels,
        hold_label="Hold",
        hold_linestyle="-",
        **plot_kw,
    )
    vel_ax = axes[2] if include_emg_panel else axes[1]
    if include_emg_panel:
        if emg_bundle is not None:
            emg_data = emg_bundle.rollout_dict(split=split)
            _plot_target_with_pred(
                axes[1],
                t,
                emg_data["targets"][row],
                emg_data["predictions"][row],
                emg_bundle.tag,
                **plot_kw,
            )
        else:
            _plot_emg(axes[1], t, input_ds.targets.numpy()[input_row], None, **plot_kw)
            axes[1].get_lines()[0].set_label("EMG 1")
    _plot_target_with_pred(
        vel_ax,
        t,
        kin_data["targets"][kin_row],
        kin_data["predictions"][kin_row],
        kin_bundle.tag,
        kin_labels=["X", "Z"],
        **plot_kw,
    )
    vel_ax.set_ylabel("")

    for ax in axes:
        _mark_go_mo(ax, go_t, mo_t)
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=FONTSIZE,
            bottom=False,
            labelbottom=False,
        )
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    _add_time_scale(axes[0])

    title = figure_title
    with_suptitle = title is not None
    _stacked_figure_legends(
        fig, _legend_rows_for_axes(axes, with_suptitle=with_suptitle), fontsize=FONTSIZE
    )
    if title is not None:
        fig.suptitle(title, fontsize=FONTSIZE, y=1.0)
    fig.subplots_adjust(
        left=0.08,
        right=0.99,
        bottom=0.12,
        top=_figure_legend_top(axes, with_suptitle=with_suptitle),
    )
    finish_figure(fig, save_path=save_path, show=show, bbox_inches=None)
    return fig


def plot_condition_avg_input_target_pred(
    *,
    condition_id: int,
    split: str = "all",
    input_mode: str = "pca",
    seed: int = CANONICAL_SEED,
    save_path,
    show: bool = False,
) -> plt.Figure:
    """Plot condition mean: RNN input | EMG+pred | velocity+pred."""
    if input_mode not in _INPUT_MODE_TAGS:
        raise ValueError(f"input_mode must be 'pca' or 'cue'; got {input_mode!r}")
    emg_tag, vel_tag = _rollout_tags_for_input_mode(input_mode)
    _, stats = build_trial_dataset(input_mode=input_mode, target="emg")
    anchor = str(stats.get("anchor", RNN_ANCHOR))
    _, go_rel, mo_rel = event_rel_times(anchor)
    feature_labels = CUE_FEATURE_LABELS if input_mode == "cue" else None

    emg_bundle = _load_rollout_bundle_at_seed(emg_tag, seed)
    kin_bundle = _load_rollout_bundle_at_seed(vel_tag, seed)
    emg_data = emg_bundle.rollout_dict(split=split)
    kin_data = kin_bundle.rollout_dict(split=split)

    emg_mask = np.asarray(emg_data["conditions"]) == condition_id
    kin_mask = np.asarray(kin_data["conditions"]) == condition_id
    if not np.any(emg_mask) or not np.any(kin_mask):
        raise ValueError(f"No rollout trials for condition {condition_id}")
    emg_idx = np.asarray(emg_data["idx"])[emg_mask]
    kin_idx = np.asarray(kin_data["idx"])[kin_mask]
    if not np.array_equal(np.sort(emg_idx), np.sort(kin_idx)):
        raise ValueError(
            f"EMG and kinematics rollouts disagree on trial set for condition {condition_id}"
        )

    n_trials = int(emg_mask.sum())
    t = _rel_axis(emg_data["inputs"].shape[1], float(stats["window_pre"]), float(stats["dt"]))
    go_t = float(np.nanmean(go_rel[emg_idx]))
    mo_t = float(np.nanmean(mo_rel[emg_idx]))
    plot_kw = dict(
        event_style="vlines",
        tick_labelsize=FONTSIZE,
        lw=LINE_WIDTH,
        cue_on=None,
        cue_off=None,
        go=None,
        mo=None,
    )

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharex=True)
    _plot_input(
        axes[0],
        t,
        emg_data["inputs"][emg_mask].mean(axis=0),
        None,
        viridis=True,
        feature_labels=feature_labels,
        hold_label="Hold",
        hold_linestyle="-",
        **plot_kw,
    )
    _plot_target_with_pred(
        axes[1],
        t,
        emg_data["targets"][emg_mask].mean(axis=0),
        emg_data["predictions"][emg_mask].mean(axis=0),
        emg_bundle.tag,
        **plot_kw,
    )
    _plot_target_with_pred(
        axes[2],
        t,
        kin_data["targets"][kin_mask].mean(axis=0),
        kin_data["predictions"][kin_mask].mean(axis=0),
        kin_bundle.tag,
        kin_labels=["X", "Z"],
        **plot_kw,
    )

    for ax in axes:
        _mark_go_mo(ax, go_t, mo_t)
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    _add_time_scale(axes[0])

    _stacked_figure_legends(fig, _legend_rows_for_axes(axes))

    fig.suptitle(
        f"cond {condition_id} mean (n={n_trials}) | {split} | anchor={anchor} "
        f"| panels: input, EMG+pred, kin+pred",
        fontsize=FONTSIZE,
        y=1.0,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.12, top=0.58)
    finish_figure(fig, save_path=save_path, show=show, bbox_inches=None)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", type=int, required=True, help="Wang condition ID (1-18)")
    parser.add_argument(
        "--trial-pos",
        type=int,
        default=0,
        help="0-based trial index within the condition (ignored with --average)",
    )
    parser.add_argument(
        "--average",
        action="store_true",
        help="Plot condition mean over all trials instead of one trial",
    )
    parser.add_argument(
        "--split",
        default="all",
        choices=("all", "train", "val", "test"),
        help="Rollout split",
    )
    parser.add_argument(
        "--input-mode",
        choices=("pca", "cue"),
        default="pca",
        help="RNN input type for the input panel and rollout tags",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=CANONICAL_SEED,
        help="Training seed for rollout NPZ under c_outputs/{tag}/seed_XXXX/",
    )
    parser.add_argument(
        "--pca-fill",
        default="until_go",
        choices=("until_go", "cue_window"),
        help="PCA input fill mode (only when --input-mode=pca)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXPERIMENTS_DIR / "fig1_schematics" / "RNN_trials",
        help="Output directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="SVG path. Overrides --out-dir and the default filename.",
    )
    args = parser.parse_args()

    mode_suffix = "_cue" if args.input_mode == "cue" else ""
    if args.out is not None:
        out = args.out
    elif args.average:
        out = (
            args.out_dir
            / f"condition_avg_input_target_pred_c{args.condition:02d}{mode_suffix}.svg"
        )
    else:
        suffix = mode_suffix
        if args.input_mode == "pca" and args.pca_fill == "cue_window":
            suffix = "_cuewin"
        out = (
            args.out_dir
            / f"single_trial_input_target_pred_c{args.condition:02d}_t{args.trial_pos}{suffix}.svg"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.average:
        plot_condition_avg_input_target_pred(
            condition_id=args.condition,
            split=args.split,
            input_mode=args.input_mode,
            seed=args.seed,
            save_path=out,
            show=False,
        )
    else:
        plot_single_trial_input_target_pred(
            condition_id=args.condition,
            trial_pos=args.trial_pos,
            split=args.split,
            input_mode=args.input_mode,
            pca_fill=args.pca_fill,
            seed=args.seed,
            save_path=out,
            show=False,
        )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
