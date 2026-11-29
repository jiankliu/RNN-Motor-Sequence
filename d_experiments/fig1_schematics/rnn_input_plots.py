"""Fig1 RNN input / target panel helpers (moved from drnn.plotting)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

import pandas as pd

from drnn.constants import CUE_DUR, EVENT_CSV_PATH
from drnn.data import continuous_anchor_time_axis
from drnn.data.generation import load_event

_rel_axis = continuous_anchor_time_axis

_LW = 2.4
_PC_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
_KIN_LABELS = ["pos x", "pos z", "vel x", "vel z"]
_ROLLOUT_KIN = ("#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd")


def event_rel_times(anchor: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cue_off, go, and MO times relative to the RNN train anchor.

    Prefers ``event.csv`` (adjusted ``move_onset``) when present; else ``behData.mat``.
    """
    if EVENT_CSV_PATH.exists():
        events = pd.read_csv(EVENT_CSV_PATH)
    else:
        events = load_event()
    cue = events["cue_on"].to_numpy(dtype=np.float64)
    go = events["go"].to_numpy(dtype=np.float64)
    mo = events["move_onset"].to_numpy(dtype=np.float64)
    if anchor == "cue_on":
        return (
            np.full(len(events), CUE_DUR, dtype=np.float64),
            go - cue,
            mo - cue,
        )
    if anchor == "move_onset":
        return (cue + CUE_DUR) - mo, go - mo, np.zeros(len(events), dtype=np.float64)
    anchor_t = events[anchor].to_numpy(dtype=np.float64)
    return (cue + CUE_DUR) - anchor_t, go - anchor_t, mo - anchor_t

def _event_vlines(
    ax,
    *,
    cue_on: float | None = 0.0,
    cue_off: float | None = None,
    go: float | None = None,
    mo: float | None = None,
) -> None:
    """Mark sequence / go / MO event times on a trial time axis."""
    marks = (
        (cue_on, "#2ca02c", ":"),
        (cue_off, "#2ca02c", "--"),
        (go, "#d62728", "-."),
        (mo, "gray", "--"),
    )
    for t, color, ls in marks:
        if t is None or not np.isfinite(t):
            continue
        ax.axvline(float(t), color=color, ls=ls, lw=_LW, alpha=0.7)


def _event_bottom_dots(
    ax,
    *,
    cue_on: float | None = 0.0,
    cue_off: float | None = None,
    go: float | None = None,
    mo: float | None = None,
    y_axes: float = 0.015,
    marker_size: float = 11,
    label_fontsize: int = 13,
) -> None:
    """Mark go cue and movement onset at the bottom of the axes."""
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    marks = (
        (go, "o", "Go"),
        (mo, "^", "MO"),
    )
    for t, marker, label in marks:
        if t is None or not np.isfinite(t):
            continue
        ax.plot(
            float(t),
            y_axes,
            marker,
            color="black",
            markerfacecolor="black",
            ms=marker_size,
            transform=trans,
            clip_on=False,
            zorder=6,
        )
        ax.text(
            float(t),
            y_axes - 0.048,
            label,
            color="black",
            fontsize=label_fontsize,
            ha="center",
            va="top",
            transform=trans,
            clip_on=False,
            zorder=6,
        )


def event_dot_legend_handles(*, marker_size: float = 14, include_go: bool = True) -> list[Line2D]:
    """Legend proxies for bottom event markers."""
    handles: list[Line2D] = []
    if include_go:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="black",
                markerfacecolor="black",
                linestyle="None",
                markersize=marker_size,
                label="Go Cue",
            )
        )
    handles.append(
        Line2D(
            [0],
            [0],
            marker="^",
            color="black",
            markerfacecolor="black",
            linestyle="None",
            markersize=marker_size,
            label="Move Onset",
        )
    )
    return handles


def _mark_events(
    ax,
    *,
    event_style: str,
    cue_on: float | None = 0.0,
    cue_off: float | None = None,
    go: float | None = None,
    mo: float | None = None,
    event_marker_size: float = 7,
    event_label_fontsize: int = 13,
) -> None:
    if event_style == "dots":
        _event_bottom_dots(
            ax,
            cue_on=cue_on,
            cue_off=cue_off,
            go=go,
            mo=mo,
            marker_size=event_marker_size,
            label_fontsize=event_label_fontsize,
        )
    else:
        _event_vlines(ax, cue_on=cue_on, cue_off=cue_off, go=go, mo=mo)


def _plot_input(
    ax,
    t,
    x,
    title: str | None,
    *,
    viridis: bool = False,
    feature_labels: list[str] | None = None,
    event_style: str = "vlines",
    tick_labelsize: int = 13,
    hold_label: str = "hold",
    hold_linestyle: str = "--",
    cue_on: float | None = 0.0,
    cue_off: float | None = None,
    go: float | None = None,
    mo: float | None = None,
    event_marker_size: float = 7,
    lw: float = _LW,
) -> None:
    n_pc = x.shape[1] - 1
    for pc in range(n_pc):
        color = (
            plt.cm.viridis(0.9 * pc / max(n_pc - 1, 1))
            if viridis
            else _PC_COLORS[pc % len(_PC_COLORS)]
        )
        if feature_labels is not None and pc < len(feature_labels):
            label = feature_labels[pc]
        else:
            label = f"PC{pc + 1}"
        ax.step(t, x[:, pc], color=color, lw=lw, where="post", label=label)
    ax.step(t, x[:, -1], color="#111111", lw=lw, ls=hold_linestyle, where="post", label=hold_label)
    _mark_events(
        ax,
        event_style=event_style,
        cue_on=cue_on,
        cue_off=cue_off,
        go=go,
        mo=mo,
        event_marker_size=event_marker_size,
        event_label_fontsize=tick_labelsize,
    )
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_ylabel("input", fontsize=tick_labelsize)
    ax.tick_params(labelsize=tick_labelsize)


def _plot_emg(
    ax,
    t,
    emg,
    title: str | None,
    *,
    event_style: str = "vlines",
    tick_labelsize: int = 13,
    cue_on: float | None = 0.0,
    cue_off: float | None = None,
    go: float | None = None,
    mo: float | None = None,
    event_marker_size: float = 7,
    lw: float = _LW,
    std: np.ndarray | None = None,
) -> None:
    y = emg[:, 0]
    if std is not None:
        s = std[:, 0]
        ax.fill_between(t, y - s, y + s, color="#d62728", alpha=0.22, linewidth=0, zorder=1)
    ax.plot(t, y, color="#d62728", lw=lw, zorder=3)
    _mark_events(
        ax,
        event_style=event_style,
        cue_on=cue_on,
        cue_off=cue_off,
        go=go,
        mo=mo,
        event_marker_size=event_marker_size,
        event_label_fontsize=tick_labelsize,
    )
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_ylabel("EMG", fontsize=tick_labelsize)
    ax.tick_params(labelsize=tick_labelsize)


def _plot_kin(
    ax,
    t,
    kin,
    title: str | None,
    *,
    two_color: bool = False,
    event_style: str = "vlines",
    tick_labelsize: int = 13,
    cue_on: float | None = 0.0,
    cue_off: float | None = None,
    go: float | None = None,
    mo: float | None = None,
    event_marker_size: float = 7,
    kin_labels: list[str] | None = None,
    lw: float = _LW,
    std: np.ndarray | None = None,
) -> None:
    labels = kin_labels if kin_labels is not None else _KIN_LABELS
    for i in range(min(kin.shape[1], len(labels))):
        if two_color:
            color = "#1f77b4" if i % 2 == 0 else "#08306b"
        else:
            color = _PC_COLORS[i % len(_PC_COLORS)]
        y = kin[:, i]
        if std is not None:
            ax.fill_between(
                t,
                y - std[:, i],
                y + std[:, i],
                color=color,
                alpha=0.22,
                linewidth=0,
                zorder=1,
            )
        ax.plot(t, y, color=color, lw=lw, label=labels[i], zorder=3)
    _mark_events(
        ax,
        event_style=event_style,
        cue_on=cue_on,
        cue_off=cue_off,
        go=go,
        mo=mo,
        event_marker_size=event_marker_size,
        event_label_fontsize=tick_labelsize,
    )
    if title:
        ax.set_title(title, fontsize=14)
    ax.set_ylabel("kin", fontsize=tick_labelsize)
    ax.tick_params(labelsize=tick_labelsize)


def _plot_target_with_pred(
    ax,
    t,
    target,
    pred,
    tag: str,
    *,
    event_style: str = "vlines",
    tick_labelsize: int = 13,
    cue_on: float | None = 0.0,
    cue_off: float | None = None,
    go: float | None = None,
    mo: float | None = None,
    event_marker_size: float = 7,
    kin_labels: list[str] | None = None,
    lw: float = _LW,
) -> None:
    """Overlay model predictions (dashed) on targets (solid)."""
    n_ch = target.shape[1]
    is_kin = "kinematics" in tag
    labels = kin_labels if kin_labels is not None else _target_labels(tag, n_ch)
    colors = _target_colors(tag, n_ch)
    for i in range(n_ch):
        color = colors[i]
        if is_kin and kin_labels is not None:
            color = "#1f77b4" if i % 2 == 0 else "#08306b"
        label = labels[i] if i < len(labels) else f"ch{i + 1}"
        ax.plot(t, target[:, i], color=color, lw=lw, label=label, zorder=3)
        ax.plot(
            t,
            pred[:, i],
            color=color,
            lw=lw,
            ls="--",
            label="_nolegend_",
            zorder=2,
        )
    _mark_events(
        ax,
        event_style=event_style,
        cue_on=cue_on,
        cue_off=cue_off,
        go=go,
        mo=mo,
        event_marker_size=event_marker_size,
        event_label_fontsize=tick_labelsize,
    )
    ylab = "kin" if is_kin else "EMG"
    ax.set_ylabel(ylab, fontsize=tick_labelsize)
    ax.tick_params(labelsize=tick_labelsize)


def _thick_legend_handle(handle: Line2D | Patch):
    """Use filled swatches for solid lines; keep dashed lines as line handles."""
    if not isinstance(handle, Line2D):
        return handle
    marker = handle.get_marker()
    if marker not in (None, "", " ", "none", "None"):
        return handle
    ls = handle.get_linestyle()
    color = handle.get_color()
    if ls not in (None, "-", "solid"):
        return Line2D(
            [],
            [],
            color=color,
            linestyle=ls,
            linewidth=handle.get_linewidth(),
            label=handle.get_label(),
        )
    return Patch(facecolor=color, edgecolor=color, label=handle.get_label())


def _shared_legend(
    fig,
    axes,
    *,
    fontsize: int = 15,
    extra_handles: list | None = None,
    loc: str = "upper center",
    bbox_to_anchor: tuple[float, float] | None = None,
) -> None:
    ih, il = axes[0].get_legend_handles_labels()
    kh, kl = axes[2 if len(axes) > 2 else -1].get_legend_handles_labels()
    handles = [_thick_legend_handle(h) for h in ih + kh]
    labels = il + kl
    if extra_handles:
        handles = handles + extra_handles
        labels = labels + [h.get_label() for h in extra_handles]
    legend_kw = dict(
        loc=loc,
        ncol=6,
        fontsize=fontsize,
        frameon=False,
        handlelength=2.2,
        handleheight=1.4,
    )
    if bbox_to_anchor is not None:
        legend_kw["bbox_to_anchor"] = bbox_to_anchor
    fig.legend(handles, labels, **legend_kw)


def _target_labels(tag: str, n_channels: int) -> list[str]:
    if "torque" in tag:
        return ["shoulder", "elbow"][:n_channels]
    if "kinematics" in tag:
        if n_channels == 4:
            return ["x", "z", "x vel", "z vel"]
        return ["x", "z"][:n_channels]
    return [f"EMG {i + 1}" for i in range(n_channels)]


def _target_colors(tag: str, n_channels: int) -> list[str]:
    if "torque" in tag:
        torque_colors = ["#1b9e77", "#d95f02"]
        return [torque_colors[ch] if ch < len(torque_colors) else f"C{ch}"
                for ch in range(n_channels)]
    if "kinematics" in tag:
        return [_ROLLOUT_KIN[ch] if ch < len(_ROLLOUT_KIN) else f"C{ch}" for ch in range(n_channels)]
    if n_channels == 1:
        return ["#d62728"]
    return [f"C{ch}" for ch in range(n_channels)]
