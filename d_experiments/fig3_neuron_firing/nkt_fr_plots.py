"""Fig3 NKT / RNN firing-rate plot helpers (moved from drnn.plotting)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from drnn.constants import CUE_DUR, DT, MO_PRE_S, NKT_PATH
from drnn.data import continuous_anchor_time_axis
from drnn.data.dataloader import load_NKT_18conditions
from drnn.data.generation import load_event
from drnn.data.rates import Rates
from drnn.utils import finish_figure

_rel_axis = continuous_anchor_time_axis

_LW = 2.4
_COND_CMAP = LinearSegmentedColormap.from_list("magma_trim", plt.cm.magma(np.linspace(0, 0.92, 256)))


@dataclass(frozen=True)
class NktPlotData:
    rates: np.ndarray
    conditions: np.ndarray
    go_rel_mo: np.ndarray
    cue_rel_mo: np.ndarray
    dt: float
    window_pre: float


def load_nkt_plot_data(nkt_path: Path = NKT_PATH) -> NktPlotData:
    """Load cached NKT trials and event times relative to move onset."""
    del nkt_path  # ``Rates.from_nkt`` uses cached NPZ at ``NKT_PATH``
    return nkt_plot_data_from_mo_rates(Rates.from_nkt(dr_range="7-18", align="mo"))


def mo_go_cue_rel_mo(conditions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial go/cue times (s) relative to move onset, aligned to ``conditions``."""
    conditions = np.asarray(conditions, dtype=int)
    n_trials = len(conditions)
    _, event = load_NKT_18conditions(NKT_PATH)
    ev_conds = event["condition"].to_numpy(dtype=int)
    if len(ev_conds) == n_trials and np.array_equal(ev_conds, conditions):
        mo = event["move_onset"].to_numpy(dtype=np.float64)
        return (
            event["go"].to_numpy(dtype=np.float64) - mo,
            event["cue_on"].to_numpy(dtype=np.float64) - mo,
        )
    events = load_event()
    if len(events) != n_trials:
        raise ValueError(f"events ({len(events)}) and rates trials ({n_trials}) are misaligned")
    mo = events["move_onset"].to_numpy(dtype=np.float64)
    return (
        events["go"].to_numpy(dtype=np.float64) - mo,
        events["cue_on"].to_numpy(dtype=np.float64) - mo,
    )


def _nkt_plot_data_mo_trials(
    rates: np.ndarray,
    conditions: np.ndarray,
    *,
    dt: float,
    window_pre: float,
) -> NktPlotData:
    go_rel_mo, cue_rel_mo = mo_go_cue_rel_mo(conditions)
    return NktPlotData(
        rates=rates,
        conditions=np.asarray(conditions, dtype=int),
        go_rel_mo=go_rel_mo,
        cue_rel_mo=cue_rel_mo,
        dt=float(dt),
        window_pre=float(window_pre),
    )


def nkt_plot_data_from_mo_rates(prep: Rates) -> NktPlotData:
    """MO-aligned :class:`Rates` → trials-first arrays + go/cue times rel. MO."""
    return _nkt_plot_data_mo_trials(
        prep.trials_first(),
        prep.trial_conditions,
        dt=1.0 / float(prep.sample_hz),
        window_pre=MO_PRE_S,
    )


def load_rnn_mo_plot_data_from_rollout(tag: str, rollout_path: Path) -> NktPlotData:
    """MO-aligned rollout at ``rollout_path`` as :class:`NktPlotData`."""
    prep = Rates.from_rollout(
        tag,
        rollout_path=rollout_path,
        align="mo",
        dataset_tag=tag,
    )
    return nkt_plot_data_from_mo_rates(prep)


def load_rnn_mo_plot_data(tag: str) -> NktPlotData:
    """Load MO-aligned RNN rollout rates and event times relative to move onset."""
    from drnn.constants import rnn_artifact

    return load_rnn_mo_plot_data_from_rollout(tag, rnn_artifact(tag, "rollout"))


def _condition_event_means(data: NktPlotData, cond_ids: list[int]) -> tuple[float, float, float]:
    trial_idx = np.concatenate([np.where(data.conditions == cid)[0] for cid in cond_ids]).astype(int)
    go_mean = float(data.go_rel_mo[trial_idx].mean())
    cue_mean = float(data.cue_rel_mo[trial_idx].mean())
    return go_mean, cue_mean, cue_mean + CUE_DUR


def _plot_neuron_across_conditions_on_ax(
    ax: plt.Axes,
    data: NktPlotData,
    neuron_idx: int,
    *,
    cond_ids: list[int],
    t: np.ndarray,
    norm: plt.Normalize,
    go_mean: float,
    cue_mean: float,
    cue_end: float,
    lw: float = 1.4,
    marker_size: float = 7.0,
) -> None:
    for cid in cond_ids:
        trials = np.where(data.conditions == cid)[0]
        ax.plot(
            t,
            data.rates[trials, :, neuron_idx].mean(axis=0),
            color=_COND_CMAP(norm(cid)),
            lw=lw,
            alpha=0.95,
        )
    ax.axvline(0, color="gray", ls="--", lw=_LW, alpha=0.6)
    for x in (go_mean, cue_mean, cue_end):
        ax.plot(
            x,
            0,
            clip_on=False,
            transform=ax.get_xaxis_transform(),
            marker="o",
            color="black",
            markersize=marker_size,
        )


def plot_neuron_across_conditions(
    nkt_data: NktPlotData,
    neuron_idx: int,
    save_path: Path | str,
    *,
    show: bool = True,
) -> plt.Figure:
    """Condition-averaged firing rate for one NKT unit across all conditions."""
    cond_ids = sorted(int(c) for c in np.unique(nkt_data.conditions))
    go_mean, cue_mean, cue_end = _condition_event_means(nkt_data, cond_ids)
    t = _rel_axis(nkt_data.rates.shape[1], nkt_data.window_pre, nkt_data.dt)

    fig, ax = plt.subplots(figsize=(8, 5))
    norm = plt.Normalize(vmin=min(cond_ids), vmax=max(cond_ids))
    _plot_neuron_across_conditions_on_ax(
        ax,
        nkt_data,
        neuron_idx,
        cond_ids=cond_ids,
        t=t,
        norm=norm,
        go_mean=go_mean,
        cue_mean=cue_mean,
        cue_end=cue_end,
    )

    sm = plt.cm.ScalarMappable(cmap=_COND_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("condition", fontsize=12)
    cbar.set_ticks([])
    ax.set_title(f"Neuron {neuron_idx} | condition averages ({len(cond_ids)} conditions)", fontsize=14)
    ax.set_xlabel("time rel. MO (s)", fontsize=13)
    ax.set_ylabel("firing rate (Hz)", fontsize=13)
    ax.tick_params(labelsize=13)
    fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show)
    return fig


def plot_neurons_across_conditions_grid(
    data: NktPlotData,
    neuron_indices: list[int] | np.ndarray,
    save_path: Path | str,
    *,
    title: str = "",
    ncols: int = 5,
    cluster_labels: dict[int, int] | None = None,
    show: bool = True,
) -> plt.Figure:
    """Grid of condition-averaged firing rates for many neurons."""
    neuron_indices = [int(n) for n in neuron_indices]
    n_neurons = len(neuron_indices)
    nrows = int(np.ceil(n_neurons / ncols))
    cond_ids = sorted(int(c) for c in np.unique(data.conditions))
    go_mean, cue_mean, cue_end = _condition_event_means(data, cond_ids)
    t = _rel_axis(data.rates.shape[1], data.window_pre, data.dt)
    norm = plt.Normalize(vmin=min(cond_ids), vmax=max(cond_ids))

    compact = n_neurons > 50
    panel_w, panel_h = (1.55, 1.15) if compact else (2.9, 2.1)
    title_fs, tick_fs, axis_fs = (6, 4, 5) if compact else (8, 6, 7)
    lw, marker_size = (0.7, 2.5) if compact else (0.9, 3.5)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_w * ncols, panel_h * nrows),
        squeeze=False,
        sharex=True,
    )
    for i, neuron_idx in enumerate(neuron_indices):
        row, col = divmod(i, ncols)
        ax = axes[row, col]
        _plot_neuron_across_conditions_on_ax(
            ax,
            data,
            neuron_idx,
            cond_ids=cond_ids,
            t=t,
            norm=norm,
            go_mean=go_mean,
            cue_mean=cue_mean,
            cue_end=cue_end,
            lw=lw,
            marker_size=marker_size,
        )
        panel_title = f"n{neuron_idx}"
        if cluster_labels is not None and neuron_idx in cluster_labels:
            panel_title = f"{panel_title} c{cluster_labels[neuron_idx]}"
        ax.set_title(panel_title, fontsize=title_fs, pad=1)
        ax.tick_params(labelsize=tick_fs)

    for j in range(n_neurons, nrows * ncols):
        row, col = divmod(j, ncols)
        axes[row, col].axis("off")

    for row in range(nrows):
        axes[row, 0].set_ylabel("Hz", fontsize=axis_fs)
    for col in range(ncols):
        axes[nrows - 1, col].set_xlabel("time rel. MO (s)", fontsize=axis_fs)

    sm = plt.cm.ScalarMappable(cmap=_COND_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.02, fraction=0.025, aspect=50)
    cbar.set_label("condition", fontsize=9)
    cbar.set_ticks([])
    if title:
        fig.suptitle(title, fontsize=11, y=0.995)
    fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show)
    return fig
