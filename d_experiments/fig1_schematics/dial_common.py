"""Shared dial helpers for fig1 hand-trajectory schematics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from drnn.constants import (
    FIRST_REACH_DIRECTION_COLORS,
    FIRST_REACH_DIRECTION_WANG_COLORS,
    FIRST_REACH_DIRECTIONS,
)


def square_limits(x: np.ndarray, y: np.ndarray, *, pad: float = 0.08) -> tuple[tuple[float, float], tuple[float, float], float]:
    half_data = max(float(np.nanmax(np.abs(x))), float(np.nanmax(np.abs(y))), 1e-6)
    half = half_data * (1.0 + pad)
    radius = half / (1.0 + pad)
    lim = (-half, half)
    return lim, lim, radius


def draw_direction_dial(
    ax: plt.Axes,
    radius: float,
    *,
    center: tuple[float, float] = (0.0, 0.0),
    directions: tuple[int, ...] | None = None,
    divider_angles: tuple[float, ...] | None = None,
    label_fontsize: float = 9.0,
    label_color: str | tuple[float, float, float] | None = None,
    show_spokes: bool = True,
    show_concentric_rings: bool = True,
    show_crosshair: bool = True,
    show_sector_dividers: bool = True,
    spoke_directions: tuple[int, ...] | None = None,
    show_direction_labels: bool = True,
    label_directions: tuple[int, ...] | None = None,
) -> None:
    directions = FIRST_REACH_DIRECTIONS if directions is None else directions
    cx, cy = center
    lw = 0.8

    if show_concentric_rings:
        for i in range(1, 5):
            ax.add_patch(Circle((cx, cy), radius * i / 4, fill=False, edgecolor="0.75", linewidth=lw, zorder=0))
    if show_crosshair:
        ax.axhline(cy, color="0.55", linewidth=0.6, zorder=0)
        ax.axvline(cx, color="0.55", linewidth=0.6, zorder=0)

    if show_sector_dividers:
        if divider_angles is None:
            divider_angles = tuple(
                boundary for direction in directions for boundary in (direction - 30.0, direction + 30.0)
            )
        for angle in divider_angles:
            theta = np.deg2rad(angle)
            ax.plot([cx, cx + radius * np.cos(theta)], [cy, cy + radius * np.sin(theta)], color="0.82", linewidth=lw, zorder=0)

    spoke_dirs = spoke_directions if spoke_directions is not None else directions
    label_r = radius * 1.08
    for direction in directions:
        color = FIRST_REACH_DIRECTION_WANG_COLORS.get(direction, FIRST_REACH_DIRECTION_COLORS[direction])
        theta = np.deg2rad(direction)
        if show_spokes and direction in spoke_dirs:
            ax.plot(
                [cx, cx + radius * np.cos(theta)],
                [cy, cy + radius * np.sin(theta)],
                color="0.35",
                linewidth=lw,
                alpha=0.85,
                zorder=1,
            )
        if show_direction_labels and (label_directions is None or direction in label_directions):
            text_color = label_color if label_color is not None else color
            ax.text(
                cx + label_r * np.cos(theta),
                cy + label_r * np.sin(theta),
                f"{direction}\N{DEGREE SIGN}",
                ha="center",
                va="center",
                fontsize=label_fontsize,
                color=text_color,
                fontweight="medium",
                zorder=1,
            )


def cond_to_trials(trial_conditions: np.ndarray) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for i, c in enumerate(np.asarray(trial_conditions)):
        out.setdefault(int(c), []).append(int(i))
    return out
