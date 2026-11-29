#!/usr/bin/env python3
"""Schematic of prep-rate geometry: identity, divisive slope, subtractive intercept.

No data. The upper-left triangle is a rate increase. The lower-right triangle
is a rate decrease.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch

EXPERIMENT_DIR = Path(__file__).resolve().parent
_SRC = EXPERIMENT_DIR.parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from drnn.utils import save_figure  # noqa: E402

SLOPE_DIVISIVE = 0.6
INTERCEPT_SUB = -0.25

COLOR_INCREASE = "#d6e8f5"
COLOR_DECREASE = "#f7d6d6"
COLOR_DIVISIVE = "#54278f"
COLOR_SUBTRACTIVE = "#e6550d"

_LIM = 1.0
FONTSIZE = 8


def _draw(ax: plt.Axes) -> None:
    xs = np.array([0.0, _LIM])
    ax.fill_between(xs, xs, _LIM, color=COLOR_INCREASE, linewidth=0, zorder=0)
    ax.fill_between(xs, 0.0, xs, color=COLOR_DECREASE, linewidth=0, zorder=0)

    ax.plot(xs, xs, color="black", ls="--", lw=1.1, zorder=2)
    ax.plot(xs, SLOPE_DIVISIVE * xs, color=COLOR_DIVISIVE, lw=1.6, zorder=3, solid_capstyle="round")
    x_sub0 = -INTERCEPT_SUB
    ax.plot(
        [x_sub0, _LIM],
        [0.0, _LIM + INTERCEPT_SUB],
        color=COLOR_SUBTRACTIVE,
        lw=1.6,
        zorder=3,
        solid_capstyle="round",
    )

    _label_lines(ax)
    _label_regions(ax)
    _mark_slope(ax)
    _mark_intercept(ax)

    ax.set_xlim(0.0, _LIM)
    ax.set_ylim(0.0, _LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$r^{\mathrm{base}}$", fontsize=FONTSIZE)
    ax.set_ylabel(r"$r^{\mathrm{mod}}$", fontsize=FONTSIZE)
    ax.set_xticks([0.0, 1.0])
    ax.set_yticks([0.0, 1.0])
    ax.tick_params(labelsize=FONTSIZE, length=3, width=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def _label_lines(ax: plt.Axes) -> None:
    ax.text(
        0.34,
        0.40,
        r"$y = x$",
        rotation=45,
        rotation_mode="anchor",
        ha="center",
        va="bottom",
        fontsize=FONTSIZE,
        color="black",
        zorder=4,
    )
    div_deg = float(np.degrees(np.arctan(SLOPE_DIVISIVE)))
    ax.text(
        0.84,
        0.84 * SLOPE_DIVISIVE - 0.02,
        "divisive",
        rotation=div_deg,
        rotation_mode="anchor",
        ha="center",
        va="top",
        fontsize=FONTSIZE,
        color=COLOR_DIVISIVE,
        zorder=4,
    )
    ax.text(
        0.52,
        0.52 + INTERCEPT_SUB,
        "subtractive",
        rotation=45,
        rotation_mode="anchor",
        ha="center",
        va="center",
        fontsize=FONTSIZE,
        color=COLOR_SUBTRACTIVE,
        zorder=4,
    )


def _label_regions(ax: plt.Axes) -> None:
    ax.text(
        0.18,
        0.78,
        "rate increased",
        ha="center",
        va="center",
        fontsize=FONTSIZE,
        color="#215c8a",
        zorder=4,
    )
    ax.text(
        0.98,
        0.12,
        "rate decreased",
        ha="right",
        va="center",
        fontsize=FONTSIZE,
        color="#8a3030",
        zorder=4,
    )


def _mark_slope(ax: plt.Axes) -> None:
    """Arc from the identity ray down to the divisive ray."""
    radius = 0.28
    theta_div = float(np.degrees(np.arctan(SLOPE_DIVISIVE)))
    theta_id = 45.0
    ax.add_patch(
        Arc(
            (0.0, 0.0),
            width=2 * radius,
            height=2 * radius,
            theta1=theta_div,
            theta2=theta_id,
            color="0.15",
            lw=0.8,
            zorder=4,
        )
    )
    end = np.deg2rad(theta_div + 1.5)
    tip = radius * np.array([np.cos(end), np.sin(end)])
    tangent = np.array([np.sin(end), -np.cos(end)])
    tangent /= np.linalg.norm(tangent)
    ax.add_patch(
        FancyArrowPatch(
            tip + 0.035 * tangent,
            tip,
            arrowstyle="-|>",
            mutation_scale=7,
            lw=0.8,
            color="0.15",
            zorder=4,
        )
    )


def _mark_intercept(ax: plt.Axes) -> None:
    """Vertical arrow from y = x down to the subtractive line."""
    x_arrow = 0.88
    y_top = x_arrow
    y_bot = x_arrow + INTERCEPT_SUB
    ax.annotate(
        "",
        xy=(x_arrow, y_bot),
        xytext=(x_arrow, y_top),
        arrowprops={"arrowstyle": "-|>", "color": "0.15", "lw": 0.8, "mutation_scale": 7},
        zorder=4,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    _draw(ax)
    fig.tight_layout()
    save_figure(fig, EXPERIMENT_DIR / "rate_geometry_schematic.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
