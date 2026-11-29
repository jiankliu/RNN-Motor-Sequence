"""Figure save/path helpers and shared plot styling constants."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

########################################################
# Figure helpers
########################################################

FIGURE_DPI = 300
FIGURE_FORMAT = "svg"
# Fixed width / type size for thesis / presentation figures (not diagnostic plots).
FIGURE_WIDTH_IN = 7.06
FIGURE_FONTSIZE = 9
# Go cue (black ▲) and movement-onset (gray dashed) event markers.
GO_MARKER_SIZE = 4.0
MO_LINEWIDTH = 2


def figure_size(height: float, *, width: float = FIGURE_WIDTH_IN) -> tuple[float, float]:
    """Return ``(width, height)`` inches with the shared thesis figure width."""
    return (width, height)


def normalize_figure_path(path: Path | str) -> Path:
    """Resolve a figure path to ``.svg`` (strip ``.png`` / other raster suffixes)."""
    out = Path(path)
    if out.suffix.lower() != ".svg":
        out = out.with_suffix(".svg")
    return out


def save_figure(
    fig: plt.Figure,
    path: Path | str,
    *,
    dpi: int = FIGURE_DPI,
    bbox_inches: str | None = "tight",
) -> Path:
    """Save a matplotlib figure as SVG at ``dpi`` and print the resolved output path."""
    out = normalize_figure_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_kw: dict = dict(format=FIGURE_FORMAT, dpi=dpi)
    if bbox_inches is not None:
        save_kw["bbox_inches"] = bbox_inches
    # SVG: live <text> (editable in Illustrator/Inkscape), not outlined paths.
    # PDF: TrueType (42), not Type 3 bitmap fonts.
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig.savefig(out, **save_kw)
    print(f"Saved: {out.resolve()}")
    return out


def finish_figure(
    fig: plt.Figure,
    *,
    save_path: Path | str | None,
    show: bool,
    bbox_inches: str | None = "tight",
) -> None:
    """Save and/or show a figure; close it when neither is requested."""
    if save_path is not None:
        save_figure(fig, save_path, bbox_inches=bbox_inches)
    if show:
        plt.show()
    elif save_path is None:
        plt.close(fig)
