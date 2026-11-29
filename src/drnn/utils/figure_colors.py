"""Paper-wide figure colors. One visual channel = one meaning."""

from __future__ import annotations

# A. Source identity (who is the network)
RECORDED = "#4d4d4d"
RNN = "#1f77b4"
EI_RNN = "#d62728"
RECORDED_EDGE = "#1a1a1a"
RNN_EDGE = "#08306b"
EI_RNN_EDGE = "#8f1a1a"

SOURCE_COLORS: dict[str, str] = {
    "nkt": RECORDED,
    "velocity_pca_short_until_go": RNN,
    "velocity_pca_ei_short_until_go": EI_RNN,
    "velocity_cue_short_until_go": RNN,
    "velocity_cue_ei_short_until_go": EI_RNN,
}

# B. Decode method — pair decode is a blue-gray ramp (not RNN blue).
# Direct decode: low-contrast gray ramp left→right (θ1, θ21, δ).
DECODE_COLORS: dict[str, str] = {
    "marginals": "#98c1d9",
    "sequential": "#5a7fad",
    "joint": "#2f4b7c",
    "theta1": "#c8c8c8",
    "theta21": "#a0a0a0",
    "delta": "#787878",
}

# C. Cell class (f + h) — matplotlib Spectral.
# E = warm orange. I types are equally spaced on the cool end (not one shared I hue).
E_FAMILY: dict[str, str] = {
    "main": "#ee6445",   # Spectral(0.18) orange
    "light": "#fba05b",  # Spectral(0.28)
}
# Cool Spectral stops, darker than the pale mint end.
I_COOL: dict[str, str] = {
    "som": "#79c9a5",          # Spectral(0.77)
    "pv_divisive": "#56b0ad",  # Spectral(0.83)
    "pv_subtract": "#459eb4",  # Spectral(0.86)
    "high_h2": "#555aa7",      # Spectral(0.98)
}
I_FAMILY: dict[str, str] = {
    "base": I_COOL["pv_subtract"],
    "mid": I_COOL["som"],
    "light": I_COOL["pv_divisive"],
}
CELLTYPE_COLORS: dict[str, str] = {
    "exc": E_FAMILY["main"],
    "pv": I_COOL["pv_subtract"],
    "som": I_COOL["som"],
}
SILENT_CUTOFF = "#666666"
RANDOM_I = "0.45"

# Dose / class-pathway plots — same hues as i_scale (pastels); top H2 = dark gray.
_DISRUPTION_PV_SUBTRACT = "#85a5d0"
_DISRUPTION_PV_DIVISIVE = "#c0a0cc"
_DISRUPTION_SOM = "#6db5b0"
_DISRUPTION_E = "#f4ad8a"
_DISRUPTION_TOP_H2 = "#4d4d4d"

DISRUPTION_FAMILY_STYLE: dict[str, dict[str, str]] = {
    "high_h2": {"color": _DISRUPTION_TOP_H2, "ls": "-", "marker": "o"},
    "random": {"color": RANDOM_I, "ls": "--", "marker": "o"},
    "e": {"color": _DISRUPTION_E, "ls": "-", "marker": "s"},
    "pv_divisive": {"color": _DISRUPTION_PV_DIVISIVE, "ls": "-", "marker": "D"},
    "som": {"color": _DISRUPTION_SOM, "ls": "-", "marker": "v"},
}

# i_scale plot — same series colors as dose class-pathway curves.
SCALE_SERIES_COLORS: dict[tuple[str, str], str] = {
    ("pv", "p"): _DISRUPTION_PV_DIVISIVE,
    ("som", "j"): _DISRUPTION_SOM,
    ("e", "j"): _DISRUPTION_E,
}


def source_tuning_style(role: str) -> dict[str, str | float]:
    """Hist / polar style for Recorded, RNN, or EI-RNN."""
    if role in ("recorded", "nkt", "Recorded"):
        color, edge = RECORDED, RECORDED_EDGE
    elif role in (
        "ei_rnn",
        "EI-RNN",
        "velocity_cue_ei_short_until_go",
        "velocity_pca_ei_short_until_go",
    ):
        color, edge = EI_RNN, EI_RNN_EDGE
    else:
        color, edge = RNN, RNN_EDGE
    return {
        "color": color,
        "edge": edge,
        "hist_alpha": 0.88,
        "polar_alpha": 0.58 if color != RECORDED else 0.68,
    }
