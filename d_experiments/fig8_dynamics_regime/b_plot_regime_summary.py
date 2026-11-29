#!/usr/bin/env python3
"""Summarize fig8 regime metrics across runs.

``uv run python b_plot_regime_summary.py``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from fig8_common import DATA_DIR, EXPERIMENT_DIR as EXP_DIR  # noqa: E402
from drnn.utils import FIGURE_FONTSIZE, save_figure  # noqa: E402

REGIME_COLORS = {
    "Q": "#4575b4",
    "AC": "#d73027",
    "PA": "#1a9850",
    "STR": "#9970ab",
    "UNCERTAIN": "#888888",
}


def _collect_rows(data_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for json_path in sorted(data_dir.glob("*/*/regime_metrics.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        dyn = payload["dynamics"]
        px = payload["weights"]["phase_proxy"]
        rows.append(
            {
                "tag": payload["tag"],
                "seed": payload["seed"],
                "checkpoint": payload["checkpoint"],
                "regime": payload["regime"],
                "isn": payload.get("isn", {}).get("classification", {}).get("label", "—"),
                "m_global": dyn["m_global"],
                "q_var": dyn["q_var"],
                "lyap": dyn["lyapunov_exponent"],
                "kuramoto_r": dyn["kuramoto_r"],
                "fft_peak_ratio": dyn["fft_peak_ratio"],
                "inv_gain_fro": px["inv_gain_fro"],
                "inh_asym": px["inh_asymmetry_proxy"],
                "sr_j": px["spectral_radius_J"],
            }
        )
    return rows


def _plot_table(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    cols = ["tag", "seed", "regime", "ISN", "m_global", "q_var", "lyap", "kuramoto_r"]
    cell_text = []
    for r in rows:
        cell_text.append(
            [
                r["tag"][:28],
                str(r["seed"]),
                r["regime"],
                r["isn"],
                f"{r['m_global']:.4f}",
                f"{r['q_var']:.4f}",
                f"{r['lyap']:.2f}",
                f"{r['kuramoto_r']:.3f}",
            ]
        )
    fig, ax = plt.subplots(figsize=(11, max(2.5, 0.35 * len(rows) + 1)))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=cols,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(FIGURE_FONTSIZE - 1)
    table.scale(1.0, 1.25)
    ax.set_title(
        "Martorell-style regime labels (5–10 s post-go, u=0)",
        fontsize=FIGURE_FONTSIZE,
    )
    save_figure(fig, out_path)
    plt.close(fig)


def _plot_phase_proxy(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for regime in ("Q", "AC", "PA", "STR", "UNCERTAIN"):
        subset = [r for r in rows if r["regime"] == regime]
        if not subset:
            continue
        x = np.array([r["inv_gain_fro"] for r in subset])
        y = np.array([r["inh_asym"] for r in subset])
        ax.scatter(
            x,
            y,
            s=48,
            c=REGIME_COLORS.get(regime, "#333"),
            label=regime,
            alpha=0.85,
            edgecolors="k",
            linewidths=0.3,
        )
    ax.set_xlabel("1 / (g · ||J||_F)  (phase proxy)")
    ax.set_ylabel("(mean |PV→E| − mean |SOM→E|) / mean |E→E|")
    ax.set_title("Regime-colored phase proxy (not DMFT boundaries)")
    ax.legend(title="Regime", fontsize=FIGURE_FONTSIZE - 2)
    save_figure(fig, out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    rows = _collect_rows(args.data_dir.resolve())
    if not rows:
        raise SystemExit(f"No regime_metrics.json under {args.data_dir}")
    _plot_table(rows, EXP_DIR / "regime_summary.svg")
    _plot_phase_proxy(rows, EXP_DIR / "regime_phase_proxy.svg")
    print(f"Wrote {len(rows)} rows → regime_summary.svg, regime_phase_proxy.svg")


if __name__ == "__main__":
    main()
