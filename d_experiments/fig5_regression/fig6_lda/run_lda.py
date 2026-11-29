#!/usr/bin/env python3
"""Fit preparatory PCALDA (Fig. 6a/b) for NKT and both PCA-RNN models."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from drnn.analysis.lda import (
    LDA_COMPARE_FIGURE,
    LdaResult,
    analyze_lda,
    analyze_lda_nkt,
    plot_lda_compare,
    print_lda_summary,
)

SOURCES: tuple[tuple[str, str], ...] = (
    ("nkt", "NKT"),
    ("emg_rnn", "PCA-EMG RNN"),
    ("kinematics_rnn", "PCA-kinematics RNN"),
    ("torque_rnn", "PCA-torque RNN"),
)


def _run_lda(tag: str, *, split: str, show: bool) -> LdaResult:
    if tag == "nkt":
        return analyze_lda_nkt(tag=tag, show=show)["results"]
    return analyze_lda(tag, split=split, show=show)["results"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="all", choices=("all", "train", "val"))
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Skip writing the population lda_compare.svg panel",
    )
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    results_by_label: dict[str, LdaResult] = {}
    for tag, label in SOURCES:
        result = _run_lda(tag, split=args.split, show=False)
        results_by_label[label] = result
        print_lda_summary(result, title=f"{label} LDA summary")

    if not args.no_compare:
        save_path = Path(LDA_COMPARE_FIGURE)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plot_lda_compare(results_by_label, save_path=save_path, show=args.show)
        print(f"Saved compare -> {save_path}")


if __name__ == "__main__":
    main()
