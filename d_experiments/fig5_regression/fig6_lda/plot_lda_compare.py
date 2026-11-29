#!/usr/bin/env python3
"""Plot Wang Fig. 6 PCALDA compare: Recorded | PCA/Cue × RNN/EI (short_until_go).

Matches ``tests/Double_Reach/tools/PCALDA_NC.m``:
  - go-aligned 600 ms prep ending at go
  - 300 ms non-overlap bins + per-unit z-score
  - NKT uses M1 units 41:end
  - Drop silent units (mean rate ≤ ``ACTIVE_MEAN_RATE_MIN``) before LDA
  - Global SR-fit PCALDA (``lda_compare.svg``)
  - Within-θ1 PCALDA panels (``lda_within_theta1_compare.svg``)

RNN columns use the CCA rollout at base ``seed_0044`` (default seed 44).

Default is conditions 1–18. For recorded (NKT) conditions 1–36::

    uv run python d_experiments/fig6_lda/plot_lda_compare.py --conditions 1-36

RNN columns support 1–18 only; 1–36 applies to the Recorded column.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from drnn.constants import GO_COMPARE_PRE_S
from drnn.analysis.lda import (
    LdaConfig,
    LdaResult,
    WANG_NKT_NEURON_START,
    WithinTheta1LdaResult,
    bin_wang_go_prep_activity,
    do_lda,
    do_lda_within_theta1,
    lda_npz_paths,
    plot_lda_compare,
    plot_lda_within_theta1_compare,
    print_lda_summary,
    save_lda_result,
)
from drnn.constants import (
    ACTIVE_MEAN_RATE_MIN,
    ALL_CONDITION_IDS,
    COMPARE_RATES_PANELS,
    DT,
    rnn_rollout_checkpoint_path,
    seed_run_dir,
)
from drnn.data.dataloader import CONDITION_DF, load_nkt_trial_rates
from drnn.data.rates import Rates
from drnn.data.rates import load_nkt_dr36_trial_rates
from drnn.utils import FIGURE_DPI

COMPARE_SEED = 44
COMPARE_CHECKPOINT = "cca"
SEED_LDA_TAGS = frozenset(
    {
        "velocity_pca_short_until_go",
        "velocity_cue_short_until_go",
        "velocity_pca_ei_short_until_go",
        "velocity_cue_ei_short_until_go",
    }
)
ConditionSet = Literal["1-18", "1-36"]

SOURCES = tuple((folder, label) for _tag, folder, label in COMPARE_RATES_PANELS)
COMPARE_COLUMN_TITLES = tuple(label for _tag, _folder, label in COMPARE_RATES_PANELS)

_FIG6_OUT_DIR = Path(__file__).resolve().parent


def _seed_lda_npz(tag: str, *, condition_set: ConditionSet) -> Path:
    suffix = "_1_36" if condition_set == "1-36" else ""
    return (
        seed_run_dir(tag, COMPARE_SEED)
        / "analysis"
        / f"lda_{COMPARE_CHECKPOINT}_wang{suffix}.npz"
    )


def _figure_paths(condition_set: ConditionSet) -> tuple[Path, Path]:
    if condition_set == "1-36":
        return (
            _FIG6_OUT_DIR / "lda_compare_1_36.svg",
            _FIG6_OUT_DIR / "lda_within_theta1_compare_1_36.svg",
        )
    return (
        _FIG6_OUT_DIR / "lda_compare.svg",
        _FIG6_OUT_DIR / "lda_within_theta1_compare.svg",
    )


def _filter_silent_units(
    rates: np.ndarray,
    *,
    min_rate: float = ACTIVE_MEAN_RATE_MIN,
    label: str = "units",
) -> np.ndarray:
    """Keep units with mean rate (trials × time) > ``min_rate``."""
    rates = np.asarray(rates, dtype=np.float64)
    if rates.ndim != 3:
        raise ValueError(f"expected (n_trials, n_time, n_units), got {rates.shape}")
    keep = rates.mean(axis=(0, 1)) > float(min_rate)
    n_kept = int(keep.sum())
    n_total = int(keep.size)
    if n_kept == 0:
        raise ValueError(f"no {label} passed mean-rate filter (>{min_rate:g})")
    print(f"  {label}: {n_kept}/{n_total} with mean rate > {min_rate:g}")
    return rates[:, :, keep]


def _fit_nkt_lda(*, condition_set: ConditionSet) -> LdaResult:
    print(f"  Wang method: go-ending 600 ms prep, M1 start={WANG_NKT_NEURON_START}")
    if condition_set == "1-18":
        rates, conditions = load_nkt_trial_rates(align="go")
        stem = "lda_wang.npz"
    else:
        rates, conditions = load_nkt_dr36_trial_rates(align="go")
        keep = np.isin(conditions, ALL_CONDITION_IDS)
        rates = rates[keep]
        conditions = conditions[keep]
        print(f"  NKT 1–36: trials={rates.shape[0]} n_cond={len(np.unique(conditions))}")
        stem = "lda_wang_1_36.npz"
    rates = rates[:, :, WANG_NKT_NEURON_START:]
    rates = _filter_silent_units(rates, label="Recorded M1")
    config = LdaConfig(neuron_start=None)
    features, conditions = bin_wang_go_prep_activity(
        rates,
        conditions,
        dt=DT,
        go_pre_s=GO_COMPARE_PRE_S,
        config=config,
    )
    result = do_lda(features, conditions, config=config, condition_df=CONDITION_DF)
    wang_path = lda_npz_paths("nkt")["npz"].with_name(stem)
    wang_path.parent.mkdir(parents=True, exist_ok=True)
    save_lda_result(result, wang_path)
    print(f"  saved LDA -> {wang_path}")
    return result


def _fit_seed_lda_1_18(tag: str, *, label: str) -> LdaResult:
    run_dir = seed_run_dir(tag, COMPARE_SEED)
    rollout_path = rnn_rollout_checkpoint_path(
        tag, checkpoint=COMPARE_CHECKPOINT, run_dir=run_dir
    )
    if not rollout_path.is_file():
        raise FileNotFoundError(
            f"Missing {COMPARE_CHECKPOINT} rollout for seed_{COMPARE_SEED:04d}: "
            f"{rollout_path}"
        )
    bundle = Rates.from_rollout_npz(tag, rollout_path=rollout_path)
    aligned = bundle.aligned_rollout_export(alignment="go")
    idx = bundle.rollout_dict(split="all")["idx"]
    rates = np.asarray(aligned["rates"], dtype=float)[idx]
    conditions = np.asarray(aligned["conditions"], dtype=int)[idx]
    print(f"  {label}: Wang go-prep from {rollout_path.name}")
    rates = _filter_silent_units(rates, label=label)
    config = LdaConfig(neuron_start=None)
    features, conditions = bin_wang_go_prep_activity(
        rates,
        conditions,
        dt=float(aligned["dt"]),
        go_pre_s=float(aligned["window_pre"]),
        config=config,
    )
    result = do_lda(features, conditions, config=config, condition_df=CONDITION_DF)
    seed_npz = _seed_lda_npz(tag, condition_set="1-18")
    seed_npz.parent.mkdir(parents=True, exist_ok=True)
    save_lda_result(result, seed_npz)
    print(f"  saved LDA -> {seed_npz}")
    return result


def _fit(tag: str, *, label: str, condition_set: ConditionSet) -> LdaResult:
    if tag == "nkt":
        return _fit_nkt_lda(condition_set=condition_set)
    if tag in SEED_LDA_TAGS:
        if condition_set == "1-36":
            raise ValueError(
                f"LDA conditions 1–36 for RNN tag {tag!r} is not supported; use 1–18."
            )
        return _fit_seed_lda_1_18(tag, label=label)
    raise ValueError(f"Unsupported LDA compare tag: {tag}")


def _save_png(fig: plt.Figure, svg_path: Path) -> None:
    png = svg_path.with_suffix(".png")
    fig.savefig(png, format="png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"Saved -> {png}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument(
        "--conditions",
        choices=("1-18", "1-36"),
        default="1-18",
        help="Condition set. 1-36 writes lda_compare_1_36.svg and leaves 1-18 files alone.",
    )
    args = parser.parse_args()
    condition_set: ConditionSet = args.conditions  # type: ignore[assignment]

    save_path, within_path = _figure_paths(condition_set)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    results_by_label: dict[str, LdaResult] = {}
    within_by_label: dict[str, dict[int, WithinTheta1LdaResult]] = {}
    for (tag, log_label), col_title in zip(SOURCES, COMPARE_COLUMN_TITLES):
        print(f"LDA ({condition_set}): {log_label} ({tag})")
        result = _fit(tag, label=log_label, condition_set=condition_set)
        results_by_label[col_title] = result
        print_lda_summary(result, title=f"{log_label} LDA summary")
        if result.trial_features is None:
            raise RuntimeError(f"{log_label}: missing trial_features for within-θ1 LDA")
        within = do_lda_within_theta1(result.trial_features, result.conditions)
        within_by_label[col_title] = within
        for t1, panel in within.items():
            print(
                f"  within θ1={t1}: n_pcs={panel.n_pcs} "
                f"cv={panel.cv_accuracy:.3f} n={len(panel.conditions)}"
            )

    fig = plot_lda_compare(results_by_label, save_path=save_path, show=args.show)
    print(f"Saved -> {save_path}")
    if not args.show:
        # Re-open for PNG: plot helpers close the fig when show=False.
        fig = plot_lda_compare(results_by_label, save_path=None, show=False)
        _save_png(fig, save_path)
        plt.close(fig)

    fig_w = plot_lda_within_theta1_compare(
        within_by_label, save_path=within_path, show=args.show
    )
    print(f"Saved -> {within_path}")
    if not args.show:
        fig_w = plot_lda_within_theta1_compare(
            within_by_label, save_path=None, show=False
        )
        _save_png(fig_w, within_path)
        plt.close(fig_w)


if __name__ == "__main__":
    main()
