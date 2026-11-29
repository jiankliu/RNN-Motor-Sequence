"""Single-model analysis for PCA-input RNN grid tags under ``c_outputs/{tag}/``."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from drnn.analysis.direction_tuning import analyze_direction_tuning
from drnn.analysis.jpca import (
    JPCA_NUM_PCS,
    JPCA_WINDOW_MS,
    jpca_artifact_dirs,
    print_jpca_summary,
    run_jpca,
)
import sys

from drnn.constants import (
    CANONICAL_SEED,
    FIG4_JPCA_DIR,
    RNN_TAGS,
    rnn_artifact,
    run_analysis_dir,
    run_figures_dir,
)
from drnn.data.rates import Rates

FIG4_DIR = FIG4_JPCA_DIR
if str(FIG4_DIR) not in sys.path:
    sys.path.insert(0, str(FIG4_DIR))

from a_plot_jpca_compare import _jpca_for_column, plot_jpca_compare  # noqa: E402

JPCA_COMPARE_NUM_JPCS = 6


@dataclass(frozen=True)
class AnalysisSpec:
    output_tag: str
    dataset_tag: str
    label: str
    rollout_checkpoint: str = "mse"  # mse | cca


_ANALYSIS_LABELS: dict[str, str] = {
    "velocity_cue_short_until_go": "Velocity cue short_until_go",
    "velocity_cue_ei_short_until_go": "Velocity cue EI short_until_go",
    "velocity_pca_short_until_go": "Velocity PCA short_until_go",
    "velocity_pca_ei_short_until_go": "Velocity PCA EI short_until_go",
}

ANALYSIS_SPECS: dict[str, AnalysisSpec] = {
    tag: AnalysisSpec(
        tag,
        tag,
        _ANALYSIS_LABELS[tag],
        rollout_checkpoint="cca" if "_ei_" in tag else "mse",
    )
    for tag in RNN_TAGS
}


def resolve_analysis_spec(output_tag: str) -> AnalysisSpec:
    if output_tag in ANALYSIS_SPECS:
        return ANALYSIS_SPECS[output_tag]
    for base_tag, parent in ANALYSIS_SPECS.items():
        if output_tag.startswith(f"{base_tag}_"):
            suffix = output_tag[len(base_tag) + 1 :]
            return AnalysisSpec(
                output_tag,
                parent.dataset_tag,
                f"{parent.label} ({suffix})",
                parent.rollout_checkpoint,
            )
    known = ", ".join(sorted(ANALYSIS_SPECS))
    raise ValueError(f"Unknown tag {output_tag!r}. Known grid tags: {known}")


def _rollout_path(spec: AnalysisSpec) -> Path:
    if spec.rollout_checkpoint == "cca":
        cca = rnn_artifact(spec.output_tag, "rollout").parent / f"{spec.output_tag}_rollout_cca.npz"
        if cca.is_file():
            return cca
    return rnn_artifact(spec.output_tag, "rollout")


def run_jpca_compare(
    spec: AnalysisSpec,
    *,
    window_ms: tuple[int, int] = JPCA_WINDOW_MS,
) -> tuple[Path, Path]:
    analysis_dir, fig_dir = jpca_artifact_dirs(
        run_analysis_dir(spec.output_tag),
        run_figures_dir(spec.output_tag),
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    npz_path = analysis_dir / "jpca.npz"
    compare_path = fig_dir / "jpca_compare.svg"

    rates = Rates.from_rollout_npz(
        spec.output_tag,
        rollout_path=_rollout_path(spec),
        dataset_tag=spec.dataset_tag,
    )
    aligned = rates.aligned_rollout_export(alignment="mo")
    result = run_jpca(
        aligned["rates"],
        aligned["conditions"],
        window_ms=window_ms,
        num_pcs=JPCA_NUM_PCS,
        num_jpcs=JPCA_COMPARE_NUM_JPCS,
        npz_path=npz_path,
    )
    print_jpca_summary(result, title=f"{spec.output_tag} jPCA summary")
    nkt_result = _jpca_for_column("nkt", seed=CANONICAL_SEED, checkpoint="mse", mode="plot")
    print_jpca_summary(nkt_result, title="Recorded (NKT) jPCA summary")
    plot_jpca_compare({"Recorded": nkt_result, spec.label: result}, save_path=compare_path)
    print(f"Saved {npz_path}")
    print(f"Saved {compare_path}")
    return npz_path, compare_path


def run_direction_tuning(spec: AnalysisSpec) -> None:
    rates = Rates.from_rollout_npz(
        spec.output_tag,
        rollout_path=_rollout_path(spec),
        dataset_tag=spec.dataset_tag,
    )
    for period in ("prep", "exec"):
        out = analyze_direction_tuning(
            rates.trials_first("rates"),
            rates.trial_conditions,
            tag=spec.output_tag,
            period=period,
            show=False,
        )
        print(f"Saved {out['figure_svg']}")
        print(f"Saved {out['results']}")


def run_from_tag(output_tag: str, argv: list[str] | None = None) -> None:
    spec = resolve_analysis_spec(output_tag)

    parser = argparse.ArgumentParser(description=f"Analysis for c_outputs/{output_tag}/")
    parser.add_argument("--skip-jpca", action="store_true")
    parser.add_argument("--skip-direction-tuning", action="store_true")
    parser.add_argument(
        "--window-ms",
        type=int,
        nargs=2,
        default=list(JPCA_WINDOW_MS),
        metavar=("T0", "T1"),
    )
    args = parser.parse_args(argv)
    window_ms = (int(args.window_ms[0]), int(args.window_ms[1]))

    if not args.skip_jpca:
        run_jpca_compare(spec, window_ms=window_ms)
    if not args.skip_direction_tuning:
        run_direction_tuning(spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="Output tag under c_outputs/")
    args, rest = parser.parse_known_args()
    run_from_tag(args.tag, rest)


if __name__ == "__main__":
    main()
