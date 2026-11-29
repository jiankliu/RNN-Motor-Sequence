#!/usr/bin/env python3
"""Write c_outputs/CCA_HYPERPARAM_GRIDS.md — Cue EI RNN best_cca matrices (α×β) per lr."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CUE_EI_ROOT = REPO_ROOT / "c_outputs" / "velocity_cue_ei_short_until_go"
OUT_PATH = REPO_ROOT / "c_outputs" / "CCA_HYPERPARAM_GRIDS.md"

CUE_EI_LRS = (2e-4, 5e-4, 8e-4)
DEFAULT_SEED = 44

E2E03_SLUG = re.compile(
    r"e2e03_a([^_]+)_b([^_]+)_g([^_]+)_lr([^_]+)",
)


@dataclass(frozen=True)
class RunCell:
    alpha: float
    beta: float
    lr: float
    cca: float
    partial: bool
    subdir: str


def _slug_part_to_float(part: str) -> float:
    if part in ("0", "1"):
        return float(part)
    if "e" in part:
        coeff, exp = part.split("e", 1)
        return float(coeff) * (10 ** int(exp))
    return float(part)


def _hparams_from_slug(subdir: str) -> tuple[float, float, float] | None:
    match = E2E03_SLUG.search(subdir)
    if not match:
        return None
    a_raw, b_raw, _gamma, lr_raw = match.groups()
    alpha = 1.0 if a_raw == "1" else _slug_part_to_float(a_raw)
    beta = 1.0 if b_raw == "1" else _slug_part_to_float(b_raw)
    lr = _slug_part_to_float(lr_raw)
    return alpha, beta, lr


def _hparams_from_log(seed_dir: Path) -> tuple[float, float, float] | None:
    log = seed_dir / "train.log"
    if not log.is_file():
        return None
    head = log.read_text(encoding="utf-8")[:4000]
    m = re.search(r"alpha=([\d.e+-]+)\s+beta=([\d.e+-]+)\s+gamma=", head)
    m_lr = re.search(r"\blr=([\d.e+-]+)\b", head)
    if not (m and m_lr):
        return None
    return float(m.group(1)), float(m.group(2)), float(m_lr.group(1))


def _best_cca(seed_dir: Path) -> tuple[float | None, bool]:
    summary_path = seed_dir / "seed_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        val = summary.get("best_cca")
        if val is not None:
            return float(val), False
    log = seed_dir / "train.log"
    if log.is_file():
        vals = [float(x) for x in re.findall(r"\[SAVED CCA=([0-9.]+)", log.read_text(encoding="utf-8"))]
        if vals:
            return max(vals), True
    return None, False


def _run_rank(subdir: str, partial: bool) -> tuple[int, int, str]:
    """Prefer final summary, then plain slug (no _suffix after lr token)."""
    final = 0 if not partial else 1
    plain = 0 if re.search(r"lr[0-9.e+-]+$", subdir.split("/")[-1]) else 1
    return (final, plain, subdir)


def _collect_runs(seed: int = DEFAULT_SEED) -> list[RunCell]:
    runs: list[RunCell] = []
    if not CUE_EI_ROOT.is_dir():
        return runs
    for seed_dir in CUE_EI_ROOT.rglob(f"seed_{seed:04d}"):
        if "/archive/" in seed_dir.as_posix():
            continue
        cca, partial = _best_cca(seed_dir)
        if cca is None:
            continue
        subdir = seed_dir.parent.relative_to(CUE_EI_ROOT).as_posix()
        summary_path = seed_dir / "seed_summary.json"
        if summary_path.is_file():
            hp = json.loads(summary_path.read_text(encoding="utf-8"))["hparams"]
            alpha, beta, lr = float(hp["alpha"]), float(hp["beta"]), float(hp["lr"])
        else:
            parsed = _hparams_from_log(seed_dir) or _hparams_from_slug(subdir)
            if parsed is None:
                continue
            alpha, beta, lr = parsed
        runs.append(RunCell(alpha, beta, lr, cca, partial, subdir))
    return runs


def _dedupe_by_cell(runs: list[RunCell]) -> dict[tuple[float, float, float], RunCell]:
    best: dict[tuple[float, float, float], RunCell] = {}
    for run in runs:
        key = (run.lr, run.alpha, run.beta)
        prev = best.get(key)
        if prev is None or _run_rank(run.subdir, run.partial) < _run_rank(prev.subdir, prev.partial):
            best[key] = run
    return best


def _fmt_lr(lr: float) -> str:
    return f"{lr:g}"


def _fmt_cca(value: float | None, partial: bool = False) -> str:
    if value is None:
        return "—"
    text = f"{value:.3f}"
    return f"{text}*" if partial else text


def _sort_unique(values: list[float]) -> list[float]:
    return sorted(set(values), reverse=True)


def _matrix_table(alphas: list[float], betas: list[float], cells: dict[tuple[float, float], RunCell]) -> str:
    col_fmt = lambda b: f"{b:g}"
    lines = [
        "| α \\ β | " + " | ".join(col_fmt(b) for b in betas) + " |",
        "|" + "---|" * (len(betas) + 1),
    ]
    for alpha in alphas:
        row = []
        for beta in betas:
            cell = cells.get((alpha, beta))
            if cell is None:
                row.append("—")
            else:
                row.append(_fmt_cca(cell.cca, cell.partial))
        lines.append("| **" + f"{alpha:g}" + "** | " + " | ".join(row) + " |")
    return "\n".join(lines)


def render(seed: int = DEFAULT_SEED) -> str:
    runs = _collect_runs(seed)
    by_key = _dedupe_by_cell(runs)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Cue EI RNN — `best_cca` grids (seed 44)",
        "",
        f"Updated **{now}**. All folders under `c_outputs/velocity_cue_ei_short_until_go/**/seed_0044/`.",
        "",
        "```bash",
        "uv run python b_train_scripts/c_run_checks/render_cca_grids_md.py",
        "```",
        "",
        "**Metric:** `best_cca` in `seed_summary.json` (validation `cc_tight_mean` at best-CCA checkpoint).",
        "**\\*:** no `seed_summary.json` yet — max `[SAVED CCA=…]` from `train.log`.",
        "**Duplicate (α, β, lr):** keeps the run with `seed_summary.json`, else the plain `e2e03_…_lr*` slug.",
        "",
    ]

    for lr in CUE_EI_LRS:
        lr_cells = {(c.alpha, c.beta): c for (l, a, b), c in by_key.items() if l == lr}
        alphas = _sort_unique([a for a, _ in lr_cells])
        betas = _sort_unique([b for _, b in lr_cells])
        lines += [
            f"## `lr = {_fmt_lr(lr)}`",
            "",
        ]
        if not alphas or not betas:
            lines.append("_No runs at this lr._")
            lines.append("")
            continue
        lines.append(_matrix_table(alphas, betas, lr_cells))
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    OUT_PATH.write_text(render(), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
