#!/usr/bin/env python3
"""Rank trained runs by effective J Frobenius norm under a c_outputs tag tree.

Uses the same J matrix and norm as ``weights_report.py`` (``effective_J``, ord=fro).

Example::

    uv run python b_train_scripts/c_run_checks/rank_j_frobenius.py \\
        --root c_outputs/velocity_pca_ei_short_until_go \\
        --top-settings 15
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from drnn.constants import resolve_output_tag_from_run_dir

from weights_report import _load_model


@dataclass(frozen=True)
class RunRow:
    frobenius_norm: float
    setting: str
    seed: str
    checkpoint: str


def _frobenius_norm(model: torch.nn.Module) -> float:
    j = model.effective_J if hasattr(model, "effective_J") else model.J
    return float(torch.linalg.norm(j, ord="fro").cpu())


def _primary_checkpoint(seed_dir: Path) -> Path | None:
    pths = sorted(seed_dir.glob("best_velocity_pca_ei_short_until_go.pth"))
    if pths:
        return pths[0]
    pths = sorted(seed_dir.glob("best_*.pth"))
    return pths[0] if pths else None


def _setting_path(seed_dir: Path, root: Path) -> str:
    return str(seed_dir.parent.relative_to(root))


def _excluded(setting: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        p = prefix.rstrip("/")
        if setting == p or setting.startswith(f"{p}/"):
            return True
    return False


def collect_rows(
    root: Path,
    *,
    exclude_prefixes: tuple[str, ...],
    device: torch.device,
) -> tuple[list[RunRow], list[str]]:
    rows: list[RunRow] = []
    errors: list[str] = []
    for seed_dir in sorted(root.rglob("seed_*")):
        if not seed_dir.is_dir():
            continue
        setting = _setting_path(seed_dir, root)
        if _excluded(setting, exclude_prefixes):
            continue
        ckpt = _primary_checkpoint(seed_dir)
        if ckpt is None:
            continue
        try:
            tag = resolve_output_tag_from_run_dir(seed_dir)
            model = _load_model(seed_dir, tag, ckpt, device)
            fro = _frobenius_norm(model)
            rows.append(
                RunRow(
                    frobenius_norm=fro,
                    setting=setting,
                    seed=seed_dir.name,
                    checkpoint=ckpt.name,
                )
            )
        except Exception as exc:
            errors.append(f"{seed_dir}: {type(exc).__name__}: {exc}")
    rows.sort(key=lambda r: r.frobenius_norm, reverse=True)
    return rows, errors


def aggregate_by_setting(rows: list[RunRow]) -> list[tuple[float, float, int, str]]:
    by_setting: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_setting[row.setting].append(row.frobenius_norm)
    agg = [
        (max(vals), sum(vals) / len(vals), len(vals), setting)
        for setting, vals in by_setting.items()
    ]
    agg.sort(key=lambda t: t[0], reverse=True)
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("c_outputs/velocity_pca_ei_short_until_go"),
        help="Tag output root (contains hyperparameter folders and seed_* dirs).",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        default="",
        help="Comma-separated setting path prefixes to skip (e.g. archive,mixed_prune).",
    )
    parser.add_argument("--top-settings", type=int, default=15)
    parser.add_argument("--top-runs", type=int, default=15)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    exclude = tuple(p.strip() for p in args.exclude.split(",") if p.strip())
    device = torch.device("cpu")

    rows, errors = collect_rows(root, exclude_prefixes=exclude, device=device)
    agg = aggregate_by_setting(rows)

    print(f"root: {root}")
    print(f"runs: {len(rows)}  settings: {len(agg)}  errors: {len(errors)}")
    if exclude:
        print(f"exclude prefixes: {exclude}")

    print(f"\nTop {args.top_settings} settings (max ||J||_F over seeds):")
    for mx, mean, n, setting in agg[: args.top_settings]:
        print(f"  max={mx:8.4f}  mean={mean:8.4f}  n={n:3d}  {setting}")

    print(f"\nTop {args.top_runs} runs:")
    for row in rows[: args.top_runs]:
        print(f"  {row.frobenius_norm:8.4f}  {row.setting}  {row.seed}  ({row.checkpoint})")

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for line in errors[:20]:
            print(f"  {line}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")

    if args.json_out is not None:
        payload = {
            "root": str(root),
            "exclude_prefixes": list(exclude),
            "runs": [asdict(r) for r in rows],
            "settings": [
                {"setting": s, "max": mx, "mean": mean, "n_seeds": n}
                for mx, mean, n, s in agg
            ],
            "errors": errors,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
