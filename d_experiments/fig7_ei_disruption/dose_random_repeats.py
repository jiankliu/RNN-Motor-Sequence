"""Within-class random silencing repeats (metrics + H2; rollouts optional)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import torch

from decode_analysis import (
    compute_decode_kappas,
    decode_condition_fields,
    prep_features,
)
from common import (
    BATCH_SIZE,
    DECODE_K_VALUES,
    DECODE_RANDOM_REPEATS,
    DoseCondition,
    K_VALUES,
    REPEAT_FAMILIES,
    SEED,
    SilenceFamily,
    TRAIN_FRACTION,
    _baseline_rollout_path,
    analysis_spec,
    apply_family,
    coerce_run,
    dose_h2_path,
    dose_random_repeats_dir,
    family_names,
    h2_npz_has_baseline_mask,
    load_dose_baseline_stats,
    load_pv_som_model,
    random_repeat_seed,
    resolve_family,
    run_h2_for_rollout,
    select_units_for_family,
    summarize_h2,
    summarize_with_deltas,
)
from drnn.data import split_indices
from drnn.models.sussillo_trainer import save_rollout_npz


def _random_repeats_summary_path(tag) -> Path:
    return dose_random_repeats_dir(tag) / "summary_dose.json"


def _metrics_path(tag, slug: str) -> Path:
    return dose_random_repeats_dir(tag) / f"metrics_{slug}.json"


def _read_metrics(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _write_metrics(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _baseline_decode_kappas(tag, *, seed: int = 0) -> dict[str, float]:
    run = coerce_run(tag)
    spec = analysis_spec(run)
    baseline_path = _baseline_rollout_path(run)
    feat, cond = prep_features(baseline_path, spec.dataset_tag)
    return compute_decode_kappas(feat, cond, seed=seed)


def load_random_repeats_summary(tag) -> dict[str, Any] | None:
    path = _random_repeats_summary_path(tag)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_random_repeats_summary(tag, rows: list[dict[str, Any]]) -> Path:
    base = dose_random_repeats_dir(tag)
    base.mkdir(parents=True, exist_ok=True)
    run = coerce_run(tag)
    path = _random_repeats_summary_path(run)
    existing = load_random_repeats_summary(run)
    merged: dict[str, dict[str, Any]] = {}
    if existing is not None:
        for row in existing.get("conditions", []):
            merged[str(row.get("slug", ""))] = row
    for row in rows:
        merged[str(row.get("slug", ""))] = row
    all_rows = [r for r in merged.values() if r.get("slug")]
    all_rows.sort(key=lambda r: (r.get("strategy", ""), r.get("k", 0), r.get("repeat") or 0))
    k_present = tuple(sorted({int(r["k"]) for r in all_rows if r.get("k") is not None}))
    payload = {
        "tag": run.tag,
        "seed": run.seed,
        "rnn_checkpoint": run.checkpoint,
        "source": "dose",
        "n_repeats": len({int(r["repeat"]) for r in all_rows if "repeat" in r}) or DECODE_RANDOM_REPEATS,
        "k_values": list(k_present) if k_present else list(K_VALUES),
        "conditions": all_rows,
        "perturbation": "class_pathway",
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _repeat_cache_ok(tag, condition: DoseCondition) -> bool:
    metrics = _read_metrics(_metrics_path(tag, condition.slug))
    if metrics is None:
        return False
    return h2_npz_has_baseline_mask(dose_h2_path(tag, condition))


def _run_family_repeat(
    tag,
    family: SilenceFamily,
    k: int,
    repeat: int,
    *,
    device: torch.device,
    decode_seed: int,
    save_rollout: bool,
) -> dict[str, Any]:
    condition = DoseCondition(k=k, strategy=family.name, repeat=repeat)
    out_path = _metrics_path(tag, condition.slug)
    existing = _read_metrics(out_path)
    if existing is not None and _repeat_cache_ok(tag, condition):
        return existing

    model, dataset, config = load_pv_som_model(tag, device=device)
    train_idx, val_idx = split_indices(dataset.conditions, TRAIN_FRACTION, SEED)
    picked_t = select_units_for_family(
        model,
        k,
        tag,
        family,
        seed=random_repeat_seed(repeat) + 1_000 * list(family_names()).index(family.name),
    )
    silenced = picked_t.cpu().tolist()
    model = apply_family(model, picked_t, family, seed=SEED)

    dose_random_repeats_dir(tag).mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        save_rollout_npz(
            tmp_path,
            model=model,
            dataset=dataset,
            train_idx=train_idx,
            val_idx=val_idx,
            device=device,
            batch_size=BATCH_SIZE,
            metadata={
                "tag": analysis_spec(tag).dataset_tag,
                "hidden_size": config.hidden_size,
                "perturbation": condition.slug,
                "silenced_units": silenced,
                "k": k,
                "strategy": family.name,
                "repeat": repeat,
            },
        )
        h2_path = dose_h2_path(tag, condition)
        run_h2_for_rollout(
            tmp_path,
            h2_path,
            run=coerce_run(tag),
            dataset_tag=analysis_spec(tag).dataset_tag,
        )
        targets = dataset.targets.numpy()
        stats = summarize_h2(h2_path, rollout_path=tmp_path, targets=targets)
        baseline = load_dose_baseline_stats(tag)
        row = summarize_with_deltas(stats, baseline)
        feat, cond = prep_features(tmp_path, analysis_spec(tag).dataset_tag)
        scores = compute_decode_kappas(feat, cond, seed=decode_seed)
        baseline_kappa = _baseline_decode_kappas(tag, seed=decode_seed)
        row.update(
            {
                "tag": getattr(tag, "tag", tag),
                "seed": getattr(tag, "seed", None),
                "source": "dose",
                "k": k,
                "repeat": repeat,
                "strategy": family.name,
                "slug": condition.slug,
                "silenced_units": silenced,
                **decode_condition_fields(scores, baseline_kappa),
            }
        )
        _write_metrics(out_path, row)
        if save_rollout:
            dest = dose_random_repeats_dir(tag) / f"rollout_{condition.slug}.npz"
            tmp_path.replace(dest)
        else:
            tmp_path.unlink(missing_ok=True)
        return row
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def run_all_random_repeats(
    tag,
    *,
    n_repeats: int = DECODE_RANDOM_REPEATS,
    k_values: tuple[int, ...] = DECODE_K_VALUES,
    families: tuple[SilenceFamily, ...] = REPEAT_FAMILIES,
    device: torch.device,
    decode_seed: int = 0,
    save_rollout: bool = False,
    skip_existing: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family in families:
        for k in k_values:
            for repeat in range(n_repeats):
                condition = DoseCondition(k=k, strategy=family.name, repeat=repeat)
                slug = condition.slug
                metrics = _metrics_path(tag, slug)
                if skip_existing and _repeat_cache_ok(tag, condition):
                    rows.append(_read_metrics(metrics))  # type: ignore[arg-type]
                    print(f"SKIP {slug}")
                    continue
                if skip_existing and metrics.is_file():
                    print(f"RECOMPUTE {slug} (stale metrics or H2)")
                print(f"\n--- {slug} ---")
                row = _run_family_repeat(
                    tag,
                    family,
                    k,
                    repeat,
                    device=device,
                    decode_seed=decode_seed,
                    save_rollout=save_rollout,
                )
                rows.append(row)
                print(
                    f"  Δtask_mse={row.get('delta_task_mse', float('nan')):+.4f}  "
                    f"Δjoint κ={row.get('delta_joint_kappa', float('nan')):+.4f}"
                )
    write_random_repeats_summary(tag, rows)
    return rows
