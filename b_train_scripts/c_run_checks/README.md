# Post-training checks (`c_run_checks`)

Build derived data first with `generate_datasets.py` (see the repo README). Then run checks on one trained seed directory under `c_outputs/{tag}/.../seed_0044/`.

Cue EI **CCA matrices** (α×β per `lr`): see [`c_outputs/CCA_HYPERPARAM_GRIDS.md`](../../c_outputs/CCA_HYPERPARAM_GRIDS.md). Refresh after training:

```bash
uv run python b_train_scripts/c_run_checks/render_cca_grids_md.py
```

## Run checks

```bash
uv run python b_train_scripts/c_run_checks/pipeline.py \
  --run-dir c_outputs/velocity_pca_ei_short_until_go/.../seed_0043 \
  --checkpoint both \
  --analyses jpca,tuning,weights,regression_quick \
  --plot-only
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--analyses` | `jpca,tuning,weights,regression_quick` | Comma list or `all` (`rollout`, `jpca`, `tuning`, `weights`, `regression_quick`) |
| `--checkpoint` | `both` | `mse`, `cca`, or `both` — which `.pth` drives rollouts and plots |
| `--plot-only` | off | Reuse existing rollouts; skip regeneration |
| `--skip-regression` | off | Omit quick regression even if listed in `--analyses` |
Full four-model regression (conditions 1–18): `d_experiments/fig5_regression/a_run_full_regression.py`.

## Weights report only

```bash
uv run python b_train_scripts/c_run_checks/weights_report.py \
  --run-dir c_outputs/.../seed_0043 \
  --checkpoint both
```

Writes `figures/recurrent_weights_report.txt` (spectrum, Schur stats, per-unit connectivity, neuron-type → neuron-type blocks).

## Rank J Frobenius norm across settings

```bash
uv run python b_train_scripts/c_run_checks/rank_j_frobenius.py \
  --root c_outputs/velocity_pca_ei_short_until_go \
  --top-settings 15
```

Optional: `--exclude archive,mixed_prune` to limit to main `ei_*` sweeps; `--json-out path.json` for machine-readable output.

## Wrappers

`pipeline.install_run_analysis_wrappers()` writes `c_outputs/{tag}/run_analysis.py` that calls `pipeline.py` for each seed dir you pass at train time.

## Condition map

```bash
uv run python b_train_scripts/c_run_checks/generate_condition_map.py
```

## Data-layer baseline hashes

```bash
uv run python b_train_scripts/c_run_checks/verify_data_layer_baseline.py
# uv run python b_train_scripts/c_run_checks/verify_data_layer_baseline.py --write-baseline
```

Compares canonical `build_trial_dataset` / `build_nkt36_rollout_dataset` outputs to `data_layer_baseline.json` in this directory.
