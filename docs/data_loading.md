# Data loading reference

Overview of how raw data is preprocessed, how cached artifacts are loaded, and how trained RNN rollouts are read back. Primary modules live under `src/drnn/data/`.

| Module | Role |
|--------|------|
| **`generation.py`** | Raw `.mat` access, trial preprocessing, **writing** NPZ/CSV caches |
| **`dataloader.py`** | **Reading** preprocessed artifacts + NKT + saved RNN rollouts |
| **`rnn_dataset.py`** | Building `DoubleReachDataset` for training |

**Notebooks and analysis scripts should import loaders from `drnn.data.dataloader`** (or via `drnn.data` re-exports).

---

## Data flow

```mermaid
flowchart TD
  beh["behData.mat"]
  nkt["NKT_158.mat"]

  beh --> gen_evt["generate_events_csv"]
  gen_evt --> evt_csv["event.csv"]
  beh --> gen_emg["generate_emg_trials_dataset"]
  gen_emg --> emg_npz["emg_trials.npz"]
  beh --> gen_kin["generate_kinematics_trials_dataset"]
  gen_kin --> kin_npz["kinematics_trials.npz"]

  nkt --> build_nkt["build_nkt_18conditions"]
  build_nkt --> nkt_mo["nkt_trials_18conditions_mo.npz"]
  nkt_mo --> build_nkt_go["build_nkt_go_aligned"]
  build_nkt_go --> nkt_go["nkt_trials_18conditions_go.npz"]
  nkt --> gen_pca["generate_pca_input_spec"]
  gen_pca --> pca_npz["pca_input_spec.npz"]

  emg_npz --> load_dl["dataloader.py"]
  kin_npz --> load_dl
  pca_npz --> load_dl
  evt_csv --> load_dl
  nkt_mo --> load_dl
  nkt_go --> load_dl

  load_dl --> build_ds["build_trial_dataset"]
  build_ds --> ds["DoubleReachDataset"]

  ds --> save_rollout["save_rollout_npz"]
  save_rollout --> rollout_npz["{tag}_rollout.npz"]
  rollout_npz --> load_dl
  load_dl --> bundle["RolloutBundle"]
```

**Regenerate preprocessed artifacts:** `python scripts/a_generate_and_train/generate_data.py [--only events|emg|kinematics|pca|nkt|nkt_go|all]`

---

## Alignment (sequence-onset RNN vs NKT compare)

RNN training uses a **sequence-onset** (`cue_on`) pipeline under `a_data/`:

| Artifact | Path | Window |
|----------|------|--------|
| EMG / kinematics / torque targets | `a_data/emg_trials.npz`, `data/kinematics_trials.npz`, `data/torque_trials.npz` | `[0, +2.66]` from `cue_on` (266 bins); go/seq indices trial-wise |
| PCA input | `a_data/pca_input_spec.npz` | shared condition vectors |
| RNN outputs | `c_outputs/{tag}/` | same sequence-onset window |

NKT has two **compare** caches (events shared):

| Align | Path | Window |
|-------|------|--------|
| MO | `a_data/nkt_trials_18conditions_mo.npz` | `[-1.15, +1.15]` (230 bins) |
| go | `a_data/nkt_trials_18conditions_go.npz` | `[-0.67, +1.15]` (182 bins), sliced from MO NKT |

Helpers: `src/drnn/alignment.py` (`nkt_trials_path`, `window_for_nkt_align`).

**Dual RNN rollout views** (post-hoc from sequence-onset rollouts):

- `align_rollout_to_nkt(bundle, view="go")` → match go NKT `[-0.67, +1.15]`
- `align_rollout_to_nkt(bundle, view="mo")` → match MO NKT `[-1.15, +1.15]`

Trials are never dropped: compare windows that start before `cue_on` are **edge-padded** (repeat earliest train sample) in `align_rollout_to_nkt`.

Optional writes: `{tag}_rollout_go.npz` / `{tag}_rollout_mo.npz` under `c_outputs/{tag}/` via `save_aligned_rollout_views`.

---

## Paths and constants

Defined in `src/drnn/constants.py`.

| Constant | Path / value | Role |
|----------|--------------|------|
| `BEH_PATH` | `a_data/behData.mat` | Behaviour + Vicon + `event_full` |
| `NKT_PATH` | `a_data/NKT_158.mat` | Biological neuron spike counts (raw 1 kHz) |
| `EMG_TRIALS_PATH` | `a_data/emg_trials.npz` | MO-aligned EMG trials @ 100 Hz |
| `KINEMATICS_TRIALS_PATH` | `a_data/kinematics_trials.npz` | MO-aligned kinematics @ 100 Hz |
| `TORQUE_TRIALS_PATH` | `a_data/torque_trials.npz` | Cue-aligned shoulder/elbow torque @ 100 Hz |
| `PCA_RNN_SPEC_PATH` | `a_data/pca_input_spec.npz` | Per-condition PCA input vectors (shared) |
| `NKT_MO_TRIALS_PATH` | `a_data/nkt_trials_18conditions_mo.npz` | MO-aligned NKT @ 100 Hz |
| `NKT_GO_TRIALS_PATH` | `a_data/nkt_trials_18conditions_go.npz` | Go-aligned NKT compare window @ 100 Hz |
| `NKT_EVENT_18CONDITIONS_PATH` | `a_data/nkt_event_18conditions.csv` | Shared NKT event table |
| `RNN_ANCHOR` / `RNN_PRE_S` / `RNN_POST_S` | `cue_on` / `0.0` / `2.66` | RNN train window (266 bins @ 100 Hz) |
| `EVENT_CSV_PATH` | `a_data/event.csv` | Exported trial event table |
| `DT` | `0.01` s | 100 Hz bin width |
| `N_PRE` | `130` | Move-onset bin index in 100 Hz arrays |
| `NKT_MO_IDX_1KHZ` | `1300` | Move-onset index in 1 kHz NKT |
| `NKT_WINDOW_PRE/POST` | `1.15` / `1.15` s | Corrected MO-aligned window (`NKT_MAT_MO_PRE_S=1.3` in source mat) |

**RNN tags:** `emg_rnn`, `kinematics_rnn`, `emg_rnn`, `kinematics_rnn`, `torque_rnn`

Assemble output paths from `OUTPUTS_DIR` at the call site, e.g. `OUTPUTS_DIR / tag / "figures" / "pca.svg"`.

| Helper | Returns |
|--------|---------|
| `rnn_artifact(tag, kind)` | Named RNN artifact (`checkpoint`, `history_npz`, `history_json`, `rollout`) under `OUTPUTS_DIR / tag` |
| `CONDITION_DF` | Condition metadata from `condition_map.csv` (via `load_condition_map()`) |

---

## 1. Preprocessing and generation — `src/drnn/data/generation.py`

Builds and writes artifacts from raw files. Load functions are **implemented here** but **exported through `dataloader.py`** for reading.

### Raw / event loading

| Function | Returns | Notes |
|----------|---------|-------|
| `load_behavior_mat(beh_path=BEH_PATH)` | `dict` | Full `scipy.io.loadmat` of `behData.mat` |
| `load_event(beh_path=BEH_PATH)` | `pd.DataFrame` | Trial table from `event_full` |

### Preprocessed trial NPZ loaders (re-exported by `dataloader.py`)

| Function | Returns | Array shapes (typical) |
|----------|---------|----------------------|
| `load_emg_trials(path=EMG_TRIALS_PATH)` | `(emg, time)` | `(590, 230, 1)`, `(230,)` |
| `load_kinematics_trials(path=KINEMATICS_TRIALS_PATH)` | `(kinematics, time)` | `(590, 230, 2)` pos x/z |
| `load_raw_kinematics_xyz(path=..., beh_path=...)` | `(xyz, conditions)` | `(590, 230, 3)`, `(590,)` |
| `load_pca_input_spec(path=PCA_RNN_SPEC_PATH)` | `cond_pc_vector` ndarray | `(n_conditions, n_components)` |

### Trial timing helpers (used by input builders)

| Function | Returns | Notes |
|----------|---------|-------|
| `get_gocue(events, fs, window_pre=1.3)` | `np.ndarray` int | Per-trial index: trial start → go cue (exclusive) |
| `get_seqcue(events, fs, window_pre=1.3)` | `(seq_on_idx, seq_off_idx)` | Sequence-cue window indices relative to MO grid |

### Resampling / trial extraction helpers

Used during dataset **generation**, not at RNN training time.

| Function | Role |
|----------|------|
| `sort_and_dedupe(t_raw, y_raw)` | Sort timestamps; average duplicates |
| `resample_to_frequency(t_raw, y_raw, fs)` | Uniform grid resampling |
| `trial_window_len(window_pre, window_post, dt)` | Sample counts for MO window |
| `_fixed_move_onset_grid(window_pre, window_post, dt)` | MO-relative time grid |
| `take_trial(time, data, anchor, grid)` | Interpolate one trial onto fixed grid |
| `take_trials(time, data, anchors, ...)` | Batch version → `(n_trials, n_time, ...)` |
| `save_trials(values, times, output, value_key=...)` | Write `{value_key, time}` NPZ |

### EMG / kinematics preprocessing

| Function | Role |
|----------|------|
| `emg_rectify(y, baseline=None)` | Full-wave rectify |
| `emg_envelope(y_rect, fs, cutoff_hz=10)` | Low-pass envelope |
| `normalize_emg_trials(emg, events, fs, window_pre)` | Per-trial baseline normalization |
| `normalize_kinematics_trials(kinematics, events, fs, window_pre)` | Prep-period z-score |
| `_extract_vicon_xyz_trials(beh_path, ...)` | Raw Vicon XYZ per trial |

### Dataset generation (write NPZ artifacts)

| Function | Output |
|----------|--------|
| `generate_events_csv(...)` | `a_data/event.csv` |
| `generate_emg_trials_dataset(...)` | `a_data/emg_trials.npz` |
| `generate_kinematics_trials_dataset(...)` | `a_data/kinematics_trials.npz` (+ `xyz`, `conditions` when regenerated) |
| `generate_pca_input_spec(n_components=6, ...)` | `a_data/pca_input_spec.npz` |

### NKT build pipeline (PCA input + cached 100 Hz trials)

| Function | Returns | Notes |
|----------|---------|-------|
| `_mean_bin_nkt(nkt, source_fs, target_fs)` | Downsampled rates | Internal |
| `build_nkt_18conditions(nkt_path, ...)` | `(nkt_trials, conditions, event, time_axis)` | Filters conditions 1–18, downsamples to 100 Hz; writes `nkt_trials_18conditions_mo.npz` + `nkt_event_18conditions.csv` |
| `build_nkt_go_aligned(...)` | `(nkt_trials, event, time_axis)` | Slices MO NKT to go window; writes `nkt_trials_18conditions_go.npz` |
| `load_NKT_18conditions(..., align='mo'|'go')` | `(nkt_trials, event_df)` | Loads cached 18-condition NKT @ 100 Hz (re-exported by `dataloader.py`) |
| `pca_spec_from_npz(data, cond_map, ...)` | `dict` | Rebuilds `{cond_pc_vector, n_components, window_post}` for input builder |
| `normalize_pca_pc_vectors(cond_pc_vector)` | `(scaled, stats)` | Global max-abs scaling to [-1, 1] |

---

## 2. Data loader — `src/drnn/data/dataloader.py`

Single entry point for **reading** preprocessed caches and RNN outputs. Re-exports generation artifact loaders and adds NKT + rollout helpers.

### Preprocessed trial / event loaders

| Function | Source artifact | Returns |
|----------|-----------------|---------|
| `load_behavior_mat(...)` | `behData.mat` | `dict` |
| `load_event(...)` | `behData.mat` | `pd.DataFrame` |
| `load_emg_trials(...)` | `emg_trials.npz` | `(emg, time)` |
| `load_kinematics_trials(...)` | `kinematics_trials.npz` | `(kinematics, time)` |
| `load_raw_kinematics_xyz(...)` | npz or `behData.mat` | `(xyz, conditions)` |
| `load_pca_input_spec(...)` | `pca_input_spec.npz` | `cond_pc_vector` ndarray |
| `load_NKT_18conditions(...)` | `nkt_trials_18conditions_{mo,go}.npz` | `(nkt_trials, event_df)` @ 100 Hz |

### NKT recordings

| Function | Returns | Sampling / layout |
|----------|---------|-------------------|
| **`load_nkt_trial_rates(nkt_path, valid_conditions=None)`** | `(rates, conditions)` | 100 Hz cached NPZ. `(n_trials, n_time, n_neurons)` |
| **`load_nkt_raw(nkt_path, valid_conditions=None)`** | `(nkt, conditions)` | 1 kHz raw mat. `(n_neurons, n_trials, n_time_ms)` |
| `load_nkt_firing_rates(...)` | `(rates, conditions)` | Alias for `load_nkt_trial_rates` |
| `load_nkt_condition_averages(...)` | `dict[int, ndarray]` | Condition-mean trajectories @ 100 Hz |

Neurons 41–158 are pre-filtered in the cached 18-condition NPZ.

### Saved RNN rollouts

Saved after training via `save_rollout_npz` in `src/drnn/models/sussillo_trainer.py`.

**Rollout NPZ keys:** `predictions`, `rates`, `x`, `conditions`, `train_idx`, `val_idx` (+ optional `tag`, `hidden_size`)

| Array | Typical shape | Meaning |
|-------|---------------|---------|
| `predictions` | `(n_trials, n_time, n_out)` | Model readout |
| `rates` | `(n_trials, n_time, n_hidden)` | Firing rates |
| `x` | `(n_trials, n_time, n_hidden)` | Hidden state (pre-nonlinearity) |
| `conditions` | `(n_trials,)` | Condition IDs |
| `train_idx` / `val_idx` | `(n_train/val,)` | Stratified split indices |

| Function | Returns | Notes |
|----------|---------|-------|
| **`load_rollout_bundle(tag, rollout_path=None)`** | `RolloutBundle` | Rollout NPZ + rebuilt `inputs`/`targets` via `build_trial_dataset_for_tag` + training history |
| **`subset_rollout(bundle, split="all")`** | `dict` of arrays | Filter by `"train"`, `"val"`, `"test"`, or `"all"` |
| `history_to_arrays(bundle)` | `dict` | Normalize JSON or NPZ history → `epoch`, `train_mse`, `val_mse`, … |
| `load_rnn_firing_rates(tag, split="all", ...)` | `(rates, conditions)` | Shortcut over bundle + subset |

### Shared trial helpers

| Function | Role |
|----------|------|
| `condition_average_trajectories(trajectories, conditions)` | Mean trajectory per condition |
| `condition_averages_dict(trajectories, conditions, valid_conditions=None)` | Keyed condition means |

### `RolloutBundle` fields

`tag`, `predictions`, `rates`, `x`, `conditions`, `train_idx`, `val_idx`, `inputs`, `targets`, `go_indices`, `history_json`, `history_npz`, `dt`, `window_pre`, `window_post`

---

## 3. RNN dataset builders — `src/drnn/data/rnn_dataset.py`

### Main entry points

| Function | Returns | Notes |
|----------|---------|-------|
| **`build_trial_dataset(input_mode, target, ...)`** | `(DoubleReachDataset, stats_dict)` | `input_mode`: `"cue"` \| `"pca"`. `target`: `"emg"` \| `"kinematics"` \| `"torque"`. |
| **`build_trial_dataset_for_tag(tag)`** | `(DoubleReachDataset, stats_dict)` | Tag → kwargs mapping for the four RNN pipelines |

Tag → dataset kwargs:

| Tag | `input_mode` | `target` | Extra |
|-----|--------------|----------|-------|
| `emg_rnn` | `cue` | `emg` | — |
| `kinematics_rnn` | `cue` | `kinematics` | — |
| `emg_rnn` | `pca` | `emg` | `n_pca_components=6` |
| `kinematics_rnn` | `pca` | `kinematics` | `n_pca_components=6` |
| `torque_rnn` | `pca` | `torque` | `n_pca_components=6` |

### Input builders

| Function | Output shape per trial | Channels |
|----------|------------------------|----------|
| `build_cue_inputs(events, targets_time, cond_map, window_pre)` | `(n_time, 5)` | sin/cos target dirs + fixation |
| `build_pca_trial_inputs(events, targets_time, pca_npz, ...)` | `(n_time, n_pc+1)` | PCA vector + fixation until go |

### PyTorch container

| Class / field | Role |
|---------------|------|
| `DoubleReachDataset` | `Dataset` with `inputs`, `targets`, `conditions`, `go_indices`, `trial_idx` |
| `RnnEvents` | Dataclass for per-trial timing metadata |

### Train/val split

| Function | Module | Role |
|----------|--------|------|
| `split_indices(conditions, train_frac=0.8, seed=42)` | `drnn.models.sussillo_trainer` | Stratified per-condition train/val indices |

### Saving (training side)

| Function | Module | Role |
|----------|--------|------|
| `save_rollout_npz(path, model, dataset, train_idx, val_idx, ...)` | `sussillo_trainer` | Forward pass all trials; write NPZ |
| `save_history_json(path, tag, best_val_mse, config, epochs)` | `sussillo_trainer` | Write JSON training log |
| `load_state_dict_checkpoint(model, checkpoint_path, key=None)` | `sussillo_trainer` | Load model weights |

---

## 4. Regression prep — `src/drnn/analysis/regression.py`

Fig. 5 regression preprocessing lives in the analysis module (not `dataloader.py`):

| Function | Role |
|----------|------|
| `prep_softn(rates, conditions, ...)` | Shared NKT + RNN prep → `RegressionPrep` |
| `run_regression_from_nkt()` | `load_nkt_trial_rates` → `prep_softn` → fit → save NPZ |
| `run_regression_from_rollout(tag)` | `load_rollout_bundle` → `prep_softn` → fit → save NPZ |
| `plot_regression_from_nkt()` / `plot_regression_from_rollout(tag)` | load NPZ → figure |
| `softnorm(data, eps=5.0)` | Per-unit min-max normalization |

`RegressionPrep` fields: `fr_stack`, `theta1_deg`, `theta21_deg`, `dr_cond_ids`, `neuron_indices`, `bin_time`.

See `docs/regression.md` for the full pipeline.

---

## 5. Plotting-layer loaders — `src/drnn/plotting/rnn.py`

Higher-level bundles for notebooks (import from `drnn.plotting`, not `dataloader`).

| Function | Returns | Used for |
|----------|---------|----------|
| `build_pca_rnn_trial_view(n_pca_components=6)` | `PcaRnnTrialViewData` | PCA inputs + EMG + kinematics targets together |
| `load_nkt_plot_data(nkt_path=NKT_PATH)` | `NktPlotData` | NKT rates + go/cue times relative to MO |

Kinematics plotting uses `load_raw_kinematics_xyz` / `load_event` via `src/drnn/plotting/kinematics.py` (imported from `dataloader`).

---

## 6. Analysis-layer loaders (downstream)

These consume data loaded via `dataloader.py`; listed for discoverability.

| Function | Module | Loads via |
|----------|--------|-----------|
| `prepare_rollout_pcalda_features(...)` | `analysis/pca_lda_shared.py` | Rollout rates/hidden state |
| `prepare_nkt_pcalda_features(...)` | `analysis/pca_lda_shared.py` | `load_nkt_raw` |
| `compute_*_from_rollout(...)` | `analysis/pca.py`, `lda.py` | `load_rollout_bundle` |
| `run_jpca_from_rollout(...)`, `run_jpca_from_nkt(...)` | `analysis/jpca.py` | `load_rollout_bundle`, `load_nkt_trial_rates` |
| `run_regression_from_rollout(...)` | `analysis/regression.py` | `load_rollout_bundle` |
| `analyze_fixed_points(...)` | `analysis/fixed_points.py` | `load_rollout_bundle` + checkpoint |
| `compute_nkt_lda` | `analysis/nkt_hidden_state.py` | `load_nkt_raw` |

Analysis modules write NPZ outputs directly with `numpy.savez` under `c_outputs/{tag}/analysis/`.

---

## 7. Public import surface

### Recommended: `drnn.data.dataloader`

```python
from drnn.data.dataloader import (
    # Events / preprocessed trials
    load_event,
    load_emg_trials,
    load_kinematics_trials,
    load_raw_kinematics_xyz,
    load_pca_input_spec,
    load_behavior_mat,
    # NKT
    load_nkt_trial_rates,
    load_nkt_raw,
    load_NKT_18conditions,
    load_nkt_firing_rates,
    load_nkt_condition_averages,
    # RNN rollouts
    load_rollout_bundle,
    subset_rollout,
    RolloutBundle,
    load_rnn_firing_rates,
    history_to_arrays,
    condition_average_trajectories,
    condition_averages_dict,
)
```

### Also available: `drnn.data` re-exports

`src/drnn/data/__init__.py` re-exports all `dataloader` loaders plus dataset builders, generation writers, and regression prep:

```python
from drnn.data import (
    load_event, load_rollout_bundle, load_nkt_trial_rates,
    build_trial_dataset, split_indices,
    prep_softn, RegressionPrep,
    generate_emg_trials_dataset, build_nkt_18conditions,
)
```

Generation-only functions (`generate_*`, `build_nkt_18conditions`, `emg_rectify`, …) are imported from `drnn.data.generation` in training scripts.

---

## 8. Common usage patterns

**Notebook: hand kinematics + events**
```python
from drnn.data.dataloader import load_event, load_kinematics_trials, load_raw_kinematics_xyz

kin, time = load_kinematics_trials()
xyz, conditions = load_raw_kinematics_xyz()
events = load_event()
```

**Training script: build dataset**
```python
from drnn.data import build_trial_dataset, split_indices

dataset, stats = build_trial_dataset(input_mode="pca", target="emg", n_pca_components=6)
train_idx, val_idx = split_indices(dataset.conditions)
```

**Analysis: load trained RNN rollout**
```python
from drnn.data.dataloader import load_rollout_bundle, subset_rollout

bundle = load_rollout_bundle("kinematics_rnn")
val = subset_rollout(bundle, split="val")
rates, conditions = val["rates"], val["conditions"]
```

**NKT diagnostics**
```python
from drnn.data.dataloader import load_nkt_trial_rates

rates, conditions = load_nkt_trial_rates()  # 100 Hz, neurons 41–158
```

**Fig. 5 regression**
```python
from drnn.analysis import run_regression_from_nkt, run_regression_from_rollout
```
