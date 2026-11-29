# Regression analysis (Wang et al. Fig. 5)

Sliding-window regression that fits four directional tuning models to each unit's soft-normalized, condition-averaged firing rate over time. Used to compare **additive** vs **multiplicative** joint coding in biological NKT neurons and in trained RNN hidden rates.

Implementation: `src/drnn/analysis/regression.py`

---

## Overview

For each **Double Reach (DR)** condition, the task has two reach directions:

- **θ1** — first reach direction (degrees)
- **θ21** — second reach direction relative to the first (degrees)

At each time bin, each unit's DR condition-averaged rate is fit with four nested cosine models. The analysis asks whether **multiplicative** tuning (interaction between θ1 and θ21) explains variance better than **additive** tuning alone.

### Public API

| Function | Role |
|----------|------|
| `run_regression_onfr` | Core: fit all units × bins, permutation baselines, Wilcoxon timeline |
| `save_regression_results` | Write in-memory results to NPZ |
| `load_regression_results` | Load saved NPZ into a results dict |
| `plot_regression` | Plot from in-memory dict or NPZ path |
| `run_regression_from_nkt` | Load NKT → `prep_softn` → `run_regression_onfr` → save NPZ |
| `run_regression_from_rollout` | Load rollout → `prep_softn` → `run_regression_onfr` → save NPZ |
| `plot_regression_from_nkt` | Load saved NKT NPZ → write figure |
| `plot_regression_from_rollout` | Load saved rollout NPZ → write figure |

`run_regression_from_*` return `{"results": Path}`. Plot entry points return `{"figure": Path, "results": Path}`.

Also exported from `drnn.data` for custom pipelines: `prep_softn`, `RegressionPrep`, `softnorm`.

---

## Forward flow (end to end)

```mermaid
flowchart TD
  subgraph entry [Entry]
    nkt_fn["run_regression_from_nkt()"]
    rnn_fn["run_regression_from_rollout()"]
  end

  subgraph phase1 [Phase 1 — prep_softn]
    nkt_load["load_nkt_trial_rates"]
    rollout["load_rollout_bundle → subset_rollout"]
    prep["prep_softn (shared NKT + RNN)"]
    nkt_load --> prep
    rollout --> prep
  end

  subgraph phase2 [Phase 2 — Per-window fit]
    one_neuron["_fit_one_neuron (all bins)"]
    one_bin["_fit_all_tuning_models (one neuron, one bin)"]
    one_model["_fit_tuning_model × 4 models"]
    one_bin --> one_model
    one_neuron --> one_bin
  end

  subgraph phase3 [Phase 3 — run_regression_onfr]
    parallel["_fit_all_neurons (n_jobs workers)"]
    perm["_compute_permutation_baselines"]
    wilc["_compute_wilcoxon_timeline"]
    prep --> parallel
    parallel --> one_neuron
    parallel --> perm
    parallel --> wilc
  end

  subgraph phase4 [Phase 4 — Save]
    save["save_regression_results"]
    npz["regression.npz"]
    save --> npz
  end

  subgraph phase5 [Phase 5 — Plot]
    plot_fn["plot_regression / plot_regression_from_*"]
    load["load_regression_results"]
    plot_fn --> load
    load --> npz
    plot_fn --> fig["c_outputs/{tag}/figures/regression.svg"]
  end

  nkt_fn --> nkt_load
  rnn_fn --> rollout
  nkt_fn --> parallel
  rnn_fn --> parallel
  parallel --> save
  perm --> save
  wilc --> save
```

### Phase 1 — `prep_softn` (shared by NKT and RNN)

Both data sources use the **same** preprocessing function. Trials are filtered to explicit Wang 18-condition IDs before averaging.

| Constant | Value | Role |
|----------|-------|------|
| `REG_SR_CONDITION_IDS` | `(1, 2, 3, 4, 5, 6)` | Single-reach — included for softnorm only |
| `REG_DR_CONDITION_IDS` | `7 … 18` (12 conditions) | Double-reach — used in tuning fits |
| `REG_CONDITION_IDS` | SR + DR | Required in every prep call |

Pipeline steps inside `prep_softn`:

| Step | Operation | Shape |
|------|-----------|-------|
| 1 | Keep trials with `conditions ∈ REG_CONDITION_IDS`; transpose if `layout="trials_first"` | `(n_units, n_trials, n_time)` |
| 2 | Validate all 18 condition IDs are present | raises `ValueError` if any missing |
| 3 | Sliding-window mean per **trial** (200 ms width, 20 ms step) | `(n_units, n_trials, n_bins)` |
| 4 | Softnorm per unit over **trials × bins** (MATLAB order) | same |
| 5 | Condition average in fixed SR+DR order | `(n_units, 18, n_bins)` |
| 6 | Stack DR conditions + attach θ1, θ21 | `fr_stack (n_dr_conds, n_bins, n_units)` |

#### NKT path

| Step | Function | Notes |
|------|----------|-------|
| Load | `load_nkt_trial_rates` → `load_NKT_18conditions` | `a_data/nkt_trials_18conditions_mo.npz` @ **100 Hz** |
| Prep | `prep_softn(..., scale_to_hz=True)` | neurons 41–158 already filtered in cached NPZ |

Input layout: `(n_trials, n_time, n_units)`.

#### RNN path

| Step | Function | Notes |
|------|----------|-------|
| Load | `load_rollout_bundle(tag)` → `subset_rollout` | `c_outputs/{tag}/{tag}_rollout.npz` @ **100 Hz** |
| Prep | `prep_softn(..., layout="trials_first")` | `scale_to_hz=False` (default) |

Input layout: `(n_trials, n_time, n_hidden)`.

Both paths keep **trial-level** data through binning and softnorm, then collapse trials → conditions. Tuning fits use condition averages only.

### `RegressionPrep` output

| Field | Shape / type | Meaning |
|-------|--------------|---------|
| `fr_stack` | `(n_dr_conds, n_bins, n_units)` | Binned softnorm rates for DR conditions only |
| `theta1_deg` | `(n_dr_conds,)` | First-reach direction per DR condition (repeats across θ21 offsets) |
| `theta21_deg` | `(n_dr_conds,)` | Second-reach direction per DR condition |
| `dr_cond_ids` | `list[int]` | Always `[7, 8, …, 18]` when all conditions present |
| `neuron_indices` | `(n_units,)` | 0-based unit indices (`0 … n_units−1`) |
| `bin_time` | `(n_bins,)` | **Window center** (ms) relative to move onset |

Angles come from `CONDITION_DF.loc[cid, "theta1"]` and `CONDITION_DF.loc[cid, "theta21"]`.

### Phase 2 — One neuron, one time bin

Fitting is a **cross-condition tuning curve**, not a time-series fit.

Call chain per unit:

```text
_fit_all_neurons
  └─ _fit_one_neuron          (one neuron, all bins)
       └─ _fit_all_tuning_models   (one neuron, one bin)
            └─ _fit_tuning_model × 4   (one model each)
```

For one `(neuron ni, bin bi)`:

```python
fr = fr_stack[:, bi, ni]   # (n_dr_conds,) — one softnorm rate per DR condition
fit = _fit_all_tuning_models(theta1_rad, theta21_rad, fr)
```

Four independent nonlinear regressions (5 random restarts, `scipy.optimize.least_squares`):

| Model | Params | Equation |
|-------|--------|----------|
| **single** | 3 | `a1·cos(θ1 − θ_pd) + c` |
| **additive** | 4 | `a1·cos(θ1 − θ_pd) + a2·cos(θ21 − θ_pd) + c` |
| **multiplicative** | 4 | `a1·cos(θ1 − θ_pd) + b·cos(θ21 − θ_pd)·cos(θ1 − θ_pd) + c` |
| **full** | 5 | additive + multiplicative |

Stored per `(ni, bi)`: `r2_single`, `r2_add`, `r2_mul`, `r2_full`, and `|a1|`, `|a2|`, `|b|` from the full model.

Bins with `fr.std() < 1e-10` are skipped (output stays 0).

### Phase 3 — `run_regression_onfr`

Accepts a `RegressionPrep` and runs:

1. **`_fit_all_neurons`** — neuron × bin fitting loop (parallel by default)
2. **`_compute_permutation_baselines`** — shuffle θ labels (optional, `run_permutation=False` to skip)
3. **`_compute_wilcoxon_timeline`** — paired mul vs add per time bin

```python
reg = run_regression_onfr(prep, n_jobs=-1, run_permutation=True, fast_permutation=False)
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_jobs` | `-1` | `1` = serial; `-1` = all CPUs; positive = worker count |
| `run_permutation` | `True` | Compute time-resolved chance levels for `\|a1\|`, `\|a2\|`, `\|b\|` |
| `fast_permutation` | `False` | Subsample neurons during permutation |
| `n_perms` | `200` | Permutation repetitions per shuffle type |

**Parallelism:** workers are dispatched per **neuron** via `ProcessPoolExecutor`. Each worker runs `_fit_one_neuron`, which loops over all time bins serially.

**Non-determinism:** each fit uses random initial guesses (`_initial_guess`). Serial vs parallel runs (or repeated runs) may differ slightly in R² values; use `n_jobs=1` for a single deterministic path.

#### Population statistics

1. **Permutation baselines** — three shuffle types (1st reach, 2nd reach, both → `\|a1\|`, `\|a2\|`, `\|b\|`), `n_perms` reps per neuron×bin; population mean ± 2 SE per bin saved and plotted.
2. **Wilcoxon timeline** — at each time bin, paired test `r2_mul[:, bi]` vs `r2_add[:, bi]` across neurons; mark bins where p < 0.0005 (multiplicative or additive wins).

### Phase 4 — Save

`save_regression_results` writes `c_outputs/{tag}/analysis/regression.npz` with all result arrays.

### Phase 5 — Plot

`plot_regression(npz_path)` or `plot_regression_from_nkt()` / `plot_regression_from_rollout()` loads the NPZ and writes `c_outputs/{tag}/figures/regression.svg` (3 panels, Wang Fig. 5 style).

---

## Window averaging

Each regression time bin is a **200 ms window** stepped by **20 ms**. The firing rate for that bin is the **mean over all samples in the window**:

| Sampling rate | Samples in 200 ms window | Operation |
|---------------|--------------------------|-----------|
| 1 kHz | 200 | `mean(200 samples)` |
| 100 Hz | 20 | `mean(20 samples)` |

```python
binned_trials[:, :, i] = rates[:, :, start:end].mean(axis=2) * hz_scale
binned_trials = softnorm(binned_trials)  # per neuron, all trials × bins
binned[:, c, :] = binned_trials[:, conditions == cid, :].mean(axis=1)
```

- **`mean(axis=2)`** — average across the entire window (sampling rate only sets how many points are averaged).
- **`hz_scale = 1000`** (NKT only) — spikes/ms → Hz. RNN rollouts use `hz_scale = 1`.
- After softnorm, values are unitless; the `× 1000` is nominal for NKT (fits are identical up to scaling without it).

`bin_time[i]` is the **center** of window `i` in ms relative to move onset (matches MATLAB `prep_softn.m`: `t = (-1300:stp:1000-bin_w) + bin_w/2`).

### SR conditions in softnorm, DR only in fits

`prep_softn` averages all 18 conditions (SR + DR) for softnorm so normalization uses the full task range. Tuning fits use **DR conditions only** (7–18), stacked into `fr_stack`:

```python
REG_SR_CONDITION_IDS = (1, 2, 3, 4, 5, 6)
REG_DR_CONDITION_IDS = tuple(range(7, 19))  # 7–18
```

Single-reach conditions contribute to softnorm but are excluded from `_fit_all_tuning_models`.

---

## Data sources

### Biological NKT

```python
from drnn.analysis import run_regression_from_nkt, plot_regression_from_nkt

paths = run_regression_from_nkt(fast_permutation=True)
fig_paths = plot_regression_from_nkt()
```

Internal chain: `load_nkt_trial_rates` → `prep_softn` → `run_regression_onfr` → `save_regression_results`.

| Step | Function | Reads |
|------|----------|-------|
| 1 | `load_nkt_trial_rates` | `a_data/nkt_trials_18conditions_mo.npz` via `load_NKT_18conditions` |
| 2 | `prep_softn` | bin trials → softnorm → cond avg → `RegressionPrep` |
| 3 | `run_regression_onfr` | fit + stats |

`load_nkt_raw()` still exists for 1 kHz access to `NKT_158.mat` but the regression entry point uses the cached 100 Hz NPZ.

### RNN

```python
from drnn.analysis import run_regression_from_rollout, plot_regression_from_rollout, load_rollout_bundle

TAG = "kinematics_rnn"
bundle = load_rollout_bundle(TAG)
paths = run_regression_from_rollout(TAG, bundle=bundle, split="all")
fig_paths = plot_regression_from_rollout(TAG)
```

| Step | Function | Reads |
|------|----------|-------|
| 1 | `load_rollout_bundle(tag)` | `c_outputs/{tag}/{tag}_rollout.npz` |
| 2 | `subset_rollout(bundle, split)` | `rates`, `conditions` |
| 3 | `prep_softn` | same pipeline as NKT |
| 4 | `run_regression_onfr` | fit + stats |

Rollout `rates`: `(n_trials, n_time, n_hidden)` @ 100 Hz (`DT=0.01`).

### Custom pipeline (prep only)

```python
from drnn.data import load_nkt_trial_rates, prep_softn
from drnn.analysis import run_regression_onfr

rates, conditions = load_nkt_trial_rates()
prep = prep_softn(rates, conditions, layout="trials_first", scale_to_hz=True)
reg = run_regression_onfr(prep, n_jobs=4, run_permutation=False)
```

### Time / sampling constants

All ms → sample conversions use explicit frequency:

```python
_ms_to_samples(ms, sample_fs)  # e.g. 200 ms @ 100 Hz → 20 samples
```

| Constant | Value | Used for |
|----------|-------|----------|
| `REG_SAMPLE_FS` | `1/DT` = **100 Hz** | NKT cached NPZ and RNN rollouts |
| `N_PRE` | 130 | Move-onset index @ 100 Hz |
| `NKT_SOURCE_FS` | 1000 Hz | Raw `NKT_158.mat` only (optional `prep_softn` path) |
| `REG_BIN_WIDTH_MS` | 200 | Sliding window width (ms) |
| `REG_BIN_STEP_MS` | 20 | Window step (ms) |
| `SOFTNORM_EPS` | 5.0 | Soft-normalization offset |
| `N_PERMS` | 200 | Permutation repetitions (override via `n_perms=` on `run_regression_onfr`) |
| `REG_NKT_M1_SLICE` | `slice(40, None)` | Default NKT plot subset (MATLAB units 41:end) |
| `REG_MO_PREF_WIN_MS` | `(-100, 100)` | Optional middle-panel window when `mo_pref_win_ms=` is passed |

Set `fast_permutation=True` to subsample neurons during permutation (`PERM_DEV_MAX_NEURONS=30`).

---

## Result dict keys

| Key | Shape | Meaning |
|-----|-------|---------|
| `time_ms` | `(n_bins,)` | Copy of `prep.bin_time` — window centers relative to MO |
| `r2_single`, `r2_add`, `r2_mul`, `r2_full` | `(n_neurons, n_bins)` | Adjusted R² per model |
| `coeff_a1`, `coeff_a2`, `coeff_b` | `(n_neurons, n_bins)` | `\|coefficients\|` from full model |
| `theta1_rad`, `theta21_rad` | `(n_dr_conds,)` | Angles used in fits |
| `dr_cond_ids` | `list[int]` | DR condition IDs aligned with angle arrays |
| `chance_a1`, `chance_a2`, `chance_b` | `(n_bins,)` | Permutation null mean per bin (1st / 2nd / mul shuffle) |
| `chance_a1_se`, `chance_a2_se`, `chance_b_se` | `(n_bins,)` | SE across neurons for each null curve |
| `n_perms` | int | Permutation reps used |
| `p_values`, `effect_r` | `(n_bins,)` | Wilcoxon mul vs add per bin |
| `mul_wins`, `add_wins` | `(n_bins,)` bool | Significant preference (p < 0.0005) |
| `neuron_indices` | `(n_neurons,)` | 0-based unit indices |
| `n_neurons` | int | Unit count |
| `fast_permutation` | bool | Whether fast permutation subsample was used |

---

## Plots (3 panels)

1. **Goodness-of-fit** — population mean ± 2 SE of adjusted R² over time; red/blue ticks = mul/add Wilcoxon wins.
2. **Model preference at MO** — scatter additive vs multiplicative adj. R² at the bin whose center is closest to 0 ms (MATLAB `t_bin=43`; Wilcoxon on that bin).
3. **Full-model coefficients** — mean ± 2 SE of `|a1|`, `|a2|`, `|b|` over time; shaded ±2 SE permutation null bands.

Plot kwargs on `plot_regression` / `plot_regression_from_*`:

| Parameter | Default (NKT) | Meaning |
|-----------|---------------|---------|
| `neuron_slice` | `slice(40, None)` for NKT; `None` for RNN | Subset units in panels |
| `mo_bin` | `None` (auto: bin nearest MO) | Fixed bin index; overrides auto MO bin |
| `mo_pref_win_ms` | `None` | If set, average R² over this window instead of single MO bin |

---

## MATLAB audit (Double_Reach)

Reference scripts: `Double_Reach/tools/plot_perm_Carray.m`, `plot_perm_G.m`, `prep_softn.m`, `softnorm.m`. Fitting/permutation **generators are not in the repo**; plots load precomputed `.mat` files from Zenodo (`Double_Reach/data/`).

Numeric verification: `scripts/verify_regression_against_matlab.py` (requires Zenodo mats).

### Preprocessing (MATLAB-aligned softnorm)

**Softnorm order matches `prep_softn.m`:** bin each trial → softnorm on `(neurons, trials, bins)` → condition average. We still use **12 Wang DR conditions (7–18)** for fits rather than MATLAB’s 30 DR subgroups.

#### Python pipeline (this repo)

1. **Bin each trial** — 200 ms sliding mean (×1000 for NKT Hz).
2. **Softnorm** — on `(neurons, trials, bins)`; scale per neuron over all trials × bins.
3. **Condition average** — mean trials within each of 18 Wang condition IDs.
4. **Fit** — DR conditions 7–18 only.

#### MATLAB softnorm walkthrough

#### Step 1 — `softnorm.m` (per neuron)

Input `data` has shape `(n_neurons, n_conditions_or_trials, n_time_or_bins)`.

```matlab
tmp = reshape(data, [n_neurons, n_conditions * n_time]);  % flatten cond×time per neuron
scale = range(tmp, 2) + 5;   % per neuron: max - min + 5
tmp = tmp ./ repmat(scale, [1, n_columns]);
xx = reshape(tmp, original_shape);
```

For each neuron, **every** value (all conditions and time points in the slice) is divided by `(max − min + 5)` computed over that same slice. Values land in roughly `[0, 1]` when the dynamic range is positive. Python `_softnorm` uses the same formula (`SOFTNORM_EPS = 5`).

#### Step 2 — `prep_softn.m` pipeline order (Fig. 5 path)

When `bin_w` and `stp` are set (200 ms window, 20 ms step at 1 kHz):

1. **Bin each trial** — sum spikes in each 200 ms window → multiply by `1000/bin_w` to get Hz.
2. **Softnorm trial-level data** — `data = softnorm(data)` on shape `(neurons, trials, bins)`. Each neuron’s scale uses **all trials × all bins** in that array.
3. **Split SR / DR** — `co_sp = data(:, cond<7, :)`, `dr_sp = data(:, cond>6, :)`.
4. **Condition average after softnorm** — e.g. `dr_spm(:, c, :) = mean(dr_sp(:, dr_con==c+6, :), 2)` for 30 DR subgroups.

So MATLAB: **bin → Hz → softnorm (trial-level) → average trials within condition**.

#### Remaining difference vs MATLAB

We still use **12 Wang DR conditions** for fits; MATLAB `prep_softn.m` averages **30 DR subgroups** (`c=1:30`). Softnorm order is now aligned.

---

| Topic | MATLAB | Python | Status |
|-------|--------|--------|--------|
| Softnorm order | Trial bin → softnorm → cond avg | Trial bin → softnorm → cond avg | **Aligned** |
| DR conditions | 30 subgroups | 12 (cond 7–18) | **Intentional** |
| Bin time axis | Window center | Window center | **Aligned** |
| Four cosine models + adj R² | `fitnlm` | `least_squares` | Low risk (optimizer may differ) |
| Wilcoxon | `signrank`, p&lt;0.0005, z/√n | `wilcoxon`, same threshold | Match |
| Middle panel | Single bin at MO (`t_bin=43`) | Single bin nearest 0 ms (auto) | **Aligned** |
| NKT units in plot | 41:end (M1) | `REG_NKT_M1_SLICE` default | **Aligned** |
| Permutation | 3 `.mat` files, mean±2SE fill | 3 shuffle types, mean±2SE fill | **Aligned** |
| `N_PERMS` | Not in repo (~1000 in notes) | Default 200 (`n_perms=`) | Raise for paper runs |

### Risk ratings

- **Low:** model equations, Wilcoxon, negative R² masking, perm shuffle logic (1st / 2nd / mul).
- **Medium:** optimizer restarts, 100 Hz vs 1 kHz downsampling.
- **Medium:** 12 vs 30 DR condition groups — affects absolute R²/coefficients vs MATLAB mats.
- **Unverified without `.mat` files:** per-neuron×bin numeric parity.

---

## Shape cheat sheet

```text
RAW
  NKT:  (n_trials, n_time, 118)  @ 100 Hz
  RNN:  (n_trials, n_time, n_hidden) @ 100 Hz

AFTER prep_softn (transpose + bin trials + softnorm + condition average)
  fr_stack:   (n_dr_conds, n_bins, n_units)   e.g. (12, 106, 118)
  theta1_deg: (n_dr_conds,)
  theta21_deg:(n_dr_conds,)
  bin_time:   (n_bins,)

ONE WINDOW FIT  (one neuron ni, one bin bi)
  fr:    (n_dr_conds,)
  θ1:    (n_dr_conds,)
  θ21:   (n_dr_conds,)
  → 4 adj R² values + 3 |coefficients|

AFTER ALL WINDOWS
  r2_mul: (n_units, n_bins)

POPULATION (per bin)
  Wilcoxon across n_units at each time bin
```

---

## Fig. 7 — Jacobian gamma sweep (observation-only)

Train EMG and kinematics RNNs at several Jacobian penalty strengths (`gamma`), holding `alpha`/`beta` at the main-train defaults, then fit Wang regression **without** permutation nulls. Summarize additive vs multiplicative preference at the MO bin.

| Metric | Definition |
|--------|------------|
| Absolute adj. R² | Population mean ± SEM of `r2_add` and `r2_mul` at the bin nearest MO |
| Preference | Population mean ± SEM of `r2_mul − r2_add` at the same bin |
| X-axis | `gamma / gamma0` (log); `gamma=0` plotted at a small sentinel labeled `0` |

`gamma0`: EMG `1e-6`, kinematics `5e-9`. Default factors: `0, 0.01, 0.1, 1, 10, 100`.

```bash
# 1) Train rollouts (long; skips completed tags by default)
uv run python scripts/a_generate_and_train/train_gamma_sweep_rnn.py --pipeline both

# 2) Observation-only fits + summary CSV
uv run python d_experiments/fig7_regularization/run_regression_gamma_sweep.py

# 3) Two-panel figure (absolute R² + ΔR²)
uv run python d_experiments/fig7_regularization/plot_regression_gamma_sweep.py
```

Outputs:

- Rollouts / fits: `c_outputs/pca_{emg,kinematics}_rnn_g{gamma}/`
- CSV: `c_outputs/figures/fig7_regularization/regression_gamma_sweep.csv`
- Figure: `c_outputs/figures/fig7_regularization/regression_gamma_sweep.svg` (+ PNG)

Helper: `mo_r2_stats(reg_or_path)` in `drnn.analysis.regression` returns MO-bin population mean/SEM for add, mul, and delta.

---

## Related code (not this regression)

| Module | Note |
|--------|------|
| `drnn/jpca/regression.py` | `skew_sym_regress` for jPCA — see [`docs/jpca.md`](jpca.md) |
| `drnn/analysis/direction_tuning.py` | Cosine tuning on prep/exec windows — separate from Fig. 5 regression |
