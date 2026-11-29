# jPCA analysis (Sussillo et al. Fig. 3 style)

Joint Principal Component Analysis (jPCA) finds **rotational dynamics** in population activity by fitting a skew-symmetric linear dynamical system on condition-mean trajectories. Used to compare biological NKT neurons and trained RNN hidden states on the same Churchland-style preprocessing and analysis window.

Implementation: [`src/drnn/analysis/jpca.py`](src/drnn/analysis/jpca.py), skew fit in [`src/drnn/jpca/`](src/drnn/jpca/).

---

## Overview

For each Wang condition, the population response is summarized as a **condition-mean trajectory** `(time ¡Á units)`. jPCA asks whether the derivative of this trajectory is well explained by a **purely rotational** linear map:

\[
\dot{x} \approx M_{\text{skew}}\, x, \quad M_{\text{skew}} = -M_{\text{skew}}^\top
\]

The analysis pipeline:

1. **Preprocess** condition means (Churchland softnorm + subtract cross-condition mean)
2. **Slice** an MO-relative window `[-280, +220]` ms
3. **PCA** to 12 dimensions
4. **Fit** `M_skew` via constrained least squares (`skew_sym_regress`)
5. **Project** trajectories onto the top jPC plane (jPC1 vs jPC2)

NKT and RNN both use **100 Hz** MO-aligned data, so `r2_skew` is directly comparable across sources.

### Public API

| Function | Role |
|----------|------|
| `prep_jpca` | Shared Phase 1: condition means ¡ú softnorm ¡ú subtract CC mean ¡ú `JpcaPrep` |
| `run_jpca` | Shared Phase 2: MO window ¡ú PCA ¡ú derivative ¡ú skew fit ¡ú project |
| `save_jpca_results` | Write in-memory results to NPZ |
| `load_jpca_results` | Load saved NPZ into a results dict |
| `plot_jpca` | Plot from in-memory dict or NPZ path |
| `run_jpca_from_nkt` | Load NKT ¡ú `prep_jpca` ¡ú `run_jpca` ¡ú save NPZ |
| `run_jpca_from_rollout` | Load rollout ¡ú `prep_jpca` ¡ú `run_jpca` ¡ú save NPZ |
| `plot_jpca_from_nkt` | Load saved NKT NPZ ¡ú write figure |
| `plot_jpca_from_rollout` | Load saved rollout NPZ ¡ú write figure |
| `summarize_jpca_result` / `print_jpca_summary` | Extract and print fit statistics |

`run_jpca_from_*` return `{"results": Path}`. Plot entry points return `{"figure": Path, "results": Path}`.

Also exported: `JpcaPrep` dataclass.

---

## Forward flow (end to end)

```mermaid
flowchart TD
  subgraph entry [Entry]
    nkt_fn["run_jpca_from_nkt()"]
    rnn_fn["run_jpca_from_rollout()"]
  end

  subgraph load [Load + condition average]
    nkt_load["load_nkt_trial_rates @ 100 Hz"]
    rollout["load_rollout_bundle ¡ú subset_rollout ¡ú condition_average_trajectories"]
    nkt_load --> cond_avg["cond_avg (n_conds, T, units)"]
    rollout --> cond_avg
  end

  subgraph phase1 [Phase 1 ¡ª prep_jpca]
    softnorm["per-unit softnorm: divide by range+5 over cond¡Átime"]
    ccmean["subtract cross-condition mean at each time bin"]
    cond_avg --> softnorm --> ccmean --> prep["JpcaPrep"]
  end

  subgraph phase2 [Phase 2 ¡ª run_jpca]
    win["slice [-280,+220] ms ¡ú PCA¡ú12 ¡ú diff/dt"]
    skew["skew_sym_regress + jPC basis + align_jpcs + project"]
    prep --> win --> skew --> result["results dict"]
  end

  subgraph phase3 [Phase 3 ¡ª Save]
    save["save_jpca_results"]
    npz["jpca.npz"]
    result --> save --> npz
  end

  subgraph phase4 [Phase 4 ¡ª Plot independent]
    plot_fn["plot_jpca / plot_jpca_from_*"]
    load_npz["load_jpca_results"]
    plot_fn --> load_npz --> npz
    plot_fn --> fig["c_outputs/{tag}/figures/jpca.svg"]
  end

  nkt_fn --> nkt_load
  rnn_fn --> rollout
  nkt_fn --> phase2
  rnn_fn --> phase2
```

---

### Phase 1 ¡ª `prep_jpca` (shared NKT + RNN)

Both data sources build **condition-mean trajectories** first, then apply Churchland preprocessing (matches [`drnn/jpca/util.py`](src/drnn/jpca/util.py) `preprocess` order, before window slice).

| Step | Operation | Shape |
|------|-----------|-------|
| 1 | Condition average trials | `(n_conds, T, n_units)` |
| 2 | Per-unit softnorm over all cond ¡Á time: `data / (max - min + eps)` | same |
| 3 | Subtract cross-condition mean at each time bin | same |
| 4 | Attach `times_ms` relative to MO | `(T,)` |

#### NKT path

| Step | Function | Notes |
|------|----------|-------|
| Load | `load_nkt_trial_rates` | `a_data/nkt_trials_18conditions_mo.npz` @ **100 Hz** |
| Average | `condition_average_trajectories` | 18 Wang conditions |
| Prep | `prep_jpca(..., mo_idx=N_PRE, dt_s=DT)` | `N_PRE=130`, `DT=0.01` |

#### RNN path

| Step | Function | Notes |
|------|----------|-------|
| Load | `load_rollout_bundle(tag)` ¡ú `subset_rollout` | `c_outputs/{tag}/{tag}_rollout.npz` @ **100 Hz** |
| Average | `condition_average_trajectories` on `signal="x"` (default) or `"rates"` | |
| Prep | `prep_jpca(..., mo_idx=round(window_pre/dt), dt_s=bundle.dt)` | |

### `JpcaPrep` output

| Field | Shape / type | Meaning |
|-------|--------------|---------|
| `trajectories` | `(n_conds, T, n_units)` | Softnormed, CC-mean-subtracted condition means |
| `cond_ids` | `(n_conds,)` | Wang condition IDs |
| `times_ms` | `(T,)` | Time axis relative to move onset |
| `mo_idx` | `int` | MO sample index (`130` @ 100 Hz) |
| `dt_s` | `float` | `0.01` for both paths |

### Phase 2 ¡ª `run_jpca`

Accepts a `JpcaPrep` and runs:

1. **`jpca_pca_window`** ¡ª slice `JPCA_WINDOW_MS`, PCA to `JPCA_NUM_PCS`, compute `X_state` / `X_dot`
2. **`skew_sym_regress`** ¡ª fit optimal skew-symmetric `M_skew`
3. **`JPCA._calculate_jpcs`** ¡ª extract jPC basis from imaginary eigenvector pairs
4. **`align_jpcs`** ¡ª rotate jPC axes so preparatory states spread along horizontal axis (plot aesthetics)
5. **`project`** ¡ª per-condition jPC trajectories + variance captured

```python
prep = prep_jpca(cond_avg, cond_ids, mo_idx=N_PRE, dt_s=DT)
result = run_jpca(prep)
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `window_ms` | `(-280, 220)` | MO-relative analysis window (ms) |
| `num_pcs` | `12` | PCA dims before skew fit |
| `num_jpcs` | `2` | jPC plane for plotting |

### Phase 3 ¡ª Save

`save_jpca_results` writes `c_outputs/{tag}/analysis/jpca.npz`.

### Phase 4 ¡ª Plot

`plot_jpca(npz_path)` or `plot_jpca_from_nkt()` / `plot_jpca_from_rollout()` loads the NPZ and writes `c_outputs/{tag}/figures/jpca.svg`. Plotting is **independent** of the run entry points (same pattern as regression).

---

## Constants

| Constant | Value | Role |
|----------|-------|------|
| `JPCA_SOFTNORM_EPS` | `5.0` | Churchland soft-normalization offset |
| `JPCA_WINDOW_MS` | `(-280, 220)` | MO-relative analysis window |
| `JPCA_NUM_PCS` | `12` | PCA dimensions before skew fit |
| `JPCA_NUM_JPCS` | `2` | jPC plane (jPC1, jPC2) |
| `N_PRE` | `130` | Move-onset index @ 100 Hz |
| `DT` | `0.01` | Sample period (s) for NKT cached NPZ and RNN rollouts |

---

## Data sources

### Biological NKT

```python
from drnn.analysis import run_jpca_from_nkt, plot_jpca_from_nkt

paths = run_jpca_from_nkt()
fig_paths = plot_jpca_from_nkt()
```

Internal chain: `load_nkt_trial_rates` ¡ú `condition_average_trajectories` ¡ú `prep_jpca` ¡ú `run_jpca` ¡ú `save_jpca_results`.

### RNN

```python
from drnn.analysis import run_jpca_from_rollout, plot_jpca_from_rollout, load_rollout_bundle

TAG = "kinematics_rnn"
bundle = load_rollout_bundle(TAG)
paths = run_jpca_from_rollout(TAG, bundle=bundle, signal="x")
fig_paths = plot_jpca_from_rollout(TAG)
```

### Custom pipeline (prep + run only)

```python
from drnn.data.dataloader import load_nkt_trial_rates, condition_average_trajectories
from drnn.analysis import prep_jpca, run_jpca
from drnn.constants import DT, N_PRE

rates, conditions = load_nkt_trial_rates()
cond_avg, cond_ids = condition_average_trajectories(rates, conditions)
prep = prep_jpca(cond_avg, cond_ids, mo_idx=N_PRE, dt_s=DT)
result = run_jpca(prep)
```

---

## Result dict keys

| Key | Shape / type | Meaning |
|-----|--------------|---------|
| `projected` | `list` of `(T_win-1, num_jpcs)` | Per-condition jPC trajectories |
| `conditions` | `(n_conds,)` | Condition IDs |
| `full_variance` | `float` | Sum of per-unit variances in analysis window (pre-PCA) |
| `pca_variance` | `(num_pcs,)` | PCA explained variance per component |
| `pca_var_pct` | `float` | Fraction of window variance captured by PCA (%) |
| `jpca_variance` | `(num_jpcs,)` | Variance captured per jPC |
| `r2_skew` | `float` | Global R? of skew-symmetric fit |
| `top_freqs_hz` | `list[float]` | Oscillation frequencies from `eig(M_skew).imag / 2¦Ð` |
| `window_ms` | `(2,)` | Analysis window |
| `mo_idx`, `dt_s` | scalars | Alignment metadata |
| `model` | `JPCA` instance | In-memory only; **not** saved to NPZ |

### Saved NPZ keys

`jpca_projected`, `jpca_conditions`, `jpca_variance`, `r2_skew`, `pca_var_pct`, `window_ms`, `mo_idx`, `dt_s`, `top_freqs_hz`.

---

## Plots

Single panel: jPC1 vs jPC2 trajectories, one colored line per condition, start marker at trajectory onset. Saved as `c_outputs/{tag}/figures/jpca.svg`.

`plot_jpca` accepts either an in-memory results dict or a saved NPZ path (like `plot_regression`).

---

## MATLAB audit

This repo has **two** MATLAB-lineage references for jPCA (unlike regression, there is no `Double_Reach/tools/*jpca*.m`):

1. **Churchland / Sussillo jPCA toolbox** ¡ª ported in [`src/drnn/jpca/`](src/drnn/jpca/) (`util.preprocess`, `JPCA.fit`, `skew_sym_regress`)
2. **Archive notebook** [`notebooks/archive/analysis_of_emg_models.ipynb`](notebooks/archive/analysis_of_emg_models.ipynb) ¡ª raw condition means, 1 kHz NKT, no softnorm (historical reference only)

### Preprocessing (Churchland-aligned)

**Production Python now matches the Churchland toolbox** on preprocessing order:

| Step | Churchland `util.preprocess` | Production `prep_jpca` |
|------|------------------------------|------------------------|
| Input | List of `T¡ÁD` condition trajectories | `(n_conds, T, units)` condition means |
| Softnorm | `data / (range + 5)` per unit over cond¡Átime | Same (`JPCA_SOFTNORM_EPS=5`) |
| Subtract CC mean | `data -= mean(axis=conditions)` | Same (default `subtract_cc_mean=True`) |
| Window + PCA | Inside `preprocess` / `JPCA.fit` | Inside `run_jpca` ¡ú `jpca_pca_window` |

#### Churchland `util.preprocess` walkthrough

Input `datas` stacked to `(n_conditions, n_time, n_units)`:

```python
fr_range = max(datas, axis=(0,1)) - min(datas, axis=(0,1))  # per unit
datas /= fr_range + soft_normalize                            # softnorm
datas -= mean(datas, axis=0, keepdims=True)                   # subtract CC mean
# then slice analysis window and PCA
```

Production `prep_jpca` applies steps 1¨C2 on the **full** MO-aligned trajectory before `run_jpca` slices the window.

---

| Topic | Churchland toolbox | Archive notebook | Production Python | Status |
|-------|-------------------|------------------|-------------------|--------|
| Input format | `T¡ÁD` trial list | Raw cond means | `JpcaPrep.trajectories` | **Aligned with Churchland** |
| Softnorm | Per unit, range+5 | None | `prep_jpca` | **Aligned** |
| Subtract CC mean | Yes (default) | None | `prep_jpca` | **Aligned** |
| Window | `tstart`/`tend` indices | `[-280,+220]` ms | `JPCA_WINDOW_MS` | **Aligned** |
| Sampling | Demo-specific | 1 kHz NKT / 100 Hz RNN | **100 Hz both** | **Aligned** |
| PCA dims | Default 6 in demo; 12 in archive | 12 | `JPCA_NUM_PCS=12` | **Aligned with archive** |
| Derivative | `diff / dt` | Same | Same | **Aligned** |
| Skew fit | `skew_sym_regress` (CG) | Expanded lstsq design matrix | `skew_sym_regress` | **Aligned with Churchland** |
| jPC basis + align | `_calculate_jpcs` + `align_jpcs` | Manual eigenvector pairing | `JPCA` class methods | **Aligned** |
| NKT MO index | N/A | 1000 @ 1 kHz | 130 @ 100 Hz (`N_PRE`) | **Aligned with regression** |
| NKT conditions | varies | 36 | 18 Wang (`CONDITION_MAP`) | **Intentional** |
| RNN signal | rates | hidden rates | `x` (default) or `rates` | Document default |

### Risk ratings

- **Low:** softnorm formula, CC-mean subtraction, window definition, PCA reshape, derivative, jPC eigenvector pairing, plot semantics.
- **Medium:** `skew_sym_regress` CG vs archive expanded lstsq (same convex problem; should be near-identical).
- **Medium:** 18 vs 36 NKT conditions ¡ª affects absolute `r2_skew` vs archive notebook outputs.
- **Unverified without external mats:** numeric parity with original Churchland MATLAB toolbox on Churchland demo data.

---

## Shape cheat sheet (100 Hz)

```text
NKT trials:  load_nkt_trial_rates ¡ú (n_trials, 230, n_units) @ 100 Hz
Cond avg:      (n_conds, 230, n_units)
After prep:    same shape, softnormed + CC-mean-subtracted
Window slice:  (n_conds, 51, n_units)   # 500 ms ¡ú 51 bins @ 100 Hz
PCA flat:      (n_conds * 51, n_units) ¡ú (n_conds * 51, 12)
State/dot:     (n_conds * 50, 12)
M_skew:        (12, 12)
Projected:     list of (50, 2) per condition
```

---

## Related code (not this jPCA)

| Module | Note |
|--------|------|
| [`docs/regression.md`](regression.md) | Wang Fig. 5 sliding-window tuning regression ¡ª separate analysis |
| `drnn/analysis/nkt_hidden_state.py` | NKT LDA only (`compute_nkt_lda`); jPCA moved to `jpca.py` |
| `drnn/jpca/jPCA.py` | Original Churchland `JPCA` class; production path uses `run_jpca` + shared prep |
