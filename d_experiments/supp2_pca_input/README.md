# supp2_pca_input

Conditional input PCA figures for the paper supplement.

## Cue window (training PCA input)

Window: **cue_on → cue_on + 400 ms** (`seqcue_on` to `seqcue_off` on the MO-aligned 100 Hz grid).

Pipeline: per-trial mean → condition mean across trials → PCA fit on **36** condition vectors → saved in `a_data/nkt/nkt_pca_input_spec.npz`.

| Output | Command |
|--------|---------|
| `conditional_input_pca_18_pc1_pc2.svg` | `uv run python d_experiments/supp2_pca_input/plot_conditional_input_pca.py --pca-input-18` |
| `conditional_input_pca_all36_pc1_pc2.svg` | `uv run python d_experiments/supp2_pca_input/plot_conditional_input_pca.py --all-conditions` |

Verify recomputation matches the saved 18-condition spec:

```bash
uv run python d_experiments/supp2_pca_input/plot_conditional_input_pca.py --verify-cue-window
```

## Prep window (analysis only)

Window: **seqcue_off → go cue** (half-open slice `[seqcue_off_index:go_index)`).

Pipeline: per-trial mean in prep window → **PCA fit on all trial-mean vectors** → project trials → **mean PC scores per condition** → global max-abs scale on those 36 points.

| Output | Command |
|--------|---------|
| `conditional_input_pca_prep_all36_pc1_pc2.svg` | `uv run python d_experiments/supp2_pca_input/plot_conditional_input_pca.py --prep-input-36` |
| `conditional_input_pca_prep_all36.npz` | written by the same command |

Logic lives in `nkt_window_pca.py` (no edits outside this folder).
