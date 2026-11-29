# Figure scripts

Run from the repo root after `generate_datasets.py` and training (see the main [README](../README.md)). Scripts read `a_data/` and `c_outputs/` and write SVG (and, where noted, JSON) next to themselves. Seed 44 is the default.

```bash
uv run python d_experiments/<folder>/<script>.py
```

## Figures

| Folder | What to run |
|--------|-------------|
| `fig1_schematics/` | Task and single-trial panels. Each `plot_*.py` writes its own SVG. |
| `fig2_basic_tuning/` | `a_plot_mse_tuning.py`, then `b_export_mse_supplementary_table.py` |
| `fig3_neuron_firing/` | `a_plot_dr_kmeans_heatmap.py`, `plot_fr_grid_by_dr_cluster.py`, `plot_selected_neuron_fr_grid.py` |
| `fig4_jpca/` | `a_plot_jpca_compare.py` |
| `fig5_regression/` | `a_run_full_regression.py`, then `b_plot_regression_compare.py`. LDA: `fig6_lda/run_lda.py`, then `fig6_lda/plot_lda_compare.py` |
| `fig6_h2_exists/` | `plot_fig6_pseudo4_nkt_noise.py` redraws the published panels from saved scores |
| `fig7_ei/` | `a_plot_j_matrix.py`. Pathway effects: `h_run_block_delta_h2.py`, then `h_plot_block_delta_h2.py` and `i_plot_block_rate_scatter.py` |
| `fig7_ei_disruption/` | `run_dose.py` then `plot_dose.py`. Scaling: `run_scale.py` then `plot_scale.py`, or `c_run_scaling.py` then `ca_plot_scaling.py`. JSON under `data/` is local and gitignored |
| `fig8_dynamics_regime/` | `run_fig8.py`. Tuning modulation lives in `tuning_modulation/run_tuning_modulation.py` |
| `fig10_h2_by_population/` | `a_summarize_h2_by_pop.py`, then `b_plot_fig10.py` |
| `population_bilinear/` | `run_*.py` scripts for subspace and ladder analyses |
| `supp1_histogram/` | `plot_RNN_trial_time_histogram.py` |
| `supp2_pca_input/` | `plot_conditional_input_pca.py` |
| `supplement_residual_decode/` | `a_run_nkt_residual_decode.py`, then `b_plot_nkt_residual_decode.py` |

Post-train rollouts used by several of these scripts come from:

```bash
uv run python b_train_scripts/c_run_checks/pipeline.py \
  --run-dir c_outputs/<tag>/<subdir>/seed_0044 \
  --checkpoint both
```
