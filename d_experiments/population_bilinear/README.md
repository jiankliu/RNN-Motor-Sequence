# Population sequence models (Wang 18 prep)

## Joint ladder (`population_joint_ladder`)

Tests joint coding of first reach (θ1) and second-reach movement direction (θ21 = MovDir2)
on **18 condition means** (6 single + 12 double reach). The null for joint terms is
**H2marg** (second harmonics on θ1 and θ21), not additive H1 alone.

- Prefer **split-half** and **noise bootstrap** over leave-one-condition-out CV on 18 conditions.
- **Freedman–Lane** tests specificity of joint terms vs other residual structure.

Run on trained rollouts (default: `velocity_pca_short_until_go`, seeds 43–52):

```bash
uv run python d_experiments/population_bilinear/run_joint_ladder_rollout.py
```

Recorded NKT (same prep window and ladder):

```bash
uv run python d_experiments/population_bilinear/run_joint_ladder_rollout.py --source nkt
```

Per-unit ladder (M4 vs M1 non-additive; M4 vs M2 joint beyond H2marg):

```bash
uv run python d_experiments/population_bilinear/run_unit_ladder_rollout.py
uv run python d_experiments/population_bilinear/run_unit_ladder_rollout.py --source nkt
```

Outputs:

- `c_outputs/{tag}/seed_XXXX/analysis/population_joint_ladder/metrics.json`
- `c_outputs/{tag}/analysis/population_joint_ladder/seed_aggregate.json`
- NKT: `d_experiments/population_bilinear/data/nkt/metrics.json`

## Model-free interaction contrasts (`interaction_subspace_dynamics`)

Difference-of-differences contrasts (6 per θ21) are **curvature-proof**: only true
θ1×θ21 combination changes the contrast. PCA on contrasts gives an interaction subspace
and **occupancy over time** (split-half + trial noise floor). On 18 conditions, contrast
energy is a **lower bound** on interaction amplitude (~7% of a full multiplicative
pattern); timing and direction are still informative.

```bash
uv run python d_experiments/population_bilinear/run_interaction_subspace_dynamics.py --mode both --fast
```

Outputs: `c_outputs/{tag}/analysis/interaction_subspace/`, NKT under
`d_experiments/population_bilinear/data/nkt/interaction_subspace/`. Use `--mode both`
to compare occupancy with ladder **combination** share (principal angles + correlation).

## Legacy DR harmonic bilinear (`population_bilinear`)

12 DR rows only. Runner:

```bash
uv run python d_experiments/population_bilinear/run_rollout_bilinear_dr.py
```
