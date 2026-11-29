# Gain modulation mechanism — `velocity_pca_ei_short_until_go` seed 44

## Equations (from `EIRNN.forward`)

- $h_i = g_i e_i + s_i + \mathrm{ext}_i$, $g_i = 1/(1+u_i^+)$, $u_i = \sum_p J_{ip}^+ r_p$
- $e_i = \sum_{j\in E} J_{ij} r_j$, $s_i = \sum_{k\in \mathrm{SOM}} J_{ik} r_k$
- Stimulus gain $G = \partial \bar r_E / \partial a$ with $a$ scaling task input in the **prep window** when exec input is ~0 (PCA tag).
- $\Delta G = G_{\mathrm{mod}} - G_{\mathrm{base}}$ under SOM/PV `bx` bump.

## Decomposition

- $C_{\mathrm{div}}$: `div_only` hybrid ($g^{\mathrm{mod}} e^{\mathrm{base}} + s^{\mathrm{base}} + ext^{\mathrm{base}}$)
- $C_{\mathrm{sub}}$: `sub_only` hybrid
- $C_{\mathrm{e/rec}}$: `e_only` hybrid
- $I_{\mathrm{int}} = \Delta G - (C_{\mathrm{div}}+C_{\mathrm{sub}}+C_{\mathrm{e/rec}})$

## Results

### som Δbx=0.1

- **Verdict:** `primarily_H_rec`
- **‖ΔG‖:** 0.00321
- **Fractions:** C_div=0.077, C_sub=0.338, C_erec=1.071, I_int=0.474, rec_pool=0.969
- **cos(ΔG, C_div vector):** -0.308
- **Pooled Δr (offset):** -0.09659
- **Non-additive |C_comb − (C_div+C_sub)| (mean):** 2.644e-06
- **Rate clamp (‖ΔG‖ remaining):** 1.157 (n=18)
- **φ′ mean (base → mod):** [0.7196493744850159, 0.6984968185424805, 0.6694889664649963, 0.7635588049888611, 0.7175820469856262, 0.7725533843040466] → [0.3151293992996216, 0.32354286313056946, 0.3155149817466736, 0.6691648364067078, 0.7254533171653748, 0.39747917652130127]
- **Local gain / Jacobian @ x_ref:** {'one_step_drE_du_norm': 1.2862082719802856, 'mean_phi_prime_E': 0.7193800806999207}

### pv Δbx=0.1

- **Verdict:** `primarily_H_rec`
- **‖ΔG‖:** 0.001154
- **Fractions:** C_div=0.318, C_sub=1.369, C_erec=1.552, I_int=1.258, rec_pool=1.417
- **cos(ΔG, C_div vector):** 0.416
- **Pooled Δr (offset):** -0.0384
- **Non-additive |C_comb − (C_div+C_sub)| (mean):** 3.535e-06
- **Rate clamp (‖ΔG‖ remaining):** 0.179 (n=18)
- **φ′ mean (base → mod):** [0.7196444272994995, 0.6984173059463501, 0.6695021986961365, 0.7634561657905579, 0.7190265655517578, 0.7732416987419128] → [0.6942348480224609, 0.6328636407852173, 0.6251881122589111, 0.7757443785667419, 0.7542051672935486, 0.713918149471283]
- **Local gain / Jacobian @ x_ref:** {'one_step_drE_du_norm': 1.2834675312042236, 'mean_phi_prime_E': 0.7172309756278992}

## Interpretation (seed 44, Δbx=0.1, all trials per condition)

- **SOM bump:** Fixed-factor hybrids do not close $\Delta G$; **primarily_H_rec** (recurrent/path interaction). Strong **$\phi'$** drop on several directions supports **operating-point (H_sub)** alongside recurrence, but $C_{\mathrm{sub}}$ alone does not reconstruct $\Delta G$. **H_div** is small (cosine vs `div_only` < 0).
- **PV bump:** **primarily_H_rec** with moderate **$C_{\mathrm{div}}$** (cosine ~0.41). Clamping PV rates to baseline leaves ~**17%** of $\|\Delta G\|$ → most gain change needs **mod PV firing**, not bx alone.
- **Not identifiable as pure divisive/subtractive** under §7 thresholds; interactions dominate ($I_{int}$ large).

## Limitations

- STR / strongly recurrent dynamics: local hybrids use open-loop drive swapping; large $I_{int}$ implies mixed or path-dependent mechanism.
- Constant `bx` bump is not direction-specific.
- Full-trial mechanism JSON: `data/velocity_pca_ei_short_until_go/seed_0044/mechanism_{som,pv}_d0p1_sr_exec.json`.
