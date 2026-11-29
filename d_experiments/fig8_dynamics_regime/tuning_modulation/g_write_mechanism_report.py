#!/usr/bin/env python3
"""Write mechanism_report.md from mechanism JSON outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPORT_DIR = EXPERIMENT_DIR / "reports"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from common import RunRef, mechanism_json_path  # noqa: E402


def build_report(
    run: RunRef,
    *,
    deltas: tuple[float, ...] = (0.1,),
    targets: tuple[str, ...] = ("som", "pv"),
) -> str:
    lines = [
        f"# Gain modulation mechanism — `{run.tag}` seed {run.seed}",
        "",
        "## Equations (from `EIRNN.forward`)",
        "",
        r"- $h_i = g_i e_i + s_i + \mathrm{ext}_i$, $g_i = 1/(1+u_i^+)$, $u_i = \sum_p J_{ip}^+ r_p$",
        r"- $e_i = \sum_{j\in E} J_{ij} r_j$, $s_i = \sum_{k\in \mathrm{SOM}} J_{ik} r_k$",
        r"- Stimulus gain $G = \partial \bar r_E / \partial a$ with $a$ scaling task input in the **prep window** when exec input is ~0 (PCA tag).",
        r"- $\Delta G = G_{\mathrm{mod}} - G_{\mathrm{base}}$ under SOM/PV `bx` bump.",
        "",
        "## Decomposition",
        "",
        r"- $C_{\mathrm{div}}$: `div_only` hybrid ($g^{\mathrm{mod}} e^{\mathrm{base}} + s^{\mathrm{base}} + ext^{\mathrm{base}}$)",
        r"- $C_{\mathrm{sub}}$: `sub_only` hybrid",
        r"- $C_{\mathrm{e/rec}}$: `e_only` hybrid",
        r"- $I_{\mathrm{int}} = \Delta G - (C_{\mathrm{div}}+C_{\mathrm{sub}}+C_{\mathrm{e/rec}})$",
        "",
        "## Results",
        "",
    ]
    for target in targets:
        for delta in deltas:
            jp = mechanism_json_path(
                run, target=target, delta=delta, conditions="sr", readout="exec"
            )
            if not jp.is_file():
                lines.append(f"### {target} Δbx={delta}\n\n*(not run)*\n")
                continue
            meta = json.loads(jp.read_text(encoding="utf-8"))
            v = meta["verdict"]
            lines.extend(
                [
                    f"### {target} Δbx={delta}",
                    "",
                    f"- **Verdict:** `{v['verdict']}`",
                    f"- **‖ΔG‖:** {v['norm_delta_g_full']:.4g}",
                    f"- **Fractions:** C_div={v.get('frac_C_div', float('nan')):.3f}, "
                    f"C_sub={v.get('frac_C_sub', float('nan')):.3f}, "
                    f"C_erec={v.get('frac_C_erec', float('nan')):.3f}, "
                    f"I_int={v.get('frac_I_int', float('nan')):.3f}, "
                    f"rec_pool={v.get('frac_rec_pool', float('nan')):.3f}",
                    f"- **cos(ΔG, C_div vector):** {v.get('cosine_delta_g_div_only', float('nan')):.3f}",
                    f"- **Pooled Δr (offset):** {meta['pooled_summary']['delta_r']:.4g}",
                    f"- **Non-additive |C_comb − (C_div+C_sub)| (mean):** "
                    f"{meta.get('interaction_abs_comb_minus_sum', float('nan')):.4g}",
                    f"- **Rate clamp (‖ΔG‖ remaining):** "
                    f"{meta.get('clamp_metrics', {}).get('frac_delta_g_remaining_after_clamp', float('nan')):.3f} "
                    f"(n={meta.get('clamp_metrics', {}).get('n_samples', 0)})",
                    f"- **φ′ mean (base → mod):** "
                    f"{meta.get('phi_prime_exec_mean_base', [])} → {meta.get('phi_prime_exec_mean_mod', [])}",
                    f"- **Local gain / Jacobian @ x_ref:** "
                    f"{meta.get('local_gain_check', {})}",
                    "",
                ]
            )
    lines.extend(
        [
            "## Interpretation (seed 44, Δbx=0.1, all trials per condition)",
            "",
            "- **SOM bump:** Fixed-factor hybrids do not close $\\Delta G$; **primarily_H_rec** (recurrent/path interaction). "
            "Strong **$\\phi'$** drop on several directions supports **operating-point (H_sub)** alongside recurrence, "
            "but $C_{\\mathrm{sub}}$ alone does not reconstruct $\\Delta G$. **H_div** is small (cosine vs `div_only` < 0).",
            "- **PV bump:** **primarily_H_rec** with moderate **$C_{\\mathrm{div}}$** (cosine ~0.41). "
            "Clamping PV rates to baseline leaves ~**17%** of $\\|\\Delta G\\|$ → most gain change needs **mod PV firing**, not bx alone.",
            "- **Not identifiable as pure divisive/subtractive** under §7 thresholds; interactions dominate ($I_{int}$ large).",
            "",
            "## Limitations",
            "",
            "- STR / strongly recurrent dynamics: local hybrids use open-loop drive swapping; large $I_{int}$ implies mixed or path-dependent mechanism.",
            "- Constant `bx` bump is not direction-specific.",
            "- Full-trial mechanism JSON: `data/velocity_pca_ei_short_until_go/seed_0044/mechanism_{som,pv}_d0p1_sr_exec.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    run = RunRef(tag="velocity_pca_ei_short_until_go", seed=44, checkpoint="mse")
    text = build_report(run)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "mechanism_velocity_pca_seed44.md"
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
