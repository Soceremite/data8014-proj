r"""Generate compact best-paper LaTeX tables for Phase 1 (fresh seeds 201-205) and Phase 2 CIFAR-10 (fresh seeds 201-203).

Formatting conventions:
- Explicit direction arrows ($\downarrow$ / $\uparrow$) in metric headers.
- Clear baseline separation and \textbf{bold} best / \underline{underlined} second-best highlights per block.
- Takeaway-first bold captions.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results/ext_solutions"
CIFAR = ROOT / "results/ext_cifar"
PAPER = ROOT / "paper"


def unique_sorted(vals, lower_is_better: bool = True) -> list[float]:
    clean = [float(v) for v in vals if pd.notna(v)]
    clean.sort(reverse=not lower_is_better)
    out: list[float] = []
    for v in clean:
        if not out or abs(v - out[-1]) > 1e-12:
            out.append(v)
    return out


def style_rank(val: float, ranked_unique: list[float], text: str, use_underline: bool = True) -> str:
    if pd.isna(val) or not ranked_unique:
        return text
    if abs(val - ranked_unique[0]) < 1e-12:
        return f"\\textbf{{{text}}}"
    if use_underline and len(ranked_unique) >= 2 and abs(val - ranked_unique[1]) < 1e-12:
        return f"\\underline{{{text}}}"
    return text


def build_phase1_tables() -> None:
    sw = pd.read_csv(EXT / "sw_per_seed.csv")
    sm = pd.read_csv(EXT / "sm_per_seed.csv")
    sp = pd.read_csv(EXT / "sp_per_seed.csv")
    cor = pd.read_csv(EXT / "sp_overfit_corroboration.csv")

    lines: list[str] = []

    # Table 1: S-W Weighting & Split-Head Architecture Solutions
    lines += [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Cosine-annealed Min-SNR achieves the lowest 64D test risk across all six arms while SplitHead (+8.6\% params) recovers most of M4's (+200\%) early leading-mode speedup.} Fresh-seed (201--205, 5 seeds, 30k updates) weighting and readout ablations (Module~S-W; * marks our proposed arms; MMD$^2$ scaled by $10^3$). Best per distribution in \textbf{bold}, second-best \underline{underlined}.}",
        r"\label{tab:ext_sw}",
        r"\scriptsize\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Dist. & Arm & Params & $\tau_{50}^{(1\text{--}4)}\downarrow$ & $\tau_{50}^{(33\text{--}64)}\downarrow$ & $R_{\rm test}\downarrow$ & $R_{\rm bin0}\downarrow$ & $R_{\rm bin9}\downarrow$ & MMD$^2{\times}10^3\downarrow$ \\",
        r"\midrule",
    ]
    arm_labels = {
        "m3_edm": "M3 EDM (Base.)",
        "m3_min_snr_5": "M3 Min-SNR-5",
        "m4_edm": "M4 3-Tower (+200\\%)",
        "m3_floored_msnr": "Floored MSNR*",
        "m3_annealed_msnr": "Annealed MSNR*",
        "m3_split_head": "SplitHead (+8.6\\%)*",
    }
    arm_order = ["m3_edm", "m3_min_snr_5", "m4_edm", "m3_floored_msnr", "m3_annealed_msnr", "m3_split_head"]
    for d_key, d_lbl in [("Gauss-Spec", "Gauss"), ("NonGauss-4thPair", "NonGauss")]:
        sub = sw[sw.dist == d_key]
        rows_d = []
        for arm in arm_order:
            r = sub[sub.arm == arm]
            rows_d.append((
                arm,
                int(r["params"].iloc[0]),
                float(r["tau50_band_1_4"].mean()),
                float(r["tau50_band_33_64"].mean()),
                float(r["R_test"].mean()),
                float(r["R_test_bin0"].mean()),
                float(r["R_test_bin9"].mean()),
                float(1000 * r["mmd2_multiscale_mean"].mean()),
            ))
        rk_t1 = unique_sorted([x[2] for x in rows_d], True)
        rk_t2 = unique_sorted([x[3] for x in rows_d], True)
        rk_rt = unique_sorted([x[4] for x in rows_d], True)
        rk_b0 = unique_sorted([x[5] for x in rows_d], True)
        rk_b9 = unique_sorted([x[6] for x in rows_d], True)
        rk_mm = unique_sorted([x[7] for x in rows_d], True)
        for arm, prm, t1, t2, rt, b0, b9, mm in rows_d:
            lines.append(
                f"{d_lbl} & {arm_labels[arm]} & {prm:,} & "
                f"{style_rank(t1, rk_t1, f'{t1:.0f}')} & "
                f"{style_rank(t2, rk_t2, f'{t2:.0f}')} & "
                f"{style_rank(rt, rk_rt, f'{rt:.5f}')} & "
                f"{style_rank(b0, rk_b0, f'{b0:.5f}')} & "
                f"{style_rank(b9, rk_b9, f'{b9:.5f}')} & "
                f"{style_rank(mm, rk_mm, f'{mm:.3f}')} \\\\"
            )
        if d_key == "Gauss-Spec":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table 2: S-M Anti-Memorization Causal Early Stopping
    lines += [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Offline causal rollback clears all 31 detector-positive final synthetic runs (0/40 positive) and cuts test risk up to 34.6$\times$.} Fresh-seed (201--205, 5 seeds) Heun-30 flag rates (\% with detector-positive seed counts $/5$, MMD$^2\times 10^3$, Module~S-M; Step = selected rollback checkpoint from full 30k runs). Only $\tau_{\rm cand}$ leaves $N{=}5\text{k}$ at 30k. Best Copy\% and $R_{\rm test}$ per row in \textbf{bold}, second-best \underline{underlined}.}",
        r"\label{tab:ext_sm}",
        r"\scriptsize\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Final 30k (Base.)} & \multicolumn{3}{c}{Rollback $\tau_{\rm cand}$*} & \multicolumn{3}{c}{Rollback $\mathrm{val\text{-}min}$*} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Cell (Dist., $N$, $W$) & Flag\%$\downarrow$ & $R_{\rm test}\downarrow$ & MMD$^2\downarrow$ & Step & Flag\%$\downarrow$ & $R_{\rm test}\downarrow$ & Step & Flag\%$\downarrow$ & $R_{\rm test}\downarrow$ \\",
        r"\midrule",
    ]
    cells = [
        ("Gauss-Spec", 256, 256, "Gauss, 256, 256"),
        ("Gauss-Spec", 512, 256, "Gauss, 512, 256"),
        ("NonGauss-4thPair", 256, 128, "NonGauss, 256, 128"),
        ("NonGauss-4thPair", 256, 512, "NonGauss, 256, 512"),
        ("NonGauss-4thPair", 512, 256, "NonGauss, 512, 256"),
        ("NonGauss-4thPair", 1000, 512, "NonGauss, 1k, 512"),
        ("NonGauss-4thPair", 1000, 256, "NonGauss, 1k, 256 (bd.)"),
        ("NonGauss-4thPair", 5000, 512, "NonGauss, 5k, 512 (ctrl)"),
    ]
    for d, n, w, lbl in cells:
        sub = sm[(sm.dist == d) & (sm.n == n) & (sm.width == w)]
        f30 = sub[sub.policy == "final_30k"]
        tc = sub[sub.policy == "stop_tau_cand"]
        vm = sub[sub.policy == "stop_val_min_causal"]
        c_vals = [100 * f30["copy_rate"].mean(), 100 * tc["copy_rate"].mean(), 100 * vm["copy_rate"].mean()]
        r_vals = [f30["R_test"].mean(), tc["R_test"].mean(), vm["R_test"].mean()]
        rk_c = unique_sorted(c_vals, True)
        rk_r = unique_sorted(r_vals, True)
        c0 = style_rank(c_vals[0], rk_c, f"{c_vals[0]:.1f}") + f" ({int(f30['copy_positive'].sum())}/5)"
        c1 = style_rank(c_vals[1], rk_c, f"{c_vals[1]:.1f}") + f" ({int(tc['copy_positive'].sum())}/5)"
        c2 = style_rank(c_vals[2], rk_c, f"{c_vals[2]:.1f}") + f" ({int(vm['copy_positive'].sum())}/5)"
        lines.append(
            f"{lbl} & {c0} & {style_rank(r_vals[0], rk_r, f'{r_vals[0]:.3f}')} & {1000*f30['mmd2_multiscale_mean'].mean():.2f} & "
            f"{tc['ckpt_step'].mean()/1000:.1f}k & {c1} & {style_rank(r_vals[1], rk_r, f'{r_vals[1]:.3f}')} & "
            f"{vm['ckpt_step'].mean()/1000:.1f}k & {c2} & {style_rank(r_vals[2], rk_r, f'{r_vals[2]:.3f}')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table 3: S-P Curvature-Aware Shadow Rollouts vs JVP, Local Trends & Zero Baseline
    cand_df = cor[cor.tau_cand.notna()]
    jvp_w = int(cand_df.jvp_corrob_win1k.sum())
    sh_w = int(cand_df.shadow50_corrob_win1k.sum())
    n_c = len(cand_df)
    lines += [
        r"\begin{table}[h!]",
        r"\centering",
        f"\\caption{{\\textbf{{Only causally calibrated $K{{=}}50$ replay-assisted live-Adam rollouts beat the zero predictor in mean RMSE across all three cohorts.}} Fresh-seed (201--205, 5 seeds) 2k-step prospective forecasting (Module~S-P). Separately, uncalibrated raw $K{{=}}50$ rollouts lift $[\\tau_{{\\rm cand}},\\tau_{{\\rm cand}}+1\\text{{k}}]$ overfit corroboration on the {n_c}/30 Exp.~4 $\\tau_{{\\rm cand}}$ runs from {jvp_w}/{n_c} (1-step JVP) to {sh_w}/{n_c} (2.8$\\times$). Best per column in \\textbf{{bold}}, second-best \\underline{{underlined}}.}}",
        r"\label{tab:ext_sp}",
        r"\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Exp.\ 3 path (1a)} & \multicolumn{2}{c}{Exp.\ 3 fork (1b)} & \multicolumn{2}{c}{Exp.\ 4 path (1a)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Predictor & RMSE ($\downarrow$) & $\rho$ ($\uparrow$) & RMSE ($\downarrow$) & $\rho$ ($\uparrow$) & RMSE ($\downarrow$) & $\rho$ ($\uparrow$) \\",
        r"\midrule",
    ]
    pred_order = [
        ("zero_pred", "Zero predictor (Base.)"),
        ("baseline3", "Local trend 3 / 3b (Base.)"),
        ("jvp_raw", "Raw 1-step JVP (Base.)"),
        ("jvp_causal_cal", "Causal-cal.\\ 1-step JVP"),
        ("shadow_K50_pow", "Power-law $K{=}50$ shadow"),
        ("shadow_K20_raw", "Raw $K{=}20$ shadow"),
        ("shadow_K50_raw", "Raw $K{=}50$ shadow"),
        ("shadow_K50_cal", "Causal-cal.\\ $K{=}50$ shadow (Ours)"),
    ]
    cohorts = [("exp3", "1a"), ("exp3", "1b"), ("exp4", "1a")]
    grid_rm = {c: [] for c in cohorts}
    grid_sp = {c: [] for c in cohorts}
    vals_table = {}
    for pkey, _ in pred_order:
        for coh, task in cohorts:
            pk = "baseline3b" if (pkey == "baseline3" and task == "1b") else pkey
            sub = sp[(sp.cohort == coh) & (sp.task == task) & (sp.predictor == pk)]
            rm = float(sub["rmse"].mean())
            sm_v = float(sub["spearman"].mean()) if sub["spearman"].notna().any() else float("nan")
            vals_table[(pkey, coh, task)] = (rm, sm_v)
            grid_rm[(coh, task)].append(rm)
            if not np.isnan(sm_v):
                grid_sp[(coh, task)].append(sm_v)
    rk_rm = {c: unique_sorted(grid_rm[c], True) for c in cohorts}
    rk_sp = {c: unique_sorted(grid_sp[c], False) for c in cohorts}

    for idx_p, (pkey, plbl) in enumerate(pred_order):
        cells_str = []
        for coh, task in cohorts:
            rm, sm_v = vals_table[(pkey, coh, task)]
            rm_raw = f"{rm:.1f}" if rm >= 10 else f"{rm:.3f}"
            rm_s = style_rank(rm, rk_rm[(coh, task)], rm_raw)
            if np.isnan(sm_v):
                sp_s = "---"
            else:
                sp_s = style_rank(sm_v, rk_sp[(coh, task)], f"{sm_v:+.3f}")
            cells_str.append(f"{rm_s} & {sp_s}")
        lbl_fmt = f"\\textbf{{{plbl}}}" if pkey == "shadow_K50_cal" else plbl
        lines.append(f"{lbl_fmt} & " + " & ".join(cells_str) + r" \\")
        if idx_p == 2:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    out = PAPER / "ext_phase1_tables.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def build_phase2_tables() -> None:
    import glob

    ev_files = sorted(glob.glob(str(CIFAR / "*/eval_metrics.csv")))
    rp_files = sorted(glob.glob(str(CIFAR / "*/rep_geometry.csv")))
    if not ev_files or not rp_files:
        print("Skipping ext_phase2_tables: no CIFAR CSVs yet.")
        return
    ev = pd.concat([pd.read_csv(f) for f in ev_files], ignore_index=True)
    rp = pd.concat([pd.read_csv(f) for f in rp_files], ignore_index=True)

    lines: list[str] = []

    # Table 4: CIFAR-10 N=1,000 Causal Bottleneck, Early Stopping & 384D Representation Geometry
    lines += [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Zeroing both U-Net spatial skips collapses mid-$\sigma$ 384D rank 3.67$\times$ onto DiT and cuts pixel flags 61\% at matched nominal 11.61M parameters.} Fresh-seed (201--203) CIFAR-10 $N{=}1{,}000$ skip ablation and offline $\tau_{\rm cand}$ rollback (Module~M2; * marks our interventions). Top block reports 3-seed means (best in \textbf{bold}, second-best \underline{underlined}); middle block reports seed-201 single-skip gate diagnostics (paired seed-201 vanilla U-Net: KID 0.0770, Flag\% 18.74\%); DiT-S/4 shown below as no-skip reference.}",
        r"\label{tab:ext_cifar_m2}",
        r"\scriptsize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Arm & Policy & Runs & KID$\downarrow$ & Cov\%$\uparrow$ & Flag\%$\downarrow$ & $R_{\rm test}\downarrow$ & $R_{0.5}^{\rm mid}$ & $r_{\rm eff}^{\rm mid}$ & $\Delta_{\rm tv} R^{\rm low}$ \\",
        r"\midrule",
    ]
    m2_unet_3s = [
        ("m2_unet_edm", "final_50k", "U-Net 11.6M (Base.)", "50k"),
        ("m2_unet_edm", "stop_tau_cand", "U-Net 11.6M*", r"Rollback $\tau_{\rm cand}$"),
        ("m2_unet_no_skip32_16", "final_50k", r"\textbf{U-Net no-skip32+16*}", "50k"),
    ]
    m2_unet_1s = [
        ("m2_unet_no_skip32", "final_50k", r"U-Net no-skip32 (s201)", "50k"),
        ("m2_unet_skip32_drop05", "final_50k", r"U-Net skip32-drop (s201)", "50k"),
        ("m2_unet_skip32_drop05", "stop_tau_cand", r"U-Net skip32-drop (s201)", r"Rollback $\tau_{\rm cand}$"),
    ]
    m2_dit = [
        ("m2_dit_edm", "final_50k", "DiT-S/4 25.0M (Ref.)", "50k"),
        ("m2_dit_edm", "stop_tau_cand", "DiT-S/4 25.0M", r"Rollback $\tau_{\rm cand}$"),
    ]

    def extract_m2(spec_list):
        out_rows = []
        for arm, pol, lbl, plbl in spec_list:
            es = ev[(ev.arm == arm) & (ev.policy == pol)]
            if len(es) == 0:
                continue
            layer = "tokens_384" if arm == "m2_dit_edm" else "bottleneck_384"
            rm = rp[(rp.arm == arm) & (rp.policy == pol) & (rp.layer == layer) & (rp.regime == "mid")]
            rl = rp[(rp.arm == arm) & (rp.policy == pol) & (rp.layer == layer) & (rp.regime == "low")]
            out_rows.append((
                lbl, plbl, len(es),
                float(es["kid"].mean()), float(100 * es["coverage_k5"].mean()),
                float(100 * es["pixel_copy_rate"].mean()), float(es["R_test"].mean()),
                float(rm["R_eps_train"].mean()), float(rm["eff_rank_train"].mean()),
                float(rl["delta_R_tv"].mean()),
            ))
        return out_rows

    u3_rows = extract_m2(m2_unet_3s)
    u1_rows = extract_m2(m2_unet_1s)
    d_rows = extract_m2(m2_dit)
    rk_uk = unique_sorted([x[3] for x in u3_rows], True)
    rk_uc = unique_sorted([x[4] for x in u3_rows], False)
    rk_up = unique_sorted([x[5] for x in u3_rows], True)
    rk_ur = unique_sorted([x[6] for x in u3_rows], True)
    for lbl, plbl, ns, kid, cov, cp, rt, rm_v, reff, dtv in u3_rows:
        lines.append(
            f"{lbl} & {plbl} & {ns} & "
            f"{style_rank(kid, rk_uk, f'{kid:.4f}')} & "
            f"{style_rank(cov, rk_uc, f'{cov:.1f}')} & "
            f"{style_rank(cp, rk_up, f'{cp:.2f}')} & "
            f"{style_rank(rt, rk_ur, f'{rt:.3f}')} & "
            f"{rm_v:.1f} & {reff:.1f} & {dtv:+.2f} \\\\"
        )
    lines.append(r"\midrule")
    for lbl, plbl, ns, kid, cov, cp, rt, rm_v, reff, dtv in u1_rows:
        lines.append(
            f"{lbl} & {plbl} & {ns} & {kid:.4f} & {cov:.1f} & {cp:.2f} & {rt:.3f} & "
            f"{rm_v:.1f} & {reff:.1f} & {dtv:+.2f} \\\\"
        )
    lines.append(r"\midrule")
    rk_dk = unique_sorted([x[3] for x in d_rows], True)
    rk_dc = unique_sorted([x[4] for x in d_rows], False)
    rk_dp = unique_sorted([x[5] for x in d_rows], True)
    rk_dr = unique_sorted([x[6] for x in d_rows], True)
    for lbl, plbl, ns, kid, cov, cp, rt, rm_v, reff, dtv in d_rows:
        lines.append(
            f"{lbl} & {plbl} & {ns} & "
            f"{style_rank(kid, rk_dk, f'{kid:.4f}', False)} & "
            f"{style_rank(cov, rk_dc, f'{cov:.1f}', False)} & "
            f"{style_rank(cp, rk_dp, f'{cp:.2f}', False)} & "
            f"{style_rank(rt, rk_dr, f'{rt:.3f}', False)} & "
            f"{rm_v:.1f} & {reff:.1f} & {dtv:+.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table 5: CIFAR-10 N=5,000 Cross-Architecture Annealed Weighting (W-CIFAR) + Cross-Arch Mean
    lines += [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{\textbf{Cosine-annealed Min-SNR resolves static Min-SNR's architectural inversion and achieves the lowest mean Heun-35 KID among the three tested schedules on both U-Net and DiT-S/4.} Fresh-seed (201--203, 3 paired seeds) CIFAR-10 $N{=}5{,}000$ weighting comparison (Module~W-CIFAR, 50k updates; bottom block pools both backbones over 6 model runs). Best per block in \textbf{bold}, second-best \underline{underlined}.}",
        r"\label{tab:ext_cifar_w}",
        r"\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Backbone & Schedule & Runs & KID$\downarrow$ & Cov\%$\uparrow$ & $R_{\rm test}\downarrow$ & Aff. & Flag\%$\downarrow$ \\",
        r"\midrule",
    ]
    w_blocks = [
        ("U-Net", [("w_unet_edm", "EDM (Base.)"), ("w_unet_minsnr", "Min-SNR-5 (Base.)"), ("w_unet_annealed", "Annealed MSNR (Ours)")]),
        ("DiT-S/4", [("w_dit_edm", "EDM (Base.)"), ("w_dit_minsnr", "Min-SNR-5 (Base.)"), ("w_dit_annealed", "Annealed MSNR (Ours)")]),
    ]
    per_sched = {"EDM (Base.)": [], "Min-SNR-5 (Base.)": [], "Annealed MSNR (Ours)": []}
    for bk, arms in w_blocks:
        b_rows = []
        for arm, sc in arms:
            es = ev[ev.arm == arm]
            if len(es) == 0:
                continue
            n_s = len(es)
            km = float(es["kid"].mean())
            ks = float(es["kid"].std()) if n_s > 1 else float("nan")
            cm = float(100 * es["coverage_k5"].mean())
            rm = float(es["R_test"].mean())
            af = float(es["train_affinity"].mean())
            cp = float(100 * es["pixel_copy_rate"].mean())
            b_rows.append((sc, n_s, km, ks, cm, rm, af, cp))
            per_sched[sc].append((km, cm, rm, af, cp))
        rk_k = unique_sorted([x[2] for x in b_rows], True)
        rk_c = unique_sorted([x[4] for x in b_rows], False)
        rk_r = unique_sorted([x[5] for x in b_rows], True)
        rk_p = unique_sorted([x[7] for x in b_rows], True)
        for sc, n_s, km, ks, cm, rm, af, cp in b_rows:
            k_raw = f"{km:.4f} $\\pm$ {ks:.4f}" if np.isfinite(ks) else f"{km:.4f}"
            sc_s = f"\\textbf{{{sc}}}" if "Ours" in sc else sc
            lines.append(
                f"{bk} & {sc_s} & {n_s} & "
                f"{style_rank(km, rk_k, k_raw)} & "
                f"{style_rank(cm, rk_c, f'{cm:.1f}')} & "
                f"{style_rank(rm, rk_r, f'{rm:.4f}')} & "
                f"{af:.3f} & {style_rank(cp, rk_p, f'{cp:.2f}')} \\\\"
            )
        lines.append(r"\midrule")

    # Cross-architecture mean block
    avg_rows = []
    for sc in ["EDM (Base.)", "Min-SNR-5 (Base.)", "Annealed MSNR (Ours)"]:
        vals = per_sched[sc]
        if len(vals) == 2:
            avg_rows.append((
                sc,
                0.5 * (vals[0][0] + vals[1][0]),
                0.5 * (vals[0][1] + vals[1][1]),
                0.5 * (vals[0][2] + vals[1][2]),
                0.5 * (vals[0][3] + vals[1][3]),
                0.5 * (vals[0][4] + vals[1][4]),
            ))
    rk_ak = unique_sorted([x[1] for x in avg_rows], True)
    rk_ac = unique_sorted([x[2] for x in avg_rows], False)
    rk_ar = unique_sorted([x[3] for x in avg_rows], True)
    rk_ap = unique_sorted([x[5] for x in avg_rows], True)
    for sc, km, cm, rm, af, cp in avg_rows:
        sc_s = f"\\textbf{{{sc}}}" if "Ours" in sc else sc
        lines.append(
            f"Mean (2 archs) & {sc_s} & 6 & "
            f"{style_rank(km, rk_ak, f'{km:.4f}')} & "
            f"{style_rank(cm, rk_ac, f'{cm:.1f}')} & "
            f"{style_rank(rm, rk_ar, f'{rm:.4f}')} & "
            f"{af:.3f} & {style_rank(cp, rk_ap, f'{cp:.2f}')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    out = PAPER / "ext_phase2_tables.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")

    # Emit live W-CIFAR slide macros so paper/slides.tex auto-updates to exact 3-seed numbers
    macro_lines = ["% Auto-generated by scripts/extension_tables.py — do not hand-edit"]
    w_keys = [
        ("w_unet_edm", "WUnetEdm"),
        ("w_unet_minsnr", "WUnetMin"),
        ("w_unet_annealed", "WUnetAnn"),
        ("w_dit_edm", "WDitEdm"),
        ("w_dit_minsnr", "WDitMin"),
        ("w_dit_annealed", "WDitAnn"),
    ]
    n_seeds_min = 99
    for arm, pfx in w_keys:
        es = ev[ev.arm == arm]
        n_s = len(es)
        n_seeds_min = min(n_seeds_min, n_s)
        km = es["kid"].mean() if n_s else float("nan")
        ks = es["kid"].std() if n_s > 1 else float("nan")
        cm = 100 * es["coverage_k5"].mean() if n_s else float("nan")
        rm = es["R_test"].mean() if n_s else float("nan")
        pm = 100 * es["pixel_copy_rate"].mean() if n_s else float("nan")
        macro_lines.append(f"\\newcommand{{\\{pfx}Seeds}}{{{n_s}}}")
        macro_lines.append(f"\\newcommand{{\\{pfx}Kid}}{{{km:.4f}}}")
        kid_pm_str = f"{km:.4f} $\\pm$ {ks:.4f}" if np.isfinite(ks) else f"{km:.4f}"
        macro_lines.append(f"\\newcommand{{\\{pfx}KidPm}}{{{kid_pm_str}}}")
        macro_lines.append(f"\\newcommand{{\\{pfx}Cov}}{{{cm:.1f}\\%}}")
        macro_lines.append(f"\\newcommand{{\\{pfx}Rtest}}{{{rm:.4f}}}")
        macro_lines.append(f"\\newcommand{{\\{pfx}Copy}}{{{pm:.2f}\\%}}")
    ue = ev[ev.arm == "w_unet_edm"]["kid"].mean()
    um = ev[ev.arm == "w_unet_minsnr"]["kid"].mean()
    ua = ev[ev.arm == "w_unet_annealed"]["kid"].mean()
    de = ev[ev.arm == "w_dit_edm"]["kid"].mean()
    dm = ev[ev.arm == "w_dit_minsnr"]["kid"].mean()
    da = ev[ev.arm == "w_dit_annealed"]["kid"].mean()
    rec_pct = 100.0 * (um - ua) / max(um - ue, 1e-9)
    macro_lines.append(f"\\newcommand{{\\WCifarSeedLabel}}{{{'3 fresh seeds 201--203' if n_seeds_min >= 3 else f'seed 201 gate (n={n_seeds_min})'}}}")
    macro_lines.append(f"\\newcommand{{\\WUnetRecPct}}{{{rec_pct:.0f}\\%}}")
    macro_lines.append(f"\\newcommand{{\\WAvgEdmKid}}{{{0.5*(ue+de):.4f}}}")
    macro_lines.append(f"\\newcommand{{\\WAvgMinKid}}{{{0.5*(um+dm):.4f}}}")
    macro_lines.append(f"\\newcommand{{\\WAvgAnnKid}}{{{0.5*(ua+da):.4f}}}")
    m_out = PAPER / "slides_wcifar_macros.tex"
    m_out.write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    print(f"Wrote {m_out}")


if __name__ == "__main__":
    build_phase1_tables()
    build_phase2_tables()
