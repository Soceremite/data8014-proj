"""Generate compact LaTeX tables for Phase 1 (fresh seeds 201-205) and Phase 2 CIFAR-10 (fresh seeds 201-203)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results/ext_solutions"
CIFAR = ROOT / "results/ext_cifar"
PAPER = ROOT / "paper"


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
        r"\caption{Fresh-seed (201--205, 5 seeds) weighting and split-head ablations (Module~S-W, 30k updates). Bold marks the best $R_{\rm test}$ per distribution.}",
        r"\label{tab:ext_sw}",
        r"\footnotesize\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Dist. & Arm & Params & $\tau_{50}^{(1\text{--}4)}$ & $\tau_{50}^{(33\text{--}64)}$ & $R_{\rm test}$ & $R_{\rm bin0}$ & $R_{\rm bin9}$ & MMD$^2$ ($\times 10^3$) \\",
        r"\midrule",
    ]
    arm_labels = {
        "m3_edm": "M3 EDM",
        "m3_min_snr_5": "M3 Min-SNR-5",
        "m3_floored_msnr": "M3 Floored MSNR",
        "m3_annealed_msnr": "M3 Annealed MSNR",
        "m3_split_head": "SplitHead (+8.6\\%)",
        "m4_edm": "M4 (+200\\%)",
    }
    for d_key, d_lbl in [("Gauss-Spec", "Gauss"), ("NonGauss-4thPair", "NonGauss")]:
        sub = sw[sw.dist == d_key]
        best_r = sub.groupby("arm")["R_test"].mean().min()
        for arm in ["m3_edm", "m3_min_snr_5", "m3_floored_msnr", "m3_annealed_msnr", "m3_split_head", "m4_edm"]:
            r = sub[sub.arm == arm]
            rm = r["R_test"].mean()
            r_str = f"\\textbf{{{rm:.5f}}}" if abs(rm - best_r) < 1e-9 else f"{rm:.5f}"
            lines.append(
                f"{d_lbl} & {arm_labels[arm]} & {int(r['params'].iloc[0]):,} & "
                f"{r['tau50_band_1_4'].mean():.0f} & {r['tau50_band_33_64'].mean():.0f} & "
                f"{r_str} & {r['R_test_bin0'].mean():.5f} & {r['R_test_bin9'].mean():.5f} & "
                f"{1000*r['mmd2_multiscale_mean'].mean():.3f} \\\\"
            )
        if d_key == "Gauss-Spec":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table 2: S-M Anti-Memorization Causal Early Stopping
    lines += [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Fresh-seed (201--205, 5 seeds) causal anti-memorization early stopping across 6 copying cells and 2 boundary/generalizing controls (Module~S-M). Copy rates are Heun-30 percentages with positive seed counts out of 5.}",
        r"\label{tab:ext_sm}",
        r"\footnotesize\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Final 30k (unstopped)} & \multicolumn{3}{c}{Causal stop $\tau_{\rm cand}$} & \multicolumn{3}{c}{Causal stop $\mathrm{val\text{-}min}$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Cell (Dist., $N$, $W$) & Copy\% & $R_{\rm test}$ & MMD$^2$ ($\times 10^3$) & Step & Copy\% & $R_{\rm test}$ & Step & Copy\% & $R_{\rm test}$ \\",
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
        lines.append(
            f"{lbl} & {100*f30['copy_rate'].mean():.1f} ({int(f30['copy_positive'].sum())}/5) & "
            f"{f30['R_test'].mean():.3f} & {1000*f30['mmd2_multiscale_mean'].mean():.2f} & "
            f"{tc['ckpt_step'].mean()/1000:.1f}k & {100*tc['copy_rate'].mean():.1f} ({int(tc['copy_positive'].sum())}/5) & "
            f"{tc['R_test'].mean():.3f} & {vm['ckpt_step'].mean()/1000:.1f}k & "
            f"{100*vm['copy_rate'].mean():.1f} ({int(vm['copy_positive'].sum())}/5) & {vm['R_test'].mean():.3f} \\\\"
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
        f"\\caption{{Fresh-seed (201--205, 5 seeds) 2k-step prospective forecasting with curvature- and momentum-aware live-Adam shadow rollouts (Module~S-P). Only \\texttt{{shadow\\_K50\\_cal}} beats \\texttt{{zero\\_pred}} (positive $R^2$) on all three cohorts; on the {n_c}/30 Exp.~4 $\\tau_{{\\rm cand}}$ runs, $K{{=}}50$ shadow raises $[\\tau_{{\\rm cand}},\\tau_{{\\rm cand}}+1\\text{{k}}]$ overfit corroboration from {jvp_w}/{n_c} (1-step JVP) to {sh_w}/{n_c}.}}",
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
        ("zero_pred", "Zero predictor ($R^2{=}0$)"),
        ("baseline3", "Local trend 3 / 3b"),
        ("jvp_raw", "Raw 1-step JVP"),
        ("jvp_causal_cal", "Causal-cal.\ JVP"),
        ("shadow_K50_pow", "Power-law $K{=}50$ shadow"),
        ("shadow_K20_raw", "Raw $K{=}20$ shadow"),
        ("shadow_K50_raw", "Raw $K{=}50$ shadow"),
        ("shadow_K50_cal", "\\textbf{Causal-cal.\\ $K{=}50$ shadow}"),
    ]
    for pkey, plbl in pred_order:
        cells_str = []
        for coh, task in [("exp3", "1a"), ("exp3", "1b"), ("exp4", "1a")]:
            pk = "baseline3b" if (pkey == "baseline3" and task == "1b") else pkey
            sub = sp[(sp.cohort == coh) & (sp.task == task) & (sp.predictor == pk)]
            rm = sub["rmse"].mean()
            rs = sub["rmse"].std()
            sm_v = sub["spearman"].mean()
            rm_s = f"{rm:.1f}" if rm >= 10 else f"{rm:.3f}"
            if pkey == "shadow_K50_cal":
                rm_s = f"\\textbf{{{rm_s}}}"
            sp_s = "---" if np.isnan(sm_v) else f"{sm_v:+.3f}"
            cells_str.append(f"{rm_s} & {sp_s}")
        lines.append(f"{plbl} & " + " & ".join(cells_str) + r" \\")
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
        r"\caption{Fresh-seed (201--203) CIFAR-10 $N{=}1{,}000$ causal skip-bottleneck ablation, causal early stopping ($\tau_{\rm cand}$), and matched 384D internal representation geometry (Module~M2). Single-skip ablations (\texttt{no\_skip32}, \texttt{skip32\_drop05}) are seed-201 gate diagnostics; primary arms report 3-seed means.}",
        r"\label{tab:ext_cifar_m2}",
        r"\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Arm & Policy & Seeds & KID ($\downarrow$) & Cov\% & Pix.\ copy\% & $R_{\rm test}$ & $R_{0.5}^{\rm mid}$ & $r_{\rm eff}^{\rm mid}$ & $\Delta_{\rm tv} R^{\rm low}$ \\",
        r"\midrule",
    ]
    m2_rows = [
        ("m2_unet_edm", "final_50k", "U-Net (11.6M)", "50k"),
        ("m2_unet_edm", "stop_tau_cand", "U-Net (11.6M)", r"Stop $\tau_{\rm cand}$"),
        ("m2_unet_no_skip32", "final_50k", r"U-Net no-skip32", "50k"),
        ("m2_unet_skip32_drop05", "final_50k", r"U-Net skip32-drop", "50k"),
        ("m2_unet_skip32_drop05", "stop_tau_cand", r"U-Net skip32-drop", r"Stop $\tau_{\rm cand}$"),
        ("m2_unet_no_skip32_16", "final_50k", r"\textbf{U-Net no-skip32+16}", "50k"),
        ("m2_dit_edm", "final_50k", "DiT-S/4 (25.0M)", "50k"),
        ("m2_dit_edm", "stop_tau_cand", "DiT-S/4 (25.0M)", r"Stop $\tau_{\rm cand}$"),
    ]
    for arm, pol, lbl, plbl in m2_rows:
        es = ev[(ev.arm == arm) & (ev.policy == pol)]
        if len(es) == 0:
            continue
        n_s = len(es)
        layer = "tokens_384" if arm == "m2_dit_edm" else "bottleneck_384"
        rm = rp[(rp.arm == arm) & (rp.policy == pol) & (rp.layer == layer) & (rp.regime == "mid")]
        rl = rp[(rp.arm == arm) & (rp.policy == pol) & (rp.layer == layer) & (rp.regime == "low")]
        lines.append(
            f"{lbl} & {plbl} & {n_s} & {es['kid'].mean():.4f} & {100*es['coverage_k5'].mean():.1f} & "
            f"{100*es['pixel_copy_rate'].mean():.2f} & {es['R_test'].mean():.3f} & "
            f"{rm['R_eps_train'].mean():.1f} & {rm['eff_rank_train'].mean():.1f} & "
            f"{rl['delta_R_tv'].mean():+.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table 5: CIFAR-10 N=5,000 Cross-Architecture Annealed Weighting (W-CIFAR)
    lines += [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Fresh-seed (201--203) CIFAR-10 $N{=}5{,}000$ cross-architecture weighting comparison (Module~W-CIFAR, Heun-35 at 50k updates).}",
        r"\label{tab:ext_cifar_w}",
        r"\small\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Backbone & Schedule & Seeds & KID ($\downarrow$) & Cov\% ($\uparrow$) & $R_{\rm test}$ ($\downarrow$) & Affinity & Pix.\ copy\% \\",
        r"\midrule",
    ]
    w_rows = [
        ("w_unet_edm", "U-Net", "EDM"),
        ("w_unet_minsnr", "U-Net", "Min-SNR-5"),
        ("w_unet_annealed", "U-Net", r"\textbf{Annealed MSNR}"),
        ("w_dit_edm", "DiT-S/4", "EDM"),
        ("w_dit_minsnr", "DiT-S/4", "Min-SNR-5"),
        ("w_dit_annealed", "DiT-S/4", r"\textbf{Annealed MSNR}"),
    ]
    for idx_w, (arm, bk, sc) in enumerate(w_rows):
        es = ev[ev.arm == arm]
        if len(es) == 0:
            continue
        n_s = len(es)
        km = es["kid"].mean()
        ks = es["kid"].std() if n_s > 1 else float("nan")
        k_str = f"{km:.4f} $\\pm$ {ks:.4f}" if np.isfinite(ks) else f"{km:.4f}"
        lines.append(
            f"{bk} & {sc} & {n_s} & {k_str} & {100*es['coverage_k5'].mean():.1f} & "
            f"{es['R_test'].mean():.4f} & {es['train_affinity'].mean():.3f} & {100*es['pixel_copy_rate'].mean():.2f} \\\\"
        )
        if idx_w == 2:
            lines.append(r"\midrule")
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
    # Cross-architecture averages & U-Net recovery percentage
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
