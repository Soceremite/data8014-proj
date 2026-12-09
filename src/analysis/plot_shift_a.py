"""Diagnostic vector PDF plotting utilities for Shift A (Exp 1, Exp 2 Audit, A+1, A+2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def plot_exp1_pair_and_secondary(
    runs_root: Path,
    ode_summary_path: Path,
    out_dir: Path,
) -> list[str]:
    """Generate Shift A Exp 1 summary figures (Gauss-Spec vs NonGauss-4thPair + LowRank/GMM)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    ode_data: dict[str, Any] = {}
    if ode_summary_path.exists():
        with ode_summary_path.open("r", encoding="utf-8") as fh:
            ode_data = json.load(fh)

    # --- Figure 1: Gauss-Spec vs NonGauss-4thPair across M1..M4 + Exact ODE ---
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))

    # (a) M1 Empirical vs Exact ODE on Gauss-Spec (4 spectral bands)
    ax = axes[0, 0]
    m1_g = _read_csv(runs_root / "pilot_exp1_gauss_m1_gd" / "metrics.csv")
    ode_m1_g = ode_data.get("Gauss-Spec_m1")
    band_colors = {
        "band_1_4": "#1f77b4",
        "band_5_16": "#ff7f0e",
        "band_17_32": "#2ca02c",
        "band_33_64": "#d62728",
    }
    if m1_g is not None:
        for b_name, col in band_colors.items():
            col_key = f"E_v_{b_name}"
            if col_key in m1_g.columns:
                ax.semilogy(m1_g["step"], m1_g[col_key], color=col, lw=1.8, label=f"{b_name} (emp)")
    if ode_m1_g is not None:
        ode_steps = ode_m1_g["steps"]
        for b_name, col in band_colors.items():
            if b_name in ode_m1_g["E_v"]:
                ax.semilogy(ode_steps, ode_m1_g["E_v"][b_name], color=col, ls="--", lw=1.4, alpha=0.85, label=f"{b_name} (ODE)")
    ax.set_title("(a) Gauss-Spec M1: Empirical GD vs. Exact ODE")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"Mode excess risk $E_v(\tau)$")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, frameon=False, fontsize=6.5)

    # (b) Unconfounded Matched-Adam Model Ladder R_*(tau) on NonGauss-4thPair (+ M1 Full-GD ref)
    ax = axes[0, 1]
    ladder = [
        ("pilot_exp1_nongauss_m1_gd", "M1 Linear (Full-GD ref)", "#444444", "--"),
        ("pilot_exp1_nongauss_m1_adam", "M1 Linear (Adam 1e-3)", "#7f7f7f", "-"),
        ("pilot_exp1_nongauss_m2a_adam", "M2a Hermite-810 (Adam 1e-3)", "#9467bd", "-"),
        ("pilot_exp1_nongauss_m2b_adam", "M2b Frozen-MLP (Adam 1e-3)", "#8c564b", "-"),
        ("pilot_exp1_nongauss", "M3 Shared-MLP (Adam 1e-3)", "#1f77b4", "-"),
        ("pilot_exp1_nongauss_m4_edm", "M4 Decoupled-MLP (Adam 1e-3)", "#d62728", "-"),
    ]
    for rname, label, col, ls in ladder:
        df = _read_csv(runs_root / rname / "metrics.csv")
        if df is not None and "R_star" in df.columns:
            ax.semilogy(df["step"], df["R_star"], color=col, ls=ls, lw=1.6, label=label)
    ax.set_title(r"(b) NonGauss-4thPair: Matched-Adam $R_*(\tau)$")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"$F$-weighted population risk $R_*$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.8)

    # (c) Analytical nonlinear excess risk E_nl(tau) on NonGauss-4thPair (offline_eval.csv)
    ax = axes[0, 2]
    for rname, label, col, ls in ladder:
        df = _read_csv(runs_root / rname / "offline_eval.csv")
        if df is not None and "nl_excess_risk_mean" in df.columns:
            ax.plot(df["step"], df["nl_excess_risk_mean"], marker="o", ms=2.8, color=col, ls=ls, lw=1.5, label=label)
    ax.set_title(r"(c) NonGauss-4thPair: Nonlinear Excess Risk $E_{\rm nl}(\tau)$")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"Bin-center $E_{\rm nl}$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.8)

    # (d) Generated Heun-ODE Standardized Excess Kurtosis RMSE on NonGauss-4thPair
    ax = axes[1, 0]
    for rname, label, col, ls in ladder:
        df = _read_csv(runs_root / rname / "offline_eval.csv")
        if df is not None and "kurtosis_rmse" in df.columns:
            ax.plot(df["step"], df["kurtosis_rmse"], marker="o", ms=2.8, color=col, ls=ls, lw=1.5, label=label)
    ax.axhline(2.0 * (0.9 ** 4), color="black", ls=":", lw=1.0, label=r"Zero-kurtosis baseline ($|\kappa_4|=1.312$)")
    ax.set_title("(d) NonGauss-4thPair: Heun-ODE Kurtosis RMSE")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"Std. excess kurtosis RMSE")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.4)

    # (e) Multi-scale RBF-MMD^2 & Covariance Frobenius Error (M3 Gauss vs NonGauss)
    ax = axes[1, 1]
    pair_m3 = [
        ("pilot_exp1_gauss", "Gauss-Spec M3", "#1f77b4", "-"),
        ("pilot_exp1_nongauss", "NonGauss-4thPair M3", "#d62728", "-"),
        ("pilot_exp1_gauss_m4_edm", "Gauss-Spec M4", "#1f77b4", "--"),
        ("pilot_exp1_nongauss_m4_edm", "NonGauss-4thPair M4", "#d62728", "--"),
    ]
    for rname, label, col, ls in pair_m3:
        df = _read_csv(runs_root / rname / "offline_eval.csv")
        if df is not None and "mmd2_multiscale_mean" in df.columns:
            vals = np.maximum(df["mmd2_multiscale_mean"].to_numpy(dtype=np.float64), 1e-6)
            ax.semilogy(df["step"], vals, color=col, ls=ls, lw=1.6, marker="o", ms=2.5, label=label)
    ax.set_title(r"(e) Heun-ODE Multi-Scale RBF-MMD$^2$ ($\sigma_{\max}=80$)")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"Mean unbiased MMD$^2$ ($\mathrm{bw}^2\in\{4..512\}$)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    # (f) Secondary distributions: Gauss-LowRank (r=8) & GMM-Cross (M3)
    ax = axes[1, 2]
    lr8 = _read_csv(runs_root / "pilot_exp1_lowrank_r8_m3_edm" / "metrics.csv")
    gmm = _read_csv(runs_root / "pilot_exp1_gmm_m3_edm" / "metrics.csv")
    if lr8 is not None:
        ax.semilogy(lr8["step"], lr8["E_v_signal"], color="#1f77b4", lw=1.8, label="LowRank-r8: Signal (8D)")
        ax.semilogy(lr8["step"], lr8["E_v_orthogonal"], color="#1f77b4", ls="--", lw=1.5, label="LowRank-r8: Orth Floor (56D)")
    if gmm is not None:
        ax.semilogy(gmm["step"], gmm["E_v_between_cluster"], color="#d62728", lw=1.8, label="GMM-Cross: Between-Cluster")
        ax.semilogy(gmm["step"], gmm["E_v_within_pca_top"], color="#ff7f0e", lw=1.6, label="GMM-Cross: Within-PCA Top")
        ax.semilogy(gmm["step"], gmm["E_v_within_pca_tail"], color="#2ca02c", ls=":", lw=1.6, label="GMM-Cross: Within-PCA Tail")
    ax.set_title("(f) Secondary Dists (M3): LowRank-r8 & GMM-Cross")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"Mode excess risk $E_v(\tau)$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.8)

    fig.tight_layout()
    p1 = out_dir / "fig_shift_a_exp1_modes.pdf"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    return saved


def plot_exp2_audit(
    m3_run_dir: Path,
    m4_run_dir: Path,
    out_dir: Path,
    ckpt_step: int = 4000,
) -> list[str]:
    """Plot Exp 2 inline FP32 probe audit: M3 vs M4 10x10 influence matrices, JVP alignment, train/val drift."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m3_npz = m3_run_dir / "probes" / f"probe_step_{ckpt_step:07d}.npz"
    m4_npz = m4_run_dir / "probes" / f"probe_step_{ckpt_step:07d}.npz"
    if not m3_npz.exists() or not m4_npz.exists():
        return []

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    with np.load(m3_npz, allow_pickle=False) as d3, np.load(m4_npz, allow_pickle=False) as d4:
        m3_dl = d3["delta_L_val_eval_emp"]
        m4_dl = d4["delta_L_val_eval_emp"]
        vmax = float(max(np.max(np.abs(m3_dl)), np.max(np.abs(m4_dl)), 1e-8))

        im0 = axes[0].imshow(m3_dl, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        axes[0].set_title(f"(a) M3 Shared MLP $\\Delta L^{{\\rm val}}_{{b\\leftarrow a}}$ (step {ckpt_step})")
        axes[0].set_xlabel("Update source bin $a$")
        axes[0].set_ylabel("Eval target bin $b$")
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(m4_dl, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        for cut in (2.5, 6.5):
            axes[1].axhline(cut, color="black", ls="--", lw=0.9)
            axes[1].axvline(cut, color="black", ls="--", lw=0.9)
        axes[1].set_title(f"(b) M4 3-Tower Decoupled $\\Delta L^{{\\rm val}}_{{b\\leftarrow a}}$ (step {ckpt_step})")
        axes[1].set_xlabel("Update source bin $a$")
        axes[1].set_ylabel("Eval target bin $b$")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # (c) Empirical vs 10-JVP scatter across all modes & bins on M3
        x_emp = d3["I_val_emp"].reshape(-1)
        y_jvp = d3["I_val_jvp"].reshape(-1)
        lim = float(max(np.max(np.abs(x_emp)), np.max(np.abs(y_jvp)), 1e-8))
        axes[2].scatter(x_emp, y_jvp, s=12, alpha=0.65, color="#1f77b4", label=f"M3 ($r={np.corrcoef(x_emp, y_jvp)[0,1]:.4f}$)")
        x4 = d4["I_val_emp"].reshape(-1)
        y4 = d4["I_val_jvp"].reshape(-1)
        axes[2].scatter(x4, y4, s=12, alpha=0.55, color="#d62728", marker="^", label=f"M4 ($r={np.corrcoef(x4, y4)[0,1]:.4f}$)")
        axes[2].plot([-lim, lim], [-lim, lim], "k--", lw=1.0, label="$y=x$")
        axes[2].set_title("(c) Inline FP32: 1-Step Emp. vs. 10-JVP")
        axes[2].set_xlabel(r"Empirical $I^{\rm val}_{v, b\leftarrow a}$")
        axes[2].set_ylabel(r"10-JVP $\langle\nabla E_{v,b}, \Delta\theta_a^{\rm precond}\rangle$")
        axes[2].grid(alpha=0.25)
        axes[2].legend(frameon=False)

    fig.tight_layout()
    p_out = out_dir / "fig_shift_a_exp2_audit.pdf"
    fig.savefig(p_out)
    plt.close(fig)
    return [str(p_out)]


def plot_extensions_a(ext_root: Path, out_dir: Path) -> list[str]:
    """Plot Appendix A+1 (3-seed NTK drift), A+2 (3-seed optimizer spread), A+3 (dim scaling), A+4 (C1 phase transition)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    a1_sum = _read_csv(ext_root / "a1_lazy_rich" / "a1_summary.csv")
    a2_sum = _read_csv(ext_root / "a2_optimizer_spectrum" / "a2_summary.csv")
    a3_sum = _read_csv(ext_root / "a3_dim_scaling" / "a3_summary.csv")
    a4_sum = _read_csv(ext_root / "a4_c1_curvature_snr" / "a4_summary.csv")
    if all(x is None for x in (a1_sum, a2_sum, a3_sum, a4_sum)):
        return []

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))

    # (a) A+1: 3-Seed Lazy-to-Rich NTK Drift vs 4th-Cumulant Nonlinear Risk
    ax = axes[0, 0]
    if a1_sum is not None:
        x_vals = a1_sum["ntk_drift_v1"].to_numpy(dtype=float)
        y_vals = a1_sum["nl_excess_risk_mean"].to_numpy(dtype=float)
        x_err = a1_sum["ntk_drift_v1_std"].to_numpy(dtype=float) if "ntk_drift_v1_std" in a1_sum.columns else None
        y_err = a1_sum["nl_excess_risk_mean_std"].to_numpy(dtype=float) if "nl_excess_risk_mean_std" in a1_sum.columns else None
        if x_err is not None and y_err is not None:
            ax.errorbar(x_vals, y_vals, xerr=x_err, yerr=y_err, fmt="none", ecolor="gray", elinewidth=0.9, capsize=2, zorder=1)
        sc = ax.scatter(x_vals, y_vals, s=65, c=a1_sum["cka_v32_lin"], cmap="viridis", edgecolor="k", zorder=2)
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=r"Tail CKA$(K_{v_{32}}, m^*_{\rm lin})$")
        for _, row in a1_sum.iterrows():
            lbl = str(row["config"]).replace("m3_", "").replace("std_", "").replace("rich_", "").replace("lazy_", "")
            xv, yv = float(row["ntk_drift_v1"]), float(row["nl_excess_risk_mean"])
            if lbl in ("m2b_W256", "alpha0.10_W256", "alpha0.25_W256", "alpha1.00_W256", "alpha4.00_W256", "alpha1.00_W64", "alpha1.00_W1024"):
                dx = -54 if xv > 0.65 * np.nanmax(x_vals) else 5
                ax.annotate(lbl.replace("_W256", ""), (xv, yv), textcoords="offset points", xytext=(dx, 4), fontsize=6.8)
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_title("(a) Ext A+1 (3-Seed, C2): NTK Drift vs. 4th-Cumulant Risk")
        ax.set_xlabel(r"Relative Mode-1 NTK Drift $\|K_{v_1}(\tau)-K_{v_1}(0)\|_F / \|K_{v_1}(0)\|_F$")
        ax.set_ylabel(r"Nonlinear Excess Risk $E_{\rm nl}$")
        ax.grid(alpha=0.25)

    # (b) A+2: 3-Seed Optimizer Geometry Spectrum Reshaping
    ax = axes[0, 1]
    if a2_sum is not None:
        valid = a2_sum.dropna(subset=["spread50_tail_over_top"]).copy()
        if len(valid) > 0:
            y_pos = np.arange(len(valid))
            colors = [
                "#7f7f7f" if ("gd" in str(r) or "sgd" in str(r)) else ("#d62728" if "edm2" in str(r) else ("#ff7f0e" if "adamw" in str(r) else "#1f77b4"))
                for r in valid["run"]
            ]
            xerr = valid["spread50_tail_over_top_std"].to_numpy(dtype=float) if "spread50_tail_over_top_std" in valid.columns else None
            ax.barh(y_pos, valid["spread50_tail_over_top"], xerr=xerr, color=colors, edgecolor="black", alpha=0.85, capsize=2)
            ax.axvline(1.0, color="black", ls="--", lw=0.9)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(valid["run"], fontsize=7.2)
            ax.set_xlabel(r"Relative Spectral Spread $\tau_{0.5}(\mathrm{band}_{33\text{-}64}) / \tau_{0.5}(\mathrm{band}_{1\text{-}4})$")
            ax.set_title("(b) Ext A+2 (3-Seed, C3): Optimizer Spectral Reshaping")
            ax.grid(axis="x", alpha=0.25)

    # (c) A+3: 3-Seed Cross-Dimension Scaling (d in {32, 64, 128})
    ax = axes[1, 0]
    if a3_sum is not None:
        ng = a3_sum[a3_sum["dist"] == "NonGauss-4thPair"].sort_values("dim")
        for mid, col, ls, lbl in [
            ("m1", "#7f7f7f", "--", "M1-GD (Top-4 Kurt. RMSE)"),
            ("m3", "#1f77b4", "-", "M3-Adam (Top-4 Kurt. RMSE)"),
        ]:
            sub = ng[ng["model_id"] == mid]
            if len(sub) > 0:
                ye = sub["kurt_rmse_top4_std"] if "kurt_rmse_top4_std" in sub.columns else None
                ax.errorbar(sub["dim"], sub["kurt_rmse_top4"], yerr=ye, marker="o", color=col, ls=ls, lw=1.8, capsize=3, label=lbl)
        sub_m3 = ng[ng["model_id"] == "m3"]
        if len(sub_m3) > 0:
            ye_t = sub_m3["kurt_rmse_tail_std"] if "kurt_rmse_tail_std" in sub_m3.columns else None
            ax.errorbar(sub_m3["dim"], sub_m3["kurt_rmse_tail"], yerr=ye_t, marker="^", color="#d62728", ls=":", lw=1.7, capsize=3, label="M3-Adam (Tail-Half Kurt. RMSE)")
        ax.set_xticks([32, 64, 128])
        ax.set_xlabel("Data Dimension $d$")
        ax.set_ylabel("Heun-ODE Std. Excess Kurtosis RMSE")
        ax.set_title(r"(c) Ext A+3 (3-Seed): 4th-Cumulant Spectral Bias Across $d$")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=7.2)

    # (d) A+4: Condition C1 Curvature-SNR Phase Transition
    ax = axes[1, 1]
    if a4_sum is not None:
        sub_eta = a4_sum[a4_sum["sweep_kind"] == "eta_sweep"].dropna(subset=["kappa_rms_dL", "corr_dL_emp_jvp"])
        palette = {"m1_gd": "#7f7f7f", "m1_adam": "#9467bd", "m2b_adam": "#8c564b", "m3_adam": "#1f77b4", "m4_adam": "#d62728"}
        for mtag, col in palette.items():
            s_m = sub_eta[sub_eta["model_tag"] == mtag]
            if len(s_m) > 0:
                ax.scatter(s_m["kappa_rms_dL"], s_m["corr_dL_emp_jvp"], s=28, alpha=0.78, color=col, edgecolor="none", label=mtag)
        ax.axvline(1.0, color="black", ls="--", lw=1.0, label=r"Breakdown $\kappa_{\rm rms}=1$")
        ax.axhline(0.0, color="gray", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel(r"Curvature Ratio $\kappa_{\rm rms} = \|\Delta L_{\rm emp} - \Delta L_{\rm JVP}\|_F / \|\Delta L_{\rm JVP}\|_F$")
        ax.set_ylabel(r"Corr$(\Delta L_{\rm emp},\, \Delta L_{\rm JVP})$")
        ax.set_title(r"(d) Ext A+4 (Condition C1): Curvature-SNR Phase Transition")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=6.8, ncol=2)

    fig.tight_layout()
    p_out = out_dir / "fig_shift_a_extensions.pdf"
    fig.savefig(p_out)
    plt.close(fig)
    return [str(p_out)]
