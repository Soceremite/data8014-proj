"""Build publication-quality DATA 8014 extension figures from fresh-seed Phase 1 & Phase 2 outputs."""
from __future__ import annotations

from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results/ext_solutions"
CIFAR = ROOT / "results/ext_cifar"

TEAL, ORANGE, NAVY, SLATE, PURPLE = "#007D76", "#C4561A", "#192D46", "#7A8B99", "#6B4C9A"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.2, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9DADBA", "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def finish(fig, name: str) -> Path:
    dest = ROOT / "results/figs"
    dest.mkdir(parents=True, exist_ok=True)
    (ROOT / "paper/figs").mkdir(parents=True, exist_ok=True)
    path = dest / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05, metadata={"CreationDate": None})
    fig.savefig(dest / f"{name}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
    shutil.copyfile(path, ROOT / "paper/figs" / path.name)
    plt.close(fig)
    return path


def fig_rep_geometry() -> None:
    """Figure 5: DATA 8014 Representation Geometry (MCR^2 inverted-U, Low-rank compression, Edge of Memorization)."""
    r1 = pd.read_csv(EXT / "r1_rep_geometry_bins.csv")
    r2 = pd.read_csv(EXT / "r2_memorization_geometry.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.45), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, wspace=0.12)

    styles = {
        "m4_decoupled": (NAVY, "-", "M4 split", 1.7),
        "m3_shared": (TEAL, "-", "M3 shared", 1.8),
        "m2b_frozen": (ORANGE, "--", "M2b frozen", 1.5),
        "raw_input": (SLATE, ":", "Raw input", 1.4),
    }

    # Panel A: GMM-Cross spontaneous mid-sigma MCR^2 Delta R_0.5
    ax = axes[0]
    gmm = r1[(r1.dist == "GMM-Cross") & ((r1.step == 30000) | (r1.model == "raw_input"))]
    for m_key, (col, ls, lbl, lw) in styles.items():
        sub = gmm[gmm.model == m_key].groupby("bin")["Delta_R_05"].agg(["mean", "std"]).reset_index()
        ax.plot(sub["bin"], sub["mean"], color=col, ls=ls, lw=lw, label=lbl)
        if m_key != "raw_input":
            ax.fill_between(sub["bin"], sub["mean"] - sub["std"], sub["mean"] + sub["std"],
                            color=col, alpha=0.13, lw=0)
    ax.axvspan(2.6, 5.4, color="#E7F3F1", alpha=0.65, zorder=0)
    ax.text(4.0, 2.5, r"Mid-$\sigma$ peak", ha="center", va="bottom", fontsize=6.5, color=TEAL, fontweight="bold")
    ax.set(xlim=(0, 9), ylim=(0, 78), xticks=[0, 2, 4, 6, 8],
           xlabel=r"Noise bin $b$ (low $\rightarrow$ high $\sigma$)",
           ylabel=r"MCR$^2$ $\Delta R_{0.5}$ (bits)",
           title=r"A. GMM-Cross MCR$^2$")
    ax.grid(axis="y", color="#DCE3E6", lw=0.5)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", handlelength=1.5, labelspacing=0.22)

    # Panel B: Gauss-LowRank (r=8) high-noise effective rank compression
    ax = axes[1]
    lr = r1[(r1.dist == "Gauss-LowRank") & ((r1.step == 30000) | (r1.model == "raw_input"))]
    for m_key, (col, ls, lbl, lw) in styles.items():
        sub = lr[lr.model == m_key].groupby("bin")["eff_rank"].agg(["mean", "std"]).reset_index()
        ax.plot(sub["bin"], sub["mean"], color=col, ls=ls, lw=lw, label=lbl)
        if m_key != "raw_input":
            ax.fill_between(sub["bin"], sub["mean"] - sub["std"], sub["mean"] + sub["std"],
                            color=col, alpha=0.13, lw=0)
    ax.annotate("M2b: 46% sig.", xy=(8.0, 78.2), xytext=(5.2, 87.5),
                fontsize=6.4, color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.7))
    ax.annotate("M3/M4: 97% sig.", xy=(7.8, 19.8), xytext=(4.4, 5.0),
                fontsize=6.4, color=TEAL, arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax.set(xlim=(0, 9), ylim=(0, 96), xticks=[0, 2, 4, 6, 8],
           xlabel=r"Noise bin $b$ (low $\rightarrow$ high $\sigma$)",
           ylabel=r"Effective rank $r_{\mathrm{eff}}(Z_\sigma)$",
           title=r"B. Low-rank ($r=8$) rank")
    ax.grid(axis="y", color="#DCE3E6", lw=0.5)

    # Panel C: Edge of Memorization — coding rate explosion & Voronoi Jacobian collapse
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(SLATE)
    for (n_val, col, lbl) in [(256, ORANGE, r"$N=256$ (48% copy)"), (5000, TEAL, r"$N=5\mathrm{k}$ (0.7% copy)")]:
        sub = r2[(r2.dist == "NonGauss-4thPair") & (r2.n == n_val) & (r2.width == 512) & (r2.regime == "low")]
        g_r = sub.groupby("step")["R_eps_train"].agg(["mean", "std"]).reset_index()
        g_j = sub.groupby("step")["jac_rms_train"].agg(["mean", "std"]).reset_index()
        xk = g_r["step"] / 1000.0
        ax.plot(xk, g_r["mean"], color=col, lw=1.8, label=lbl)
        ax.fill_between(xk, g_r["mean"] - g_r["std"], g_r["mean"] + g_r["std"], color=col, alpha=0.14, lw=0)
        ax2.plot(xk, g_j["mean"], color=col, lw=1.3, ls="--")
    ax.axvline(1.0, color=NAVY, ls=":", lw=1.0)
    ax.text(2.2, 232, r"$\tau_{\mathrm{cand}}\!=\!1\mathrm{k}$", fontsize=6.4, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set(xlim=(0, 30), ylim=(40, 318), xticks=[0, 10, 20, 30],
           xlabel=r"Training updates $\tau$ ($\times 10^3$)",
           ylabel=r"Train $R_{0.5}$ bits (solid)",
           title=r"C. Edge of memorization")
    ax2.set_ylabel(r"Jacobian RMS (dashed)", fontsize=7.4, color=SLATE)
    ax2.set_ylim(0.45, 1.05)
    ax2.tick_params(axis="y", colors=SLATE, labelsize=7.0)
    ax.grid(axis="y", color="#DCE3E6", lw=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
              fontsize=6.3, loc="center right", bbox_to_anchor=(0.99, 0.57), handlelength=1.4)

    for a in axes:
        a.title.set_fontsize(7.9)
        a.tick_params(labelsize=7.2)

    out = finish(fig, "rep_geometry")
    print(f"Saved {out}")


def fig_solutions_synthetic() -> None:
    """Supplementary / Main Figure 6: Fresh-seed synthetic solutions (Weighting, Early Stopping, Shadow Rollout)."""
    sw = pd.read_csv(EXT / "sw_per_seed.csv")
    sm = pd.read_csv(EXT / "sm_per_seed.csv")
    sp = pd.read_csv(EXT / "sp_per_seed.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.40), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, wspace=0.12)

    # Panel A: NonGauss S-W R_test vs Leading-mode acquisition time
    ax = axes[0]
    sub = sw[sw.dist == "NonGauss-4thPair"]
    order = [
        ("m3_edm", "M3 EDM", SLATE, "o"),
        ("m3_min_snr_5", "Min-SNR-5", ORANGE, "s"),
        ("m3_floored_msnr", "Floored MSNR", PURPLE, "^"),
        ("m3_annealed_msnr", "Annealed MSNR", TEAL, "D"),
        ("m3_split_head", "M3 SplitHead", "#2E6F9E", "v"),
        ("m4_edm", "M4 (3x params)", NAVY, "P"),
    ]
    for arm, lbl, col, mk in order:
        r = sub[sub.arm == arm]
        x, y = r["tau50_band_1_4"].mean(), r["R_test"].mean() * 1000
        ye = r["R_test"].std() * 1000
        ax.errorbar(x, y, yerr=ye, fmt=mk, color=col, ms=5.2, lw=1.1, capsize=2, label=lbl)
    ax.set(xlim=(0, 68), ylim=(14.0, 17.5),
           xlabel=r"Leading $\tau_{50}$ (updates, $\downarrow$)",
           ylabel=r"$R_{\mathrm{test}} \times 10^3$ ($\downarrow$)",
           title="A. Weighting & split-head")
    ax.grid(color="#DCE3E6", lw=0.5)
    ax.legend(frameon=False, fontsize=6.1, loc="upper right", ncol=1, handletextpad=0.3, labelspacing=0.2)

    # Panel B: S-M Anti-memorization early stopping copy rate across copying cells + control
    ax = axes[1]
    cells = [
        ("Gauss-Spec", 256, 256, "G\n256"),
        ("Gauss-Spec", 512, 256, "G\n512"),
        ("NonGauss-4thPair", 256, 512, "NG\n256"),
        ("NonGauss-4thPair", 512, 256, "NG\n512"),
        ("NonGauss-4thPair", 1000, 512, "NG\n1k"),
        ("NonGauss-4thPair", 5000, 512, "NG 5k\n(ctrl)"),
    ]
    xs = np.arange(len(cells))
    for off, pol, col, lbl in [
        (-0.25, "final_30k", ORANGE, "30k unstopped"),
        (0.0, "stop_tau_cand", TEAL, r"Stop $\tau_{\mathrm{cand}}$"),
        (0.25, "stop_val_min_causal", NAVY, r"Stop val-min"),
    ]:
        vals = []
        for d, n, w, _ in cells:
            vals.append(100.0 * sm[(sm.dist == d) & (sm.n == n) & (sm.width == w) & (sm.policy == pol)]["copy_rate"].mean())
        ax.bar(xs + off, vals, width=0.24, color=col, label=lbl)
    ax.axhline(1.0, color=SLATE, ls="--", lw=0.8)
    ax.set(xticks=xs, xticklabels=[c[3] for c in cells], ylim=(0, 54),
           ylabel="Heun-30 copy rate (%)",
           title="B. Causal early stopping")
    ax.grid(axis="y", color="#DCE3E6", lw=0.5)
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")

    # Panel C: S-P Forecasting RMSE vs zero_pred across cohorts (only shadow_K50_cal beats zero!)
    ax = axes[2]
    cohs = [("exp3", "1a", "Exp 3\npath"), ("exp3", "1b", "Exp 3\nfork"), ("exp4", "1a", "Exp 4\npath")]
    xc = np.arange(len(cohs))
    for off, pred_k, col, lbl in [
        (-0.27, "baseline3", SLATE, "Local 3/3b"),
        (-0.09, "jvp_causal_cal", ORANGE, "Cal. JVP"),
        (0.09, "zero_pred", "#9DADBA", "Zero pred"),
        (0.27, "shadow_K50_cal", TEAL, "K=50 shadow"),
    ]:
        means, sds = [], []
        for c, t, _ in cohs:
            pk = "baseline3b" if (pred_k == "baseline3" and t == "1b") else pred_k
            r = sp[(sp.cohort == c) & (sp.task == t) & (sp.predictor == pk)]["rmse"]
            means.append(r.mean())
            sds.append(r.std())
        ax.bar(xc + off, means, yerr=sds, width=0.17, color=col, capsize=1.5, error_kw={"lw": 0.7}, label=lbl)
    ax.set(xticks=xc, xticklabels=[c[2] for c in cohs], ylim=(0, 3.45),
           ylabel=r"2k-step log RMSE ($\downarrow$)",
           title="C. Curvature-aware rollout")
    ax.grid(axis="y", color="#DCE3E6", lw=0.5)
    ax.legend(frameon=False, fontsize=6.0, loc="upper right", ncol=2, columnspacing=0.6, handlelength=1.1)

    for a in axes:
        a.title.set_fontsize(7.9)
        a.tick_params(labelsize=6.8)

    out = finish(fig, "solutions_synthetic")
    print(f"Saved {out}")


def fig_cifar_solutions() -> None:
    """Figure 6: Fresh-seed (201-203) CIFAR-10 causal bottleneck + representation rank (M2) & annealed weighting (W-CIFAR)."""
    import glob

    ev_files = sorted(glob.glob(str(CIFAR / "*/eval_metrics.csv")))
    rp_files = sorted(glob.glob(str(CIFAR / "*/rep_geometry.csv")))
    if not ev_files or not rp_files:
        print("Skipping cifar_solutions: no CIFAR eval CSVs yet.")
        return
    ev = pd.concat([pd.read_csv(f) for f in ev_files], ignore_index=True)
    rp = pd.concat([pd.read_csv(f) for f in rp_files], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.50), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14, wspace=0.18)

    # Panel A: M2 (N=1,000) Pixel Copy % vs Mid-sigma 384D Effective Rank across 3 fresh seeds
    ax = axes[0]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(NAVY)

    m2_specs = [
        ("m2_unet_edm", "final_50k", "U-Net\n50k"),
        ("m2_unet_no_skip32_16", "final_50k", "U-Net\nno-skip"),
        ("m2_unet_edm", "stop_tau_cand", "U-Net\nstop τ"),
        ("m2_dit_edm", "final_50k", "DiT-S/4\n50k"),
    ]
    xs = np.arange(len(m2_specs))
    pix_m, pix_s, rk_m, rk_s, kids = [], [], [], [], []
    for arm, pol, _ in m2_specs:
        e_sub = ev[(ev.arm == arm) & (ev.policy == pol)]
        pix_m.append(100.0 * e_sub["pixel_copy_rate"].mean())
        pix_s.append(100.0 * e_sub["pixel_copy_rate"].std() if len(e_sub) > 1 else 0.0)
        kids.append(e_sub["kid"].mean())
        layer = "tokens_384" if arm == "m2_dit_edm" else "bottleneck_384"
        r_sub = rp[(rp.arm == arm) & (rp.policy == pol) & (rp.layer == layer) & (rp.regime == "mid")]
        rk_m.append(r_sub["eff_rank_train"].mean())
        rk_s.append(r_sub["eff_rank_train"].std() if len(r_sub) > 1 else 0.0)

    bars = ax.bar(xs - 0.16, pix_m, yerr=pix_s, width=0.32, color=ORANGE, capsize=2,
                  error_kw={"lw": 0.8}, label="Pixel copy % (left)")
    ax2.bar(xs + 0.16, rk_m, yerr=rk_s, width=0.32, color=TEAL, alpha=0.88, capsize=2,
            error_kw={"lw": 0.8}, label=r"Mid-$\sigma$ $r_{\mathrm{eff}}$ (right)")
    for i, (pm, rm) in enumerate(zip(pix_m, rk_m)):
        ax.text(xs[i] - 0.16, pm + pix_s[i] + 0.6, f"{pm:.1f}%", ha="center", va="bottom", fontsize=6.2, color=ORANGE, fontweight="bold")
        ax2.text(xs[i] + 0.16, rm + rk_s[i] + 3.0, f"{rm:.0f}", ha="center", va="bottom", fontsize=6.2, color=TEAL, fontweight="bold")
    ax.axhline(1.0, color=SLATE, ls="--", lw=0.7)
    ax.set(xticks=xs, xticklabels=[s[2] for s in m2_specs], ylim=(0, 23.5),
           ylabel="Pixel copy rate (%)", title=r"A. CIFAR-10 $N{=}1\mathrm{k}$: copy vs. rank")
    ax2.set_ylabel(r"Mid-$\sigma$ effective rank $r_{\mathrm{eff}}$", fontsize=7.6, color=TEAL)
    ax2.set_ylim(0, 145)
    ax2.tick_params(axis="y", colors=TEAL, labelsize=7.2)
    ax.grid(axis="y", color="#DCE3E6", lw=0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.4, loc="upper right")

    # Panel B: W-CIFAR (N=5,000) Cross-Architecture Weighting KID (lower better)
    ax = axes[1]
    w_ev = ev[ev.arm.str.startswith("w_")]
    archs = [("unet", "U-Net (11.6M)"), ("dit", "DiT-S/4 (25.0M)")]
    xa = np.arange(len(archs))
    for off, sched, col, lbl in [
        (-0.25, "edm", SLATE, "EDM"),
        (0.0, "minsnr", ORANGE, "Min-SNR-5"),
        (0.25, "annealed", TEAL, "Annealed MSNR"),
    ]:
        km, ks, covs = [], [], []
        for ak, _ in archs:
            sub = w_ev[w_ev.arm == f"w_{ak}_{sched}"]
            km.append(sub["kid"].mean())
            ks.append(sub["kid"].std() if len(sub) > 1 else 0.0)
            covs.append(100.0 * sub["coverage_k5"].mean())
        ax.bar(xa + off, km, yerr=ks, width=0.23, color=col, capsize=2, error_kw={"lw": 0.8}, label=lbl)
        for i in range(len(archs)):
            if np.isfinite(km[i]):
                ax.text(xa[i] + off, km[i] + ks[i] + 0.0018, f"{km[i]:.3f}\n({covs[i]:.0f}%)",
                        ha="center", va="bottom", fontsize=5.8, color=col, fontweight="bold", linespacing=0.95)
    ax.set(xticks=xa, xticklabels=[a[1] for a in archs], ylim=(0, 0.080),
           ylabel=r"Heun-35 KID ($\downarrow$; Cov% above)",
           title=r"B. CIFAR-10 $N{=}5\mathrm{k}$: annealed weighting")
    ax.grid(axis="y", color="#DCE3E6", lw=0.5)
    ax.legend(frameon=False, fontsize=6.3, loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.2)

    for a in axes:
        a.title.set_fontsize(8.0)
        a.tick_params(labelsize=7.2)

    out = finish(fig, "cifar_solutions")
    print(f"Saved {out}")


if __name__ == "__main__":
    fig_rep_geometry()
    fig_solutions_synthetic()
    fig_cifar_solutions()
