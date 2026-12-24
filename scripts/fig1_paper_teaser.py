"""Generate publication-grade 3-panel Figure 1 teaser for paper/main.tex directly from real archived CSVs.

Panels (native 5.5 in ICLR/NeurIPS text width, Okabe-Ito colorblind-safe palette, zero cartoon flowcharts):
  (a) Representation phase transition (64D NonGauss-4thPair, w=512, bin 1, 5 fresh seeds 201-205):
      Generalizing (N=5k) stays compressed while memorizing (N=256) dips to 78.6 bits at 0.5k,
      rebounds before tau_cand=1k (126.8), and surges to 287.1 bits at 16k.
  (b) Skip bottleneck controls 384D effective rank & pixel flags (CIFAR-10 N=1k, fresh seeds 201-203):
      Single-skip h1 cut (s201) fails, while zeroing both skips (h1+h2, Ours) collapses rank 3.7x onto DiT
      and cuts pixel flags 61%; offline tau_cand rollback cuts flags 26x.
  (c) Cross-architecture weighting inversion resolved (CIFAR-10 N=5k, 3 paired fresh seeds 201-203):
      Static Min-SNR-5 flips sign across U-Net vs. DiT-S/4, while Cosine-Annealed MSNR (Ours)
      achieves the lowest mean Heun-35 KID among all three schedules on both backbones.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
PAPER_FIGS = ROOT / "paper/figs"
OUT_FIGS = ROOT / "results/figs"

# Okabe-Ito colorblind-safe publication palette (matches bestpaper.mplstyle)
C_OURS = "#0072B2"      # Saturated blue: Ours / compression
C_BAD = "#D55E00"       # Vermilion: memorizing / static Min-SNR / vanilla U-Net
C_REF = "#009E73"       # Bluish green: DiT reference / generalizing
C_BASE = "#595959"      # Neutral charcoal: EDM baseline
C_FAIL = "#8C8C8C"      # Muted grey: failed single-skip gate
C_GRID = "#EAECEF"
C_INK = "#1A1A1A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "font.size": 6.8,
    "axes.titlesize": 7.1,
    "axes.labelsize": 6.7,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.8,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#333333",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": C_INK,
    "axes.labelcolor": C_INK,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})


def load_m2_points() -> dict[str, dict]:
    """Load exact per-seed CIFAR-10 N=1k mid-sigma 384D effective rank and pixel flag rates."""
    specs = {
        "unet_base": ("m2_unet_edm", "final_50k", [201, 202, 203]),
        "unet_noskip1": ("m2_unet_no_skip32", "final_50k", [201]),
        "unet_noskip12": ("m2_unet_no_skip32_16", "final_50k", [201, 202, 203]),
        "unet_roll": ("m2_unet_edm", "stop_tau_cand", [201, 202, 203]),
        "dit_ref": ("m2_dit_edm", "final_50k", [201, 202, 203]),
    }
    out = {}
    for key, (prefix, policy, seeds) in specs.items():
        ranks, flags = [], []
        for s in seeds:
            d = ROOT / "results/ext_cifar" / f"{prefix}_n1000_seed{s}"
            ev = pd.read_csv(d / "eval_metrics.csv")
            rg = pd.read_csv(d / "rep_geometry.csv")
            ev_row = ev[ev["policy"] == policy].iloc[0]
            # Mid-sigma 384D bottleneck/token representation
            rg_sub = rg[(rg["policy"] == policy) & (rg["regime"] == "mid")]
            if "bottleneck_384" in set(rg_sub["layer"]):
                rg_row = rg_sub[rg_sub["layer"] == "bottleneck_384"].iloc[0]
            else:
                rg_row = rg_sub.iloc[0]
            ranks.append(float(rg_row["eff_rank_val"]))
            flags.append(100.0 * float(ev_row["pixel_copy_rate"]))
        out[key] = {
            "ranks": np.array(ranks),
            "flags": np.array(flags),
            "r_mean": float(np.mean(ranks)),
            "r_sd": float(np.std(ranks, ddof=1)) if len(ranks) > 1 else 0.0,
            "f_mean": float(np.mean(flags)),
            "f_sd": float(np.std(flags, ddof=1)) if len(flags) > 1 else 0.0,
        }
    return out


def load_wcifar() -> dict[tuple[str, str], np.ndarray]:
    """Load exact per-seed CIFAR-10 N=5k Heun-35 KID across 3 paired seeds."""
    out = {}
    for arch in ["unet", "dit"]:
        for sched, slug in [("edm", "edm"), ("minsnr", "minsnr"), ("annealed", "annealed")]:
            vals = []
            for s in [201, 202, 203]:
                p = ROOT / "results/ext_cifar" / f"w_{arch}_{slug}_n5000_seed{s}" / "eval_metrics.csv"
                df = pd.read_csv(p)
                vals.append(float(df[df["policy"] == "final_50k"]["kid"].iloc[0]))
            out[(arch, sched)] = np.array(vals)
    return out


def build_fig1() -> None:
    fig, axes = plt.subplots(
        1, 3,
        figsize=(6.70, 2.32),
        gridspec_kw={"width_ratios": [1.06, 1.12, 0.96], "wspace": 0.38},
        dpi=300,
    )

    # =========================================================================
    # Panel (a): Real 5-seed coding-rate trajectory (Compression vs Rebound)
    # =========================================================================
    ax = axes[0]
    r2 = pd.read_csv(ROOT / "results/ext_solutions/r2_memorization_geometry.csv")
    sub = r2[(r2["dist"] == "NonGauss-4thPair") & (r2["width"] == 512) & (r2["regime"] == "low")]

    for n_val, col, lbl, lw, zo in [
        (5000, C_OURS, r"$N{=}5\mathrm{k}$ (gen.)", 1.55, 4),
        (256, C_BAD, r"$N{=}256$ (mem.)", 1.55, 5),
    ]:
        g = sub[sub["n"] == n_val].groupby("step")["R_eps_train"].agg(["mean", "std"]).reset_index()
        x = g["step"].to_numpy() / 1000.0
        y = g["mean"].to_numpy()
        sd = g["std"].to_numpy()
        ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.14, lw=0, zorder=zo - 1)
        ax.plot(x, y, color=col, lw=lw, zorder=zo, label=lbl)

    # Subtle shaded de-compression zone past tau_cand = 1k
    ax.axvspan(1.0, 30.8, color=C_BAD, alpha=0.04, lw=0, zorder=0)
    ax.axvline(1.0, color="#444444", ls="--", lw=0.75, zorder=3)
    ax.text(2.1, 314, r"$\tau_{\mathrm{cand}}{=}1\mathrm{k}$", fontsize=5.7, color="#333333", va="top")

    # Key measured anchor dots on N=256: 0.5k minimum (78.6) & 16k peak (287.1)
    ax.scatter([0.5, 16.0], [78.6, 287.1], s=13, color=C_BAD, edgecolors="white", linewidths=0.5, zorder=6)
    ax.annotate("78.6 (0.5k)", xy=(0.5, 78.6), xytext=(6.2, 50),
                fontsize=5.6, color=C_BAD, va="center",
                arrowprops=dict(arrowstyle="-", color=C_BAD, lw=0.6, shrinkA=1, shrinkB=2))
    ax.text(21.2, 297, "287 bits (16k)", fontsize=5.6, color=C_BAD, ha="center", va="bottom", fontweight="bold")

    # Direct clean end labels
    ax.text(29.8, 254, r"$N{=}256$ (48% flags)", fontsize=5.8, color=C_BAD, ha="right", fontweight="bold")
    ax.text(29.8, 129, r"$N{=}5\mathrm{k}$ (0.7% flags)", fontsize=5.8, color=C_OURS, ha="right", fontweight="bold")

    ax.set_xlim(-1.0, 31.0)
    ax.set_ylim(25, 328)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([50, 150, 250])
    ax.set_xlabel(r"Updates $\tau$ ($\times 10^3$)", labelpad=2.5)
    ax.set_ylabel(r"Low-$\sigma$ coding rate $R_{0.5}$ (bits)", labelpad=2.5)
    ax.set_title("(a) Coding-rate transition (64D)", loc="left", pad=6, fontweight="bold")
    ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)

    # =========================================================================
    # Panel (b): Skip Bottleneck -> 384D Effective Rank vs Pixel Flags (CIFAR 1k)
    # =========================================================================
    ax = axes[1]
    m2 = load_m2_points()

    # Nominal 1% false-positive floor line
    ax.axhline(1.0, color="#9CA3AF", ls=":", lw=0.75, zorder=1)
    ax.text(129, 1.55, "1% nom. FPR", fontsize=5.2, color="#6B7280", ha="right", va="bottom")

    # Plot individual seeds faintly for 3-seed arms
    for key, col, mk in [
        ("unet_base", C_BAD, "s"),
        ("unet_noskip12", C_OURS, "o"),
        ("unet_roll", C_OURS, "^"),
        ("dit_ref", C_REF, "D"),
    ]:
        d = m2[key]
        ax.scatter(d["ranks"], d["flags"], s=9, color=col, marker=mk, alpha=0.28, edgecolors="none", zorder=2)

    # Plot 3-seed means ± SD and s201 single-skip gate
    def _pt(key, col, mk, ms, fill=True, zo=5):
        d = m2[key]
        if d["r_sd"] > 0 or d["f_sd"] > 0:
            ax.errorbar(
                d["r_mean"], d["f_mean"], xerr=d["r_sd"], yerr=d["f_sd"],
                fmt="none", ecolor=col, elinewidth=0.75, capsize=1.6, capthick=0.6, zorder=zo - 1,
            )
        ax.scatter(
            [d["r_mean"]], [d["f_mean"]],
            s=ms, marker=mk,
            facecolors=col if fill else "white",
            edgecolors=col if not fill else "white",
            linewidths=0.9 if not fill else 0.5,
            zorder=zo,
        )

    _pt("unet_base", C_BAD, "s", 26, fill=True, zo=5)
    _pt("unet_noskip1", C_FAIL, "d", 22, fill=False, zo=4)
    _pt("unet_noskip12", C_OURS, "o", 30, fill=True, zo=6)
    _pt("unet_roll", C_OURS, "^", 28, fill=True, zo=6)
    _pt("dit_ref", C_REF, "D", 25, fill=True, zo=6)

    # Clean causal arrow from U-Net 50k -> U-Net no-skip32+16 (Ours)
    arr = FancyArrowPatch(
        (m2["unet_base"]["r_mean"] - 5.5, m2["unet_base"]["f_mean"] - 1.2),
        (m2["unet_noskip12"]["r_mean"] + 5.0, m2["unet_noskip12"]["f_mean"] + 0.9),
        connectionstyle="arc3,rad=0.16",
        arrowstyle="-|>,head_length=3.8,head_width=2.2",
        color=C_OURS, lw=1.1, zorder=4,
    )
    ax.add_patch(arr)
    ax.text(84.0, 9.6, r"$-3.7\times$ rank" + "\n" + r"$-61\%$ flags",
            fontsize=5.6, color=C_OURS, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=5)

    # Direct clean point labels (zero overlaps)
    ax.text(124.5, 13.7, "U-Net 50k", fontsize=5.7, color=C_BAD, ha="right", fontweight="bold")
    ax.text(102.0, 19.7, "cut h1 (s201)", fontsize=5.4, color=C_FAIL, ha="right", va="center")
    ax.text(16.5, 11.4, "Zero h1+h2\n(Ours)", fontsize=5.7, color=C_OURS, ha="left", va="bottom", fontweight="bold")
    ax.annotate("", xy=(30.5, 7.8), xytext=(28.5, 11.1),
                arrowprops=dict(arrowstyle="-", color=C_OURS, lw=0.55))
    ax.text(46.5, 2.55, r"$\tau_{\mathrm{cand}}$ rollback", fontsize=5.5, color=C_OURS, ha="left", va="bottom")
    ax.text(28.0, 2.75, "DiT", fontsize=5.7, color=C_REF, ha="center", va="bottom", fontweight="bold")

    ax.set_xlim(13, 131)
    ax.set_ylim(-0.8, 22.8)
    ax.set_xticks([25, 50, 75, 100, 125])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel(r"Mid-$\sigma$ 384D effective rank $r_{\mathrm{eff}}$", labelpad=2.5)
    ax.set_ylabel("Pixel flag rate (%)", labelpad=2.5)
    ax.set_title("(b) Skip bottleneck (CIFAR 1k)", loc="left", pad=6, fontweight="bold")
    ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)

    # =========================================================================
    # Panel (c): Cross-Architecture Weighting Reversal Resolved (CIFAR 5k)
    # =========================================================================
    ax = axes[2]
    wc = load_wcifar()
    xs = np.array([0.0, 1.0])

    sched_meta = [
        ("edm", "EDM (Base.)", C_BASE, "s", "--", 1.15, -0.05, 3),
        ("minsnr", "Min-SNR-5", C_BAD, "D", "-", 1.35, 0.0, 4),
        ("annealed", "Annealed (Ours)", C_OURS, "o", "-", 1.80, +0.05, 6),
    ]
    for sk, lbl, col, mk, ls, lw, dx, zo in sched_meta:
        u_vals = wc[("unet", sk)]
        d_vals = wc[("dit", sk)]
        ym = np.array([u_vals.mean(), d_vals.mean()])
        ys = np.array([u_vals.std(ddof=1), d_vals.std(ddof=1)])
        xp = xs + dx
        # Faint individual seeds
        ax.scatter(np.full(3, xp[0]), u_vals, s=7, color=col, marker=mk, alpha=0.25, edgecolors="none", zorder=2)
        ax.scatter(np.full(3, xp[1]), d_vals, s=7, color=col, marker=mk, alpha=0.25, edgecolors="none", zorder=2)
        # Slope line + errorbars + mean markers
        ax.plot(xp, ym, color=col, ls=ls, lw=lw, zorder=zo)
        ax.errorbar(xp, ym, yerr=ys, fmt="none", ecolor=col, elinewidth=0.75, capsize=1.6, capthick=0.6, zorder=zo)
        ax.scatter(
            xp, ym, s=26 if sk == "annealed" else 18, marker=mk,
            color=col, edgecolors="white", linewidths=0.45, zorder=zo + 1, label=lbl,
        )

    # Concise direct annotations with generous clearance from legend
    ax.text(-0.02, 0.0592, "0.0531", fontsize=5.6, color=C_BAD, ha="center", va="bottom", fontweight="bold")
    ax.text(1.01, 0.0518, "0.0459", fontsize=5.4, color=C_BASE, ha="center", va="bottom")
    ax.text(0.06, 0.0328, "0.0381", fontsize=5.6, color=C_OURS, ha="center", va="top", fontweight="bold")
    ax.text(1.05, 0.0285, "0.0327", fontsize=5.6, color=C_OURS, ha="center", va="top", fontweight="bold")

    ax.set_xlim(-0.32, 1.38)
    ax.set_ylim(0.0245, 0.0710)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["U-Net\n(11.6M)", "DiT-S/4\n(25.0M)"])
    ax.set_yticks([0.03, 0.04, 0.05, 0.06])
    ax.set_ylabel(r"Heun-35 KID ($\downarrow$)", labelpad=2.5)
    ax.set_title("(c) Weighting inversion (CIFAR 5k)", loc="left", pad=6, fontweight="bold")
    ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.04, 1.02),
        handlelength=1.1,
        handletextpad=0.32,
        labelspacing=0.22,
        borderpad=0.1,
    )

    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    pdf_out = PAPER_FIGS / "fig1_teaser.pdf"
    png_out = OUT_FIGS / "fig1_teaser.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig(png_out, bbox_inches="tight", pad_inches=0.02, dpi=300)
    shutil.copyfile(pdf_out, OUT_FIGS / "fig1_teaser.pdf")
    plt.close(fig)
    print(f"Saved {pdf_out} and {png_out}")


if __name__ == "__main__":
    build_fig1()
