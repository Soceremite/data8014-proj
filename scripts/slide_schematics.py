"""Generate Slide-2 architecture schematic & Slide-11 unified DATA 8014 mechanism diagram (PDF + 300 DPI PNG)."""
from __future__ import annotations

from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_FIGS = ROOT / "results/figs"
PAPER_FIGS = ROOT / "paper/figs"

NAVY = "#192D46"
TEAL = "#007D76"
TEAL_BG = "#E6F4F2"
ORANGE = "#C4561A"
ORANGE_BG = "#FDF0E8"
SLATE = "#64748B"
SLATE_BG = "#F1F5F9"
PURPLE = "#6B4C9A"
PURPLE_BG = "#F3EFFA"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "text.color": NAVY,
})


def _box(ax, x, y, w, h, title, sub="", fc=WHITE, ec=NAVY, lw=1.2, title_c=NAVY, fs=7.5, sub_fs=6.2, title_y=0.72, sub_y=0.32, pad=0.008):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.018",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + h * sub_y, sub, ha="center", va="center",
                fontsize=sub_fs, color=SLATE if title_c == NAVY else title_c, linespacing=1.28, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=title_c, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.2, ls="-", rad=0.0, label="", lx=None, ly=None, lfs=6.2):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=4.5,head_width=2.8",
                          color=color, linewidth=lw, linestyle=ls, zorder=4)
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=lfs, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=5)


def make_arch_overview() -> None:
    """Slide 2 schematic: Synthetic ladder (left) vs CIFAR-10 U-Net skips vs DiT-S/4 global token bottleneck (right)."""
    fig, ax = plt.subplots(figsize=(10.6, 3.7), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Left panel container: 64D Synthetic Model Ladder
    ax.add_patch(FancyBboxPatch((0.01, 0.04), 0.355, 0.91, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0, zorder=1))
    ax.text(0.025, 0.905, "A. 64D Synthetic Ladder (EDM, 30k steps)", fontsize=7.9, fontweight="bold", color=NAVY)
    _box(ax, 0.03, 0.72, 0.315, 0.125, "M1 / M2a / M2b  (Fixed / Lazy)",
         "Linear RBF (41.6k) | Hermite | Frozen MLP", fc=SLATE_BG, ec=SLATE, fs=7.3, title_y=0.68, sub_y=0.28)
    _box(ax, 0.03, 0.51, 0.315, 0.125, "M3 Shared MLP  (381.2k)",
         "4-layer ResMLP shared across all 10 sigma bins", fc=ORANGE_BG, ec=ORANGE, title_c=ORANGE, fs=7.3, title_y=0.68, sub_y=0.28)
    _box(ax, 0.03, 0.30, 0.315, 0.125, "M3SplitHead  (414.1k, +8.6%)",
         "Shared trunk + 3 noise-routed linear heads", fc=PURPLE_BG, ec=PURPLE, title_c=PURPLE, fs=7.3, title_y=0.68, sub_y=0.28)
    _box(ax, 0.03, 0.09, 0.315, 0.125, "M4 Decoupled Towers  (1.14M, +200%)",
         "3 disjoint towers: bins {0-2}, {3-6}, {7-9}", fc=TEAL_BG, ec=TEAL, title_c=TEAL, fs=7.3, title_y=0.68, sub_y=0.28)
    _arrow(ax, 0.187, 0.712, 0.187, 0.643, color=SLATE, lw=1.0)
    _arrow(ax, 0.187, 0.502, 0.187, 0.433, color=SLATE, lw=1.0)
    _arrow(ax, 0.187, 0.292, 0.187, 0.223, color=SLATE, lw=1.0)

    # Right panel container: CIFAR-10 FLOPs-Matched Backbones
    ax.add_patch(FancyBboxPatch((0.39, 0.04), 0.60, 0.91, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0, zorder=1))
    ax.text(0.405, 0.905, "B. CIFAR-10 FLOPs-Matched Backbones (32x32, 50k steps, BF16)", fontsize=7.9, fontweight="bold", color=NAVY)

    # Top sub-block: UNet32 with red skip bypasses
    ax.text(0.405, 0.84, "M5a: UNet32 (11.61M, 1.51 GMACs) — Multi-scale spatial skips bypass 8x8 bottleneck",
            fontsize=6.8, fontweight="bold", color=ORANGE)
    _box(ax, 0.408, 0.59, 0.095, 0.12, "Enc 32x32", "d1 (96 ch)", fc=WHITE, ec=NAVY, fs=6.8, sub_fs=5.9, title_y=0.67, sub_y=0.28)
    _box(ax, 0.528, 0.53, 0.095, 0.12, "Enc 16x16", "d2 (192 ch)", fc=WHITE, ec=NAVY, fs=6.8, sub_fs=5.9, title_y=0.67, sub_y=0.28)
    _box(ax, 0.65, 0.465, 0.105, 0.13, "8x8 Attn", "hm (384D)", fc=TEAL_BG, ec=TEAL, title_c=TEAL, fs=7.0, sub_fs=5.9, title_y=0.67, sub_y=0.28)
    _box(ax, 0.78, 0.53, 0.082, 0.12, "Dec 16", "u2", fc=WHITE, ec=NAVY, fs=6.8, sub_fs=5.9, title_y=0.67, sub_y=0.28)
    _box(ax, 0.885, 0.59, 0.088, 0.12, "Dec 32", "u1->out", fc=WHITE, ec=NAVY, fs=6.8, sub_fs=5.9, title_y=0.67, sub_y=0.28)
    _arrow(ax, 0.511, 0.635, 0.524, 0.60, color=NAVY, lw=1.0)
    _arrow(ax, 0.631, 0.57, 0.645, 0.535, color=NAVY, lw=1.0)
    _arrow(ax, 0.763, 0.535, 0.776, 0.57, color=NAVY, lw=1.0)
    _arrow(ax, 0.87, 0.60, 0.881, 0.635, color=NAVY, lw=1.0)
    # Clean non-overlapping skip bypass arcs
    _arrow(ax, 0.455, 0.72, 0.928, 0.72, color=ORANGE, lw=1.5, ls="--", rad=-0.09,
           label="h1 skip (32x32) — zeroed in no_skip32 / no_skip32_16", lx=0.692, ly=0.775, lfs=5.9)
    _arrow(ax, 0.575, 0.66, 0.821, 0.66, color=ORANGE, lw=1.4, ls="--", rad=-0.07,
           label="h2 skip (16x16) — zeroed in no_skip32_16", lx=0.698, ly=0.698, lfs=5.9)

    ax.plot([0.405, 0.975], [0.425, 0.425], color="#CBD5E1", lw=0.8, ls=":")

    # Bottom sub-block: DiT-S/4 patchified global token attention
    ax.text(0.405, 0.365, "M5b: DiT-S/4 (25.04M, 1.40 GMACs) — Patchified 8x8 token bottleneck, zero spatial skips",
            fontsize=6.8, fontweight="bold", color=TEAL)
    _box(ax, 0.408, 0.11, 0.125, 0.195, "4x4 Patchify", "32x32 -> 64 tok\n(8x8 grid, 384D)", fc=TEAL_BG, ec=TEAL, title_c=TEAL, fs=7.0, sub_fs=5.9, title_y=0.73, sub_y=0.32)
    _box(ax, 0.56, 0.11, 0.258, 0.195, "12x AdaLN Global Self-Attn", "6 heads, 384D subspace compression\n(CRATE-like token geometry; r_eff = 28)", fc=TEAL_BG, ec=TEAL, title_c=TEAL, fs=7.0, sub_fs=5.9, title_y=0.73, sub_y=0.32)
    _box(ax, 0.845, 0.11, 0.128, 0.195, "Unpatch", "64 tok -> 32x32\n(no pixel skips)", fc=WHITE, ec=TEAL, title_c=NAVY, fs=7.0, sub_fs=5.9, title_y=0.73, sub_y=0.32)
    _arrow(ax, 0.541, 0.207, 0.556, 0.207, color=TEAL, lw=1.4)
    _arrow(ax, 0.826, 0.207, 0.841, 0.207, color=TEAL, lw=1.4)

    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGS / "arch_overview.pdf", bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    fig.savefig(OUT_FIGS / "arch_overview.png", bbox_inches="tight", pad_inches=0.04, dpi=300)
    shutil.copyfile(OUT_FIGS / "arch_overview.pdf", PAPER_FIGS / "arch_overview.pdf")
    plt.close(fig)
    print("Saved arch_overview.{pdf,png}")


def make_unified_mechanism() -> None:
    """Slide 11 schematic: Minimalist Swiss 2-ink DATA 8014 Compression vs De-Compression & 4-Lever Map."""
    fig, ax = plt.subplots(figsize=(11.4, 4.15), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    INK = "#111827"
    TEAL2 = "#0F6270"
    TEAL2_BG = "#EDF7F8"
    RED2 = "#C0392B"
    RED2_BG = "#FDF2F1"
    SLATE2 = "#4B5563"
    SLATE2_BG = "#F8FAFC"
    LINE2 = "#CBD5E1"

    # Top flow: 3 regimes along training time tau
    _box(ax, 0.015, 0.56, 0.275, 0.37,
         r"Regime I · Generalization ($\tau \leq \tau_{\mathrm{gen}}$)",
         "Representation Compression\n• High-noise rank 4× lower (78 → 20)\n• Mid-σ MCR² peaks (69–70 bits, 8×8 blocks)\n• Smooth denoiser field (Jacobian = 0.99)",
         fc=TEAL2_BG, ec=TEAL2, title_c=TEAL2, fs=7.6, sub_fs=6.5, title_y=0.83, sub_y=0.36, pad=0.008)

    _box(ax, 0.362, 0.56, 0.275, 0.37,
         r"Regime II · Overfit Onset ($\tau_{\mathrm{cand}}$)",
         "Copying Precursor (30/30, lead +8.8k)\n• Fixed train ↓ while val ↑ (3 consecutive)\n• 1-step JVP uncorroborated on 41/50\n• Raw K=50 shadow lifts recall 2.8×",
         fc=SLATE2_BG, ec=INK, title_c=INK, fs=7.6, sub_fs=6.5, title_y=0.83, sub_y=0.36, pad=0.008)

    _box(ax, 0.710, 0.56, 0.275, 0.37,
         r"Regime III · Memorization ($\tau \geq \tau_{\mathrm{mem}}$)",
         "De-Compression & Flattening\n• Low-σ R_0.5: 79 (0.5k) → 287 bits (16k)\n• Training Jacobian drops (0.99 → 0.52)\n• U-Net skips: 3.7× rank → 17.1% flags",
         fc=RED2_BG, ec=RED2, title_c=RED2, fs=7.6, sub_fs=6.5, title_y=0.83, sub_y=0.36, pad=0.008)

    _arrow(ax, 0.300, 0.745, 0.352, 0.745, color=INK, lw=1.8,
           label=r"$\tau_{\mathrm{cand}}$", lx=0.326, ly=0.815, lfs=7.2)
    _arrow(ax, 0.647, 0.745, 0.700, 0.745, color=RED2, lw=1.8,
           label="+8.8k", lx=0.673, ly=0.815, lfs=7.0)

    # Bottom row: 4 Targeted Interventions — crisp white cards with clean accent top border
    levers = [
        ("Intervention 1 · Annealed MSNR", "Restores late endpoints (vs. 461–945× cut)\nLowest 3-sched mean CIFAR KID (0.0354)\nLimit: trails EDM on R_test (0/3)", TEAL2, WHITE),
        ("Intervention 2 · Dual-Skip Cut", "Zero h1+h2 (11.6M): rank 118→32 (≈ DiT 28)\nPixel flags −61%, R_test −41% (3/3)\nLimit: h1-only (s201) fails (18.7→19.7%)", TEAL2, WHITE),
        ("Intervention 3 · Causal Rollback", "Clears 31/31 syn & 26× U-Net flags\nUp to 83% nominal CIFAR update savings\nLimit: hurts DiT KID (0.055→0.095)", INK, WHITE),
        ("Intervention 4 · K=50 Replay", "Cal. K=50 beats zero RMSE (3/3 cohorts)\nRaw K=50 lifts recall 5→14/25 (2.8×)\nLimit: privileged replay; noisy AUROC", INK, WHITE),
    ]
    for i, (t, s, ec, fc) in enumerate(levers):
        x = 0.015 + i * 0.249
        _box(ax, x, 0.05, 0.223, 0.36, t, s, fc=fc, ec=ec, lw=1.15, title_c=ec, fs=7.4, sub_fs=6.3, title_y=0.81, sub_y=0.35, pad=0.008)

    _arrow(ax, 0.126, 0.425, 0.150, 0.548, color=TEAL2, lw=1.3)
    _arrow(ax, 0.375, 0.425, 0.800, 0.548, color=TEAL2, lw=1.2, rad=-0.05)
    _arrow(ax, 0.624, 0.425, 0.500, 0.548, color=INK, lw=1.3)
    _arrow(ax, 0.873, 0.425, 0.555, 0.548, color=INK, lw=1.2, rad=0.05)

    fig.savefig(OUT_FIGS / "unified_mechanism.pdf", bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    fig.savefig(OUT_FIGS / "unified_mechanism.png", bbox_inches="tight", pad_inches=0.04, dpi=300)
    shutil.copyfile(OUT_FIGS / "unified_mechanism.pdf", PAPER_FIGS / "unified_mechanism.pdf")
    plt.close(fig)
    print("Saved unified_mechanism.{pdf,png}")


def make_methodology_diagram() -> None:
    """Slide 4 visual: Formal Definitions, Cross-Noise JVP Operator & DATA 8014 Representation Geometry Pipeline."""
    fig, ax = plt.subplots(figsize=(10.6, 3.65), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Left Card: EDM & Cross-Noise JVP Dynamics
    ax.add_patch(FancyBboxPatch((0.01, 0.04), 0.475, 0.91, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#F8FAFC", edgecolor=NAVY, lw=1.1, zorder=1))
    ax.text(0.028, 0.90, "Pillar 1: EDM Coordinates & Cross-Noise JVP Operator", fontsize=7.6, fontweight="bold", color=NAVY)
    _box(ax, 0.028, 0.65, 0.438, 0.19, "Normalized EDM F-Space Loss & Mode Risk",
         r"$D_\theta = c_{\mathrm{skip}}y + c_{\mathrm{out}}F_\theta,\quad \mathcal{L}=\frac{1}{2d}\mathbb{E}[w_F(\sigma)\|F_\theta-F_{\mathrm{tgt}}\|^2],\ \mathbb{E}_q[w_F]=1$"
         + "\n" + r"$Q_{vb}=\mathbb{E}[\|V_v^\top(D_\theta-z)\|^2/r_v\mid b]$ ($z=m^*$ synthetic, $z=x$ CIFAR)",
         fc=WHITE, ec=SLATE, fs=7.0, sub_fs=6.3, title_y=0.77, sub_y=0.33, pad=0.006)
    _box(ax, 0.028, 0.36, 0.438, 0.22, "Inline FP32 JVP Coupling & Exact-State Forking",
         r"$u_a = -\eta P_\tau g_a,\quad I^{\mathrm{val}}_{v,b\leftarrow a}=\nabla_\theta Q^{\mathrm{probe}}_{vb}{}^\top u_a,\quad \widehat{v}_{vb}=\sum_a q_a I^{\mathrm{val}}_{v,b\leftarrow a}$"
         + "\n" + r"Forecast: $\widehat{y}_{vb}(\tau,H)=H\widehat{v}_{vb}/(Q^{\mathrm{probe}}_{vb}+e_{vb})$  |  Bit-exact Adam+RNG fork",
         fc=ORANGE_BG, ec=ORANGE, title_c=ORANGE, fs=7.0, sub_fs=6.2, title_y=0.79, sub_y=0.35, pad=0.006)
    _box(ax, 0.028, 0.08, 0.438, 0.21, "Five Audited Failure Modes (C1-C5) & Benchmarks",
         "C1: 2nd-order curvature   C2: Feature drift   C3: Adam momentum rotation\n"
         "C4: Loss-scale shift   C5: Sampler at fixed weights  |  Baselines: zero_pred, Local 3/3b",
         fc=SLATE_BG, ec=SLATE, fs=7.0, sub_fs=6.0, title_y=0.76, sub_y=0.33, pad=0.006)

    # Right Card: DATA 8014 Representation Geometry & Phase Event Criteria
    ax.add_patch(FancyBboxPatch((0.51, 0.04), 0.48, 0.91, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#F8FAFC", edgecolor=TEAL, lw=1.1, zorder=1))
    ax.text(0.526, 0.90, "Pillar 2: DATA 8014 Rep. Geometry & Phase Criteria", fontsize=7.6, fontweight="bold", color=TEAL)
    _box(ax, 0.528, 0.56, 0.443, 0.28, "Unit-Sphere Coding Rate, MCR^2 & Effective Rank (HW3 / Ch. 4)",
         r"$\tilde{z}_i = z_i / \|z_i\|_2,\quad R_\epsilon(\tilde{Z}) = \frac{1}{2}\log_2\det\!\left(I_D + \frac{D}{N\epsilon^2}\tilde{Z}^\top\tilde{Z}\right),\ \epsilon=0.5$"
         + "\n" + r"$\Delta R_\epsilon(\tilde{Z}\mid\Pi) = R_\epsilon(\tilde{Z}) - \sum_k \frac{N_k}{N} R_\epsilon(\tilde{Z}_k),\quad r_{\mathrm{eff}}=\exp(-\sum p_i \ln p_i)$"
         + "\n" + "Matched train/val size M=min(N,1000) | 384D U-Net vs DiT | Hutchinson Jacobian RMS",
         fc=TEAL_BG, ec=TEAL, title_c=TEAL, fs=6.9, sub_fs=6.0, title_y=0.84, sub_y=0.38, pad=0.006)
    _box(ax, 0.528, 0.08, 0.443, 0.41, "Exact Acquisition & Four Phase-Transition Event Definitions",
         r"• $\tau_{50}$: 3 consecutive checkpoints with mode error $\leq 50\%$ of initial error" + "\n"
         + r"• $\tau_{\mathrm{gen}}$: $R_{\mathrm{val}} \leq 15\%$ of $R(0)$ (3 consecutive 500-step intervals)" + "\n"
         + r"• $\tau_{\mathrm{cand}}$: Fixed train loss $\downarrow$ & val loss $\uparrow$ (3 consecutive 500-step intervals)" + "\n"
         + r"• $\tau_{\mathrm{over}}$: $\tau_{\mathrm{cand}}$ + $\langle \nabla L_{\mathrm{val}}^{(w_{\mathrm{train}})},\Delta\theta\rangle > 0$ inside $[\tau_{\mathrm{cand}}, \tau_{\mathrm{cand}}+1\mathrm{k}]$" + "\n"
         + r"• $\tau_{\mathrm{mem}}$: 1%-FPR $d_1/d_2$ calibrated on val_cal (copy $\geq 3\%$, Fisher $p<10^{-3}$, uniq $\geq 0.5$)",
         fc=WHITE, ec=PURPLE, title_c=PURPLE, fs=6.9, sub_fs=5.9, title_y=0.88, sub_y=0.40, pad=0.006)

    fig.savefig(OUT_FIGS / "methodology_diagram.pdf", bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    fig.savefig(OUT_FIGS / "methodology_diagram.png", bbox_inches="tight", pad_inches=0.04, dpi=300)
    shutil.copyfile(OUT_FIGS / "methodology_diagram.pdf", PAPER_FIGS / "methodology_diagram.pdf")
    plt.close(fig)
    print("Saved methodology_diagram.{pdf,png}")


if __name__ == "__main__":
    make_arch_overview()
    make_unified_mechanism()
    make_methodology_diagram()
