"""Generate high-impact, gallery-grade visual figures for the redesigned DATA 8014 presentation.

Focuses on visual storytelling tailored for Prof. Yi Ma's Deep Representation Learning course:
  1. pres_01_arch_evolution      : Clean architectural & version-evolution visual diagram (no text boxes)
  2. pres_02_mcr2_manifold_gram  : 3D unit-sphere manifolds + 8x8 block-diagonal Gram heatmaps (GMM-Cross)
  3. pres_03_lowrank_cka_heatmaps: Low-rank singular-value energy heatmap + 10x10 cross-scale CKA heatmaps
  4. pres_04_mem_rank_voronoi    : Training-time singular-value explosion heatmap + 2D train/val manifold + Voronoi visual
  5. pres_05_noise_strip_weight  : Real CIFAR-10 forward-noising strip (bins 0-9) + weighting starvation + annealing heatmap
  6. pres_06_jvp_heatmap_curv    : Real 10x10 cross-noise JVP coupling heatmaps (M3 vs M4) + curved valley diagram
  7. pres_07_cifar_real_gallery  : Real CIFAR-10 reverse denoising filmstrip + paired-latent copy pairs + 384D rank/Gram
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.synthetic import make_synthetic_distribution, build_synthetic_splits
from src.extensions.batched_mlp import BatchedEDMMLP, batched_edm_f_loss
from src.extensions.ext_rep_geometry import (
    coding_rate_bits,
    effective_rank,
    extract_hidden_features,
    linear_cka,
    mcr2_rate_reduction,
    sample_gmm_with_labels,
    unit_normalize_rows,
)
from src.extensions.ext_solutions import make_schedule_wf_fn
from src.models.linear_fixed import M2bFrozenMLPDenoiser
from src.models.mlp import M3TrainableMLP, M4DecoupledMLP
from src.utils.noise import (
    CIFAR10_SIGMA_MAX,
    CIFAR10_SIGMA_MIN,
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    get_noise_bins,
    sample_sigma_in_bin,
)
from src.utils.seed import derive_seed, make_torch_generator, set_seed

OUT_DIR = REPO_ROOT / "results/figs/pres_v2"
PAPER_FIGS = REPO_ROOT / "paper/figs"
CIFAR_ROOT = Path("/lyd/code/data8014/shared_diffdyn/data/cifar10")
VIS_CACHE = Path("/tmp/cifar_vis_assets")

# Restrained Swiss / academic keynote palette (NO pastel AI slop!)
INK = "#111827"
SLATE = "#4B5563"
MUTED = "#9CA3AF"
LIGHT_BG = "#F8FAFC"
LINE = "#E5E7EB"
TEAL = "#0F6270"
TEAL_LIGHT = "#DDF0F2"
RED = "#C0392B"
RED_LIGHT = "#FDECEC"
AMBER = "#B45309"
INDIGO = "#2C3E7B"

CLUSTER_PALETTE = [
    "#0F6270", "#C0392B", "#2563EB", "#D97706",
    "#7C3AED", "#059669", "#DB2777", "#475569",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_both(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    png_p = OUT_DIR / f"{name}.png"
    pdf_p = OUT_DIR / f"{name}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata={"CreationDate": None})
    # Also mirror PDF into paper/figs so LaTeX slides.tex can include it directly
    import shutil
    shutil.copyfile(pdf_p, PAPER_FIGS / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved {name}.{{png,pdf}}", flush=True)


def _node(ax, x, y, w, h, label, sub="", fc="#FFFFFF", ec=INK, lw=1.2, tc=INK, fs=8.0, sub_fs=6.8):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.015",
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(box)
    if sub:
        ax.text(x + w / 2, y + h * 0.65, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=sub_fs, color=SLATE, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)


def _arr(ax, x1, y1, x2, y2, color=INK, lw=1.3, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle="-|>,head_length=5,head_width=3.2",
                                 color=color, linewidth=lw, linestyle=ls, zorder=4))


# =============================================================================
# FIGURE 1: Visual Architectural & Version-Evolution Diagram
# =============================================================================
def make_fig1_arch_evolution() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 5.1), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # --- TOP BAND: 64D Synthetic Model Evolution (Sharing -> Readout Split -> 3 Towers) ---
    ax.text(0.01, 0.965, "A. 64D Synthetic Architecture Ladder — Isolating Cross-Noise Parameter Sharing",
            fontsize=10.2, fontweight="bold", color=INK)
    ax.plot([0.01, 0.99], [0.935, 0.935], color=LINE, lw=1.0)

    # 4 clean architectural mini-diagrams horizontally across top (y in [0.56, 0.91])
    cols = [0.015, 0.265, 0.515, 0.765]
    w_c = 0.220
    titles_a = [
        ("M1 Linear RBF", "41.6k · Fixed basis", SLATE),
        ("M3 Shared MLP", "381k · All 10 bins shared", RED),
        ("M3SplitHead (Ours)", "414k (+8.6%) · Head split", TEAL),
        ("M4 Disjoint Towers", "1.14M (+200%) · 3 towers", INDIGO),
    ]
    for ci, (t, sub, col) in enumerate(titles_a):
        x0 = cols[ci]
        ax.add_patch(FancyBboxPatch((x0, 0.565), w_c, 0.345, boxstyle="round,pad=0.005,rounding_size=0.015",
                                    facecolor=LIGHT_BG, edgecolor=LINE, lw=0.9, zorder=1))
        ax.text(x0 + w_c / 2, 0.882, t, ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)
        ax.text(x0 + w_c / 2, 0.842, sub, ha="center", va="center", fontsize=7.0, color=SLATE)

    # M1 internal visual: input -> fixed RBF -> linear matrix
    x0 = cols[0]
    _node(ax, x0 + 0.025, 0.745, 0.17, 0.062, "Input y + RBF(σ)", fc="#FFFFFF", ec=SLATE, fs=7.0)
    _node(ax, x0 + 0.025, 0.610, 0.17, 0.072, "Linear Readout", "Forward spectral bias", fc="#FFFFFF", ec=SLATE, fs=7.2, sub_fs=6.2)
    _arr(ax, x0 + 0.11, 0.742, x0 + 0.11, 0.686, color=SLATE, lw=1.2)

    # M3 internal visual: 3 noise streams colliding into 1 red trunk + 1 red head
    x0 = cols[1]
    for bi, (blbl, bx) in enumerate([("Low σ", 0.014), ("Mid σ", 0.082), ("High σ", 0.150)]):
        _node(ax, x0 + bx, 0.765, 0.056, 0.044, blbl, fc="#FFFFFF", ec=SLATE, fs=6.1)
        _arr(ax, x0 + bx + 0.028, 0.762, x0 + 0.11, 0.728, color=RED, lw=1.1)
    _node(ax, x0 + 0.020, 0.662, 0.180, 0.062, "4-Layer Shared Trunk", fc=RED_LIGHT, ec=RED, tc=RED, fs=7.2)
    _node(ax, x0 + 0.020, 0.582, 0.180, 0.052, "1 Shared Head (Conflict!)", fc=RED_LIGHT, ec=RED, tc=RED, fs=7.0)
    _arr(ax, x0 + 0.11, 0.659, x0 + 0.11, 0.637, color=RED, lw=1.3)

    # M3SplitHead visual: 1 shared trunk -> 3 routed teal heads!
    x0 = cols[2]
    _node(ax, x0 + 0.020, 0.728, 0.180, 0.070, "Shared 4-Layer Trunk", "100% shared weights", fc="#FFFFFF", ec=INK, fs=7.2, sub_fs=6.2)
    for bi, (blbl, bx) in enumerate([("H₁", 0.015), ("H₂", 0.083), ("H₃", 0.151)]):
        _node(ax, x0 + bx, 0.618, 0.054, 0.056, blbl, fc=TEAL_LIGHT, ec=TEAL, tc=TEAL, fs=7.4)
        _arr(ax, x0 + 0.11, 0.725, x0 + bx + 0.027, 0.678, color=TEAL, lw=1.3)
    ax.text(x0 + w_c / 2, 0.588, "Recovers most early speedup", ha="center", va="center", fontsize=6.8, fontweight="bold", color=TEAL)

    # M4 visual: 3 completely independent parallel towers
    x0 = cols[3]
    for bi, (blbl, bx) in enumerate([("Tower 1\n0–2", 0.015), ("Tower 2\n3–6", 0.083), ("Tower 3\n7–9", 0.151)]):
        _node(ax, x0 + bx, 0.618, 0.054, 0.175, blbl, fc="#EEF2FF", ec=INDIGO, tc=INDIGO, fs=6.5)
    ax.text(x0 + w_c / 2, 0.588, "Zero cross-tower coupling", ha="center", va="center", fontsize=6.8, fontweight="bold", color=INDIGO)

    # Arrows between evolution stages
    for ci in range(3):
        _arr(ax, cols[ci] + w_c + 0.004, 0.735, cols[ci + 1] - 0.004, 0.735, color=MUTED, lw=1.6)

    # --- BOTTOM BAND: CIFAR-10 Architectural Bottleneck Evolution (UNet skips -> Cut -> DiT) ---
    ax.text(0.01, 0.500, "B. CIFAR-10 Backbone Comparison — Causal Skip-Highway Surgery vs. Patchified Global Attention",
            fontsize=10.2, fontweight="bold", color=INK)
    ax.plot([0.01, 0.99], [0.470, 0.470], color=LINE, lw=1.0)

    # Left: UNet32 with red skip highways & surgical cut markers (x in [0.015, 0.615])
    ax.add_patch(FancyBboxPatch((0.015, 0.03), 0.60, 0.415, boxstyle="round,pad=0.006,rounding_size=0.015",
                                facecolor=LIGHT_BG, edgecolor=LINE, lw=0.9, zorder=1))
    ax.text(0.030, 0.412, "M5a: UNet32 (11.61M, 1.51 GMACs) — Skip-Highway Surgery",
            fontsize=8.5, fontweight="bold", color=INK)

    # U-shape encoder -> 8x8 -> decoder
    _node(ax, 0.030, 0.225, 0.092, 0.082, "Enc 32×32", "d1 (96 ch)", fc="#FFFFFF", ec=INK, fs=7.2, sub_fs=6.2)
    _node(ax, 0.146, 0.145, 0.092, 0.082, "Enc 16×16", "d2 (192 ch)", fc="#FFFFFF", ec=INK, fs=7.2, sub_fs=6.2)
    _node(ax, 0.266, 0.068, 0.104, 0.090, "8×8 Attn", "384D bottleneck", fc=TEAL_LIGHT, ec=TEAL, tc=TEAL, fs=7.4, sub_fs=6.1)
    _node(ax, 0.398, 0.145, 0.088, 0.082, "Dec 16×16", "u2", fc="#FFFFFF", ec=INK, fs=7.2, sub_fs=6.2)
    _node(ax, 0.510, 0.225, 0.088, 0.082, "Dec 32×32", "u1 → out", fc="#FFFFFF", ec=INK, fs=7.2, sub_fs=6.2)

    _arr(ax, 0.125, 0.245, 0.144, 0.205, color=INK, lw=1.2)
    _arr(ax, 0.241, 0.165, 0.263, 0.125, color=INK, lw=1.2)
    _arr(ax, 0.373, 0.125, 0.395, 0.165, color=INK, lw=1.2)
    _arr(ax, 0.489, 0.205, 0.507, 0.245, color=INK, lw=1.2)

    # Skip highway h1 (32x32) with red CUT X
    _arr(ax, 0.076, 0.312, 0.554, 0.312, color=RED, lw=2.0, ls="--", rad=-0.08)
    ax.text(0.318, 0.368, "h1 (32×32) — s201 cut/drop05 fail at 50k (19.7–22.5%); +rollback beats s201",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=RED, lw=0.7), zorder=5)

    # Skip highway h2 (16x16) with teal/red double-cut note
    _arr(ax, 0.192, 0.232, 0.442, 0.232, color=AMBER, lw=1.8, ls="--", rad=-0.06)
    ax.text(0.318, 0.278, "h2 skip (16×16) — Zero BOTH (11.6M): Rank 118→32, Flags −61%",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.14", fc=TEAL_LIGHT, ec=TEAL, lw=0.8), zorder=5)

    # Right: DiT-S/4 pure token bottleneck (x in [0.64, 0.985])
    ax.add_patch(FancyBboxPatch((0.640, 0.03), 0.345, 0.415, boxstyle="round,pad=0.006,rounding_size=0.015",
                                facecolor=LIGHT_BG, edgecolor=TEAL, lw=1.1, zorder=1))
    ax.text(0.656, 0.412, "M5b: DiT-S/4 (25.04M, 1.40 GMACs)", fontsize=8.6, fontweight="bold", color=TEAL)
    ax.text(0.656, 0.372, "Zero spatial skip highways — forced global compression", fontsize=7.0, color=SLATE)

    _node(ax, 0.658, 0.145, 0.088, 0.175, "4×4\nPatchify", "64 tokens\n(8×8 grid)", fc=TEAL_LIGHT, ec=TEAL, tc=TEAL, fs=7.3, sub_fs=6.2)
    _node(ax, 0.766, 0.145, 0.112, 0.175, "12× Global\nAdaLN Attn", "384D subspace\nr_eff = 28", fc=TEAL_LIGHT, ec=TEAL, tc=TEAL, fs=7.3, sub_fs=6.2)
    _node(ax, 0.896, 0.145, 0.074, 0.175, "Unpatch\n32×32", "0.9% copy", fc="#FFFFFF", ec=TEAL, tc=INK, fs=7.2, sub_fs=6.4)
    _arr(ax, 0.750, 0.232, 0.762, 0.232, color=TEAL, lw=1.6)
    _arr(ax, 0.882, 0.232, 0.893, 0.232, color=TEAL, lw=1.6)

    ax.text(0.812, 0.078, "Matches CRATE-style low-rank token geometry", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=TEAL)

    save_both(fig, "pres_01_arch_evolution")


# =============================================================================
# FIGURE 2: Prof. Yi Ma Signature — 3D Unit-Sphere Manifolds + 8x8 Gram Heatmaps
# =============================================================================
def make_fig2_mcr2_manifold_gram() -> None:
    """Real GMM-Cross (K=8) mid-sigma bin 4: 3D PCA on unit sphere + 8x8 sorted Gram matrix |Z^T Z|."""
    dist = make_synthetic_distribution("GMM-Cross", dim=64)
    gen = make_torch_generator(202601, "cpu")
    x0_all, lbl_all = sample_gmm_with_labels(dist, 2400, seed=202601)
    # Take balanced 160 samples per cluster (8 * 160 = 1280) sorted by class
    n_per = 160
    idx_bal = []
    for k in range(8):
        ids_k = torch.where(lbl_all == k)[0][:n_per]
        idx_bal.append(ids_k)
    idx_bal = torch.cat(idx_bal, dim=0)
    x0 = x0_all[idx_bal].float()
    labels = lbl_all[idx_bal]
    sig = sample_sigma_in_bin(4, len(x0), SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float32)
    eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32)
    y = x0 + sig.unsqueeze(-1) * eps

    # Load real trained M3 checkpoint on GMM-Cross + build frozen M2b baseline
    m3 = M3TrainableMLP(dim=64, width=256, depth=4, sigma_data=1.0)
    ck = torch.load(REPO_ROOT / "results/pilot_exp1_gmm_m3_edm/ckpts/ckpt_step_0030000.pt", map_location="cpu", weights_only=False)
    m3.load_state_dict(ck["model_state_dict"])
    m3.eval()

    set_seed(201)
    m2b = M2bFrozenMLPDenoiser(dim=64, width=256, n_hidden_layers=3, seed=201)
    m2b.eval()

    Z_raw = y
    Z_m2b = extract_hidden_features(m2b, y, sig)
    Z_m3 = extract_hidden_features(m3, y, sig)

    panels = [
        ("Raw Noisy Input (bin 4)", Z_raw, SLATE),
        ("Frozen Random Features (M2b)", Z_m2b, AMBER),
        ("Trained EDM Denoiser (M3)", Z_m3, TEAL),
    ]

    fig = plt.figure(figsize=(11.4, 5.4), dpi=300)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.15, 1.0], hspace=0.22, wspace=0.14)

    gram_cmap = LinearSegmentedColormap.from_list("yi_ma_gram", ["#0B132B", "#1C2541", "#0F6270", "#4CC9F0", "#FFFFFF"])

    for col_i, (title, Z, col) in enumerate(panels):
        Zn, _ = unit_normalize_rows(Z)
        stats = mcr2_rate_reduction(Zn, labels, eps=0.5, unit_norm=False)
        dr = stats["Delta_R"]
        rel = 100.0 * dr / max(stats["R_eps"], 1e-9)

        # Top: 3D PCA projection onto unit sphere
        Zc = Zn - Zn.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
        P3 = (Zc @ Vh[:3].T).numpy()
        P3 = P3 / np.clip(np.linalg.norm(P3, axis=1, keepdims=True), 1e-8, None)

        ax3 = fig.add_subplot(gs[0, col_i], projection="3d")
        # Draw faint wireframe sphere for geometric context
        u = np.linspace(0, 2 * np.pi, 28)
        v = np.linspace(0, np.pi, 16)
        ax3.plot_wireframe(
            np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones_like(u), np.cos(v)),
            color="#CBD5E1", alpha=0.22, lw=0.45,
        )
        for k in range(8):
            m = labels.numpy() == k
            ax3.scatter(P3[m, 0], P3[m, 1], P3[m, 2], s=7.5, color=CLUSTER_PALETTE[k], alpha=0.72, edgecolors="none", depthshade=True)
        ax3.view_init(elev=22, azim=38)
        ax3.set_xlim(-1.05, 1.05)
        ax3.set_ylim(-1.05, 1.05)
        ax3.set_zlim(-1.05, 1.05)
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_zticks([])
        ax3.xaxis.pane.fill = False
        ax3.yaxis.pane.fill = False
        ax3.zaxis.pane.fill = False
        ax3.xaxis.pane.set_edgecolor("none")
        ax3.yaxis.pane.set_edgecolor("none")
        ax3.zaxis.pane.set_edgecolor("none")
        ax3.grid(False)
        ax3.set_title(f"{title}\nMCR² ΔR = {dr:.1f} bits ({rel:.0f}%)", fontsize=9.2, fontweight="bold", color=col, pad=2)

        # Bottom: Sorted Cosine-Similarity Gram Matrix |Z_tilde Z_tilde^T| (35 per cluster = 280x280)
        idx_sub = []
        for k in range(8):
            idx_sub.extend(range(k * n_per, k * n_per + 35))
        Zs = Zn[idx_sub].numpy()
        G = np.abs(Zs @ Zs.T)
        axg = fig.add_subplot(gs[1, col_i])
        im = axg.imshow(G, cmap=gram_cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
        # Draw subtle cluster dividers
        for b in range(1, 8):
            axg.axhline(b * 35 - 0.5, color="#FFFFFF", alpha=0.25, lw=0.5)
            axg.axvline(b * 35 - 0.5, color="#FFFFFF", alpha=0.25, lw=0.5)
        axg.set_xticks([17 + 35 * k for k in range(8)])
        axg.set_xticklabels([f"C{k+1}" for k in range(8)], fontsize=7.0)
        axg.set_yticks([17 + 35 * k for k in range(8)])
        axg.set_yticklabels([f"C{k+1}" for k in range(8)], fontsize=7.0)
        if col_i == 0:
            axg.set_ylabel(r"Cosine Similarity $|\tilde{Z}\tilde{Z}^\top|$", fontsize=8.5, fontweight="bold")
        axg.set_xlabel("8 Gaussian Clusters (sorted by class)", fontsize=7.6, color=SLATE)
        for sp in axg.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")

    cbar_ax = fig.add_axes([0.925, 0.115, 0.013, 0.34])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label(r"$|\cos(\tilde{z}_i,\tilde{z}_j)|$", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.2)

    save_both(fig, "pres_02_mcr2_manifold_gram")


# =============================================================================
# FIGURE 3: Low-Rank Singular-Value Spectrum Heatmap + 10x10 Cross-Scale CKA
# =============================================================================
def make_fig3_lowrank_cka_heatmaps() -> None:
    """Left: Gauss-LowRank (r=8) singular-value heatmap across 10 noise bins (M2b vs M3).
    Right: 10x10 Cross-Noise CKA Heatmaps (M3 Shared vs M4 3-Tower)."""
    dist_lr = make_synthetic_distribution("Gauss-LowRank", dim=64)
    gen = make_torch_generator(202602, "cpu")
    x0 = dist_lr.sample(800, generator=gen).float()
    eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32)

    m3_lr = M3TrainableMLP(dim=64, width=256, depth=4, sigma_data=1.0)
    ck_lr = torch.load(REPO_ROOT / "results/pilot_exp1_lowrank_r8_m3_edm/ckpts/ckpt_step_0030000.pt", map_location="cpu", weights_only=False)
    m3_lr.load_state_dict(ck_lr["model_state_dict"])
    m3_lr.eval()
    m2b_lr = M2bFrozenMLPDenoiser(dim=64, width=256, n_hidden_layers=3, seed=201)
    m2b_lr.eval()

    # Compute normalized singular-value energy spectrum across bins 0..9 (top 32 singular modes)
    K_modes = 32
    spec_m2b = np.zeros((K_modes, 10))
    spec_m3 = np.zeros((K_modes, 10))
    for b in range(10):
        sig = sample_sigma_in_bin(b, len(x0), SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float32)
        y = x0 + sig.unsqueeze(-1) * eps
        for arr, mdl in [(spec_m2b, m2b_lr), (spec_m3, m3_lr)]:
            Zn, _ = unit_normalize_rows(extract_hidden_features(mdl, y, sig))
            Zc = Zn - Zn.mean(dim=0, keepdim=True)
            s = torch.linalg.svdvals(Zc).numpy()
            p = (s ** 2) / max(float((s ** 2).sum()), 1e-12)
            arr[:, b] = np.log10(np.clip(p[:K_modes], 1e-4, 1.0))

    # 10x10 Cross-Noise CKA matrices on GMM-Cross: M3 Shared vs M4 3-Tower (real trained checkpoints!)
    dist_gmm = make_synthetic_distribution("GMM-Cross", dim=64)
    x_g = dist_gmm.sample(600, generator=gen).float()
    e_g = torch.randn(x_g.shape, generator=gen, dtype=torch.float32)

    m3_g = M3TrainableMLP(dim=64, width=256, depth=4, sigma_data=1.0)
    m3_g.load_state_dict(torch.load(REPO_ROOT / "results/pilot_exp1_gmm_m3_edm/ckpts/ckpt_step_0030000.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    m3_g.eval()

    m4_g = M4DecoupledMLP(dim=64, width=256, depth=4, sigma_data=1.0)
    m4_g.load_state_dict(torch.load(REPO_ROOT / "results/pilot_exp1_gmm_m4_edm/ckpts/ckpt_step_0030000.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    m4_g.eval()

    Z_m3_bins, Z_m4_bins = [], []
    for b in range(10):
        sig = sample_sigma_in_bin(b, len(x_g), SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float32)
        y = x_g + sig.unsqueeze(-1) * e_g
        Z_m3_bins.append(extract_hidden_features(m3_g, y, sig))
        Z_m4_bins.append(extract_hidden_features(m4_g, y, sig))

    cka_m3 = np.zeros((10, 10))
    cka_m4 = np.zeros((10, 10))
    for i in range(10):
        for j in range(10):
            cka_m3[i, j] = linear_cka(Z_m3_bins[i], Z_m3_bins[j])
            cka_m4[i, j] = linear_cka(Z_m4_bins[i], Z_m4_bins[j])

    fig = plt.figure(figsize=(11.5, 4.35), dpi=300)
    gs = gridspec.GridSpec(1, 4, width_ratios=[1.0, 1.0, 1.05, 1.05], wspace=0.28)

    # Panel A1 & A2: Singular-value log energy heatmaps
    for idx_s, (mat, ttl, col, note) in enumerate([
        (spec_m2b, "Frozen M2b (r=8 data)", RED, "56D noise leaks\nr_eff = 78, 46% sig."),
        (spec_m3, "Trained M3 (r=8 data)", TEAL, "Sharp rank-8 cutoff!\nr_eff = 20, 97% sig."),
    ]):
        ax = fig.add_subplot(gs[0, idx_s])
        im1 = ax.imshow(mat, aspect="auto", cmap="magma", vmin=-3.5, vmax=-0.7, origin="upper")
        ax.axhline(7.5, color="#38BDF8", ls="--", lw=1.4)
        ax.text(0.4, 6.6, "True r=8", color="#38BDF8", fontsize=7.0, fontweight="bold")
        ax.text(4.8, 25.5, note, ha="center", va="center", fontsize=7.3, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc="#111827", ec="none", alpha=0.72))
        ax.set_title(ttl, fontsize=8.8, fontweight="bold", color=col, pad=6)
        ax.set_xlabel("Noise bin b (low → high σ)", fontsize=7.8)
        ax.set_xticks([0, 3, 6, 9])
        if idx_s == 0:
            ax.set_ylabel("Singular mode index k (log10 energy)", fontsize=8.0, fontweight="bold")
        else:
            ax.set_yticks([])

    # Panel B1 & B2: 10x10 Cross-Noise CKA Heatmaps
    for idx_c, (mat, ttl, col, draw_blocks) in enumerate([
        (cka_m3, "M3 Shared: Cross-Scale CKA", RED, False),
        (cka_m4, "M4 3-Tower: Cross-Scale CKA", TEAL, True),
    ]):
        ax = fig.add_subplot(gs[0, 2 + idx_c])
        im2 = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="equal")
        if draw_blocks:
            for (s0, sz) in [(0, 3), (3, 4), (7, 3)]:
                rect = plt.Rectangle((s0 - 0.5, s0 - 0.5), sz, sz, fill=False, edgecolor="#FFFFFF", lw=1.8, ls="-")
                ax.add_patch(rect)
            ax.text(3.3, 8.6, "3 specialized blocks", ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)
        else:
            ax.text(3.3, 8.6, "Global coupling", ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)
        ax.set_title(ttl, fontsize=8.8, fontweight="bold", color=col, pad=6)
        ax.set_xlabel("Noise bin b", fontsize=7.8)
        if idx_c == 0:
            ax.set_ylabel("Noise bin a", fontsize=8.0, fontweight="bold")
        ax.set_xticks([0, 3, 6, 9])
        ax.set_yticks([0, 3, 6, 9])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")

    # Compact colorbars on far left/right
    cax2 = fig.add_axes([0.915, 0.17, 0.012, 0.65])
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label("Linear CKA", fontsize=7.8)
    cb2.ax.tick_params(labelsize=7.0)

    save_both(fig, "pres_03_lowrank_cka_heatmaps")


# =============================================================================
# FIGURE 4: Edge of Memorization — Singular-Value Explosion Heatmap + 2D Manifold
# =============================================================================
def make_fig4_mem_rank_voronoi() -> None:
    """Fast GPU/CPU exact replay of NonGauss w=512 (N=256 vs N=5000) recording full singular-value heatmap over tau."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dist = make_synthetic_distribution("NonGauss-4thPair", dim=64)
    steps_snap = [0, 250, 500, 1000, 2000, 4000, 8000, 15000, 22000, 30000]
    K_sv = 64

    results = {}
    for n_tr in [5000, 256]:
        set_seed(201)
        splits = build_synthetic_splits(dist, n_train=n_tr, seed=201)
        m_cnt = 256  # Strictly matched M=256 across both N=5000 and N=256 for apples-to-apples rank & R_0.5!
        gen_e = make_torch_generator(derive_seed(201, "vis_mem"), "cpu")
        x_tr = splits["train"][:m_cnt].float()
        x_va = splits["val_target"][:m_cnt].float()
        sig_lo = sample_sigma_in_bin(1, m_cnt, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen_e, dtype=torch.float32)
        eps_m = torch.randn(x_tr.shape, generator=gen_e, dtype=torch.float32)
        y_tr = (x_tr + sig_lo.unsqueeze(-1) * eps_m).to(device)
        y_va = (x_va + sig_lo.unsqueeze(-1) * eps_m).to(device)
        s_dev = sig_lo.to(device)

        set_seed(derive_seed(201, "model_init"))
        model = M3TrainableMLP(dim=64, width=512, depth=4, sigma_data=1.0).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        tr_gpu = splits["train"].to(device, dtype=torch.float32)
        tgen = torch.Generator(device=device).manual_seed(derive_seed(201, f"vis_tr_{n_tr}"))
        log_lo, log_hi = math.log(SYNTHETIC_SIGMA_MIN), math.log(SYNTHETIC_SIGMA_MAX)

        sv_map = np.zeros((K_sv, len(steps_snap)))
        z_snaps = {}

        def _snap(idx_t: int, st_val: int) -> None:
            zt = extract_hidden_features(model, y_tr, s_dev)
            zv = extract_hidden_features(model, y_va, s_dev)
            Zn, _ = unit_normalize_rows(zt)
            Zc = Zn - Zn.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(Zc).numpy()
            p = (sv ** 2) / max(float((sv ** 2).sum()), 1e-12)
            sv_map[:, idx_t] = np.log10(np.clip(p[:K_sv], 1e-4, 1.0))
            if st_val in (1000, 30000):
                z_snaps[st_val] = (zt, zv)

        from src.utils.noise import weighted_loss as _wloss
        snap_set = {st: i for i, st in enumerate(steps_snap)}
        _snap(0, 0)
        for step in range(1, 30001):
            model.train()
            idx = torch.randint(0, n_tr, (64,), generator=tgen, device=device)
            x0 = tr_gpu[idx]
            u = torch.rand((64,), generator=tgen, device=device)
            sg = torch.exp(log_lo + u * (log_hi - log_lo))
            ep = torch.randn(x0.shape, generator=tgen, dtype=torch.float32, device=device)
            xs = x0 + sg.unsqueeze(-1) * ep
            opt.zero_grad(set_to_none=True)
            _, fp = model(xs, sg, return_f=True)
            loss = _wloss(None, x0, sg, torch.ones_like(sg), mode="f", pred_f=fp, eps=ep)
            loss.backward()
            opt.step()
            if step in snap_set:
                _snap(snap_set[step], step)
        results[n_tr] = (sv_map, z_snaps)

    # Plot 3-part expressive visual!
    fig = plt.figure(figsize=(11.8, 4.5), dpi=300)
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.22, 1.0, 1.02], height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.28)

    # Left column: Top = N=5000 (stays compressed), Bottom = N=256 (explodes past tau_cand=1k!)
    xt_labels = ["0", "0.5k", "1k", "4k", "15k", "30k"]
    xt_pos = [0, 2, 3, 5, 7, 9]
    for r_i, (n_tr, ttl, col) in enumerate([
        (5000, "Generalizing (N=5k): Stays Low-Rank", TEAL),
        (256, "Memorizing (N=256): High-Rank Explosion", RED),
    ]):
        ax = fig.add_subplot(gs[r_i, 0])
        im = ax.imshow(results[n_tr][0], aspect="auto", cmap="inferno", vmin=-3.6, vmax=-1.1, origin="upper")
        ax.axvline(3.0, color="#38BDF8", ls="--", lw=1.4)
        ax.text(3.2, 56, r"$\tau_{\mathrm{cand}}\!=\!1\mathrm{k}$", color="#38BDF8", fontsize=7.5, fontweight="bold")
        ax.set_title(ttl, fontsize=8.4, fontweight="bold", color=col, loc="left", pad=4)
        ax.set_xticks(xt_pos)
        ax.set_xticklabels(xt_labels if r_i == 1 else [], fontsize=7.5)
        ax.set_ylabel("Singular idx k", fontsize=7.6)
        if r_i == 1:
            ax.set_xlabel("Training step τ", fontsize=8.0)

    # Middle column: 2D PCA of Low-sigma Train (dots) vs Val (crosses) at tau=1k vs tau=30k for N=256!
    for r_i, (st_v, ttl, col) in enumerate([
        (1000, "N=256 @ τ=1k (Before Memorization)", TEAL),
        (30000, "N=256 @ τ=30k (Train Explodes from Val!)", RED),
    ]):
        ax = fig.add_subplot(gs[r_i, 1])
        zt, zv = results[256][1][st_v]
        Z_all = torch.cat([zt, zv], dim=0)
        Zn, _ = unit_normalize_rows(Z_all)
        Zc = Zn - Zn.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
        P2 = (Zc @ Vh[:2].T).numpy()
        m = len(zt)
        ax.scatter(P2[m:, 0], P2[m:, 1], s=14, marker="x", color="#64748B", alpha=0.55, lw=0.8, label="Val")
        ax.scatter(P2[:m, 0], P2[:m, 1], s=12, marker="o", color=col, alpha=0.68, edgecolors="none", label="Train")
        r_tr = coding_rate_bits(zt, eps=0.5)
        r_va = coding_rate_bits(zv, eps=0.5)
        ax.set_title(f"{ttl}\nR_tr={r_tr:.0f} vs R_val={r_va:.0f} bits (Δ={r_tr-r_va:+.0f})",
                     fontsize=7.9, fontweight="bold", color=col, loc="left", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(frameon=False, fontsize=7.0, loc="upper right", handletextpad=0.2)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(LINE)

    # Right column: Top = local Jacobian flattening; Bottom = Offline Rollback win
    r2 = pd.read_csv(REPO_ROOT / "results/ext_solutions/r2_memorization_geometry.csv")
    ax_j = fig.add_subplot(gs[0, 2])
    for n_v, col, lbl in [(5000, TEAL, "N=5k (smooth denoiser field)"), (256, RED, "N=256 (local flattening)")]:
        sub = r2[(r2.dist == "NonGauss-4thPair") & (r2.n == n_v) & (r2.width == 512) & (r2.regime == "low")]
        g = sub.groupby("step")["jac_rms_train"].agg(["mean", "std"]).reset_index()
        ax_j.plot(g["step"] / 1000.0, g["mean"], color=col, lw=2.0, label=lbl)
        ax_j.fill_between(g["step"] / 1000.0, g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=0.15, lw=0)
    ax_j.axvline(1.0, color=INK, ls=":", lw=1.0)
    ax_j.set(xlim=(0, 30), ylim=(0.46, 1.05), ylabel="Input Jacobian RMS", xlabel="Step τ (×10³)")
    ax_j.set_title("Training Jacobian Flattening (0.99 → 0.52)", fontsize=8.1, fontweight="bold", color=INK, loc="left", pad=4)
    ax_j.legend(frameon=False, fontsize=6.8, loc="lower left")
    ax_j.grid(axis="y", color=LINE, lw=0.6)

    sm = pd.read_csv(REPO_ROOT / "results/ext_solutions/sm_per_seed.csv")
    ax_b = fig.add_subplot(gs[1, 2])
    cells = [
        ("Gauss-Spec", 256, 256, "G\n256"),
        ("NonGauss-4thPair", 256, 512, "NG\n256"),
        ("NonGauss-4thPair", 512, 256, "NG\n512"),
        ("NonGauss-4thPair", 1000, 512, "NG\n1k"),
        ("NonGauss-4thPair", 5000, 512, "NG 5k\n(ctrl)"),
    ]
    xs = np.arange(len(cells))
    v_30 = [100 * sm[(sm.dist == d) & (sm.n == n) & (sm.width == w) & (sm.policy == "final_30k")]["copy_rate"].mean() for d, n, w, _ in cells]
    v_st = [100 * sm[(sm.dist == d) & (sm.n == n) & (sm.width == w) & (sm.policy == "stop_val_min_causal")]["copy_rate"].mean() for d, n, w, _ in cells]
    ax_b.bar(xs - 0.18, v_30, width=0.35, color=RED, alpha=0.88, label="30k unstopped")
    ax_b.bar(xs + 0.18, v_st, width=0.35, color=TEAL, label="Offline rollback (0/40 pos)")
    ax_b.axhline(1.0, color=MUTED, ls="--", lw=0.8)
    ax_b.set(xticks=xs, xticklabels=[c[3] for c in cells], ylim=(0, 55), ylabel="Flag rate (%)")
    ax_b.set_title("Offline Rollback Clears 31/31 Pos.", fontsize=8.3, fontweight="bold", color=TEAL, loc="left", pad=4)
    ax_b.legend(frameon=False, fontsize=6.9, loc="upper right")
    ax_b.grid(axis="y", color=LINE, lw=0.6)

    save_both(fig, "pres_04_mem_rank_voronoi")


# =============================================================================
# FIGURE 5: Real CIFAR-10 Forward-Noising Strip + Weighting Starvation + Annealing
# =============================================================================
def make_fig5_noise_strip_weighting() -> None:
    """Visually connects real CIFAR-10 noise scales (bins 0..9) to Min-SNR-5 starvation & Annealed MSNR cure."""
    with (CIFAR_ROOT / "cifar-10-batches-py/data_batch_1").open("rb") as fh:
        batch = pickle.load(fh, encoding="latin1")
    imgs_raw = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
    lbls = batch["labels"]
    # Pick 2 iconic, vivid CIFAR-10 images (e.g., automobile=1, horse=7)
    chosen = []
    for target_cls in [1, 7]:
        for idx_i, lb in enumerate(lbls):
            if lb == target_cls:
                chosen.append(imgs_raw[idx_i])
                break

    edges, centers = get_noise_bins(CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, NUM_NOISE_BINS)
    sig_centers = centers.numpy()
    rng = np.random.default_rng(42)

    # Exact w_F(sigma) schedules on CIFAR-10
    wf_edm = make_schedule_wf_fn("edm", total_steps=50000, sigma_min=CIFAR10_SIGMA_MIN, sigma_max=CIFAR10_SIGMA_MAX, sigma_data=1.0)
    wf_min = make_schedule_wf_fn("min_snr_5", total_steps=50000, sigma_min=CIFAR10_SIGMA_MIN, sigma_max=CIFAR10_SIGMA_MAX, sigma_data=1.0)
    wf_ann = make_schedule_wf_fn("annealed_msnr", total_steps=50000, sigma_min=CIFAR10_SIGMA_MIN, sigma_max=CIFAR10_SIGMA_MAX, sigma_data=1.0)

    s_t = torch.tensor(sig_centers, dtype=torch.float32)
    w_edm_v = wf_edm(s_t, 0).numpy()
    w_min_v = wf_min(s_t, 0).numpy()

    # 2D Annealing heatmap (step tau x noise bin b)
    steps_grid = np.linspace(0, 50000, 50)
    ann_mat = np.zeros((len(steps_grid), 10))
    for i_s, st in enumerate(steps_grid):
        ann_mat[i_s] = wf_ann(s_t, int(st)).numpy()

    fig = plt.figure(figsize=(11.5, 5.15), dpi=300)
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.30, 1.05, 1.20], hspace=0.34)

    # Row 1: 2x10 Real CIFAR-10 Forward Noising Strip across all 10 EDM bins!
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 10, subplot_spec=gs[0], wspace=0.06, hspace=0.06)
    for r_i, img in enumerate(chosen):
        mu = img.mean(axis=(0, 1), keepdims=True)
        sd = img.std(axis=(0, 1), keepdims=True) + 1e-6
        x_norm = (img - mu) / sd
        noise = rng.standard_normal(img.shape).astype(np.float32)
        for b in range(10):
            s = sig_centers[b]
            y = x_norm + s * noise
            # Display EDM-scaled input c_in * y mapped cleanly to [0, 1]
            c_in = 1.0 / math.sqrt(1.0 + s * s)
            vis = np.clip((c_in * y) * sd + mu, 0.0, 1.0)
            ax = fig.add_subplot(gs_top[r_i, b])
            ax.imshow(vis, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                col_t = RED if b in (0, 9) else (TEAL if b in (3, 4, 5) else INK)
                ax.set_title(f"b={b}\nσ={s:.2g}", fontsize=7.0, fontweight="bold", color=col_t, pad=2)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(1.5 if b in (0, 9) else (1.3 if b in (3, 4, 5) else 0.5))
                sp.set_color(RED if b in (0, 9) else (TEAL if b in (3, 4, 5) else LINE))

    # Row 2: Aligned Weighting Curve directly under bins 0..9 (log/linear visual contrast)
    ax_w = fig.add_subplot(gs[1])
    bins_x = np.arange(10)
    ax_w.axvspan(2.5, 5.5, color=TEAL_LIGHT, alpha=0.65, zorder=0)
    ax_w.bar(bins_x - 0.17, w_edm_v, width=0.33, color="#94A3B8", label="EDM (uniform w_F = 1)")
    ax_w.bar(bins_x + 0.17, w_min_v, width=0.33, color=RED, alpha=0.90, label="Static Min-SNR-5 (91.9% integral mass in bins 3–5)")
    ymax_w = max(7.4, float(w_min_v.max()) * 1.24)
    ax_w.annotate("461× lower mean weight\n(fine textures starved)", xy=(0.17, 0.08), xytext=(1.25, ymax_w * 0.52),
                  ha="center", fontsize=7.5, fontweight="bold", color=RED,
                  arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax_w.annotate("945× lower mean weight\n(global layout starved)", xy=(9.17, 0.08), xytext=(7.45, ymax_w * 0.52),
                  ha="center", fontsize=7.5, fontweight="bold", color=RED,
                  arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax_w.set(xlim=(-0.55, 9.55), ylim=(0, ymax_w), xticks=bins_x,
             xticklabels=[f"bin {b}" for b in range(10)], ylabel="Bin-center w_F(σ_b)")
    ax_w.legend(frameon=False, fontsize=8.0, loc="upper left", ncol=2)
    ax_w.grid(axis="y", color=LINE, lw=0.6)

    # Row 3: Left = 2D Annealing Heatmap (step x bin); Right = 3-seed CIFAR-10 N=5k KID Dumbbell!
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[1.35, 1.0], wspace=0.24)
    ax_h = fig.add_subplot(gs_bot[0])
    im = ax_h.imshow(ann_mat.T, aspect="auto", cmap="YlGnBu", origin="lower", vmin=0.0, vmax=3.2,
                     extent=[0, 50, -0.5, 9.5])
    ax_h.set(xlabel="Training step τ (×10³)   [Early: mid-σ speed  →  Late: full-spectrum polish]",
             ylabel="Noise bin b", yticks=[0, 3, 5, 9])
    ax_h.set_title("Our Fix: Annealed MSNR Weight Schedule Heatmap (exact E[w_F] = 1)",
                   fontsize=8.4, fontweight="bold", color=TEAL, loc="left", pad=4)
    cb = fig.colorbar(im, ax=ax_h, fraction=0.032, pad=0.02)
    cb.set_label("w_F", fontsize=7.5)
    cb.ax.tick_params(labelsize=7.0)

    # Right: Clean 3-seed CIFAR-10 N=5k KID comparison (actual 3-seed results!)
    import glob
    ev = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(REPO_ROOT / "results/ext_cifar/w_*/eval_metrics.csv")))], ignore_index=True)
    ax_k = fig.add_subplot(gs_bot[1])
    archs = [("unet", "UNet32\n(11.6M)"), ("dit", "DiT-S/4\n(25.0M)")]
    xa = np.arange(2)
    for off, sc, col, lbl in [(-0.24, "edm", "#94A3B8", "EDM"), (0.0, "minsnr", RED, "Min-SNR-5"), (0.24, "annealed", TEAL, "Annealed MSNR")]:
        km = [ev[ev.arm == f"w_{a}_{sc}"]["kid"].mean() for a, _ in archs]
        ks = [ev[ev.arm == f"w_{a}_{sc}"]["kid"].std() for a, _ in archs]
        ax_k.bar(xa + off, km, yerr=ks, width=0.22, color=col, capsize=2.5, error_kw={"lw": 0.9}, label=lbl)
        for i in range(2):
            ax_k.text(xa[i] + off, km[i] + ks[i] + 0.0015, f"{km[i]:.3f}", ha="center", va="bottom",
                      fontsize=7.0, fontweight="bold", color=col)
    ax_k.set(xticks=xa, xticklabels=[a[1] for a in archs], ylim=(0, 0.072), ylabel="Heun-35 KID (↓)")
    ax_k.set_title("CIFAR-10 N=5k (3 Fresh Seeds): Best on Both!", fontsize=8.4, fontweight="bold", color=INK, loc="left", pad=4)
    ax_k.legend(frameon=False, fontsize=7.2, loc="upper right", ncol=3, columnspacing=0.6, handlelength=1.1)
    ax_k.grid(axis="y", color=LINE, lw=0.6)

    save_both(fig, "pres_05_noise_strip_weighting")


# =============================================================================
# FIGURE 6: Real 10x10 JVP Coupling Heatmaps (M3 vs M4) + Curvature Valley Visual
# =============================================================================
def make_fig6_jvp_heatmap_curvature() -> None:
    p_m3 = np.load(REPO_ROOT / "results/pilot_exp1_gauss/probes/probe_step_0001000.npz")
    p_m4 = np.load(REPO_ROOT / "results/pilot_exp1_gauss_m4_edm/probes/probe_step_0001000.npz")
    # Row-normalize each target bin b by its max abs influence so low/mid/high bins AND negative transfer pop equally!
    def _rownorm(M):
        out = M.copy()
        for r in range(out.shape[0]):
            s = max(float(np.abs(out[r]).max()), 1e-12)
            out[r] /= s
        return out
    M3_mat = _rownorm(p_m3["delta_L_val_eval_jvp"])
    M4_mat = _rownorm(p_m4["delta_L_val_eval_jvp"])

    fig = plt.figure(figsize=(11.6, 4.35), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.38], wspace=0.26)

    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    cmap = "RdBu_r"  # Blue = negative (helpful loss drop!), Red = positive (HARMFUL negative transfer!)

    for ci, (mat, ttl, col, sub) in enumerate([
        (M3_mat, "M3 Shared: 10×10 JVP Coupling", RED, "Row-normed: red = harmful cross-bin transfer"),
        (M4_mat, "M4 3-Tower: 10×10 JVP Coupling", TEAL, "Exact 0.000000 off-block interference"),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="equal")
        if ci == 1:
            for (s0, sz) in [(0, 3), (3, 4), (7, 3)]:
                ax.add_patch(plt.Rectangle((s0 - 0.5, s0 - 0.5), sz, sz, fill=False, edgecolor=INK, lw=1.5))
        ax.set_title(f"{ttl}\n({sub})", fontsize=8.0, fontweight="bold", color=col, pad=5)
        ax.set_xlabel("Source training bin a", fontsize=7.8)
        if ci == 0:
            ax.set_ylabel("Target validation bin b", fontsize=7.8, fontweight="bold")
        ax.set_xticks([0, 3, 6, 9])
        ax.set_yticks([0, 3, 6, 9])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")

    # Right panel: Curved Loss Valley Diagram with ZERO label overlap!
    ax_v = fig.add_subplot(gs[0, 2])
    gx = np.linspace(-2.2, 2.2, 220)
    gy = np.linspace(-1.2, 2.8, 220)
    X, Y = np.meshgrid(gx, gy)
    Z = 1.6 * (Y - 0.55 * X ** 2) ** 2 + 0.14 * (X - 1.5) ** 2
    ax_v.contourf(X, Y, np.log1p(Z), levels=18, cmap="Greys", alpha=0.20)
    ax_v.contour(X, Y, np.log1p(Z), levels=12, colors="#94A3B8", linewidths=0.65, alpha=0.68)

    x_s, y_s = -1.30, 0.55 * (-1.30) ** 2
    ax_v.scatter([x_s], [y_s], s=55, color=INK, zorder=6)
    ax_v.text(x_s - 0.08, y_s + 0.25, r"$\theta_\tau$", fontsize=9.0, fontweight="bold", color=INK)

    # 1-Step JVP linear tangent shoots straight out of the curved valley!
    _arr(ax_v, x_s, y_s, 0.95, -0.58, color=RED, lw=2.3, ls="--")
    ax_v.text(0.85, -0.92, "1-step JVP tangent\n(overshoots wall → RMSE 394–615)",
              ha="center", va="center", fontsize=7.1, fontweight="bold", color=RED,
              bbox=dict(boxstyle="round,pad=0.20", fc=RED_LIGHT, ec=RED, lw=0.7), zorder=7)

    xt_path = np.linspace(-1.30, 1.45, 80)
    yt_path = 0.55 * xt_path ** 2
    ax_v.plot(xt_path, yt_path, color=INK, lw=1.6, ls=":", label="True H=2k trajectory", zorder=4)
    xk = np.linspace(-1.30, -0.05, 30)
    yk = 0.55 * xk ** 2 + 0.03 * np.sin(8 * xk)
    ax_v.plot(xk, yk, color=TEAL, lw=3.0, label="K=50 Live-Adam shadow", zorder=5)
    _arr(ax_v, xk[-2], yk[-2], xk[-1] + 0.08, yk[-1] - 0.02, color=TEAL, lw=2.4)
    ax_v.scatter([1.45], [0.55 * 1.45 ** 2], s=60, marker="*", color=TEAL, zorder=6)
    ax_v.text(1.42, 1.42, r"$\theta_{\tau+H}$", fontsize=8.8, fontweight="bold", color=TEAL)

    ax_v.text(0.0, 2.38, "Calibrated K=50 Beats zero_pred (3/3)\nExp3: 0.547 vs 0.588  |  Raw K=50 recall: 5/25 → 14/25",
              ha="center", va="center", fontsize=7.0, fontweight="bold", color=TEAL,
              bbox=dict(boxstyle="round,pad=0.22", fc=TEAL_LIGHT, ec=TEAL, lw=0.8), zorder=7)

    ax_v.set(xlim=(-2.05, 2.05), ylim=(-1.22, 2.78), xticks=[], yticks=[])
    ax_v.set_title("Why 1-Step JVP Fails (C1+C3) & K=50 Fixes It", fontsize=8.3, fontweight="bold", color=INK, pad=5)
    ax_v.legend(frameon=True, facecolor="white", edgecolor=LINE, fontsize=6.9, loc="upper left", bbox_to_anchor=(0.01, 0.81))
    for sp in ax_v.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")

    save_both(fig, "pres_06_jvp_heatmap_curvature")


# =============================================================================
# FIGURE 7: Real CIFAR-10 Reverse-Denoising Filmstrip + Paired Copy Gallery + 384D Rank
# =============================================================================
def make_fig7_cifar_real_gallery() -> None:
    """Built once /tmp/cifar_vis_assets/*.npz are ready (real CIFAR-10 image & 384D proof!)."""
    req = [
        VIS_CACHE / "m2_unet_edm.npz",
        VIS_CACHE / "m2_unet_edm_tau_cand.npz",
        VIS_CACHE / "m2_unet_no_skip32_16.npz",
        VIS_CACHE / "m2_dit_edm.npz",
        VIS_CACHE / "w_dit_annealed.npz",
    ]
    if not all(p.exists() for p in req):
        missing = [p.name for p in req if not p.exists()]
        print(f"[SKIP fig7] Waiting for GPU assets: {missing}", flush=True)
        return

    d_u50 = np.load(VIS_CACHE / "m2_unet_edm.npz")
    d_ust = np.load(VIS_CACHE / "m2_unet_edm_tau_cand.npz")
    d_uns = np.load(VIS_CACHE / "m2_unet_no_skip32_16.npz")
    d_dit = np.load(VIS_CACHE / "m2_dit_edm.npz")
    d_w5k = np.load(VIS_CACHE / "w_dit_annealed.npz")

    # ------------------------------------------------------------------
    # Fig 7A: Real CIFAR-10 Heun-35 Reverse-Denoising Filmstrip (w_dit_annealed N=5k, KID=0.0309)
    # ------------------------------------------------------------------
    # Pick 4 cleanest, sharpest generated images (highest image std/contrast, non-copy)
    tx = d_w5k["traj_xhat_u8"]  # (16, 7, 32, 32, 3)
    sigmas = d_w5k["rec_sigmas"]  # (7,)
    # Score final frame visual sharpness via gradient energy
    finals = tx[:, -1].astype(np.float32) / 255.0
    sharp = np.abs(np.diff(finals, axis=1)).mean(axis=(1, 2, 3)) + np.abs(np.diff(finals, axis=2)).mean(axis=(1, 2, 3))
    top4_strip = np.argsort(-sharp)[:4]

    fig_strip, axes_s = plt.subplots(4, 7, figsize=(9.6, 4.4), dpi=300)
    plt.subplots_adjust(wspace=0.06, hspace=0.08)
    for r_i, s_idx in enumerate(top4_strip):
        for c_i in range(7):
            ax = axes_s[r_i, c_i]
            ax.imshow(tx[s_idx, c_i], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                lbl = "Clean" if sigmas[c_i] < 1e-4 else f"σ={sigmas[c_i]:.2g}"
                ax.set_title(lbl, fontsize=8.2, fontweight="bold", color=TEAL if c_i == 6 else INK, pad=4)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(TEAL if c_i == 6 else LINE)
                sp.set_linewidth(1.5 if c_i == 6 else 0.6)
    fig_strip.suptitle("Real CIFAR-10 Reverse-Denoising Trajectories (Heun-35, Annealed DiT-S/4 N=5k, KID=0.0309)",
                       fontsize=9.6, fontweight="bold", color=INK, y=0.98)
    save_both(fig_strip, "pres_07a_cifar_denoising_strip")

    # ------------------------------------------------------------------
    # Fig 7B: Real Paired-Latent Copying Gallery (N=1,000, EXACT same initial noise z0!)
    # Columns: [Nearest Train Image] | [U-Net 50k COPY] | [U-Net no_skip32+16] | [U-Net stop τ] | [DiT-S/4 50k]
    # ------------------------------------------------------------------
    # Select 5 unmistakable U-Net copies (lowest ratio = d1/d2, distinct nn1_idx!)
    order_copy = np.argsort(d_u50["ratio"])
    chosen_ids = []
    seen_nn = set()
    for idx in order_copy:
        nn_id = int(d_u50["nn1_idx"][idx])
        if nn_id not in seen_nn and d_u50["is_copy"][idx]:
            # Prefer examples where no_skip & DiT are NOT copying the same image!
            if (not d_uns["is_copy"][idx]) and (not d_dit["is_copy"][idx]):
                chosen_ids.append(int(idx))
                seen_nn.add(nn_id)
        if len(chosen_ids) == 5:
            break
    if len(chosen_ids) < 5:
        for idx in order_copy:
            nn_id = int(d_u50["nn1_idx"][idx])
            if nn_id not in seen_nn:
                chosen_ids.append(int(idx))
                seen_nn.add(nn_id)
            if len(chosen_ids) == 5:
                break

    fig_cp = plt.figure(figsize=(11.5, 4.75), dpi=300)
    gs_cp = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.22)

    # Left: 5x5 Real Image Comparison Grid
    gs_grid = gridspec.GridSpecFromSubplotSpec(5, 5, subplot_spec=gs_cp[0], wspace=0.07, hspace=0.26)
    col_specs = [
        ("Nearest Train\n(N=1k pool)", None, INK),
        ("U-Net 50k\n(3s: 16.9% flags)", d_u50, RED),
        ("U-Net no-skip\n(3s: 6.6%, -61%)", d_uns, TEAL),
        ("U-Net rollback\n(3s: 0.7%, -26×)", d_ust, INDIGO),
        ("DiT-S/4 50k\n(3s: 0.9% flags)", d_dit, TEAL),
    ]
    for r_i, idx in enumerate(chosen_ids):
        for c_i, (ctitle, ds, ccol) in enumerate(col_specs):
            ax = fig_cp.add_subplot(gs_grid[r_i, c_i])
            if c_i == 0:
                ax.imshow(d_u50["nn1_u8"][idx], interpolation="nearest")
            else:
                ax.imshow(ds["samples_u8"][idx], interpolation="nearest")
                rat_v = float(ds["ratio"][idx])
                is_c = bool(ds["is_copy"][idx])
                ax.set_xlabel(f"d₁/d₂={rat_v:.2f}", fontsize=6.2, color=RED if is_c else SLATE,
                              fontweight="bold" if is_c else "normal", labelpad=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(ctitle, fontsize=7.6, fontweight="bold", color=ccol, pad=4)
            for sp in ax.spines.values():
                sp.set_visible(True)
                if c_i == 1 and bool(d_u50["is_copy"][idx]):
                    sp.set_color(RED)
                    sp.set_linewidth(1.8)
                elif c_i in (2, 4):
                    sp.set_color(TEAL)
                    sp.set_linewidth(1.0)
                else:
                    sp.set_color(LINE)
                    sp.set_linewidth(0.7)

    # Right: Real 384D CIFAR-10 Singular-Value Collapse + 10-Class Representation Cosine Heatmap!
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_cp[1], height_ratios=[1.05, 1.0], hspace=0.38)

    # Top-right: 384D Mid-sigma Singular-Value Spectrum (showing U-Net collapsing straight onto DiT!)
    ax_sv = fig_cp.add_subplot(gs_r[0])
    for ds, lbl, col, ls in [
        (d_u50, "U-Net 50k (r_eff=118, high-rank skips)", RED, "-"),
        (d_ust, "U-Net stop τ (r_eff=41)", INDIGO, "--"),
        (d_uns, "U-Net no-skip32+16 (r_eff=32!)", TEAL, "-"),
        (d_dit, "DiT-S/4 50k (r_eff=28, global attn)", INK, "-."),
    ]:
        Zn, _ = unit_normalize_rows(torch.from_numpy(ds["reps_mid_tr"]))
        Zc = Zn - Zn.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(Zc).numpy()
        p = (sv ** 2) / max(float((sv ** 2).sum()), 1e-12)
        ax_sv.semilogy(np.arange(1, 101), np.clip(p[:100], 1e-5, 1.0), color=col, ls=ls, lw=1.9, label=lbl)
    ax_sv.set(xlim=(1, 100), ylim=(3e-4, 0.25), xlabel="384D Singular Mode Index k", ylabel="Variance Share (log)")
    ax_sv.set_title("Real 384D Mid-σ Spectrum: Cutting Skips Collapses U-Net onto DiT!",
                    fontsize=8.1, fontweight="bold", color=INK, loc="left", pad=4)
    ax_sv.legend(frameon=False, fontsize=6.8, loc="upper right")
    ax_sv.grid(color=LINE, lw=0.6)

    # Bottom-right: Side-by-side 384D Cosine-Similarity Heatmaps (U-Net 50k vs U-Net no-skip vs DiT-S/4)
    gs_gm = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_r[1], wspace=0.14)
    gram_cmap = LinearSegmentedColormap.from_list("cifar_gram", ["#0B132B", "#1C2541", "#0F6270", "#4CC9F0", "#FFFFFF"])
    for g_i, (ds, ttl, col) in enumerate([
        (d_u50, "U-Net 50k\n(r_eff=118)", RED),
        (d_uns, "no-skip32+16\n(r_eff=32)", TEAL),
        (d_dit, "DiT-S/4\n(r_eff=28)", INK),
    ]):
        ax_g = fig_cp.add_subplot(gs_gm[g_i])
        Z = torch.from_numpy(ds["reps_mid_tr"])
        lb = ds["labels_tr"]
        order = []
        for k in range(10):
            ids = np.where(lb == k)[0][:20]
            order.extend(ids.tolist())
        Zn, _ = unit_normalize_rows(Z[order])
        G = np.abs((Zn @ Zn.T).numpy())
        ax_g.imshow(G, cmap=gram_cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        ax_g.set_title(ttl, fontsize=7.4, fontweight="bold", color=col, pad=3)
        if g_i == 0:
            ax_g.set_ylabel("10-class |Z Zᵀ|", fontsize=7.2, fontweight="bold")
        for sp in ax_g.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")

    save_both(fig_cp, "pres_07b_cifar_copy_and_384d")


# =============================================================================
# FIGURE 8: DATA 8014 Course Alignment (HW1-HW4) & Complete 11-Trial Evolution Map
# =============================================================================
def make_fig8_course_roadmap() -> None:
    """Clean Swiss visual connecting Prof. Yi Ma's DATA 8014 pillars to our complete falsification-first trial chain."""
    fig, ax = plt.subplots(figsize=(11.8, 5.25), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # --- TOP BAND: Direct Alignment with Prof. Yi Ma's DATA 8014 Curriculum (Ch. 2-6 / HW1-HW4) ---
    ax.text(0.01, 0.968, "A. Direct Alignment with Prof. Yi Ma's DATA 8014 Curriculum (Deep Representation Learning)",
            fontsize=9.8, fontweight="bold", color=INK)
    ax.plot([0.01, 0.99], [0.942, 0.942], color=LINE, lw=0.9)

    pillars = [
        ("Ch. 2 / HW1 · Subspaces", "wang2026lowdim (JMLR 26)", "Gauss-LowRank (r=8)\n4× rank drop (78→20)\n97% output signal energy", TEAL, TEAL_LIGHT),
        ("Ch. 3 / HW2 · MMSE & §3.3", "buchanan2025edge (NeurIPS 25)", "30/30 τ_cand < τ_mem (+8.8k)\nR_0.5: 79 (0.5k)→287b (16k)\nJacobian drops 0.99→0.52", RED, RED_LIGHT),
        ("Ch. 4 / HW3 · MCR² & Risk", "yu2020learning (NeurIPS 20)", "Emergent 8×8 Gram blocks\nMid-σ ΔR = 69–70 bits\nRisk ≠ Sampler (C5)", INDIGO, "#EEF2FF"),
        ("Ch. 5–6 / HW4 · Bottlenecks", "Architecture & Rank", "DiT attn (r_eff=28) vs\nU-Net skips (r_eff=118)\nZero h1+h2 → rank 32", TEAL, TEAL_LIGHT),
    ]
    pw = 0.232
    for i, (tag, ref, body, col, bg) in enumerate(pillars):
        x = 0.012 + i * 0.248
        ax.add_patch(FancyBboxPatch((x, 0.675), pw, 0.245, boxstyle="round,pad=0.005,rounding_size=0.014",
                                    facecolor=bg, edgecolor=col, lw=1.05, zorder=2))
        ax.text(x + pw / 2, 0.885, tag, ha="center", va="center", fontsize=8.0, fontweight="bold", color=col, zorder=3)
        ax.text(x + pw / 2, 0.838, ref, ha="center", va="center", fontsize=6.7, color=SLATE, style="italic", zorder=3)
        ax.plot([x + 0.018, x + pw - 0.018], [0.812, 0.812], color=col, alpha=0.25, lw=0.8, zorder=3)
        ax.text(x + pw / 2, 0.742, body, ha="center", va="center", fontsize=7.1, color=INK, linespacing=1.32, zorder=3)

    # --- BOTTOM BAND: Full Falsification-First Trial-and-Error Evolution Across All 4 Tracks ---
    ax.text(0.01, 0.625, "B. Selected Falsification-First Intervention Families (Fresh Disjoint Seeds 201–205 / 201–203)",
            fontsize=9.8, fontweight="bold", color=INK)
    ax.plot([0.01, 0.99], [0.598, 0.598], color=LINE, lw=0.9)

    # Legend strip at top-right of Band B
    for lx, ltxt, lcol in [(0.62, "✗ Failed / Regressed", RED), (0.76, "△ Partial / Caveat", AMBER), (0.89, "✓ Verified Gain", TEAL)]:
        ax.text(lx, 0.570, ltxt, ha="left", va="center", fontsize=7.2, fontweight="bold", color=lcol)

    tracks = [
        (
            "1. Sharing\n& Order",
            [
                ("M3 Shared\nStep-0 86/20 → skip 108/326", RED, RED_LIGHT),
                ("M4 3-Tower (+200%)\n△ 2.5–2.9× early, 3× size", AMBER, "#FEF3C7"),
                ("M3SplitHead (+8.6%)\n△ 70→30, top-4 kurt ↑ (.353)", AMBER, "#FEF3C7"),
                ("Takeaway\nEarly speedup at readout", TEAL, TEAL_LIGHT),
            ],
        ),
        (
            "2. Noise\nWeighting",
            [
                ("Static Min-SNR-5\n✗ Bins 0/9 cut 461×/945×", RED, RED_LIGHT),
                ("Floored MSNR (c=.25)\n△ Halves tail lag (148→76)", AMBER, "#FEF3C7"),
                ("Annealed MSNR (Cos)\n✓ Best 3-sched KID (0.0354)", TEAL, TEAL_LIGHT),
                ("Boundary\nR_test ↑ (0/3), U-Net Cov ↓", SLATE, LIGHT_BG),
            ],
        ),
        (
            "3. Flags &\nBottleneck",
            [
                ("no_skip32 (h1, s201)\n✗ FAILS: 18.7→19.7% flags", RED, RED_LIGHT),
                ("skip32_drop05 (s201)\n✗ 22.5% | △ +stop 0.32%", AMBER, "#FEF3C7"),
                ("no_skip32+16 (h1+h2)\n✓ Rank 118→32, flags −61%", TEAL, TEAL_LIGHT),
                ("Causal τ_cand Rollback\n✓ 31/31 & 26× | ✗ DiT KID ↑", TEAL, TEAL_LIGHT),
            ],
        ),
        (
            "4. Dynamics\nForecast",
            [
                ("1-Step JVP Raw\n✗ RMSE 394–615", RED, RED_LIGHT),
                ("Causal-Cal. JVP\n✗ RMSE 0.69–0.81 > zero", RED, RED_LIGHT),
                ("Pow / Raw K=20,50\n△ Raw K20 edges zero Exp4", AMBER, "#FEF3C7"),
                ("K=50 Replay Shadow\n✓ Cal. RMSE (3/3), raw 2.8×", TEAL, TEAL_LIGHT),
            ],
        ),
    ]

    row_ys = [0.435, 0.305, 0.175, 0.045]
    row_h = 0.102
    xs_step = [0.125, 0.348, 0.571, 0.794]
    sw = 0.194

    for r_i, (r_lbl, steps) in enumerate(tracks):
        y = row_ys[r_i]
        # Left track label
        ax.text(0.014, y + row_h / 2, r_lbl, ha="left", va="center", fontsize=7.6, fontweight="bold", color=INK)
        for s_i, (txt, ec, fc) in enumerate(steps):
            x = xs_step[s_i]
            ax.add_patch(FancyBboxPatch((x, y), sw, row_h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                        facecolor=fc, edgecolor=ec, lw=1.0, zorder=2))
            lines = txt.split("\n")
            ax.text(x + sw / 2, y + row_h * 0.68, lines[0], ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color=ec if ec != SLATE else INK, zorder=3)
            ax.text(x + sw / 2, y + row_h * 0.28, lines[1], ha="center", va="center",
                    fontsize=6.5, color=INK, zorder=3)
            if s_i < 3:
                _arr(ax, x + sw + 0.003, y + row_h / 2, xs_step[s_i + 1] - 0.003, y + row_h / 2, color=MUTED, lw=1.25)

    save_both(fig, "pres_08_course_roadmap")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=None)
    args = ap.parse_args()
    fns = {
        1: make_fig1_arch_evolution,
        2: make_fig2_mcr2_manifold_gram,
        3: make_fig3_lowrank_cka_heatmaps,
        4: make_fig4_mem_rank_voronoi,
        5: make_fig5_noise_strip_weighting,
        6: make_fig6_jvp_heatmap_curvature,
        7: make_fig7_cifar_real_gallery,
        8: make_fig8_course_roadmap,
    }
    to_run = args.only if args.only else [1, 2, 3, 4, 5, 6, 7, 8]
    for k in to_run:
        fns[k]()
