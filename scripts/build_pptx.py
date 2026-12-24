"""Build the pure-English, visual-first, Swiss-Keynote DATA 8014 Final Presentation (.pptx).

Zero AI-template pastel box soup; zero formula walls!
- Pure white canvas (#FFFFFF), restrained 2-ink palette (Charcoal Ink #111827 + Deep Teal #0F6270,
  Terracotta Red #C0392B ONLY for anomalies/memorization/failure boundaries).
- 70-78% of every content slide is a commanding real visual (3D unit-sphere manifolds, 8x8 Gram
  heatmaps, 10x10 CKA & JVP heatmaps, singular-value explosion maps, real CIFAR-10 forward/reverse
  denoising strips, real paired-latent copying gallery, and clean architectural evolution diagrams).
- 2-3 ultra-concise, unboxed takeaways + subtle 1-line academic Setting & Condition footer.
- 100% pure English throughout all slides, tables, figures, and timed 10-minute presenter notes.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Sequence

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
V2_FIGS = ROOT / "results/figs/pres_v2"
BASE_FIGS = ROOT / "results/figs"
CIFAR = ROOT / "results/ext_cifar"
OUT_PPTX = ROOT / "docs/DATA8014_Final_Presentation.pptx"

# Restrained Swiss / Academic Keynote Palette
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x11, 0x18, 0x27)
BODY = RGBColor(0x37, 0x41, 0x51)
MUTED = RGBColor(0x6B, 0x72, 0x80)
HAIRLINE = RGBColor(0xE5, 0xE7, 0xEB)
SOFT_BG = RGBColor(0xF8, 0xFA, 0xFC)
TEAL = RGBColor(0x0F, 0x62, 0x70)
RED = RGBColor(0xC0, 0x39, 0x2B)
INDIGO = RGBColor(0x2C, 0x3E, 0x7B)

FONT = "Arial"


def load_live_wcifar() -> dict[str, str]:
    ev = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(str(CIFAR / "w_*/eval_metrics.csv")))],
        ignore_index=True,
    )
    out: dict[str, str] = {}
    vals: dict[str, float] = {}
    for arm, k in [
        ("w_unet_edm", "ue"),
        ("w_unet_minsnr", "um"),
        ("w_unet_annealed", "ua"),
        ("w_dit_edm", "de"),
        ("w_dit_minsnr", "dm"),
        ("w_dit_annealed", "da"),
    ]:
        s = ev[ev.arm == arm]
        km = float(s["kid"].mean())
        vals[k] = km
        out[f"{k}_kid"] = f"{km:.4f}"
        out[f"{k}_cov"] = f"{100 * s['coverage_k5'].mean():.1f}%"
        out[f"{k}_r"] = f"{s['R_test'].mean():.4f}"
    out["avg_edm"] = f"{0.5 * (vals['ue'] + vals['de']):.4f}"
    out["avg_min"] = f"{0.5 * (vals['um'] + vals['dm']):.4f}"
    out["avg_ann"] = f"{0.5 * (vals['ua'] + vals['da']):.4f}"
    return out


def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    top_line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.035)
    )
    top_line.fill.solid()
    top_line.fill.fore_color.rgb = TEAL
    top_line.line.fill.background()
    return slide


def add_header(slide, kicker: str, headline: str, num: str) -> None:
    tb = slide.shapes.add_textbox(Inches(0.50), Inches(0.16), Inches(11.65), Inches(0.76))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = kicker.upper()
    r0.font.name = FONT
    r0.font.size = Pt(9.2)
    r0.font.bold = True
    r0.font.color.rgb = TEAL

    p1 = tf.add_paragraph()
    p1.space_before = Pt(3)
    r1 = p1.add_run()
    r1.text = headline
    r1.font.name = FONT
    r1.font.size = Pt(18.5)
    r1.font.bold = True
    r1.font.color.rgb = INK

    nb = slide.shapes.add_textbox(Inches(12.20), Inches(0.26), Inches(0.633), Inches(0.36))
    ntf = nb.text_frame
    ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
    np0 = ntf.paragraphs[0]
    np0.alignment = PP_ALIGN.RIGHT
    nr = np0.add_run()
    nr.text = num
    nr.font.name = FONT
    nr.font.size = Pt(10.8)
    nr.font.color.rgb = MUTED

    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(0.95), Inches(12.333), Inches(0.012)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = HAIRLINE
    rule.line.fill.background()


def add_footer(slide, text: str) -> None:
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(7.04), Inches(12.333), Inches(0.010)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = HAIRLINE
    rule.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.50), Inches(7.09), Inches(12.333), Inches(0.34))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r0 = p.add_run()
    r0.text = "Setting & Condition: "
    r0.font.name = FONT
    r0.font.size = Pt(8.6)
    r0.font.bold = True
    r0.font.color.rgb = MUTED
    r1 = p.add_run()
    r1.text = text
    r1.font.name = FONT
    r1.font.size = Pt(8.6)
    r1.font.color.rgb = MUTED


def add_pic_fit(
    slide, img_path: Path, left: float, top: float, max_w: float, max_h: float
) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
        x = left
        y = top + (max_h - h) / 2.0
    else:
        h = max_h
        w = max_h * ratio
        x = left + (max_w - w) / 2.0
        y = top
    slide.shapes.add_picture(
        str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h)
    )


def add_takeaway_strip(
    slide,
    items: Sequence[tuple[str, str, RGBColor]],
    top: float = 5.95,
    height: float = 0.98,
    left: float = 0.50,
    total_w: float = 12.333,
    title_sz: float = 10.6,
    body_sz: float = 9.4,
) -> None:
    """Clean, unboxed editorial takeaway columns separated only by a thin left accent bar."""
    n = len(items)
    gap = 0.26
    col_w = (total_w - gap * (n - 1)) / n
    for i, (head, desc, accent) in enumerate(items):
        x = left + i * (col_w + gap)
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(x),
            Inches(top + 0.03),
            Inches(0.042),
            Inches(height - 0.10),
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(
            Inches(x + 0.13), Inches(top), Inches(col_w - 0.13), Inches(height)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = head
        r0.font.name = FONT
        r0.font.size = Pt(title_sz)
        r0.font.bold = True
        r0.font.color.rgb = accent

        p1 = tf.add_paragraph()
        p1.space_before = Pt(2.5)
        p1.line_spacing = 1.15
        r1 = p1.add_run()
        r1.text = desc
        r1.font.name = FONT
        r1.font.size = Pt(body_sz)
        r1.font.color.rgb = BODY


def add_open_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    font_sz: float = 9.8,
    accent_cols: dict[int, RGBColor] | None = None,
    verdict_col: int | None = None,
    pad_v: float = 0.04,
) -> None:
    """Clean Swiss academic open table (subtle header tint, crisp rows)."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = SOFT_BG
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.margin_left = c.margin_right = Inches(0.07)
        c.margin_top = c.margin_bottom = Inches(max(0.03, pad_v))
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(font_sz)
        r.font.bold = True
        r.font.color.rgb = INK

    ac = accent_cols or {}
    for i, row in enumerate(rows):
        bg = WHITE if i % 2 == 0 else SOFT_BG
        for j, val in enumerate(row):
            c = tbl.cell(i + 1, j)
            c.fill.solid()
            c.fill.fore_color.rgb = bg
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.07)
            c.margin_top = c.margin_bottom = Inches(pad_v)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.10
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_sz - 0.3)
            is_verdict = verdict_col is not None and j == verdict_col
            r.font.bold = (j == 0) or is_verdict
            if is_verdict:
                if val.startswith("✓"):
                    r.font.color.rgb = TEAL
                elif val.startswith("✗"):
                    r.font.color.rgb = RED
                else:
                    r.font.color.rgb = INDIGO
            else:
                r.font.color.rgb = ac.get(j, INK if j == 0 else BODY)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def build_deck() -> Path:
    wc = load_live_wcifar()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # =========================================================================
    # SLIDE 1: MINIMALIST GALLERY COVER (Left Title + Right Real 3D Manifold Hero)
    # =========================================================================
    s = new_slide(prs)
    tb = s.shapes.add_textbox(Inches(0.65), Inches(1.05), Inches(6.65), Inches(3.95))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "DATA 8014 (FALL 2026) · DEEP REPRESENTATION LEARNING"
    r0.font.name = FONT
    r0.font.size = Pt(11.0)
    r0.font.bold = True
    r0.font.color.rgb = TEAL

    p1 = tf.add_paragraph()
    p1.space_before = Pt(14)
    p1.line_spacing = 1.10
    r1 = p1.add_run()
    r1.text = "What Governs the\nTraining Dynamics of\nDiffusion Models?"
    r1.font.name = FONT
    r1.font.size = Pt(34)
    r1.font.bold = True
    r1.font.color.rgb = INK

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    p2.line_spacing = 1.24
    r2 = p2.add_run()
    r2.text = (
        "From High-Dimensional Representation Geometry\n"
        "(Low-Rank Compression, MCR², Voronoi Collapse)\n"
        "to Falsifiable Etiology & Causal Fixes"
    )
    r2.font.name = FONT
    r2.font.size = Pt(14.0)
    r2.font.color.rgb = BODY

    line1 = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(5.22), Inches(2.4), Inches(0.035)
    )
    line1.fill.solid()
    line1.fill.fore_color.rgb = TEAL
    line1.line.fill.background()

    ab = s.shapes.add_textbox(Inches(0.65), Inches(5.44), Inches(6.60), Inches(1.10))
    atf = ab.text_frame
    atf.word_wrap = True
    atf.margin_left = atf.margin_right = atf.margin_top = atf.margin_bottom = 0
    ap0 = atf.paragraphs[0]
    ar0 = ap0.add_run()
    ar0.text = "Yadong Liu   ·   Siyi Qian   ·   Wenzhe Wang"
    ar0.font.name = FONT
    ar0.font.size = Pt(13.5)
    ar0.font.bold = True
    ar0.font.color.rgb = INK
    ap1 = atf.add_paragraph()
    ap1.space_before = Pt(7)
    ar1 = ap1.add_run()
    ar1.text = "Instructor: Prof. Yi Ma   |   390 Locked + 199 Fresh Fits + 120 Forks"
    ar1.font.name = FONT
    ar1.font.size = Pt(10.8)
    ar1.font.color.rgb = MUTED

    # Right hero visual: Real 3D unit-sphere MCR² manifold & Gram preview
    add_pic_fit(s, V2_FIGS / "pres_02_mcr2_manifold_gram.png", 7.45, 0.90, 5.45, 5.45)
    cap = s.shapes.add_textbox(Inches(7.45), Inches(6.46), Inches(5.45), Inches(0.50))
    ctf = cap.text_frame
    ctf.word_wrap = True
    ctf.margin_left = ctf.margin_right = ctf.margin_top = ctf.margin_bottom = 0
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    cr = cp.add_run()
    cr.text = (
        "Illustrative single-run 3D unit-sphere clusters & 8×8 block-structured Gram "
        "matrix from pure EDM denoising."
    )
    cr.font.name = FONT
    cr.font.size = Pt(9.2)
    cr.font.color.rgb = MUTED

    set_notes(
        s,
        """[0:00-0:35] Good afternoon Prof. Ma and everyone. Today we present our DATA 8014 final project: "What Governs the Training Dynamics of Diffusion Models?"
The figure on the right previews our core representation-learning diagnostic: even trained purely with EDM denoising MSE and zero explicit MCR² regularization, a diffusion denoiser exhibits emergent 8x8 class-block structure at intermediate noise—while memorizing trajectories show rising low-noise coding rates and local Jacobian flattening.""",
    )

    # =========================================================================
    # SLIDE 2: DATA 8014 COURSE ALIGNMENT & INTERVENTION FAMILIES
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "01 · DATA 8014 Course Alignment & Trial Chain",
        "Mapping Prof. Yi Ma's Curriculum (Ch. 2–6, HW1–4) to Selected Intervention Families",
        "2 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_08_course_roadmap.png", 0.45, 1.02, 12.43, 4.92)
    add_takeaway_strip(
        s,
        [
            (
                "Direct DATA 8014 Fit (Top)",
                "Connects diffusion anomalies to Ch. 2–6 / HW1–4: low-rank subspaces (wang2026lowdim), edge of memorization (buchanan2025edge), emergent MCR² (yu2020learning), and skip bottlenecks.",
                TEAL,
            ),
            (
                "Falsification-First Chain (Bottom)",
                "Explicitly reports failed arms (no_skip32, cal. JVP, power-law shadow) alongside partial steps (Floored MSNR, skip32_drop05) and verified gains.",
                RED,
            ),
            (
                "Disjoint Seed Discipline",
                "390 locked confirmation runs (101–105 / 101–103) diagnose anomalies; 199 fresh extension fits + 120 forks use distinct seed IDs (201–205 / 201–203).",
                INK,
            ),
        ],
        top=6.00,
        height=0.98,
        title_sz=10.2,
        body_sz=8.9,
    )
    add_footer(
        s,
        "All fresh-seed interventions (failed arms and verified gains) are paired against minimal counterfactuals (zero_pred, vanilla EDM/U-Net); full 14-item ledger on Slide 16.",
    )
    set_notes(
        s,
        """[0:35-1:15] Before diving into results, this roadmap shows how our work connects to Prof. Ma's DATA 8014 curriculum and lays out our selected falsification-first intervention families (with the complete 14-intervention ledger on Slide 16).
The top row maps our four modules to Chapters 2–6 and Homeworks 1–4: low-rank subspaces (wang2026lowdim), the edge of memorization (buchanan2025edge), emergent MCR² coding-rate reduction (yu2020learning), and architectural skip bottlenecks.
The bottom row transparently traces failed arms, partial steps, and verified fresh-seed gains.""",
    )

    # =========================================================================
    # SLIDE 3: ARCHITECTURE & VERSION EVOLUTION (Visual Framework Diffs)
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "02 · Task & Version Evolution",
        "Architecture Ladder: Exact Structural Changes Across Versions",
        "3 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_01_arch_evolution.png", 0.45, 1.04, 12.43, 4.82)
    add_takeaway_strip(
        s,
        [
            (
                "64D Synthetic Controls",
                "Covariance-matched Gauss vs. NonGauss-4thPair (exact posterior m*), plus LowRank (r=8) & GMM-Cross (K=8); 30k Adam 1e-3.",
                INK,
            ),
            (
                "FLOPs-Matched CIFAR-10",
                "UNet32 (11.61M, 1.51 GMACs) vs. DiT-S/4 (25.04M, 1.40 GMACs); N in {1k, 5k, 10k, 40k}, 50k BF16.",
                TEAL,
            ),
            (
                "4-Tier Seed Separation",
                "Seed 0 freeze -> 101–105 / 101–103 (4 SHA-256 locks) -> fresh 201–205 / 201–203 + codex/siyi 301–613.",
                INDIGO,
            ),
        ],
        top=5.96,
        height=0.98,
        title_sz=10.4,
        body_sz=9.2,
    )
    add_footer(
        s,
        "Unified EDM preconditioning (E_q[w_F]=1); CIFAR-10 32x32 with no horizontal flips (shared test references across seeds); FP32 Heun-35 & offline InceptionV3.",
    )
    set_notes(
        s,
        """[1:15-1:55] This diagram shows the exact structural diffs across our model versions.
On top is our 64D synthetic ladder: moving from linear M1 to shared MLP M3, we test M3SplitHead—splitting only the final linear readout head for +8.6% parameters—against the full 3-tower M4 (+200% parameters).
On the bottom are our FLOPs-matched CIFAR-10 backbones: UNet32 has two spatial skip highways at 32x32 (h1) and 16x16 (h2) bypassing its 8x8 bottleneck, whereas DiT-S/4 uses 4x4 patchification with zero spatial skips. We zero U-Net's spatial skips at matched nominal 11.61M parameters to test the bottleneck effect.""",
    )

    # =========================================================================
    # SLIDE 4: FOUR STARK ANOMALIES — MINIMALIST KEYNOTE STAT BOARD
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "03 · Status Quo & Four Anomalies",
        "Four Confirmation & Controlled Anomalies That Break Single-Factor Theories",
        "4 / 17",
    )

    h_div = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(3.96), Inches(12.333), Inches(0.012)
    )
    h_div.fill.solid()
    h_div.fill.fore_color.rgb = HAIRLINE
    h_div.line.fill.background()
    v_div = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(6.66), Inches(1.22), Inches(0.012), Inches(5.55)
    )
    v_div.fill.solid()
    v_div.fill.fore_color.rgb = HAIRLINE
    v_div.line.fill.background()

    anomalies = [
        (
            0.55,
            1.28,
            "86/20 → 108/326",
            RED,
            "1. Step-0 Inflation, Sampling Variance & Order",
            "Step-0 half-times appear inverted (86 vs. 20) via random-output inflation, yet flip back to 108 vs. 326 under fixed skip baselines. Still, matched-loss qw slows M3 to 192 steps and reversed identical noise multisets diverge (0.81 vs. 2.26, 3s; 2.09, 6s).",
        ),
        (
            6.95,
            1.28,
            "+0.017 vs. −0.012",
            TEAL,
            "2. Static Min-SNR Flips Sign Across Backbones",
            "At CIFAR-10 N=5k, Min-SNR-5 hurts U-Net KID (0.037 -> 0.055, 3/3) yet helps DiT-S/4 (0.045 -> 0.033, 3/3)—while scalar R_test worsens on both.",
        ),
        (
            0.55,
            4.20,
            "17.1% vs. 1.2%",
            RED,
            "3. Matched-FLOPs Backbones Split 14.6× on Flags",
            "At CIFAR-10 N=1k, smaller UNet32 (11.6M) flags 17.1% pixel near-neighbors (p < 1.35×10⁻¹¹²), while DiT-S/4 (25.0M) stays near the nominal 1% false-positive rate (1.2%).",
        ),
        (
            6.95,
            4.20,
            "RMSE 288–712",
            INDIGO,
            "4. 1-Step JVP Fails Magnitude Yet Ranks Direction",
            "1-step JVP explodes on RMSE across all 5 cohorts and leaves 41/50 overfitters uncorroborated, yet beats local trends on Spearman ordering in 4/5 cohorts (up to +0.55).",
        ),
    ]
    for x, y, big_num, col, title, desc in anomalies:
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(5.85), Inches(2.45))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = big_num
        r0.font.name = FONT
        r0.font.size = Pt(32)
        r0.font.bold = True
        r0.font.color.rgb = col

        p1 = tf.add_paragraph()
        p1.space_before = Pt(8)
        r1 = p1.add_run()
        r1.text = title
        r1.font.name = FONT
        r1.font.size = Pt(13.5)
        r1.font.bold = True
        r1.font.color.rgb = INK

        p2 = tf.add_paragraph()
        p2.space_before = Pt(6)
        p2.line_spacing = 1.28
        r2 = p2.add_run()
        r2.text = desc
        r2.font.name = FONT
        r2.font.size = Pt(11.0)
        r2.font.color.rgb = BODY

    add_footer(
        s,
        "Anomalies 2–4 & qw come from the 390-run locked release (101–105 / 101–103); skip-reference reproductions (101–105) & order reversal (401–406) come from codex/siyi.",
    )
    set_notes(
        s,
        """[1:55-2:35] Across the locked confirmation archive and complementary 64D controls, four stark anomalies break any single-factor explanation:
First, apparent step-0 spectral inversion (86 vs. 20) reflects random-output inflation and flips back to 108 vs. 326 under fixed skip baselines, yet expectation-preserving sampling controls still slow M3 to 192 steps and reversing an identical noise multiset splits spectral error (0.81 vs. 2.26 on 3 seeds; 2.09 on 6 seeds).
Second, static Min-SNR-5 hurts U-Net KID by +0.017 yet improves DiT by -0.012, while worsening scalar test risk on both.
Third, at CIFAR-10 N=1k, the smaller 11.6M U-Net flags 17.1% pixel near-neighbors—14.6x more than 25M DiT-S/4 (all three Fisher p < 1.35e-112).
Fourth, 1-step JVP explodes to RMSE 288–712 yet wins Spearman directional ordering on 4/5 cohorts.""",
    )

    # =========================================================================
    # SLIDE 5: REAL DENOISING FILMSTRIP + CLEAN VISUAL DEFINITIONS
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "04 · Denoising Regimes & Exact Criteria",
        "Real CIFAR-10 Reverse-Denoising Trajectories & Implemented Event Criteria",
        "5 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_07a_cifar_denoising_strip.png", 0.45, 1.04, 12.43, 4.55)
    add_takeaway_strip(
        s,
        [
            (
                "Three Noise Regimes",
                "High σ > 10: suppress orthogonal noise; Mid σ ≈ 0.5–3: class cluster formation (MCR² peak); Low σ < 0.2: detail polish or local memorization.",
                TEAL,
            ),
            (
                "Scale-Free DATA 8014 Probes",
                "Unit-normalized pre-readout features (ε=0.5): Coding Rate R_0.5 (volume), MCR² ΔR_0.5 (separation), spectral-entropy rank r_eff.",
                INK,
            ),
            (
                "Implemented Event Criteria",
                "τ_50 (3 pts ≤50% ref) · τ_gen (≤15% syn / 25% CIFAR) · τ_cand (3 intervals train↓, val↑) · τ_mem (≥3%, p<10⁻³, uniq≥0.5).",
                INDIGO,
            ),
        ],
        top=5.72,
        height=1.22,
        title_sz=10.4,
        body_sz=9.1,
    )
    add_footer(
        s,
        "Top: illustrative Heun-35 one-step predictions x̂₀(x_σ, σ) from Annealed DiT-S/4 (N=5k, s201, viz. schedule [0.002,80]; full-eval KID 0.0309); CIFAR features at 384D.",
    )
    set_notes(
        s,
        """[2:35-3:15] Instead of a wall of equations, look directly at illustrative Heun-35 reverse-denoising predictions x-hat-zero from our CIFAR-10 DiT model.
At high noise (sigma > 10), the denoiser suppresses orthogonal noise; in the mid-noise transition (sigma ~ 0.5–3), object geometry and class clusters form—right where MCR² peaks; at low noise (sigma < 0.35), it refines fine texture or risks local memorization.
Below are our three scale- and rotation-invariant representation probes on the unit sphere (coding rate R_0.5, MCR² ΔR_0.5, and spectral-entropy rank r_eff) and the implemented event criteria used across every experiment.""",
    )

    # =========================================================================
    # SLIDE 6: PROF. YI MA HIGHLIGHT I — 3D MANIFOLDS + 8x8 GRAM HEATMAP
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "05 · DATA 8014 Ch. 4 / HW3 · Emergent MCR²",
        "Pure EDM Denoising Exhibits 3D Clusters & 8×8 Block-Structured MCR²",
        "6 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_02_mcr2_manifold_gram.png", 0.45, 1.02, 12.43, 4.92)
    add_takeaway_strip(
        s,
        [
            (
                "3D Unit-Sphere Separation",
                "Raw noisy input (left) and frozen random M2b (middle) tangle all 8 classes; trained M3 (right) separates them into 8 distinct class clusters.",
                TEAL,
            ),
            (
                "Emergent 8×8 Gram Blocks",
                "Class-sorted cosine similarity |Z̃Z̃ᵀ| forms 8 visible class blocks with zero MCR² loss (5-seed R1: ΔR_0.5 = 68.8–70.4 bits).",
                INK,
            ),
            (
                "6× Lower M3 Excess Risk",
                "End-to-end training lowers M3 excess denoising risk 6× relative to frozen M2b (0.0094 vs. 0.0576, ΔR = 40.4 bits).",
                TEAL,
            ),
        ],
        top=6.00,
        height=0.98,
        title_sz=10.3,
        body_sz=9.0,
    )
    add_footer(
        s,
        "Single-run illustration on GMM-Cross (64D, K=8, mid-σ bin 4; 1,280 PCA pts & 280x280 |Z̃Z̃ᵀ|); quantitative means from 5 fresh seeds 201–205.",
    )
    set_notes(
        s,
        """[3:15-4:05] This slide connects directly to Prof. Ma's MCR² coding-rate reduction principle (yu2020learning, Chapter 4 and HW3).
At mid-noise bin 4 on 64D 8-cluster GMM-Cross, both raw inputs (left) and frozen random features M2b (middle) mix all eight classes together.
Once we train M3 end-to-end with pure EDM denoising MSE—no labels and no explicit MCR² loss—its pre-readout features separate into 8 clusters on the unit sphere and exhibit 8 visible class blocks in cosine similarity, reaching ΔR_0.5 = 68.8–70.4 bits across 5 fresh seeds and lowering M3 excess risk 6x.""",
    )

    # =========================================================================
    # SLIDE 7: PROF. YI MA HIGHLIGHT II — LOW-RANK SPECTRUM + 10x10 CKA + SPLITHEAD
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "06 · DATA 8014 Ch. 2 / HW1 (wang2026lowdim)",
        "4× High-Noise Rank Compression & 10×10 Cross-Scale CKA Heatmaps",
        "7 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_03_lowrank_cka_heatmaps.png", 0.45, 1.04, 12.43, 4.80)
    add_takeaway_strip(
        s,
        [
            (
                "Low-Rank Filtering (wang2026lowdim)",
                "On rank-8 data, frozen M2b retains high-noise variance (r_eff=78, 46% output signal energy); trained M3 cuts rank 4× (r_eff=20, 97% output energy, 14× lower M3 risk 0.0053).",
                TEAL,
            ),
            (
                "10×10 Cross-Scale CKA",
                "Shared M3 couples bins 0–6 globally (CKA -> 0.90); 3-tower M4 splits into 3 clean diagonal blocks (LowRank CKA 0.36 vs. 0.63).",
                INK,
            ),
            (
                "+8.6% SplitHead & Caveat",
                "Splitting ONLY the linear readout achieves leading τ_50 of 30/22 vs. M4's 32/18 (+200%), but hard switching worsens top-4 kurtosis RMSE (0.113->0.353).",
                RED,
            ),
        ],
        top=5.92,
        height=1.04,
        title_sz=10.2,
        body_sz=8.9,
    )
    add_footer(
        s,
        "Single-run illustrations (5-seed R1/S-W means on 201–205): left = Gauss-LowRank (r=8) top-32 singular modes; right = GMM-Cross 10x10 linear CKA.",
    )
    set_notes(
        s,
        """[4:05-4:55] Our second representation heatmap pair illustrates two structural findings.
On the left, on rank-8 data embedded in 64D, frozen M2b retains high-noise orthogonal variance (effective rank 78, 46% output signal energy), whereas trained M3 lowers rank 4x to 20 (remaining above 8 due to cross-scale sharing) while placing 97% of denoiser output energy in the signal subspace and cutting M3 risk 14x, consistent with wang2026lowdim.
On the right, 10x10 cross-scale CKA shows shared M3 coupling bins 0–6 globally while 3-tower M4 specializes into three diagonal blocks. Splitting only the final readout head (+8.6% params) achieves leading τ_50 of 30/22 vs M4's 32/18, though hard switching degrades top-4 kurtosis RMSE.""",
    )

    # =========================================================================
    # SLIDE 8: REAL CIFAR-10 NOISING STRIP + WEIGHTING SUPPRESSION + ANNEALING
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "07 · Diagnostics & Trial Chain II: Noise Weighting",
        "Real 10-Bin Strip Exposes 461×/945× Endpoint Suppression; Annealed Wins Mean KID",
        "8 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_05_noise_strip_weighting.png", 0.45, 1.00, 12.43, 5.02)
    add_takeaway_strip(
        s,
        [
            (
                "Visual Etiology (Top + Mid)",
                "Static Min-SNR-5 puts 91.9% integral mass on bins 3–5, cutting mean weights 461× in bin 0 and 945× in bin 9 vs. EDM, degrading U-Net.",
                RED,
            ),
            (
                "Trial Chain: Floored → Annealed",
                "Floored MSNR (c_min=0.25) halves tail lag (148->76); Cosine-Annealed MSNR (E[w_F]=1) wins 64D R_test (6 arms) while retaining early tail lag.",
                TEAL,
            ),
            (
                "3-Schedule CIFAR Win & Limit",
                f"Lowest 3-schedule mean Heun KID ({wc['avg_ann']}, Cov 40.0%): U-Net 3/3 vs. Min-SNR, 2/3 vs. EDM; DiT 3/3 vs. EDM, 2/3 vs. Min-SNR; limit: 0/3 vs. EDM on R_test.",
                INK,
            ),
        ],
        top=6.08,
        height=0.90,
        title_sz=10.1,
        body_sz=8.8,
    )
    add_footer(
        s,
        "Top: real CIFAR-10 images across 10 EDM bins; middle: bin-center w_F(σ_b) (annotations give exact bin-averaged suppression); bottom-right: N=5k, 3 seeds 201–203.",
    )
    set_notes(
        s,
        """[4:55-5:45] This slide explains why static Min-SNR-5 flips sign between U-Net and DiT.
Aligned under two real CIFAR-10 10-bin noising strips, exact bin integration shows Min-SNR-5 puts 91.9% of total weight onto bins 3–5, cutting mean residual weights 461x in fine-texture bin 0 and 945x in global-layout bin 9 relative to uniform EDM—damaging U-Net.
Floored MSNR halves synthetic tail lag, and Cosine-Annealed MSNR—keeping E[w_F]=1—restores uniform endpoint weighting late in training. Across 3 paired CIFAR-10 seeds, Annealed MSNR achieves the lowest mean Heun-35 KID among the three tested schedules on both U-Net (0.0381) and DiT (0.0327, mean 0.0354), while we honestly note it trails pure EDM 0/3 on scalar R_test.""",
    )

    # =========================================================================
    # SLIDE 9: EDGE OF MEMORIZATION — CODING-RATE REBOUND + LOCAL FLATTENING
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "08 · DATA 8014 §3.3 / HW2 (buchanan2025edge)",
        "Memorizing Trajectories Rebound in Coding Rate & Flatten Locally Around Training Points",
        "9 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_04_mem_rank_voronoi.png", 0.45, 1.04, 12.43, 4.82)
    add_takeaway_strip(
        s,
        [
            (
                "Left: Rebound Before τ_cand",
                "On N=256, R_0.5 drops to 78.6 bits at 0.5k, already rebounds to 126.8 by τ_cand=1k, peaks at 287.1 (16k), and finishes at 284.5 (gap +22.6; max +34.7 at 8k).",
                RED,
            ),
            (
                "Mid: PCA Split & Local Flattening",
                "Train & val overlap at 1k then separate in 2D PCA by 30k as 4-probe training Jacobian RMS falls 0.99->0.52 (consistent with local flattening).",
                INK,
            ),
            (
                "Right: Offline Rollback Clears 31/31",
                "30/30 copying runs trigger τ_cand beforehand (+8.8k; 7/60 show all 3 events). Rollback clears 31/31 positives (47.9%->1.2% τ_cand / 0.5% val-min); only τ_cand leaves N=5k at 30k.",
                TEAL,
            ),
        ],
        top=5.94,
        height=1.02,
        title_sz=10.2,
        body_sz=8.9,
    )
    add_footer(
        s,
        "Left/Mid: single-run illustration on NonGauss (w=512, bin 1, M=256); Right: 5-seed means on 201–205 (40 runs; risk cut up to 34.6×; nominal 73–93% update savings).",
    )
    set_notes(
        s,
        """[5:45-6:35] Now we examine the edge of memorization (buchanan2025edge and textbook §3.3) in representation space.
On N=256, low-noise coding rate compresses to 78.6 bits at step 500, already begins rebounding to 126.8 bits by candidate onset τ_cand=1k, peaks at 287.1 bits at 16k (with maximal train-val gap +34.7 bits at 8k), and ends at 284.5 bits.
In the middle 2D PCA plots, train and validation points separate by 30k while 4-probe training Jacobian RMS drops from 0.99 to 0.52—consistent with local flattening around memorized examples. All 30/30 copying runs triggered τ_cand beforehand (median lead 8.8k), and offline rollback clears all 31/31 detector-positive final runs (47.9% down to 1.2% at τ_cand and 0.5% at val-min), with only τ_cand leaving the N=5k control at 30k.""",
    )

    # =========================================================================
    # SLIDE 10: SELECTED CIFAR-10 DISCORDANT GALLERY + 384D RANK COLLAPSE
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "09 · DATA 8014 Ch. 5 / HW4 (Skip Bottlenecks)",
        "Selected Seed-201 Discordant Gallery & 384D Spectrum Reduction Onto DiT",
        "10 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_07b_cifar_copy_and_384d.png", 0.45, 1.02, 12.43, 4.90)
    add_takeaway_strip(
        s,
        [
            (
                "Left: Selected Seed-201 Examples",
                "Five discordant seed-201 latents (viz. schedule [0.002,80]): vanilla U-Net produces flagged near-neighbors (d₁/d₂=0.52–0.56), while no-skip, rollback, and DiT are unflagged.",
                RED,
            ),
            (
                "Right: 384D Rank Drops 3.67×",
                "At nominal 11.61M params, zeroing h1+h2 lowers U-Net rank onto DiT (r_eff: 118->32 ≈ 28), cutting pixel flags 61%, R_test 41%, Cov +4.0 pp (3/3).",
                TEAL,
            ),
            (
                "Paired s201 Gates & Limits",
                "On s201 (vanilla 18.74%, KID 0.0770), single h1 cut (19.66%) & Dropout(0.5) (22.54%) fail at 50k (drop05+rollback: 0.32%, 0.0721); τ_cand rollback hurts DiT (0.095).",
                INK,
            ),
        ],
        top=5.98,
        height=1.00,
        title_sz=10.2,
        body_sz=8.9,
    )
    add_footer(
        s,
        "CIFAR-10 N=1k, fresh seeds 201–203; gallery uses 256-latent viz. schedule [0.002,80] while headers & metrics come from full 5k-latent [0.004,160] eval (Table 10).",
    )
    set_notes(
        s,
        """[6:35-7:30] Here is our main natural-image skip-bottleneck result on CIFAR-10 N=1,000.
On the left are five selected seed-201 discordant examples illustrating detector outcomes (generated under a 256-latent visualization schedule): vanilla U-Net produces flagged near-neighbors (d1/d2 = 0.52–0.56), while dual-skip removal, rollback, and DiT produce unflagged outputs.
On the right, matched 384D singular-value spectra quantify the full 3-seed evaluation: vanilla U-Net sits at rank 118, while zeroing both h1 and h2 at matched nominal 11.61M parameters lowers U-Net's rank 3.67x onto DiT (32 vs 28), cutting pixel flags 61%, R_test 41%, and raising Coverage +4.0 pp across 3/3 seeds. On seed 201 (paired vanilla 18.74%), single h1 removal (19.66%) and dropout (22.54%) failed to reduce 50k flags.""",
    )

    # =========================================================================
    # SLIDE 11: 10x10 JVP HEATMAPS + REPLAY-ASSISTED SHADOW ROLLOUTS
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "10 · Diagnostics & Trial Chain IV: Forecasting",
        "Weighted-Loss 10×10 JVP Heatmaps & 20/50-Step Replay-Assisted Rollouts",
        "11 / 17",
    )
    add_pic_fit(s, V2_FIGS / "pres_06_jvp_heatmap_curvature.png", 0.45, 1.04, 12.43, 4.78)
    add_takeaway_strip(
        s,
        [
            (
                "Left + Mid: 10×10 Loss JVP",
                "Weighted-loss JVP (delta_L_val_eval_jvp, seed 0): shared M3 leaks across scales (red), while 3-tower M4 yields a 10×10 matrix with 3 diagonal blocks (0.000000 off-block).",
                INK,
            ),
            (
                "Comparison Against Zero Baseline",
                "Raw JVP (394–615), cal. JVP (0.69–0.81), and power-law K=50 (13.6–19.8) all lose to zero_pred (0.59–0.74); raw K=20 narrowly beats zero on Exp. 4 (0.602 vs. 0.604).",
                RED,
            ),
            (
                "Cal. K=50 RMSE & Raw 2.8× Recall",
                "Calibrated K=50 replay beats zero RMSE on 3/3 cohorts (zero-relative skill +0.056..+0.135); raw K=50 separately lifts windowed overfit recall 2.8× (5->14/25). Limit: privileged RNG; AUROC 0.60 vs. 0.94 (10/30 runs).",
                TEAL,
            ),
        ],
        top=5.90,
        height=1.06,
        title_sz=10.2,
        body_sz=8.8,
    )
    add_footer(
        s,
        "Left/Mid: seed-0 Gauss-Spec step 1k weighted-loss JVP; Right: Module S-P on 5 fresh seeds 201–205 (reusing Adam state + RNG stream; nominal 50/2000 update ratio).",
    )
    set_notes(
        s,
        """[7:30-8:20] Our fourth module examines why 1-step JVP explodes on magnitude yet succeeds on directional ordering.
The seed-0 10x10 weighted-loss JVP matrices on the left visualize cross-scale sharing: shared M3 exhibits cross-bin negative transfer in red, whereas 3-tower M4 yields a 10x10 matrix with three diagonal blocks and exact zeros off-block.
On the right, 99.6% of eligible pilot mode-bin finite-step residuals are positive and Adam momentum rotates updates nearly orthogonal to fresh gradients (cos=0.072). On fresh seeds, raw JVP, calibrated JVP, and power-law K=50 all lose to zero_pred; raw K=20 narrowly edges zero on Exp. 4. Only causally calibrated K=50 replay-assisted rollouts beat zero in mean RMSE across all 3 cohorts (zero-relative skill +0.056 to +0.135), while uncalibrated raw K=50 rollouts separately raise windowed overfit corroboration 2.8x (5/25 to 14/25).""",
    )

    # =========================================================================
    # SLIDE 12: UNIFIED DATA 8014 REPRESENTATION PICTURE
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "11 · DATA 8014 Synthesis",
        "Compression vs. De-Compression Diagnostics & Four Targeted Interventions",
        "12 / 17",
    )
    add_pic_fit(s, BASE_FIGS / "unified_mechanism.png", 0.45, 1.04, 12.43, 4.74)
    add_takeaway_strip(
        s,
        [
            (
                "Ch. 2 & HW1–3: Compression",
                "Generalizing denoisers reduce high-noise rank 4× (wang2026lowdim) and exhibit emergent mid-σ MCR² ΔR_0.5 (yu2020learning, 8×8 blocks).",
                TEAL,
            ),
            (
                "Ch. 5 & HW4: Skip Bottlenecks",
                "DiT global attention yields low rank (r_eff=28); U-Net skips yield high rank (r_eff=118); zeroing h1+h2 closes most of the rank gap (32).",
                INK,
            ),
            (
                "Book §3.3: De-Compression",
                "Memorizing runs rebound in low-σ coding rate and flatten locally (buchanan2025edge); fixed-weight ODE vs. SDE separates MSE risk from sample quality.",
                RED,
            ),
        ],
        top=5.88,
        height=1.06,
        title_sz=10.3,
        body_sz=9.1,
    )
    add_footer(
        s,
        "Connects Prof. Yi Ma's DATA 8014 pillars to empirical diagnostics and targeted interventions; isolating direct causal mediation by coding rate remains open.",
    )
    set_notes(
        s,
        """[8:20-9:05] This synthesis diagram connects our empirical findings directly to Deep Representation Learning.
Across controlled synthetic distributions and CIFAR-10, generalizing trajectories align with low-dimensional compression—4x high-noise rank drop and emergent mid-noise MCR² separation—whereas memorizing trajectories rebound in low-noise coding rate and flatten locally. These geometric diagnostics motivate the four targeted interventions below, while isolating direct causal mediation by coding rate remains an open problem.""",
    )

    # =========================================================================
    # SLIDE 13: CLEAN SWISS DECISION PLAYBOOK & HONEST BOUNDARIES
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "12 · Conclusion & Practical Playbook",
        "Four Targeted Interventions, Fresh-Seed Gains & Honest Operating Boundaries",
        "13 / 17",
    )

    add_open_table(
        s,
        0.50,
        1.14,
        12.333,
        4.28,
        ["Intervention", "When to Use", "Verified Fresh-Seed Gain", "Explicit Operating Boundary"],
        [
            [
                "Annealed MSNR\n(Cosine Weighting)",
                "Multi-scale weighting across backbones",
                f"Lowest 64D R_test (6 arms); lowest 3-schedule CIFAR KID on BOTH U-Net ({wc['ua_kid']}) & DiT ({wc['da_kid']}; mean {wc['avg_ann']})",
                f"Trails pure EDM on CIFAR R_test (0/3 on both); retains 64D early tail lag (146–148); U-Net Cov {wc['ua_cov']} vs. {wc['ue_cov']}",
            ],
            [
                "Dual-Skip Cut\n(no-skip32+16)",
                "Small/medium-N U-Nets with high flag risk",
                "Nominal 11.61M cut lowers rank 3.67× (118->32 ≈ DiT 28), cuts pixel flags 61%, R_test 41%, Cov +4.0 pp (3/3)",
                "h1-only fails on s201 (18.7->19.7%); no h2-only control; residual 6.6% vs. DiT 0.9% gap",
            ],
            [
                "Offline τ_cand\nRollback",
                "Fast-memorizing regimes (MLPs, high-skip U-Nets)",
                "Clears 31/31 syn positives (47.9->1.2% τ_cand / 0.5% val-min) & cuts U-Net flags 26× (0.66%; 83% nominal savings)",
                "Do NOT apply blindly to slow-memorizing DiTs: hurts KID (0.055->0.095); val-min triggers early on N=5k",
            ],
            [
                "K=50 Replay\nShadow",
                "Short-horizon replay forecasting & warning",
                "Cal. K=50 beats zero_pred RMSE on 3/3 cohorts (skill +0.056..+0.135); raw K=50 lifts recall 2.8× (5->14/25)",
                "Privileged RNG replay; loses to 1k-step trend on 10/30 eligible Exp. 4 Task 2 AUROC runs (0.60 vs. 0.94)",
            ],
        ],
        col_widths=[2.05, 2.45, 4.15, 3.683],
        font_sz=9.4,
        accent_cols={0: TEAL, 2: TEAL, 3: RED},
    )

    qbar = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(5.68), Inches(0.055), Inches(1.16)
    )
    qbar.fill.solid()
    qbar.fill.fore_color.rgb = TEAL
    qbar.line.fill.background()

    qb = s.shapes.add_textbox(Inches(0.70), Inches(5.64), Inches(12.10), Inches(1.24))
    qtf = qb.text_frame
    qtf.word_wrap = True
    qtf.margin_left = qtf.margin_right = qtf.margin_top = qtf.margin_bottom = 0
    qp0 = qtf.paragraphs[0]
    qp0.line_spacing = 1.18
    qr0 = qp0.add_run()
    qr0.text = (
        "Takeaway: Across synthetic distributions and CIFAR-10, representation geometry "
        "provides reliable diagnostics of generalization (low-rank compression, emergent "
        "MCR²) and memorization (coding-rate rebound, local flattening), guiding practical "
        "weighting, skip-bottleneck, rollback, and replay fixes."
    )
    qr0.font.name = FONT
    qr0.font.size = Pt(11.8)
    qr0.font.bold = True
    qr0.font.color.rgb = INK

    qp1 = qtf.add_paragraph()
    qp1.space_before = Pt(8)
    qr1 = qp1.add_run()
    qr1.text = (
        "Author-run 29/29 pytest passing · 4 SHA-256 locked confirmation files intact · "
        "Complete 14-intervention ledger (p. 16) & closing synthesis (p. 17)."
    )
    qr1.font.name = FONT
    qr1.font.size = Pt(10.0)
    qr1.font.color.rgb = MUTED

    set_notes(
        s,
        """[9:05-10:00] To close, here is our practical decision playbook pairing each targeted intervention with its verified fresh-seed gain and explicit operating boundary.
All four SHA-256 locked confirmation files remain untouched and our author-run 29-test suite passes. Thank you Prof. Ma and everyone—we welcome your questions!""",
    )

    # =========================================================================
    # BACKUP SLIDE B1 (SLIDE 14): ZERO-LEAKAGE AUDIT & THRESHOLD SUBTLETIES
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "Q&A Backup B1 · Experimental Hygiene & Thresholds",
        "4-Tier Seed-Isolation Audit & CIFAR-10 Threshold Subtleties",
        "14 / 17",
    )

    add_open_table(
        s,
        0.50,
        1.10,
        12.333,
        2.85,
        ["Tier", "Seed Pool", "Protocol / Isolation", "Verification"],
        [
            [
                "Tier 1 · Pilot Freeze",
                "Seed 0",
                "Selected JVP coordinates, probe cadence, 12 Exp. 4 cells",
                "docs/PILOT_FREEZE.json SHA-256 locked",
            ],
            [
                "Tier 2 · Locked Confirm",
                "101–105 / 101–103",
                "390 runs released once; zero tuning or edits",
                "4-file SHA-256 check (test_confirmation_archive.py)",
            ],
            [
                "Tier 3 · Fresh Solutions",
                "201–205 / 201–203",
                "199 parent fits + 120 forks; CIFAR runtime guard blocks locked seeds",
                "Author-run 29/29 pytest (HW3 MCR² < 1e-10, parity)",
            ],
            [
                "Tier 4 · 64D Controls",
                "101–105 (EDM) & 301–613",
                "Siyi Qian: 20 EDM val reprods + 1%-certified direct-x0 controls",
                "Distilled in docs/SIYI_CONTRIBUTIONS_SUMMARY.md",
            ],
        ],
        col_widths=[2.15, 2.05, 4.35, 3.783],
        font_sz=8.8,
        accent_cols={0: INK, 3: TEAL},
    )

    add_takeaway_strip(
        s,
        [
            (
                "Why CIFAR U-Net Flagged 17.1% Yet Had 0/3 Strict τ_mem",
                "At N=1k (50k steps), U-Net flagged 15.0–18.6% of samples (mean 17.10%, Fisher p < 1.35×10⁻¹¹², median d₁ halved 43->22), concentrated on 345/881, 277/752, and 373/932 distinct IDs (unique_fraction = 0.37–0.40 < 0.50). Raw flag rate, Fisher p, distinct IDs, and sustained onset must be reported separately.",
                RED,
            ),
            (
                "Why 0/42 CIFAR Runs Triggered τ_gen or τ_over",
                "(1) Evaluating against clean image x (no exact m*) keeps R_val/R_val(0) near 0.46 > 0.25 CIFAR threshold. (2) 26/42 runs (3/3 of both N=1k models) triggered loss-based τ_cand, while 0/42 had positive 1-step JVP corroboration τ_over at available probes.",
                INDIGO,
            ),
        ],
        top=4.22,
        height=2.45,
        title_sz=11.4,
        body_sz=10.0,
    )
    add_footer(
        s,
        "Full audit details in paper/appendix.tex (Appendices B, C & F); CIFAR-10 test images are shared across training seeds with paired within-seed comparisons.",
    )
    set_notes(
        s,
        """[Q&A Backup B1 — 14 / 17] If asked about seed-isolation auditing or CIFAR threshold subtleties, point to the 4-tier seed table (Pilot Freeze, 390 Locked Confirm, 199 Fresh Fits + 120 Forks, and Siyi Qian's independent 64D controls on codex/siyi) and the two threshold details: concentrated neighbor matching at 50k (unique_fraction 0.37–0.40) and clean-image R_val/R_val(0) remaining near 0.46 > 0.25.""",
    )

    # =========================================================================
    # BACKUP SLIDE B2 (SLIDE 15): FIXED-WEIGHT SAMPLER SEPARATION (C5)
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "Q&A Backup B2 · Empirical Sampler Separation (C5)",
        "Empirical Sampler Separation at Fixed Weights (ODE vs. SDE) & Synthetic Summary",
        "15 / 17",
    )
    add_pic_fit(s, BASE_FIGS / "solutions_synthetic.png", 0.45, 1.04, 12.43, 3.45)

    add_open_table(
        s,
        0.50,
        4.65,
        7.25,
        2.15,
        ["CIFAR-10 N=5k (Locked 101–103)", "Sampler (69 NFE)", "KID (↓)", "Cov% (↑)", "Affinity"],
        [
            ["UNet32 · EDM", "Heun-35 (ODE)", "0.0372", "41.7", "0.521"],
            ["UNet32 · EDM", "Stochastic EDM (SDE)", "0.0320 (3/3)", "42.3", "0.530"],
            ["DiT-S/4 · EDM", "Heun-35 (ODE)", "0.0451", "31.1", "0.517"],
            ["DiT-S/4 · EDM", "Stochastic EDM (SDE)", "0.0478 (mixed)", "30.5", "0.501"],
        ],
        col_widths=[2.15, 1.95, 1.25, 0.95, 0.95],
        font_sz=9.0,
        accent_cols={2: TEAL},
    )
    add_takeaway_strip(
        s,
        [
            (
                "De Bruijn / C5 Separation",
                "Holding the exact same trained weights and 5,000 paired initial latents fixed, switching ODE -> SDE improves U-Net on 3/3 seeds (0.0372->0.0320) yet slightly worsens DiT (0.0451->0.0478)—confirming MSE denoising risk decouples from sampling geometry.",
                INK,
            ),
        ],
        top=4.68,
        height=2.10,
        left=7.95,
        total_w=4.88,
        title_sz=11.0,
        body_sz=9.8,
    )
    add_footer(
        s,
        "Top: fresh seeds 201–205 synthetic solutions (S-W / S-M / S-P); bottom: locked seeds 101–103, CIFAR-10 N=5k, 50k steps, paired latents at 69 NFE.",
    )
    set_notes(
        s,
        """[Q&A Backup B2] If asked how training-time denoising loss relates to final sample quality, this slide shows our fixed-weight sampler counterfactual (C5 / De Bruijn separation): keeping weights and 5,000 initial latents identical, switching ODE to SDE helps U-Net 3/3 yet slightly hurts DiT.""",
    )

    # =========================================================================
    # FINAL SLIDE (16 / 16): COMPLETE MASTER SUMMARY OF ALL 14 TRIED EXPERIMENTS
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "Master Summary · All Tried Experiments",
        "Complete Experimental Ledger: All 14 Tried Interventions, Results & Analysis",
        "16 / 17",
    )

    add_open_table(
        s,
        0.42,
        1.03,
        12.493,
        5.92,
        [
            "Axis",
            "Tried Intervention (Scope)",
            "Verdict",
            "Quantitative Result (vs. Baseline)",
            "Mechanistic Analysis (Why It Worked / Failed)",
        ],
        [
            [
                "Optimizer",
                "Adam / AdamW / EDM2 vs. SGD (A+2, 3s)",
                "✓ Adam",
                "Configured Adam cuts R* 4.1× vs. SGD (0.0234->0.0058), τ_50^(1-4) 17× (1433->83); EDM2 0.0089.",
                "Full recipe (incl. LR) speeds all bands; step-0 tail inflation (83/20) flips to 108/326 under skip ref.",
            ],
            [
                "Decoupling",
                "3-Tower M4 (+200% params, 64D, 5s)",
                "△ Partial",
                "τ_50^(1-4) 2.2–3.2× faster (70->32, 58->18), cross-tower JVP=0.000; R_test flat (0.00467 vs. 0.00461).",
                "Eliminates cross-noise transfer (CKA 0.36 vs. 0.63), but 3× params buys early speed only.",
            ],
            [
                "Decoupling",
                "M3SplitHead (+8.6% params, 64D, 5s)",
                "△ Partial",
                "Leading τ_50 70->30 / 58->22 (vs. M4 32/18), R_test 0.00453; top-4 kurtosis RMSE worsens (0.113->0.353).",
                "Recovers most of M4's early leading speedup, but hard bin cuts degrade top-4 kurtosis.",
            ],
            [
                "Weighting",
                "Static Min-SNR-5 (64D 5s, CIFAR 3s)",
                "✗ Arch-Flip",
                f"64D tail 7.4× slower (20->148); CIFAR DiT improves ({wc['de_kid']}->{wc['dm_kid']}) yet U-Net degrades 3/3 ({wc['ue_kid']}->{wc['um_kid']}).",
                "Puts 91.9% integral weight on bins 3–5, cutting bin 0 (461×) & bin 9 (945×) mean weights vs. EDM.",
            ],
            [
                "Weighting",
                "Floored MSNR (c_min=0.25, 64D, 5s)",
                "△ Partial",
                "Halves tail lag (148->76), lowers R_test below EDM (0.00454/0.01483), keeps fast τ_50^(1-4)=10.",
                "Mitigates endpoint suppression, though a static floor leaves mild endpoint trade-offs vs. annealing.",
            ],
            [
                "Weighting",
                "Cosine-Annealed MSNR (64D 5s, CIFAR 3s)",
                "✓ Verified",
                f"Lowest 64D R_test (6 arms); lowest 3-sched CIFAR KID on BOTH U-Net ({wc['ua_kid']}) & DiT ({wc['da_kid']}; mean {wc['avg_ann']}).",
                "Restores late uniform endpoints (E[w_F]=1); trails EDM on CIFAR R_test (0/3) & 64D early tail (148).",
            ],
            [
                "Memory",
                "Offline τ_cand / val-min Rollback",
                "✓ Fast-Mem",
                "Clears 31/31 syn positives (47.9%->1.2%/0.5%); U-Net flags 26×↓ (0.66%, 83% nom. save); hurts DiT (0.095).",
                "Exploits 30/30 τ_cand<τ_mem precursor; only τ_cand leaves N=5k at 30k; unsafe on DiT.",
            ],
            [
                "Bottleneck",
                "U-Net no_skip32 (cut h1, s201)",
                "✗ Failed",
                "Paired s201 flags rise 18.74%->19.66%; mid-σ 384D rank stays high (r_eff=108.5, R_0.5=263.3).",
                "Single h1 cut fails on s201 while remaining 16×16 skip (h2) stays intact.",
            ],
            [
                "Bottleneck",
                "U-Net skip32_drop05 (s201)",
                "✗ / △ Roll.",
                "Paired s201 50k flags rise 18.74%->22.54%; with τ_cand rollback hits 0.32%, KID 0.0721 (beats s201 vanilla).",
                "Soft dropout alone fails at 50k, yet improves over paired s201 vanilla when rolled back.",
            ],
            [
                "Bottleneck",
                "U-Net no_skip32+16 (h1+h2, 3s)",
                "✓ Verified",
                "Nominal 11.61M: rank drops 3.67× (117.9->32.1 ≈ DiT 28.0), flags -61% (6.6%), R_test -41%, Cov +4.0 pp.",
                "Forces flow through 8×8 bottleneck; residual 6.6% vs. 0.9% gap & no h2-only control remain.",
            ],
            [
                "Forecast",
                "Raw & Cal. 1-Step JVP (64D, 5s)",
                "✗ Mag. Fail",
                "Raw RMSE 394–615, cal. 0.69–0.81 (lose to zero_pred 0.59–0.74); 41/50 uncorroborated; ρ=+0.32..+0.55.",
                "99.6% positive finite-step residuals (C1) & Adam rotation (cos=0.072, C3) break tangent scaling.",
            ],
            [
                "Forecast",
                "Pow-Law & Raw K=20/50 Shadow (5s)",
                "△ Partial",
                "Power-law 13.6–19.8; raw K=20 edges zero on Exp. 4 (0.602 vs. 0.604); ρ=+0.281..+0.390.",
                "Uncalibrated raw K=50 lifts windowed overfit recall 2.8× (5->14/25); raw deltas miss Exp. 3 RMSE.",
            ],
            [
                "Forecast",
                "Cal. K=50 Replay Shadow (64D, 5s)",
                "✓ Verified",
                "Only predictor beating zero_pred on 3/3 cohorts (0.547/0.692/0.586, skill +0.056..+0.135).",
                "Privileged replay captures curvature + momentum; noisy on 10/30 eligible Exp. 4 AUROC runs (0.60).",
            ],
            [
                "Sampling",
                "Fixed-Weight ODE -> SDE (locked 3s)",
                "△ Arch-Dep.",
                "Identical weights & 5k latents (69 NFE): U-Net KID improves 3/3 (0.0372->0.0320), DiT worsens 2/3 (0.0478).",
                "Empirical C5 separation: reverse-sampling geometry decouples sample quality from MSE risk.",
            ],
        ],
        col_widths=[0.98, 2.25, 0.98, 4.18, 4.103],
        font_sz=8.0,
        accent_cols={0: INK, 1: INK},
        verdict_col=2,
        pad_v=0.024,
    )
    add_footer(
        s,
        "Complete 14-intervention ledger across Shift A (A+2, {0,101,102}), locked Shift C (101–103), and Shift D fresh seeds (199 parent fits + 120 forks, 201–205 / 201–203). ✓ Verified | △ Partial | ✗ Failed.",
    )
    set_notes(
        s,
        """[Master Ledger — Slide 16 / 17] This slide compiles all 14 interventions tried across Shifts A through D with exact seed scope, quantitative outcomes versus baseline, falsification verdicts, and mechanistic root causes.""",
    )

    # =========================================================================
    # SLIDE 17 (FINAL CLOSING): FULL-CIRCLE RETURN TO THE CENTRAL THEME
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "Closing Synthesis · Returning to Our Central Question",
        "What Governs the Training Dynamics of Diffusion Models?",
        "17 / 17",
    )

    # Top lead thesis bar (no heavy box!)
    tbar = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(1.12), Inches(0.055), Inches(0.84)
    )
    tbar.fill.solid()
    tbar.fill.fore_color.rgb = TEAL
    tbar.line.fill.background()

    ltb = s.shapes.add_textbox(Inches(0.68), Inches(1.08), Inches(12.15), Inches(0.92))
    ltf = ltb.text_frame
    ltf.word_wrap = True
    ltf.margin_left = ltf.margin_right = ltf.margin_top = ltf.margin_bottom = 0
    lp = ltf.paragraphs[0]
    lp.line_spacing = 1.22
    lr = lp.add_run()
    lr.text = (
        "Not any single factor (covariance spectrum, expected loss, or parameter count alone)—"
        "across controlled synthetic benchmarks and CIFAR-10, diffusion dynamics align with "
        "representation compression during generalization versus local de-compression during "
        "memorization, shaped by architecture, weighting, and optimizer curvature."
    )
    lr.font.name = FONT
    lr.font.size = Pt(12.2)
    lr.font.bold = True
    lr.font.color.rgb = INK

    # Clean 2x2 open hairline grid (visual symmetry with Slide 4's Four Anomalies!)
    ch_div = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(4.24), Inches(12.333), Inches(0.012)
    )
    ch_div.fill.solid()
    ch_div.fill.fore_color.rgb = HAIRLINE
    ch_div.line.fill.background()
    cv_div = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(6.66), Inches(2.20), Inches(0.012), Inches(4.06)
    )
    cv_div.fill.solid()
    cv_div.fill.fore_color.rgb = HAIRLINE
    cv_div.line.fill.background()

    laws = [
        (
            0.52,
            2.24,
            "FINDING I · REPRESENTATION GEOMETRY (CH. 2 & 4)",
            TEAL,
            "Compression Tracks Generalization",
            "Pure EDM denoising reduces high-noise rank 4× (wang2026lowdim) and exhibits emergent 8×8 mid-σ MCR² blocks (ΔR_0.5 ≈ 70 bits, yu2020learning); fixed-skip baselines & Fourier power flips confirm directional SNR sets head-before-tail order.",
        ),
        (
            6.92,
            2.24,
            "FINDING II · MULTI-SCALE BALANCE (WEIGHTING × ARCH)",
            TEAL,
            "Expected Loss Alone Does Not Govern",
            f"Gradient variance (qw) and reversed identical noise multisets (0.81 vs. 2.26, 3s; 2.09, 6s) shift trajectories, while static Min-SNR cuts endpoint weights 461×/945×. Annealed MSNR attains lowest 3-sched KID ({wc['avg_ann']}, Cov 40.0%).",
        ),
        (
            0.52,
            4.42,
            "FINDING III · ARCHITECTURAL BOTTLENECK (CH. 5 & §3.3)",
            RED,
            "Skip Paths & Capacity Shape Memorization",
            "Memorizing runs rebound in low-σ coding rate (79->287 bits) and flatten locally (buchanan2025edge). Zeroing both U-Net skips (h1+h2, nominal 11.61M) drops 384D rank 3.67× onto DiT (118->32 ≈ 28), cutting pixel flags 61%.",
        ),
        (
            6.92,
            4.42,
            "FINDING IV · CURVATURE & SAMPLING (C1, C3, C5)",
            INDIGO,
            "1-Step Tangents & MSE Risk Decouple",
            "99.6% positive finite-step residuals and Adam momentum (cos=0.072) break 1-step JVP RMSE—addressed by calibrated K=50 replay shadows (3/3 cohorts; raw K=50 2.8× recall)—while fixed-weight ODE vs. SDE separates risk from sampling.",
        ),
    ]
    for x, y, tag, col, title, desc in laws:
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(5.90), Inches(1.86))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = tag
        r0.font.name = FONT
        r0.font.size = Pt(9.0)
        r0.font.bold = True
        r0.font.color.rgb = col

        p1 = tf.add_paragraph()
        p1.space_before = Pt(4)
        r1 = p1.add_run()
        r1.text = title
        r1.font.name = FONT
        r1.font.size = Pt(13.5)
        r1.font.bold = True
        r1.font.color.rgb = INK

        p2 = tf.add_paragraph()
        p2.space_before = Pt(5)
        p2.line_spacing = 1.22
        r2 = p2.add_run()
        r2.text = desc
        r2.font.name = FONT
        r2.font.size = Pt(10.0)
        r2.font.color.rgb = BODY

    # Bottom closing teal rule + sign-off
    c_rule = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(6.48), Inches(12.333), Inches(0.022)
    )
    c_rule.fill.solid()
    c_rule.fill.fore_color.rgb = TEAL
    c_rule.line.fill.background()

    cb_l = s.shapes.add_textbox(Inches(0.50), Inches(6.58), Inches(6.80), Inches(0.72))
    ctf_l = cb_l.text_frame
    ctf_l.word_wrap = True
    ctf_l.margin_left = ctf_l.margin_right = ctf_l.margin_top = ctf_l.margin_bottom = 0
    cp0 = ctf_l.paragraphs[0]
    cr0 = cp0.add_run()
    cr0.text = "Thank You · Questions & Discussion"
    cr0.font.name = FONT
    cr0.font.size = Pt(15.5)
    cr0.font.bold = True
    cr0.font.color.rgb = TEAL

    cp1 = ctf_l.add_paragraph()
    cp1.space_before = Pt(3)
    cr1 = cp1.add_run()
    cr1.text = "Yadong Liu · Siyi Qian · Wenzhe Wang   |   DATA 8014 (Fall 2026) · Prof. Yi Ma"
    cr1.font.name = FONT
    cr1.font.size = Pt(9.8)
    cr1.font.color.rgb = BODY

    cb_r = s.shapes.add_textbox(Inches(7.35), Inches(6.62), Inches(5.483), Inches(0.68))
    ctf_r = cb_r.text_frame
    ctf_r.word_wrap = True
    ctf_r.margin_left = ctf_r.margin_right = ctf_r.margin_top = ctf_r.margin_bottom = 0
    rp0 = ctf_r.paragraphs[0]
    rp0.alignment = PP_ALIGN.RIGHT
    rr0 = rp0.add_run()
    rr0.text = "390 Locked + 199 Fresh Fits + 120 Forks + codex/siyi"
    rr0.font.name = FONT
    rr0.font.size = Pt(9.4)
    rr0.font.bold = True
    rr0.font.color.rgb = INK

    rp1 = ctf_r.add_paragraph()
    rp1.alignment = PP_ALIGN.RIGHT
    rp1.space_before = Pt(3)
    rr1 = rp1.add_run()
    rr1.text = "Author-run 29/29 pytest · 4 SHA-256 Locks Intact · Branch shift-d"
    rr1.font.name = FONT
    rr1.font.size = Pt(9.0)
    rr1.font.color.rgb = MUTED

    set_notes(
        s,
        """[Closing Slide — 17 / 17] Returning full circle to our title question—What Governs the Training Dynamics of Diffusion Models?
Across 390 locked runs, 199 fresh extension fits, 120 forecast forks, and complementary 64D controls on codex/siyi, no single factor suffices. Instead, four empirical findings emerge:
1. Low-dimensional representation compression tracks generalization (4x rank drop and emergent mid-noise MCR²).
2. Multi-scale weighting and order matter beyond expected loss—Annealed MSNR attains the lowest 3-schedule CIFAR KID on both U-Net and DiT.
3. Skip paths and capacity shape memorization—zeroing U-Net's h1+h2 skips at nominal 11.61M collapses rank 3.67x onto DiT and cuts pixel flags 61%.
4. Finite-step residuals and sampling geometry decouple 1-step tangents and scalar MSE from long-horizon dynamics and sample quality.
Thank you Prof. Ma and everyone—we look forward to your questions and discussion!""",
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved pure-English visual-first PPTX ({len(prs.slides)} slides): {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
