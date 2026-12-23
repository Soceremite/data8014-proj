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
    ar1.text = "Instructor: Prof. Yi Ma   |   390 Locked + 201 Fresh-Seed Runs"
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
        "Emergent 3D unit-sphere clusters & 8×8 block-diagonal MCR² Gram matrix "
        "learned from pure EDM denoising."
    )
    cr.font.name = FONT
    cr.font.size = Pt(9.2)
    cr.font.color.rgb = MUTED

    set_notes(
        s,
        """[0:00-0:35] Good afternoon Prof. Ma and everyone. Today we present our DATA 8014 final project: "What Governs the Training Dynamics of Diffusion Models?"
The figure on the right previews our core representation-learning discovery: even trained purely with EDM denoising MSE and zero explicit MCR² regularization, a diffusion denoiser spontaneously organizes its mid-noise hidden space into crisp 8x8 block-diagonal orthogonal clusters—while memorization is the exact geometric reversal of that compression.""",
    )

    # =========================================================================
    # SLIDE 2: DATA 8014 COURSE ALIGNMENT & COMPLETE 11-TRIAL ROADMAP
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "01 · DATA 8014 Course Alignment & Trial Chain",
        "Mapping Prof. Yi Ma's Curriculum (Ch. 2–6, HW1–4) to All 11 Tested Fixes",
        "2 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_08_course_roadmap.png", 0.45, 1.02, 12.43, 4.92)
    add_takeaway_strip(
        s,
        [
            (
                "Direct DATA 8014 Fit (Top)",
                "Grounds every diffusion anomaly in Ch. 2–6 / HW1–4: low-rank subspaces (wang2026lowdim), edge of memorization (buchanan2025edge), MCR² coding rate, and CRATE bottlenecks.",
                TEAL,
            ),
            (
                "Falsification-First Chain (Bottom)",
                "Explicitly reports every dead-end (no_skip32, cal. JVP, power-law shadow) alongside partial steps (Floored MSNR, skip32_drop05) and verified fixes.",
                RED,
            ),
            (
                "Zero-Leakage Discipline",
                "390 locked confirmation runs (101–105 / 101–103) diagnose anomalies; all 201 representation & solution runs use fresh disjoint seeds (201–205 / 201–203).",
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
        "Every tried intervention (both falsified dead-ends and causal wins) is evaluated against minimal counterfactuals (zero_pred, vanilla EDM/U-Net) on fresh seeds.",
    )
    set_notes(
        s,
        """[0:35-1:15] Before diving into results, this roadmap shows how our work directly connects to Prof. Ma's DATA 8014 curriculum and lays out all 11 interventions we tested.
The top row maps our four modules to Chapters 2–6 and Homeworks 1–4: low-rank subspace filtering (wang2026lowdim), the edge of memorization (buchanan2025edge), MCR² coding-rate reduction and De Bruijn separation, and CRATE-like architectural compression bottlenecks.
The bottom row transparently traces our falsification-first trial chain—showing every dead-end marked with a red cross, every partial step with a yellow triangle, and the four verified fresh-seed fixes in teal.""",
    )

    # =========================================================================
    # SLIDE 3: ARCHITECTURE & VERSION EVOLUTION (Visual Framework Diffs)
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "02 · Task & Version Evolution",
        "Architecture Ladder: Exact Structural Changes Across Versions",
        "3 / 13",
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
                "3-Tier Zero-Leakage Seeds",
                "Seed 0 pilot freeze -> 101–105 / 101–103 (4 SHA-256 locked files) -> fresh 201–205 / 201–203 for all fixes.",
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
        "Unified EDM preconditioning (E_q[w_F]=1); CIFAR-10 32x32 with no horizontal flips; FP32 Heun-35 sampling & offline InceptionV3 evaluation.",
    )
    set_notes(
        s,
        """[1:15-1:55] This diagram shows the exact structural diffs across our model versions.
On top is our 64D synthetic ladder: moving from linear M1 to shared MLP M3, we isolate cross-noise conflict by introducing M3SplitHead—splitting only the final linear readout head for +8.6% parameters—against the full 3-tower M4 (+200% parameters).
On the bottom are our FLOPs-matched CIFAR-10 backbones: UNet32 has two spatial skip highways at 32x32 (h1) and 16x16 (h2) bypassing its 8x8 bottleneck, whereas DiT-S/4 forces global 4x4 patchification with zero spatial skips. We perform exact parameter-matched (11.61M) skip surgery on UNet32 to causally isolate the bottleneck effect.""",
    )

    # =========================================================================
    # SLIDE 4: FOUR STARK ANOMALIES — MINIMALIST KEYNOTE STAT BOARD
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "03 · Status Quo & Four Anomalies",
        "Four Locked-Confirmation Anomalies That Break Single-Factor Theories",
        "4 / 13",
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
            "Step-0 half-times invert linear order (86 vs. 20) via random-output inflation, yet flip back to 108 vs. 326 under fixed skip baselines. Still, matched-loss qw slows M3 to 192 steps and reversed identical noise multisets diverge (0.81 vs. 2.26).",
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
            "3. Matched-FLOPs Backbones Split 14× on Copying",
            "At CIFAR-10 N=1k, smaller UNet32 (11.6M) copies 17.1% of samples (p < 10⁻¹¹²), while DiT-S/4 (25.0M) stays near the 1% calibration floor (1.2%).",
        ),
        (
            6.95,
            4.20,
            "RMSE 288–712",
            INDIGO,
            "4. 1-Step JVP Fails Magnitude Yet Ranks Direction",
            "1-step JVP explodes on RMSE across all 5 cohorts and misses 41/50 overfitters, yet beats local trends on Spearman ordering in 4/5 cohorts (up to +0.55).",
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
        "All four anomalies come from the SHA-256 locked confirmation release (330 synthetic runs, seeds 101–105; 60 CIFAR-10 runs, seeds 101–103).",
    )
    set_notes(
        s,
        """[1:55-2:35] On the locked confirmation archive, four stark anomalies break any single-factor explanation:
First, apparent step-0 spectral inversion (86 vs. 20) reflects random-output inflation and flips back to 108 vs. 326 under fixed skip baselines, yet expectation-preserving sampling controls still slow M3 to 192 steps and reversing an identical noise multiset splits spectral error (0.81 vs. 2.26).
Second, static Min-SNR-5 hurts U-Net KID by +0.017 yet improves DiT by -0.012, while worsening scalar test risk on both.
Third, at CIFAR-10 N=1k, the smaller 11.6M U-Net copies 17.1% of samples—14x more than 25M DiT-S/4.
Fourth, 1-step JVP explodes to RMSE 288–712 yet wins Spearman directional ordering on 4/5 cohorts.
Next, we unpack all four through real denoising trajectories, high-dimensional representation geometry, and causal interventions.""",
    )

    # =========================================================================
    # SLIDE 5: REAL DENOISING FILMSTRIP + CLEAN VISUAL DEFINITIONS
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "04 · Denoising Regimes & Exact Criteria",
        "Real CIFAR-10 Reverse-Denoising Trajectories & Visual Metric Definitions",
        "5 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_07a_cifar_denoising_strip.png", 0.45, 1.04, 12.43, 4.55)
    add_takeaway_strip(
        s,
        [
            (
                "Three Noise Regimes",
                "High σ > 10: filter orthogonal noise; Mid σ ≈ 0.5–3: semantic speciation (MCR² peak); Low σ < 0.2: fine detail polish or local copying.",
                TEAL,
            ),
            (
                "Scale-Free DATA 8014 Probes",
                "Project pre-readout features to unit sphere (ε=0.5): Coding Rate R_0.5 (volume), MCR² ΔR_0.5 (cluster separation), effective rank r_eff.",
                INK,
            ),
            (
                "Exact Event Conditions",
                "τ_50 (3 pts ≤50% init err) · τ_gen (R_val ≤15%) · τ_cand (3 intervals train↓, val↑) · τ_mem (1%-FPR d₁/d₂, ≥3%, p<10⁻³).",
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
        "Top: real Heun-35 reverse-denoising predictions x̂₀(x_σ, σ) from Annealed DiT-S/4 (N=5k, seed 201, KID 0.0309); CIFAR features extracted at matched 384D bottleneck/tokens.",
    )
    set_notes(
        s,
        """[2:35-3:15] Instead of a wall of equations, look directly at real Heun-35 reverse-denoising predictions x-hat-zero from our CIFAR-10 DiT model.
At high noise (sigma > 10), the denoiser projects out orthogonal noise; in the mid-noise transition (sigma ~ 0.5–3), object geometry and class identity crystallize—right where MCR² peaks; at low noise (sigma < 0.35), it refines fine texture or slips into local memorization.
Below are our three scale-free representation probes on the unit sphere (coding rate R_0.5, MCR² rate reduction ΔR_0.5, and spectral effective rank r_eff) and the four exact deterministic event criteria used across every experiment.""",
    )

    # =========================================================================
    # SLIDE 6: PROF. YI MA HIGHLIGHT I — 3D MANIFOLDS + 8x8 GRAM HEATMAP
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "05 · DATA 8014 Ch. 4 / HW3 · MCR² Geometry",
        "Pure EDM Denoising Spontaneously Forms 3D Clusters & 8×8 Block-Diagonal MCR²",
        "6 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_02_mcr2_manifold_gram.png", 0.45, 1.02, 12.43, 4.92)
    add_takeaway_strip(
        s,
        [
            (
                "3D Unit-Sphere Separation",
                "Raw noisy input (left) and frozen random M2b (middle) tangle all 8 classes; trained M3 (right) pushes them into 8 isolated orthogonal subspace islands.",
                TEAL,
            ),
            (
                "Emergent 8×8 Gram Matrix",
                "Class-sorted cosine similarity |Z̃Z̃ᵀ| snaps into crisp block-diagonal structure with zero MCR² supervision (ΔR_0.5 = 68.8–70.4 bits, 5 seeds).",
                INK,
            ),
            (
                "6× Lower Excess Risk",
                "End-to-end representation compression cuts excess denoising risk from 0.0576 (frozen M2b, ΔR = 40.4) down to 0.0094.",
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
        "GMM-Cross (64D, K=8 clusters), mid-σ bin 4; top: 3D PCA on unit sphere (1,280 pts); bottom: 280x280 class-sorted |Z̃Z̃ᵀ|; 5 fresh seeds 201–205.",
    )
    set_notes(
        s,
        """[3:15-4:05] This slide connects directly to Prof. Ma's MCR² coding-rate reduction principle from Chapter 4 and HW3.
At mid-noise bin 4 on 64D 8-cluster GMM-Cross, both raw inputs (left) and frozen random features M2b (middle) mix all eight classes together with blurry Gram matrices.
Once we train M3 end-to-end with pure EDM denoising MSE—no labels and no explicit MCR² loss—its pre-readout features spontaneously separate into 8 crisp islands on the unit sphere and form a textbook 8x8 block-diagonal Gram matrix, driving ΔR_0.5 to 68.8–70.4 bits across 5 fresh seeds and cutting excess risk 6x.""",
    )

    # =========================================================================
    # SLIDE 7: PROF. YI MA HIGHLIGHT II — LOW-RANK SPECTRUM + 10x10 CKA + SPLITHEAD
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "06 · DATA 8014 Ch. 2 / HW1 (wang2026lowdim)",
        "4× High-Noise Subspace Filtering & 10×10 Cross-Scale CKA Heatmaps",
        "7 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_03_lowrank_cka_heatmaps.png", 0.45, 1.04, 12.43, 4.80)
    add_takeaway_strip(
        s,
        [
            (
                "Low-Rank Filtering (wang2026lowdim)",
                "On rank-8 data, frozen M2b leaks 56D noise (r_eff=78, 46% signal); trained M3 cuts sharply at r=8 (r_eff=20, 97% Bayes energy, 14× lower R*).",
                TEAL,
            ),
            (
                "10×10 Cross-Scale CKA",
                "Shared M3 couples bins 0–6 globally (CKA -> 0.90); 3-tower M4 splits into 3 clean diagonal blocks (LowRank CKA 0.36 vs. 0.63).",
                INK,
            ),
            (
                "+8.6% SplitHead & Caveat",
                "Splitting ONLY the linear readout recovers 90–100% of M4's speedup (70->30, 58->22), but hard bin switching hurts NonGauss kurtosis (0.113->0.353).",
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
        "Left: Gauss-LowRank (r=8, 95% variance) top-32 singular-mode log10 energy heatmap; right: GMM-Cross 10x10 linear CKA; SplitHead on 5 fresh seeds 201–205.",
    )
    set_notes(
        s,
        """[4:05-4:55] Our second representation heatmap pair validates two structural mechanisms.
On the left, on rank-8 data embedded in 64D, frozen M2b leaks the 56D orthogonal noise floor (effective rank 78), whereas trained M3 develops a razor-sharp spectral cutoff right at the dashed line r=8—compressing rank 4x to 20 and preserving 97% of Bayes signal energy, directly verifying wang2026lowdim.
On the right, 10x10 cross-scale CKA reveals why shared networks suffer cross-noise interference: M3 locks bins 0–6 into one coupled block, while 3-tower M4 decouples into three specialized blocks. Splitting only the final readout head (+8.6% params) recovers 90–100% of M4's early speedup, though hard bin switching degrades NonGauss kurtosis.""",
    )

    # =========================================================================
    # SLIDE 8: REAL CIFAR-10 NOISING STRIP + WEIGHTING STARVATION + ANNEALING
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "07 · Etiology & Trial Chain II: Noise Weighting",
        "Real 10-Bin Strip Exposes 4,680× Starvation; Floored → Annealed Wins Both Backbones",
        "8 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_05_noise_strip_weighting.png", 0.45, 1.00, 12.43, 5.02)
    add_takeaway_strip(
        s,
        [
            (
                "Visual Etiology (Top + Mid)",
                "Static Min-SNR-5 puts 91.9% weight on bins 3–5, starving fine-detail bin 0 (4,680×) and global-layout bin 9 (2,340×), damaging U-Net.",
                RED,
            ),
            (
                "Trial Chain: Floored → Annealed",
                "Floored MSNR (c_min=0.25) halves tail delay (148->76); Cosine-Annealed MSNR (E[w_F]=1) achieves lowest synthetic R_test across all 6 arms.",
                TEAL,
            ),
            (
                "3-Seed CIFAR Win & Limit",
                f"Beats Min-SNR-5 3/3 on U-Net ({wc['um_kid']}->{wc['ua_kid']}) & best on DiT ({wc['da_kid']}; mean {wc['avg_ann']}); limit: scalar R_test trails pure EDM (0/3).",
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
        "Top: real CIFAR-10 images corrupted across all 10 EDM bins; bottom-right: N=5,000, 3 fresh seeds 201–203 (Heun-35, 50k steps), mean ± SD; cross-backbone mean Cov 40.0%.",
    )
    set_notes(
        s,
        """[4:55-5:45] This slide explains why static Min-SNR-5 flips sign between U-Net and DiT.
Aligned directly under two real CIFAR-10 10-bin noising strips, the normalized weight profile shows Min-SNR-5 dumps 91.9% of total weight onto mid-noise bins 3–5, starving fine-texture bin 0 by 4,680x and global-layout bin 9 by 2,340x—crippling U-Net's multi-scale skip pathways.
Following our trial chain, Floored MSNR first halves tail delay, and Cosine-Annealed MSNR—strictly keeping E[w_F]=1—starts fast and restores endpoints. Across 3 fresh CIFAR-10 seeds, Annealed MSNR beats Min-SNR-5 3/3 on U-Net, achieves the best KID on both U-Net (0.0381) and DiT (0.0327, mean 0.0354), while we honestly note scalar R_test still slightly trails pure EDM.""",
    )

    # =========================================================================
    # SLIDE 9: EDGE OF MEMORIZATION — RANK EXPLOSION + TRAIN/VAL SPLIT
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "08 · DATA 8014 §3.3 / HW2 (buchanan2025edge)",
        "Past τ_cand, Representations Explode in Rank & Tear Train Apart From Val",
        "9 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_04_mem_rank_voronoi.png", 0.45, 1.04, 12.43, 4.82)
    add_takeaway_strip(
        s,
        [
            (
                "Left: Rank-Explosion Heatmap",
                "Both N=5k and N=256 compress before τ_cand=1k; past 1k, memorizing N=256 erupts into high-rank orange fire (R_0.5: 79->287 bits, r_eff 6.4×).",
                RED,
            ),
            (
                "Mid: Train Tears Apart From Val",
                "At τ=1k train & val overlap; by 30k the 256 train points rip into a disjoint island while local Jacobian collapses 0.99->0.52 (Voronoi basins).",
                INK,
            ),
            (
                "Right: Causal Stop Clears 31/31",
                "Strict ordering τ_gen < τ_cand < τ_mem holds 30/30 (lead 8.8k); causal stopping zeroes 31/31 fresh-seed copies (47.9%->0.5%), saving 73–93% compute.",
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
        "NonGauss-4thPair (w=512, low-σ bin 1, matched M=256); right plots: 5 fresh seeds 201–205 (40 runs, zero false triggers on N=5k controls).",
    )
    set_notes(
        s,
        """[5:45-6:35] Now we examine the edge of memorization (buchanan2025edge and textbook §3.3) in representation space.
In the left singular-value heatmaps, both N=5k and N=256 compress cleanly before the overfitting onset τ_cand=1k. Once N=256 crosses τ_cand, high-order singular values erupt in orange fire—coding rate jumps 3.6x from 79 to 287 bits and effective rank expands 6.4x.
In the middle 2D PCA plots, train and validation points overlap at 1k, but by 30k the 256 training points physically tear away into a disjoint island while input Jacobian norm collapses from 0.99 to 0.52—direct visualization of local Voronoi memorization basins. Exploiting the 30/30 strict ordering τ_gen < τ_cand < τ_mem, causal early stopping clears all 31/31 fresh-seed copying runs.""",
    )

    # =========================================================================
    # SLIDE 10: REAL CIFAR-10 PAIRED COPY GALLERY + 384D RANK COLLAPSE
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "09 · DATA 8014 Ch. 5 / HW4 (CRATE Bottleneck)",
        "Real Paired-Latent Copying Gallery & 384D Spectrum Collapse Onto DiT",
        "10 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_07b_cifar_copy_and_384d.png", 0.45, 1.02, 12.43, 4.90)
    add_takeaway_strip(
        s,
        [
            (
                "Left: Same Noise → Copy vs. Novel",
                "Starting from identical noise z₀, U-Net 50k copies training images pixel-for-pixel (16.9%); cutting skips, early stopping, and DiT synthesize novel images.",
                RED,
            ),
            (
                "Right: 384D Rank Collapses 3.7×",
                "Zeroing h1+h2 (exact 11.61M) drops U-Net's spectrum right onto DiT (r_eff: 118->32 ≈ 28), cutting copying 61%, R_test 41%, Cov +4.0 pp (3/3).",
                TEAL,
            ),
            (
                "Full Skip-Ablation Trial Chain",
                "Single h1 cut (19.7%) & Dropout(0.5) (22.5%) both fail at 50k (yet drop05+stop Pareto-wins 0.32%); τ_cand stop cuts U-Net 26× yet hurts DiT (0.095).",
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
        "CIFAR-10 N=1,000, 3 fresh seeds 201–203; left: real seed-201 flagged U-Net copies paired at identical initial noise z₀; right: real 384D bottleneck/token spectra & 10-class Gram maps.",
    )
    set_notes(
        s,
        """[6:35-7:30] This is our strongest natural-image causal result, linking directly to CRATE bottleneck geometry in Chapter 5 and HW4.
On the left, each row starts from the exact same initial Gaussian noise z_0. Standard U-Net at 50k (column 2) reproduces training images pixel-for-pixel (d1/d2 = 0.52–0.56), whereas zeroing both skips (col 3), early stopping (col 4), and DiT-S/4 (col 5) generate genuinely novel images.
On the right, our matched 384D singular-value spectra reveal why: vanilla U-Net sits at effective rank 118, while parameter-matched removal of both h1 and h2 collapses U-Net's spectrum right onto DiT (rank 32 vs 28), cutting copying 61%, cutting R_test 41%, and raising Coverage +4.0 pp across 3/3 seeds. Equally important, cutting only h1 fails (19.7%), proving both high-res skip highways act as redundant pixel-copying shortcuts.""",
    )

    # =========================================================================
    # SLIDE 11: 10x10 JVP HEATMAPS + CURVED VALLEY GEOMETRY
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "10 · Etiology & Trial Chain IV: Forecasting",
        "Real 10×10 JVP Coupling Heatmaps & 4-Step Shadow Rollout Elimination",
        "11 / 13",
    )
    add_pic_fit(s, V2_FIGS / "pres_06_jvp_heatmap_curvature.png", 0.45, 1.04, 12.43, 4.78)
    add_takeaway_strip(
        s,
        [
            (
                "Left + Mid: 10×10 JVP Matrices",
                "Shared M3 leaks across scales with red negative transfer; 3-tower M4 yields an exact 3×3 block-diagonal matrix with 0.000000 off-block coupling.",
                INK,
            ),
            (
                "Three Eliminated Attempts vs. Zero",
                "Raw JVP (394–615), causal-cal. JVP (0.69–0.81), power-law K=50 (13.6–19.8), and raw K=20/50 shadow ALL lose to zero_pred (0.59–0.74).",
                RED,
            ),
            (
                "Only Cal. K=50 Shadow Beats Zero",
                "Calibrated K=50 live-Adam shadow achieves R² > 0 on 3/3 cohorts & triples overfit recall (5->14/25); limit: Task 2 AUROC lags local trend (0.60 vs. 0.94).",
                TEAL,
            ),
        ],
        top=5.90,
        height=1.06,
        title_sz=10.2,
        body_sz=8.9,
    )
    add_footer(
        s,
        "Left/Mid: inline FP32 10x10 JVP coupling (Gauss-Spec step 1k, row-normalized); Right: Module S-P on 5 fresh seeds 201–205 (2.5% compute overhead, bit-exact Adam+RNG restore).",
    )
    set_notes(
        s,
        """[7:30-8:20] Our fourth module explains why 1-step JVP explodes on magnitude yet succeeds on direction.
The real 10x10 JVP coupling matrices on the left directly visualize cross-scale parameter sharing: shared M3 exhibits cross-bin leakage and negative transfer in red, whereas 3-tower M4 is strictly block-diagonal with exact zeros off-block.
On the right, the curved loss-valley diagram shows why three intuitive forecasting fixes—calibrated JVP, power-law extrapolation, and uncalibrated K=20/50 rollouts—all lose to a trivial zero predictor: positive curvature cancels 54–94% of the 1-step tangent, and Adam momentum rotates updates nearly orthogonal to fresh gradients. Only causally ridge-calibrated K=50 live-Adam shadow rollouts achieve positive R² across all 3 cohorts and triple overfitting recall.""",
    )

    # =========================================================================
    # SLIDE 12: UNIFIED DATA 8014 REPRESENTATION PICTURE
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "11 · DATA 8014 Theoretical Synthesis",
        "Compression vs. De-Compression Dynamics & Four Verified Causal Levers",
        "12 / 13",
    )
    add_pic_fit(s, BASE_FIGS / "unified_mechanism.png", 0.45, 1.04, 12.43, 4.74)
    add_takeaway_strip(
        s,
        [
            (
                "Ch. 2 & HW1–3: Compression",
                "End-to-end denoising executes 4× low-dim subspace filtering (wang2026lowdim) and spontaneously maximizes mid-σ MCR² ΔR_0.5 (8×8 Gram).",
                TEAL,
            ),
            (
                "Ch. 5 & HW4: Architecture",
                "DiT global attention acts as a CRATE-like low-rank bottleneck (r_eff=28); U-Net skips bypass it (r_eff=118); cutting skips closes the rank gap.",
                INK,
            ),
            (
                "Book §3.3: De-Compression",
                "Crossing τ_cand triggers high-rank de-compression & Voronoi Jacobian collapse (buchanan2025edge); De Bruijn warns MSE risk ≠ sampling quality.",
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
        "Directly unifies Prof. Yi Ma's DATA 8014 pillars (low-dim subspaces, MCR² coding rate, bottleneck geometry, edge of memorization) with causal empirical evidence.",
    )
    set_notes(
        s,
        """[8:20-9:05] This unified diagram synthesizes all our findings into the core framework of Deep Representation Learning.
Diffusion training is a tug-of-war between low-dimensional compression during generalization—4x subspace filtering and emergent mid-noise MCR² separation—and local high-rank de-compression during memorization—3.6x coding-rate explosion and Voronoi Jacobian collapse. Architectural skips, multi-scale noise weighting, and optimizer curvature mediate that tug-of-war, yielding the four causal levers below.""",
    )

    # =========================================================================
    # SLIDE 13: CLEAN SWISS DECISION PLAYBOOK & HONEST BOUNDARIES
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "12 · Conclusion & Practical Playbook",
        "Four Verified Interventions, Real Gains & Honest Failure Boundaries",
        "13 / 13",
    )

    add_open_table(
        s,
        0.50,
        1.14,
        12.333,
        4.28,
        ["Causal Lever", "When to Use", "Verified Fresh-Seed Gain", "Explicit Failure Boundary"],
        [
            [
                "Annealed MSNR\n(Cosine Weighting)",
                "Default multi-scale loss across backbones",
                f"Lowest syn R_test (all 6 arms); best 3-seed CIFAR KID on BOTH U-Net ({wc['ua_kid']}) & DiT ({wc['da_kid']}; mean {wc['avg_ann']})",
                f"Scalar R_test slightly trails pure EDM (0/3 CIFAR); U-Net Cov {wc['ua_cov']} vs. EDM {wc['ue_cov']}",
            ],
            [
                "Skip Bottleneck\n(no-skip32+16)",
                "Small/medium-N U-Nets where copying is a risk",
                "Exact 11.61M cut drops rank 3.67× (118->32 ≈ DiT 28), cuts copying 61%, R_test 41%, Cov +4.0 pp (3/3)",
                "Cutting ONLY h1 fails (19.7% copy); residual gap vs. DiT (6.6% vs. 0.9%)",
            ],
            [
                "Causal τ_cand Stop\n(Online Rollback)",
                "Fast-memorizing regimes (MLPs, high-skip U-Nets)",
                "Eliminates 31/31 synthetic copying runs (0/40) & cuts U-Net copy 26× (0.66%), saving 73–93% compute",
                "Do NOT apply blindly to slow-memorizing DiTs: hurts KID (0.055->0.095) & Cov (29.5%->17.9%)",
            ],
            [
                "K=50 Live-Adam\nShadow (Calibrated)",
                "Fork magnitude forecasting & overfit corroboration",
                "Only method beating zero_pred (R² > 0 on 3/3 cohorts); triples τ_cand recall (5->14/25)",
                "Noisy single rollout loses to 1k-step local trend on monotonic Exp. 4 Task 2 AUROC (0.60 vs. 0.94)",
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
        "One-Sentence Answer: Diffusion training dynamics are governed by the competition "
        "between low-dimensional representation compression (generalization) and local "
        "high-rank de-compression (memorization), mediated by architectural bottlenecks, "
        "multi-scale weighting balance, and optimizer curvature."
    )
    qr0.font.name = FONT
    qr0.font.size = Pt(12.2)
    qr0.font.bold = True
    qr0.font.color.rgb = INK

    qp1 = qtf.add_paragraph()
    qp1.space_before = Pt(8)
    qr1 = qp1.add_run()
    qr1.text = (
        "29/29 automated pytest passing · 4 SHA-256 locked confirmation files untouched · "
        "Full 14-experiment ledger (p. 16) & closing synthesis (p. 17)."
    )
    qr1.font.name = FONT
    qr1.font.size = Pt(10.0)
    qr1.font.color.rgb = MUTED

    set_notes(
        s,
        """[9:05-10:00] To close, here is our practical decision playbook pairing each verified causal lever with its exact fresh-seed gain and explicit failure boundary.
In one sentence: diffusion training dynamics are governed by the competition between low-dimensional representation compression and local high-rank de-compression, mediated by architectural bottlenecks, multi-scale weighting balance, and optimizer curvature.
All 29 automated tests pass and all 4 SHA-256 locked confirmation files remain untouched. Thank you Prof. Ma and everyone—we welcome your questions!""",
    )

    # =========================================================================
    # BACKUP SLIDE B1: ZERO-LEAKAGE AUDIT & THRESHOLD SUBTLETIES
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "Q&A Backup B1 · Experimental Hygiene & Thresholds",
        "4-Tier Zero-Leakage Audit & CIFAR-10 Threshold Subtleties",
        "B1 / 3",
    )

    add_open_table(
        s,
        0.50,
        1.10,
        12.333,
        2.85,
        ["Tier", "Seed Pool", "Protocol / Isolation", "Automated Verification"],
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
                "201 representation & fix runs; runtime guard blocks locked seeds",
                "29/29 pytest (HW3 MCR² < 1e-10, GPU parity)",
            ],
            [
                "Tier 4 · 64D Controls",
                "301–613 (codex/siyi)",
                "Siyi Qian 1%-loss-certified studies: skip-ref audit, 99.2% scale match, Fourier flip, order reversal, GMM layers",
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
                "Why CIFAR U-Net Copied 17.1% Yet Had 0/3 Strict τ_mem",
                "At N=1k, U-Net copied 15.0–18.6% of samples (mean 17.10%, Fisher p < 10⁻¹¹², median d₁ halved 43->22), concentrated on 277–373 prototype training images (unique_fraction = 0.37–0.40 < 0.50 collapse gate). Raw 1%-FPR copy rate, Fisher p, and unique-neighbor counts must be reported together.",
                RED,
            ),
            (
                "Why 0/42 CIFAR Runs Triggered τ_gen or τ_over",
                "(1) Evaluating against clean image x (no exact m*) caps R_val/R(0) near 0.46 > 0.25 irreducible Bayes floor. (2) 26/42 runs (3/3 of both N=1k models) triggered loss-based τ_cand, while 0/42 passed the 1-step JVP gate τ_over because C1 curvature + C3 Adam momentum flip the 1-step inner product.",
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
        "Full audit details in paper/appendix.tex (Appendices C & F) and tests/test_confirmation_archive.py, tests/test_extensions_phase{1,2}.py.",
    )
    set_notes(
        s,
        """[Q&A Backup B1] If asked about zero-leakage auditing or CIFAR threshold subtleties, point to the 4-tier seed isolation table (covering Pilot Freeze, Locked Confirm 101-105/101-103, Shift D Fresh Solutions 201-205/201-203, and Siyi Qian's independent 64D controls 301-613 on codex/siyi) and the two key boundary findings: U-Net's 17.1% copying concentrates on 277–373 prototype training images (unique_fraction 0.37–0.40), and clean-image Bayes noise floor explains why R_val/R(0) stays near 0.46.""",
    )

    # =========================================================================
    # BACKUP SLIDE B2: FIXED-WEIGHT SAMPLER SEPARATION (DE BRUIJN / C5)
    # =========================================================================
    s = new_slide(prs)
    add_header(
        s,
        "Q&A Backup B2 · De Bruijn / C5 Sampler Separation",
        "Sampler Separation at Fixed Weights (ODE vs. SDE) & Synthetic Summary",
        "B2 / 3",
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
                "Adam / AdamW / EDM2 vs. SGD (64D, 3s)",
                "✓ Adam",
                "Adam cuts R* 4.1× vs. SGD (0.0234->0.0058), speeds τ_50^(1-4) 17× (1433->83); EDM2-norm worsens R* (0.0089).",
                "Adaptive preconditioning speeds all bands; step-0 inversion (83 vs. 20) flips to 108 vs. 326 under skip ref.",
            ],
            [
                "Decoupling",
                "3-Tower M4 (+200% params, 64D, 5s)",
                "△ Partial",
                "τ_50^(1-4) 2.2–3.2× faster (70->32, 58->18), cross-tower JVP=0.000; R_test flat (0.00467 vs. 0.00461).",
                "Eliminates cross-noise negative transfer (CKA 0.36 vs. 0.63), but 3× params buys early speed only.",
            ],
            [
                "Decoupling",
                "M3SplitHead (+8.6% params, 64D, 5s)",
                "△ Partial",
                "Recovers 90–100% M4 speedup (70->30, 58->22), R_test 0.00453; NonGauss kurtosis worsens (0.113->0.353).",
                "Isolates early spectral conflict to shared linear readout, but hard bin cuts break 4th-moment continuity.",
            ],
            [
                "Weighting",
                "Static Min-SNR-5 (64D 5s & CIFAR 3s)",
                "✗ Arch-Flip",
                f"64D tail 7.4× slower (20->148); CIFAR DiT improves ({wc['de_kid']}->{wc['dm_kid']}) yet U-Net degrades 3/3 ({wc['ue_kid']}->{wc['um_kid']}).",
                "Puts 91.9% weight on bins 3–5, starving bin 0 (4,680×) & bin 9 (2,340×); fits DiT, breaks U-Net skips.",
            ],
            [
                "Weighting",
                "Floored MSNR (c_min=0.25, 64D, 5s)",
                "△ Partial",
                "Halves tail lag (148->76), lowers R_test below EDM (0.00454/0.01483), keeps fast τ_50^(1-4)=10.",
                "Mitigates extreme-bin starvation, though a static floor leaves mild endpoint trade-offs vs. annealing.",
            ],
            [
                "Weighting",
                "Cosine-Annealed MSNR (64D & CIFAR 3s)",
                "✓ Verified",
                f"Lowest 64D R_test (all 6 arms); best CIFAR KID on BOTH U-Net ({wc['ua_kid']}) & DiT ({wc['da_kid']}; mean {wc['avg_ann']}, Cov 40.0%).",
                "Front-loads mid-σ speed then restores full-scale EDM (E[w_F]=1); limit: CIFAR R_test slightly trails EDM (0/3).",
            ],
            [
                "Memory",
                "Causal τ_cand Stop (64D 40r & CIFAR 3s)",
                "✓ Fast-Mem",
                "Clears 31/31 syn copies (47.9%->0.5%, -73–93% compute); U-Net copy 26×↓ (0.66%); hurts DiT KID (0.055->0.095).",
                "Exploits 30/30 strict τ_gen<τ_cand<τ_mem law to stop pre-Voronoi rank burst; unsafe on slow-memorizing DiTs.",
            ],
            [
                "Bottleneck",
                "U-Net no_skip32 (cut h1, CIFAR s201)",
                "✗ Falsified",
                "Copying rises 16.9%->19.7%; mid-σ 384D rank stays high (r_eff=108.5, R_0.5=263.3).",
                "Falsifies single-skip hypothesis: remaining 16×16 skip (h2) still provides a redundant high-rank shortcut.",
            ],
            [
                "Bottleneck",
                "U-Net skip32_drop05 (CIFAR s201)",
                "✗ / △ Stop",
                "50k copy rises to 22.5% (r_eff=106.8, Cov 34.1%); paired with τ_cand stop hits Pareto 0.32% copy, KID 0.0721.",
                "Soft dropout alone cannot block late-stage copying via h2, yet regularizes cleanly when early-stopped.",
            ],
            [
                "Bottleneck",
                "U-Net no_skip32+16 (h1+h2, CIFAR 3s)",
                "✓ Verified",
                "Exact 11.61M: rank drops 3.67× (117.9->32.1 ≈ DiT 28.0), copy -61% (6.6%), R_test -41%, Cov +4.0 pp (3/3).",
                "Forces flow through 8×8 CRATE-like bottleneck; residual 6.6% vs. 0.9% gap reflects low-σ conv bias.",
            ],
            [
                "Forecast",
                "Raw & Cal. 1-Step JVP (64D, 5s)",
                "✗ Mag. Fail",
                "Raw RMSE 394–615, cal. 0.69–0.81 (lose to zero_pred 0.59–0.74); misses 41/50 overfitters; ρ=+0.32..+0.55.",
                "Positive curvature cancels 54–94% of 1-step tangent (C1); Adam momentum rotates steps orthogonal (cos=0.072, C3).",
            ],
            [
                "Forecast",
                "Power-Law & Raw K=20/50 Shadow (5s)",
                "✗ Falsified",
                "Power-law RMSE 13.6–19.8; raw K=20/50 RMSE 0.602–0.759 (all lose to zero_pred); ρ=+0.35..+0.39.",
                "Short rollouts capture direction, but naive power-law overshoots and raw 50-step deltas need causal scaling.",
            ],
            [
                "Forecast",
                "Causal Ridge-Cal. K=50 Shadow (5s)",
                "✓ Verified",
                "Only predictor beating zero_pred on 3/3 cohorts (0.547/0.692/0.586, R²>0); triples overfit recall (5->14/25).",
                "Live-Adam rollout captures real curvature (C1) + momentum (C3) at 2.5% cost; limit: noisy Exp. 4 AUROC (0.60 vs. 0.94).",
            ],
            [
                "Sampling",
                "Fixed-Weight ODE -> SDE (CIFAR 3s)",
                "△ Arch-Dep.",
                "Identical weights & 5k latents (69 NFE): U-Net KID improves 3/3 (0.0372->0.0320), DiT worsens (0.0451->0.0478).",
                "Direct proof of De Bruijn / C5 separation: reverse-sampling geometry decouples sample quality from MSE risk.",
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
        "Complete ledger across Shift A (A+2), locked Shift C (390 runs, seeds 101–105/101–103), and Shift D fresh-seed solutions (201 runs, disjoint seeds 201–205/201–203). ✓ Verified | △ Partial | ✗ Falsified.",
    )
    set_notes(
        s,
        """[Master Ledger — Slide 16 / 17] This slide compiles every single intervention tried across Shifts A through D—14 experiments in total—with exact seed scope, quantitative outcomes versus baseline, falsification verdicts, and mechanistic root causes.""",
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
        "training dynamics are governed by a geometric tug-of-war between low-dimensional "
        "representation compression (generalization) and local high-rank de-compression "
        "(memorization), coupled across noise scales by architecture, weighting, and curvature."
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
            "LAW I · REPRESENTATION GEOMETRY (CH. 2 & 4)",
            TEAL,
            "Compression Drives Generalization",
            "Pure EDM denoising executes 4× low-rank subspace filtering (wang2026lowdim) at high σ and spontaneously forms 8×8 block-diagonal MCR² clusters (ΔR_0.5 ≈ 70 bits) at mid σ; fixed-skip baselines & Fourier power flips confirm directional SNR governs learning order.",
        ),
        (
            6.92,
            2.24,
            "LAW II · MULTI-SCALE BALANCE (WEIGHTING × ARCH)",
            TEAL,
            "Expected Loss Alone Does Not Govern",
            f"Gradient variance (qw) and identical-multiset order reversal (0.81 vs. 2.26) shift trajectories at fixed E[L], while static Min-SNR-5 starves extreme bins 2,340–4,680×. Cosine-Annealed MSNR (E[w_F]=1) reconciles both U-Net & DiT (KID {wc['avg_ann']}, Cov 40.0%).",
        ),
        (
            0.52,
            4.42,
            "LAW III · ARCHITECTURAL BOTTLENECK (CH. 5 & §3.3)",
            RED,
            "Skip Capacity Sets the Edge of Memorization",
            "Past τ_cand, compression flips into 3.6× coding-rate explosion & Voronoi collapse (buchanan2025edge). Parameter-matched removal of both U-Net skips (h1+h2, 11.61M) drops 384D rank 3.67× onto DiT (118->32 ≈ 28), cutting copying 61%.",
        ),
        (
            6.92,
            4.42,
            "LAW IV · CURVATURE & SAMPLING (C1, C3, C5)",
            INDIGO,
            "1-Step Tangents & MSE Risk Decouple",
            "Positive curvature (54–94% cancellation) and Adam momentum (cos=0.072) break 1-step JVP magnitude—requiring calibrated K=50 live-Adam shadows (R²>0 on 3/3 cohorts)—while fixed-weight ODE vs. SDE confirms De Bruijn separation.",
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

    cb_l = s.shapes.add_textbox(Inches(0.50), Inches(6.58), Inches(7.10), Inches(0.72))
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

    cb_r = s.shapes.add_textbox(Inches(7.75), Inches(6.62), Inches(5.083), Inches(0.68))
    ctf_r = cb_r.text_frame
    ctf_r.word_wrap = True
    ctf_r.margin_left = ctf_r.margin_right = ctf_r.margin_top = ctf_r.margin_bottom = 0
    rp0 = ctf_r.paragraphs[0]
    rp0.alignment = PP_ALIGN.RIGHT
    rr0 = rp0.add_run()
    rr0.text = "591 Runs + codex/siyi Controls (390 Locked + 201 Fresh)"
    rr0.font.name = FONT
    rr0.font.size = Pt(9.6)
    rr0.font.bold = True
    rr0.font.color.rgb = INK

    rp1 = ctf_r.add_paragraph()
    rp1.alignment = PP_ALIGN.RIGHT
    rp1.space_before = Pt(3)
    rr1 = rp1.add_run()
    rr1.text = "29/29 pytest · 4 SHA-256 Locks Intact · Branch shift-d"
    rr1.font.name = FONT
    rr1.font.size = Pt(9.2)
    rr1.font.color.rgb = MUTED

    set_notes(
        s,
        """[Closing Slide — 17 / 17] Returning full circle to our title question—What Governs the Training Dynamics of Diffusion Models?
Across 591 verified runs, no single factor suffices. Instead, four interlocking geometric laws govern training:
1. Low-dimensional representation compression drives generalization (4x subspace filtering and emergent mid-noise MCR²).
2. Multi-scale weighting balance matters beyond expected loss—Cosine-Annealed MSNR reconciles U-Net and DiT.
3. Architectural skip capacity sets the edge of memorization—parameter-matched removal of U-Net's h1+h2 skips collapses rank 3.67x onto DiT and cuts copying 61%.
4. Optimizer curvature and sampling geometry decouple 1-step tangents and scalar MSE from long-horizon dynamics and sample quality.
Thank you Prof. Ma and everyone—we look forward to your questions and discussion!""",
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved pure-English visual-first PPTX ({len(prs.slides)} slides): {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
