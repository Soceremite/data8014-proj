"""Build the redesigned, visual-first, Swiss-Keynote DATA 8014 Final Presentation (.pptx).

Zero AI-template pastel box soup; zero formula walls!
- Pure white canvas (#FFFFFF), restrained 2-ink palette (Charcoal Ink #111827 + Deep Teal #0F6270,
  Terracotta Red #C0392B ONLY for anomalies/memorization/failure boundaries).
- 70-78% of every content slide is a commanding real visual (3D unit-sphere manifolds, 8x8 Gram
  heatmaps, 10x10 CKA & JVP heatmaps, singular-value explosion maps, real CIFAR-10 forward/reverse
  denoising strips, real paired-latent copying gallery, and clean architectural evolution diagrams).
- 2-3 ultra-concise, unboxed large-font takeaways + subtle 1-line academic Setting & Condition footer.
- Full 10-minute Chinese presenter notes in every slide's Notes pane.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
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

FONT = "Microsoft YaHei"


def load_live_wcifar() -> dict[str, str]:
    ev = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(CIFAR / "w_*/eval_metrics.csv")))], ignore_index=True)
    out: dict[str, str] = {}
    vals: dict[str, float] = {}
    for arm, k in [
        ("w_unet_edm", "ue"), ("w_unet_minsnr", "um"), ("w_unet_annealed", "ua"),
        ("w_dit_edm", "de"), ("w_dit_minsnr", "dm"), ("w_dit_annealed", "da"),
    ]:
        s = ev[ev.arm == arm]
        km = float(s["kid"].mean())
        vals[k] = km
        out[f"{k}_kid"] = f"{km:.4f}"
        out[f"{k}_cov"] = f"{100*s['coverage_k5'].mean():.1f}%"
        out[f"{k}_r"] = f"{s['R_test'].mean():.4f}"
    out["avg_edm"] = f"{0.5*(vals['ue']+vals['de']):.4f}"
    out["avg_min"] = f"{0.5*(vals['um']+vals['dm']):.4f}"
    out["avg_ann"] = f"{0.5*(vals['ua']+vals['da']):.4f}"
    return out


def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # Pure white background + razor-thin 0.035in teal accent line at very top
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    top_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.035))
    top_line.fill.solid()
    top_line.fill.fore_color.rgb = TEAL
    top_line.line.fill.background()
    return slide


def add_header(slide, kicker: str, headline: str, num: str) -> None:
    tb = slide.shapes.add_textbox(Inches(0.50), Inches(0.18), Inches(11.6), Inches(0.76))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = kicker
    r0.font.name = FONT
    r0.font.size = Pt(9.5)
    r0.font.bold = True
    r0.font.color.rgb = TEAL

    p1 = tf.add_paragraph()
    p1.space_before = Pt(2)
    r1 = p1.add_run()
    r1.text = headline
    r1.font.name = FONT
    r1.font.size = Pt(20.5)
    r1.font.bold = True
    r1.font.color.rgb = INK

    nb = slide.shapes.add_textbox(Inches(12.1), Inches(0.28), Inches(0.73), Inches(0.36))
    ntf = nb.text_frame
    ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
    np0 = ntf.paragraphs[0]
    np0.alignment = PP_ALIGN.RIGHT
    nr = np0.add_run()
    nr.text = num
    nr.font.name = FONT
    nr.font.size = Pt(11)
    nr.font.color.rgb = MUTED

    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(0.96), Inches(12.333), Inches(0.012))
    rule.fill.solid()
    rule.fill.fore_color.rgb = HAIRLINE
    rule.line.fill.background()


def add_footer(slide, text: str) -> None:
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(7.04), Inches(12.333), Inches(0.010))
    rule.fill.solid()
    rule.fill.fore_color.rgb = HAIRLINE
    rule.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.50), Inches(7.08), Inches(12.333), Inches(0.34))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r0 = p.add_run()
    r0.text = "Setting & Condition · "
    r0.font.name = FONT
    r0.font.size = Pt(8.8)
    r0.font.bold = True
    r0.font.color.rgb = MUTED
    r1 = p.add_run()
    r1.text = text
    r1.font.name = FONT
    r1.font.size = Pt(8.8)
    r1.font.color.rgb = MUTED


def add_pic_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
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
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_takeaway_strip(
    slide,
    items: Sequence[tuple[str, str, RGBColor]],
    top: float = 5.95,
    height: float = 0.98,
    left: float = 0.50,
    total_w: float = 12.333,
    title_sz: float = 11.2,
    body_sz: float = 10.2,
) -> None:
    """Clean, unboxed editorial takeaway columns separated only by a thin 2.5pt left accent bar."""
    n = len(items)
    gap = 0.28
    col_w = (total_w - gap * (n - 1)) / n
    for i, (head, desc, accent) in enumerate(items):
        x = left + i * (col_w + gap)
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(top + 0.04), Inches(0.042), Inches(height - 0.12))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(x + 0.14), Inches(top), Inches(col_w - 0.14), Inches(height))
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
        p1.line_spacing = 1.18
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
    font_sz: float = 10.0,
    accent_cols: dict[int, RGBColor] | None = None,
) -> None:
    """Clean Swiss academic open table (subtle header tint, pure white/faint rows, no garish colors)."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = SOFT_BG
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.margin_left = c.margin_right = Inches(0.08)
        c.margin_top = c.margin_bottom = Inches(0.05)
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
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.15
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_sz - 0.3)
            r.font.bold = (j == 0)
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
    tb = s.shapes.add_textbox(Inches(0.65), Inches(1.15), Inches(6.75), Inches(3.85))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "DATA 8014 · 深度表征学习结课汇报"
    r0.font.name = FONT
    r0.font.size = Pt(12)
    r0.font.bold = True
    r0.font.color.rgb = TEAL

    p1 = tf.add_paragraph()
    p1.space_before = Pt(14)
    p1.line_spacing = 1.12
    r1 = p1.add_run()
    r1.text = "What Governs the\nTraining Dynamics of\nDiffusion Models?"
    r1.font.name = FONT
    r1.font.size = Pt(34)
    r1.font.bold = True
    r1.font.color.rgb = INK

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    p2.line_spacing = 1.25
    r2 = p2.add_run()
    r2.text = "从高维表征几何（低秩压缩、MCR²、Voronoi 坍缩）\n到可证伪病因诊断与因果修复"
    r2.font.name = FONT
    r2.font.size = Pt(14.5)
    r2.font.color.rgb = BODY

    line1 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(5.15), Inches(2.4), Inches(0.035))
    line1.fill.solid()
    line1.fill.fore_color.rgb = TEAL
    line1.line.fill.background()

    ab = s.shapes.add_textbox(Inches(0.65), Inches(5.38), Inches(6.6), Inches(1.1))
    atf = ab.text_frame
    atf.word_wrap = True
    ap0 = atf.paragraphs[0]
    ar0 = ap0.add_run()
    ar0.text = "Yadong Liu   ·   Siyi Qian   ·   Wenzhe Wang"
    ar0.font.name = FONT
    ar0.font.size = Pt(13.5)
    ar0.font.bold = True
    ar0.font.color.rgb = INK
    ap1 = atf.add_paragraph()
    ap1.space_before = Pt(6)
    ar1 = ap1.add_run()
    ar1.text = "指导教师：马毅老师   |   390 次锁定验证 + 201 次全新种子因果实验"
    ar1.font.name = FONT
    ar1.font.size = Pt(10.8)
    ar1.font.color.rgb = MUTED

    # Right hero visual: Real 3D unit-sphere MCR² manifold & Gram preview
    add_pic_fit(s, V2_FIGS / "pres_02_mcr2_manifold_gram.png", 7.45, 0.95, 5.45, 5.65)
    cap = s.shapes.add_textbox(Inches(7.45), Inches(6.48), Inches(5.45), Inches(0.45))
    ctf = cap.text_frame
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    cr = cp.add_run()
    cr.text = "实测高维表征演化：去噪网络在中噪自发涌现 8×8 块对角 MCR² 结构"
    cr.font.name = FONT
    cr.font.size = Pt(9.5)
    cr.font.color.rgb = MUTED

    set_notes(s, """[0:00-0:35] 马老师、各位同学好！今天汇报我们 DATA 8014 结课项目：究竟是什么在支配扩散模型的训练动力学？
右侧这幅图直接亮出我们的核心发现：即使没有任何显式 MCR² 损失，端到端训练的扩散去噪器也会在中噪尺度自发把高维隐空间组织成清晰的 8×8 块对角正交子空间；而记忆抄袭则正好是这种低维压缩的失控反转。""")

    # =========================================================================
    # SLIDE 2 (NEW): DATA 8014 COURSE ALIGNMENT & COMPLETE 11-TRIAL ROADMAP
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "01 · 课程深度契合与完整试错演进链", "紧扣马毅老师 DATA 8014 四大支柱：11 项方案从证伪到修复的全景路线", "2 / 13")
    add_pic_fit(s, V2_FIGS / "pres_08_course_roadmap.png", 0.45, 1.04, 12.43, 5.02)
    add_takeaway_strip(
        s,
        [
            ("为何对口 DATA 8014（上）", "不只停留在经验调参，而是直接用 HW1–HW4 / 教材 Ch.2–6 的编码率 R_ε、MCR²、低维子空间与 CRATE 瓶颈几何解剖扩散动力学。", TEAL),
            ("坚持“先证伪、再立论”（下）", "公开呈现全部 11 项尝试中的每一条死胡同（✗ 单拆 h1、✗ 校准 JVP、✗ 幂律影子），只有跨全新种子打赢反事实基线的才算有效修复。", RED),
            ("后续 11 页讲什么", "先看版本框架与锁定集四大反常，再沿四条主线逐一呈现高维表征热力图、真实 CIFAR-10 图像实证与最终决策边界。", INK),
        ],
        top=6.12, height=0.86, title_sz=10.3, body_sz=9.1,
    )
    add_footer(s, "零泄露三层纪律：锁定验证集 390 次运行 (101–105/101–103) 仅用于发现问题；全部表征几何测量与 11 项方案试错均在全新独立种子 (201–205/201–203) 完成。")
    set_notes(s, """[0:35-1:20] 进入正文前，先用一页总览我们如何深度结合马毅老师这学期的课程，以及我们走过的完整试错演进路线。
上半部分把我们的四大研究模块精准对齐到 DATA 8014 的 Ch.2–6 和 HW1–HW4：低维子空间滤波 (wang2026lowdim)、记忆相变边界 (buchanan2025edge)、编码率/MCR² 与 De Bruijn 分离、以及 CRATE 式架构压缩瓶颈。
下半部分如实画出了我们测试过的全部 11 个方案——带红叉的都是我们先证伪的死胡同（比如只切单跳连 h1、直接校准 1 步 JVP、幂律外推影子），带黄三角的是部分有效/有副作用的中间方案（Floored MSNR、SplitHead、skip32_drop05），带绿勾的才是经全新种子证实的因果修复。""")

    # =========================================================================
    # SLIDE 3: ARCHITECTURE & VERSION EVOLUTION (Visual Framework Diffs!)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "02 · 任务设定与版本框架演变", "对照框架：我们跨版本具体修改了什么结构？", "3 / 13")
    add_pic_fit(s, V2_FIGS / "pres_01_arch_evolution.png", 0.45, 1.06, 12.43, 4.78)
    add_takeaway_strip(
        s,
        [
            ("64D 合成对照（精确后验 m*）", "协方差匹配的 Gauss vs NonGauss-4thPair，加 LowRank (r=8) 与 GMM-Cross (K=8)；30k 步 Adam 1e-3。", INK),
            ("CIFAR-10 算力对齐骨干", "UNet32 (11.61M, 1.51 GMACs) vs DiT-S/4 (25.04M, 1.40 GMACs)；N∈{1k, 5k, 10k, 40k}，50k 步 BF16。", TEAL),
            ("三层零泄露种子隔离", "Seed 0 预冻结 → 101–105/101–103 (SHA-256 锁验证) → 201–205/201–203 (全新种子表征与修复)。", INDIGO),
        ],
        top=5.94, height=0.98, title_sz=10.8, body_sz=9.8,
    )
    add_footer(s, "统一 EDM 连续噪声预条件 (E_q[w_F]=1)；CIFAR-10 无水平翻转，FP32 Heun-35 采样与离线 InceptionV3 评估。")
    set_notes(s, """[0:35-1:20] 这页从框架结构上直观画出我们不同版本之间改了什么。
上半部分是 64D 合成模型阶梯：从线性 M1 到共享 MLP M3，我们构造了只拆末层线性读出头（仅 +8.6% 参数）的 M3SplitHead，对照完全独立三塔 M4（+200% 参数），精准定位跨噪声冲突位置。
下半部分是 CIFAR-10 上计算量对齐的两大架构：UNet32 带有 32×32 (h1) 和 16×16 (h2) 两条绕过 8×8 瓶颈的空间跳连高速路，而 DiT-S/4 通过 4×4 Patchify 强制全局压缩、零跳连。我们逐条对 U-Net 做等参（精确 11.61M）跳连切除手术，直接因果验证瓶颈效应。""")

    # =========================================================================
    # SLIDE 3: FOUR STARK ANOMALIES — MINIMALIST KEYNOTE STAT BOARD (NO BOX SOUP!)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "03 · 问题与反常现象", "锁定验证集上的四大反常，击穿任何单一视角理论", "4 / 13")

    # Clean 2x2 open hairline grid (NO pastel rectangles!)
    h_div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(3.96), Inches(12.333), Inches(0.012))
    h_div.fill.solid()
    h_div.fill.fore_color.rgb = HAIRLINE
    h_div.line.fill.background()
    v_div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.66), Inches(1.22), Inches(0.012), Inches(5.55))
    v_div.fill.solid()
    v_div.fill.fore_color.rgb = HAIRLINE
    v_div.line.fill.background()

    anomalies = [
        (0.55, 1.28, "86 vs 20 步", RED, "反常 1 · 神经网络颠倒模态学习顺序",
         "线性 M1 先学主模态 (10 vs 52 步)，共享 M3 彻底倒置为 86 vs 20 步；\n即使保持期望目标严格不变 (qw 对照)，主模态仍拖慢至 192 步。"),
        (6.95, 1.28, "+0.017 vs −0.012", TEAL, "反常 2 · 静态 Min-SNR 在跨架构上正负反转",
         "CIFAR-10 N=5k 上，Min-SNR-5 使 U-Net KID 恶化 (+0.017, 3/3)，\n却让 DiT-S/4 改善 (−0.012, 3/3)，而两者去噪损失 R_test 同时变差。"),
        (0.55, 4.20, "17.1% vs 1.2%", RED, "反常 3 · 等算力架构像素抄袭相差 14 倍",
         "CIFAR-10 N=1k 训练 50k 步，参数更少的 U-Net (11.6M) 抄袭 17.1%\n训练图 (p < 10⁻¹¹²)，而 25M 的 DiT-S/4 仅 1.2% 且 KID 更优。"),
        (6.95, 4.20, "RMSE 288–712", INDIGO, "反常 4 · 单步 JVP 幅度崩溃，方向排序却 4/5 胜出",
         "1 步线性外推在全部 5 个队列幅度爆炸，漏检 41/50 过拟合轨迹；\n但跨模态 Spearman 方向排序却在 4/5 队列击败局部趋势 (达 +0.55)。"),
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
        r0.font.size = Pt(34)
        r0.font.bold = True
        r0.font.color.rgb = col

        p1 = tf.add_paragraph()
        p1.space_before = Pt(8)
        r1 = p1.add_run()
        r1.text = title
        r1.font.name = FONT
        r1.font.size = Pt(14)
        r1.font.bold = True
        r1.font.color.rgb = INK

        p2 = tf.add_paragraph()
        p2.space_before = Pt(6)
        p2.line_spacing = 1.32
        r2 = p2.add_run()
        r2.text = desc
        r2.font.name = FONT
        r2.font.size = Pt(11.5)
        r2.font.color.rgb = BODY

    add_footer(s, "全部来自 SHA-256 锁定验证集 (330 合成 seeds 101–105 + 60 CIFAR-10 seeds 101–103)；后续诊断与修复全部在全新种子 201–205 / 201–203 验证。")
    set_notes(s, """[1:20-2:05] 在锁定验证集上，我们观测到四个令人意外的强反常：
第一，共享网络把线性谱顺序完全倒置，连同目标方差对照都拖慢两倍；
第二，静态 Min-SNR 在 U-Net 上大幅伤图、在 DiT 上却大幅提质，但标量去噪风险同时变差；
第三，小参数 U-Net 反而比大参数 DiT 剧烈抄袭 14 倍；
第四，单步 JVP 幅度预测爆炸到 288–712，方向排序却在 4/5 队列反超局部趋势。
下面我们用具体图像去噪过程、高维表征几何与热力图，把这四个谜团一一拆开。""")

    # =========================================================================
    # SLIDE 4: REAL DENOISING FILMSTRIP + CLEAN VISUAL DEFINITIONS (NO FORMULA WALL!)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "04 · 去噪物理图像与核心判定条件", "从真实 CIFAR-10 逆向去噪轨迹看表征探针与相变定义", "5 / 13")
    add_pic_fit(s, V2_FIGS / "pres_07a_cifar_denoising_strip.png", 0.45, 1.04, 12.43, 4.42)
    add_takeaway_strip(
        s,
        [
            ("高噪 → 中噪 → 低噪三尺度几何", "高噪 (σ>10) 滤除正交噪底；中噪 (σ≈0.5–3) 完成语义簇分化 (MCR² 峰)；低噪 (σ<0.2) 精修纹理或滑入局部记忆。", TEAL),
            ("DATA 8014 三项无尺度表征探针", "读出前特征统一投影到单位球面 (ε=0.5)：编码率 R_0.5 测体积、MCR² ΔR_0.5 测簇分离、谱熵有效秩 r_eff 测低维压缩。", INK),
            ("四项确定性相变判定条件", "τ_50 (连3点≤50%初错) · τ_gen (R_val≤15%) · τ_cand (连3区间训练降+验证升) · τ_mem (1%-FPR d₁/d₂ 校准, 抄≥3%, p<10⁻³)。", INDIGO),
        ],
        top=5.62, height=1.30, title_sz=10.6, body_sz=9.5,
    )
    add_footer(s, "上图为真实 Annealed DiT-S/4 (N=5k, seed 201, KID=0.0309) 的 Heun-35 逆向去噪预测 x̂₀(x_σ, σ) 演变；CIFAR 表征在对齐的 384D 瓶颈/token 提取。")
    set_notes(s, """[2:05-2:55] 我们不堆公式墙，直接看我们模型在 CIFAR-10 上真实的 Heun-35 逆向去噪轨迹：
最左 σ=80 时只是模糊色块（高噪子空间滤波），到中间 σ=3.5→1.1 时清晰物体轮廓和类别语义瞬间涌现（正是中噪 MCR² 峰值所在），最右 σ<0.35 精修细节（也是小样本记忆抄袭爆发的温床）。
下方给出全片统一的三项无尺度表征几何探针（全部在单位球面归一化）与四个相变事件的严格阈值条件，确保每个结论都清晰可证伪。""")

    # =========================================================================
    # SLIDE 5: PROF. YI MA HIGHLIGHT I — 3D UNIT-SPHERE MANIFOLD + 8x8 GRAM HEATMAP
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "05 · 紧扣 DATA 8014 Ch.4 / HW3 · MCR² 自发涌现", "零显式正则下，扩散去噪器在中噪自发涌现 8×8 块对角 MCR² 结构", "6 / 13")
    add_pic_fit(s, V2_FIGS / "pres_02_mcr2_manifold_gram.png", 0.45, 1.04, 12.43, 4.92)
    add_takeaway_strip(
        s,
        [
            ("3D 单位球面几何直观", "原始含噪输入 (左) 与冻结随机特征 M2b (中) 八类混杂；训练后 M3 (右) 自发将 8 个高维簇推成清晰的孤立子空间簇。", TEAL),
            ("经典 MCR² 8×8 块对角 Gram 矩阵", "按类别排序的余弦相似度 |Z̃Z̃ᵀ| 呈现极锐利的 8×8 块对角（类内高亮、类间近零正交），中噪 ΔR_0.5 达 68.8–70.4 bits (5 种子)。", INK),
            ("表征增益直达去噪目标", "相比冻结随机特征 M2b (ΔR=40.4 bits)，端到端表征压缩将超额风险压低 6 倍 (0.0094 vs 0.0576)。", TEAL),
        ],
        top=6.02, height=0.94, title_sz=10.6, body_sz=9.5,
    )
    add_footer(s, "GMM-Cross (64D, K=8 旋转各向异性簇), 中噪 bin 4 (σ≈0.5)；上排为 3D PCA 单位球面投影 (1,280 点)，下排为 280×280 类排序余弦相似度热力图；5 全新种子均值 ΔR=68.8±0.9 / 70.4±1.1 bits。")
    set_notes(s, """[2:55-3:50] 这一页直接对应马毅老师课程核心的 MCR² 编码率缩减原理。
我们在 64 维 8 簇 GMM-Cross 的中噪尺度 bin 4，把读出层前的隐层特征投影到单位球面：
左列原始输入和中列冻结特征 M2b 都是混杂一团，Gram 矩阵几乎没有清晰块结构；
而右列端到端训练的扩散去噪器 M3，虽然训练目标仅仅是纯粹的 EDM 去噪 MSE、没有任何类标签或显式 MCR² 项，却在 3D 球面上把 8 个簇自然拉开成孤立岛屿，Gram 矩阵涌现出教科书般的 8×8 块对角正交结构！5 个全新种子上中噪 ΔR_0.5 达到 68.8–70.4 bits，风险降 6 倍。""")

    # =========================================================================
    # SLIDE 6: PROF. YI MA HIGHLIGHT II — LOW-RANK SPECTRUM + 10x10 CKA + SPLITHEAD
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "06 · 紧扣 DATA 8014 Ch.2 / HW1 (wang2026lowdim) · 低秩滤波与 CKA", "高噪 4× 低秩压缩印证子空间理论；CKA 热力图揭示共享耦合与读出冲突", "7 / 13")
    add_pic_fit(s, V2_FIGS / "pres_03_lowrank_cka_heatmaps.png", 0.45, 1.06, 12.43, 4.78)
    add_takeaway_strip(
        s,
        [
            ("左：低维子空间过滤 (wang2026lowdim)", "在 rank-8 数据上，冻结 M2b 无法抑制 56D 正交噪底 (r_eff=78, 46% 信号)；训练 M3 在 r=8 处呈现锐利暗断层 (r_eff=20, 97% 信号, 风险降 14×)。", TEAL),
            ("右：10×10 跨噪声 CKA 热力图", "共享 M3 呈整块深蓝全局耦合 (CKA 0.85→0.90)；三塔 M4 分化为 3 个清晰块对角专精区 (LowRank CKA 0.36 vs 0.63)。", INK),
            ("因果定位：+8.6% SplitHead 与诚实边界", "仅拆末层读出头恢复 M4 90–100% 早期提速 (70→30, 58→22)，但硬边界切头在 NonGauss 上损伤峰度 (0.113→0.353)。", RED),
        ],
        top=5.94, height=1.00, title_sz=10.5, body_sz=9.4,
    )
    add_footer(s, "左两图：Gauss-LowRank (r=8 信号占 95% 方差, 56D 噪底) 前 32 奇异模态 log10 能量热力图；右两图：GMM-Cross 10×10 噪声箱线性 CKA 矩阵；SplitHead 指标来自 5 全新种子 201–205。")
    set_notes(s, """[3:50-4:45] 第二组高维表征热力图回答两个机制问题。
左边是 rank-8 低秩流形上的奇异值能量热力图：冻结特征 M2b 在高噪箱 6–9 全屏泛橙，56 维正交噪声完全漏过；而训练后的 M3 在蓝色虚线 r=8 处出现断崖式暗切口，有效秩压缩 4 倍到 20，输出保留 97% 贝叶斯信号能量，直接印证 wang2026lowdim。
右边是 10×10 跨噪声 CKA 热力图：直观看到共享 M3 把 0–6 箱死死耦合成一整块，而三塔 M4 分化为三块独立表征。我们进一步用仅 +8.6% 参数的 M3SplitHead 把早期速度冲突精准定位到线性读出层（恢复 90–100% 提速），同时诚实保留 NonGauss 峰度恶化的边界。""")

    # =========================================================================
    # SLIDE 7: REAL CIFAR-10 NOISING STRIP + WEIGHTING STARVATION + ANNEALING HEATMAP
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "07 · 病因与试错演进 II · 噪声加权几何", "真实加噪条直击 Min-SNR 4,680× 饥饿；Floored 缓解 → Annealed 双架构夺冠", "8 / 13")
    add_pic_fit(s, V2_FIGS / "pres_05_noise_strip_weighting.png", 0.45, 1.02, 12.43, 5.10)
    add_takeaway_strip(
        s,
        [
            ("病因：4,680× 极端箱饥饿（上+中）", "静态 Min-SNR-5 把 91.9% 权重锁死在中噪 3–5 箱，饿死细节 bin 0 (4,680×) 与全局 bin 9 (2,340×)，重创 U-Net。", RED),
            ("试错链：Floored → Annealed（左下）", "先试保底 Floored MSNR (c=0.25) 砍半尾延迟 (148→76)；再升级为余弦退火 Annealed MSNR (E[w_F]=1)，合成 6 臂 R_test 最低。", TEAL),
            ("CIFAR-10 3-Seed 实证与边界（右下）", "U-Net 3/3 大幅救回 (0.053→0.0381) 且 2/3 略胜 EDM；DiT 达最佳 0.0327，均值 0.0354 第一（边界：R_test 仍略高于纯 EDM）。", INK),
        ],
        top=6.16, height=0.82, title_sz=10.2, body_sz=9.1,
    )
    add_footer(s, "上排：真实 CIFAR-10 图像在 10 个 EDM 噪声箱的加噪视图；右下：N=5,000, 3 个全新种子 201–203 (Heun-35, 50k 步) 均值±SD；跨架构平均 Coverage 40.0% (EDM 37.0% / Min-SNR 34.7%)。")
    set_notes(s, """[4:45-5:40] 这张图把“噪声加权为何在 U-Net 和 DiT 上反转”讲得一清二楚。
看最上面两行真实 CIFAR-10 汽车与马在 10 个噪声箱里的样子：bin 0 是精细边缘纹理，bins 3–5 是语义轮廓，bin 9 是全局布局。
紧贴下方画出精确权重分布：静态 Min-SNR-5 把 91.9% 的权重堆在中间三箱，把 bin 0 饿死了 4,680 倍、bin 9 饿死了 2,340 倍！这直接破坏了强局部像素通道的 U-Net。
左下角热力图展示我们的修复方案 Annealed MSNR：早期借 Min-SNR 加速，后期余弦退火回 EDM 补全两端。右下 3 个全新种子实测：它不仅在 U-Net 上 3/3 救回（甚至小胜纯 EDM），还在 DiT 上刷出 0.0327 最佳 KID，跨架构均值 0.0354 遥遥领先。""")

    # =========================================================================
    # SLIDE 8: EDGE OF MEMORIZATION — RANK EXPLOSION HEATMAP + TRAIN/VAL SPLIT
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "08 · 紧扣 DATA 8014 §3.3 / HW2 (buchanan2025edge) · 记忆边界", "跨过 τ_cand 后表征由压缩翻转为秩爆炸、Train/Val 撕裂与 Voronoi 坍缩", "9 / 13")
    add_pic_fit(s, V2_FIGS / "pres_04_mem_rank_voronoi.png", 0.45, 1.06, 12.43, 4.82)
    add_takeaway_strip(
        s,
        [
            ("左：奇异值谱热力图撕开记忆相变", "τ_cand=1k 之前，N=5k 与 N=256 同步压缩成暗紫低秩带；越过 τ_cand 后，N=256 高阶奇异值骤然燃红爆炸 (R_0.5: 79→287 bits, 秩 6.4×)。", RED),
            ("中：Train 与 Val 在隐空间彻底分离", "τ=1k 时训练点与验证点高度重叠；τ=30k 记忆后，256 个训练点在 2D 主空间撕裂成完全孤立的岛屿，同时局部雅可比坍缩至 0.52 (Voronoi 盆地)。", INK),
            ("右：在线因果早停清零 31/31 抄袭", "锁定集 30/30 抄袭均严格滞后 τ_cand (中位 8,750 步)；在线早停清零全部 31/31 全新种子抄袭 (47.9%→0.5%)，省 73–93% 算力且 N=5k 零误触。", TEAL),
        ],
        top=5.96, height=0.98, title_sz=10.4, body_sz=9.2,
    )
    add_footer(s, "NonGauss-4thPair (w=512, 低噪 bin 1, 对齐 M=256)；右上 5 全新种子 201–205 均值±SD；右下 8 单元×5 种子=40 次运行，因果 val-min 零未来偷看。")
    set_notes(s, """[5:40-6:35] 这一页展示记忆边界（buchanan2025edge）最震撼的几何证据。
看左列奇异值随训练步数的热力图：在过拟合拐点 τ_cand=1k 之前，无论大样本还是小样本都在压缩表征；但跨过 1k 之后，泛化组 N=5k 始终保持暗紫低秩，记忆组 N=256 却瞬间爆出漫天橙红色高秩火焰！
看中间两张 2D PCA 散点：τ=1k 时训练点和验证点融为一体；到了 30k，256 个训练点在表征空间里竟然硬生生从验证集云团中撕裂成一个完全孤立的红岛，配合右上输入雅可比从 0.99 掉到 0.52，这就是局部 Voronoi 记忆盆地的直接视觉化。利用 τ_cand 在线因果早停，直接把 31/31 次合成抄袭全部清零。""")

    # =========================================================================
    # SLIDE 9: THE SHOWSTOPPER — REAL CIFAR-10 PAIRED COPY GALLERY + 384D RANK COLLAPSE
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "09 · 紧扣 DATA 8014 Ch.5 / HW4 (CRATE 瓶颈几何) · CIFAR-10 N=1k", "真实像素抄袭对照与 384D 谱坍缩：双空间跳连是 U-Net 记忆的元凶", "10 / 13")
    add_pic_fit(s, V2_FIGS / "pres_07b_cifar_copy_and_384d.png", 0.45, 1.04, 12.43, 4.90)
    add_takeaway_strip(
        s,
        [
            ("左：完全相同初始噪声下的真实对比", "第 2 列 U-Net 50k 几乎像素级照搬第 1 列训练图 (16.9%)；切双跳连 (第 3 列)、早停 (第 4 列) 与 DiT (第 5 列) 均生成全新图像！", RED),
            ("右：384D 谱直接塌缩并重合 DiT", "等参 (11.61M) 归零 h1+h2 后，U-Net 中噪秩降 3.67× (118→32 ≈ DiT 28)，抄袭砍 61%、R_test 降 41%、Cov +4.0 pp (3/3)。", TEAL),
            ("完整消融试错链（先证伪再立论）", "✗ 单切 h1 (19.7%) 与 ✗ 单加 Dropout0.5 (22.5%) 均失败（但 Dropout+早停 Pareto 占优 0.32%）；早停降 U-Net 26× 却伤 DiT (0.095)。", INK),
        ],
        top=6.00, height=0.96, title_sz=10.4, body_sz=9.2,
    )
    add_footer(s, "CIFAR-10 N=1,000, 全新种子 201–203 (3/3 配对均值；左图展示 seed 201 相同 256 初噪下实际被 1%-FPR 检出的 U-Net 复制样本与同噪声其余模型输出)；右图 384D 特征来自对齐瓶颈/token。")
    set_notes(s, """[6:35-7:35] 这页是整场汇报最硬核的自然图像因果实证！
看左侧 5×5 真实图像画廊——每一行的 4 个模型从完全一模一样的初始高斯噪声出发：第 2 列标准 U-Net 几乎一模一样地像素级复制了第 1 列训练集图片（d₁/d₂ 低至 0.4–0.6）；而同一初噪喂给切除双跳连的 U-Net no-skip（第 3 列）、早停 U-Net（第 4 列）和 DiT-S/4（第 5 列），复制瞬间消失、生成出全新的合理图像！
看右侧真实的 384D 奇异值衰减曲线和 10 类表征热力图：标准 U-Net 的红线高高飘起（有效秩 118），一旦等参归零 h1+h2 两条空间跳连，青色曲线瞬间塌缩并与黑色 DiT 曲线重合（有效秩 32 vs 28），在 3/3 种子上削减 61% 抄袭并提升 Coverage +4 个百分点！同时我们诚实指出：只切单跳连 h1 无效，且早停不适合慢记忆的 DiT。""")

    # =========================================================================
    # SLIDE 10: 10x10 JVP HEATMAPS + CURVED VALLEY GEOMETRY (FORECASTING REPAIR)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "10 · 病因与试错演进 IV · 跨噪声耦合与曲率盲区", "10×10 JVP 热力图直视负迁移；四轮试错唯有校准 K=50 影子胜出", "11 / 13")
    add_pic_fit(s, V2_FIGS / "pres_06_jvp_heatmap_curvature.png", 0.45, 1.06, 12.43, 4.78)
    add_takeaway_strip(
        s,
        [
            ("左+中：实测 10×10 跨噪声 JVP 热力图", "M3 共享网络跨噪声箱剧烈串扰并出现红色负迁移；三塔 M4 呈纯白零背景的 3×3 块对角矩阵（跨塔影响严格 0.000000）。", INK),
            ("试错淘汰链：三类直觉方案全败给零基线", "✗ 原始 JVP (394–615)、✗ 因果校准 JVP (0.69–0.81)、✗ 幂律外推 (13.6–19.8) 与未校准 K=20/50 影子全输给 zero_pred (0.59–0.74)！", RED),
            ("唯一正 R² 胜者与诚实上限", "唯有校准 K=50 活体 Adam 影子在 3/3 队列击败 zero_pred (0.547/0.692/0.586)，过拟合佐证翻近 3 倍 (5→14/25)；上限：Task 2 AUROC 输局部趋势 (0.60 vs 0.94)。", TEAL),
        ],
        top=5.94, height=1.00, title_sz=10.4, body_sz=9.1,
    )
    add_footer(s, "左中：实测 Gauss-Spec step 1,000 内联 FP32 10×10 JVP 矩阵 (按目标行归一)；右：全新种子 201–205 (Module S-P, 2.5% 算力开销，比特级保存/恢复 Adam 与 RNG 状态)。")
    set_notes(s, """[7:35-8:25] 第四个模块解决跨噪声动力学预测。
左中两张真实的 10×10 JVP 耦合热力图直接把参数共享的物理效应画了出来：共享 M3 跨箱串扰且在 bin 9 出现红色负迁移，而三塔 M4 则是干净利落的 3×3 块对角矩阵，块外严格为零。
右图用弯曲峡谷直观解释为什么单步 JVP 幅度预测会爆到 394–615：恒定步长下正曲率抵消了 54–94% 的线性步长，单步切线直接冲出峡谷墙！只有保留真实曲率与 Adam 动量的 K=50 步活体影子推演能够顺着峡谷转弯，成为全部方法中唯一在 3/3 队列击败 zero_pred 的预测器，并把过拟合佐证率翻了近三倍。""")

    # =========================================================================
    # SLIDE 11: UNIFIED DATA 8014 REPRESENTATION PICTURE
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "11 · DATA 8014 统一理论图景", "压缩 vs. 解压缩动力学：四大因果杠杆的全景机理", "12 / 13")
    add_pic_fit(s, BASE_FIGS / "unified_mechanism.png", 0.45, 1.06, 12.43, 4.72)
    add_takeaway_strip(
        s,
        [
            ("Ch. 2 & HW1–3 · 压缩即泛化", "端到端去噪在高噪执行 4× 低维投影 (wang2026lowdim)，在中噪自发极大化类间 MCR² ΔR_0.5 (8×8 块对角 Gram)。", TEAL),
            ("Ch. 5 & HW4 · 架构即表征瓶颈", "DiT 全局注意力天然等价于 CRATE 低秩瓶颈 (r_eff=28)；U-Net 空间跳连绕过压缩 (r_eff=118)，切除双跳连即闭合秩鸿沟。", INK),
            ("Book §3.3 · 解压缩即记忆", "跨越 τ_cand 等价于低噪表征的高秩解压缩与 Voronoi 雅可比坍缩 (buchanan2025edge)；且 De Bruijn 分离警示去噪风险≠采样质量。", RED),
        ],
        top=5.88, height=1.04, title_sz=10.6, body_sz=9.5,
    )
    add_footer(s, "完整贯穿 DATA 8014 四大核心模块（低维子空间、MCR² 编码率、瓶颈架构几何、记忆边界），全部有全新隔离种子因果实证支撑。")
    set_notes(s, """[8:25-9:10] 这张总图把我们的全部研究统一进马毅老师《深度表征学习》的理论脉络：
扩散训练是一场“泛化期低维压缩（4×降秩 + 中噪 MCR² 涌现）”与“记忆期高秩解压缩（3.6× 编码率暴涨 + Voronoi 坍缩）”的拔河；架构跳连、加权分布与优化器曲率分别拨动这场拔河的天平，对应下方四项已验证的因果杠杆。""")

    # =========================================================================
    # SLIDE 12: CLEAN SWISS DECISION PLAYBOOK & HONEST BOUNDARIES
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "12 · 结论与实践决策手册", "四项已验证干预方案的适用条件、收益与诚实失效边界", "13 / 13")

    add_open_table(
        s, 0.50, 1.15, 12.333, 4.25,
        ["因果杠杆", "适用场景", "全新种子实证收益", "明确失效边界（先证伪）"],
        [
            ["Annealed MSNR\n(余弦退火加权)", "跨架构默认多尺度加权，替代静态 Min-SNR",
             "合成 6 臂最低 R_test；CIFAR 3-seed 在 U-Net (" + wc["ua_kid"] + ") 与 DiT (" + wc["da_kid"] + ") 均达最佳 KID (均值 " + wc["avg_ann"] + ")",
             "CIFAR 标量 R_test 仍略高于纯 EDM (0/3)；U-Net Cov (" + wc["ua_cov"] + ") 略逊纯 EDM (" + wc["ue_cov"] + ")"],
            ["双空间跳连瓶颈\n(no-skip32+16)", "中小样本 U-Net 防像素级记忆抄袭",
             "等参 (11.61M) 降中噪秩 3.67× (118→32 ≈ DiT 28)，砍抄袭 61%、降 R_test 41%、Cov +4.0 pp (3/3)",
             "仅切单跳连 h1 完全无效 (19.7% 抄袭)；与 DiT 仍存 6.6% vs 0.9% 低噪瓶颈残余差"],
            ["因果 τ_cand 早停\n(在线监测回滚)", "快记忆 regime（MLP、强跳连 U-Net）",
             "清零 31/31 合成抄袭 (0/40)，U-Net 抄袭压降 26× (0.66%)，省 73–93% 算力，N=5k 零误触",
             "严禁盲目套用于慢记忆 DiT：会显著恶化 KID (0.055→0.095) 与 Cov (29.5%→17.9%)"],
            ["K=50 活体影子\n(因果岭校准)", "干预分叉幅度前瞻预测 & 过拟合佐证",
             "唯一在 3/3 队列击败 zero_pred (R²>0) 的方法；窗口过拟合佐证翻近 3 倍 (5/25→14/25)",
             "单条带噪 50 步推演在单调爬升的 Exp4 Task 2 AUROC 上逊于 1k 步局部趋势 (0.60 vs 0.94)"],
        ],
        col_widths=[2.05, 2.50, 4.05, 3.733],
        font_sz=9.8,
        accent_cols={0: TEAL, 2: TEAL, 3: RED},
    )

    # Clean bottom takeaway quote (NO heavy box!)
    qbar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(5.72), Inches(0.055), Inches(1.02))
    qbar.fill.solid()
    qbar.fill.fore_color.rgb = TEAL
    qbar.line.fill.background()

    qb = s.shapes.add_textbox(Inches(0.70), Inches(5.68), Inches(12.1), Inches(1.12))
    qtf = qb.text_frame
    qtf.word_wrap = True
    qp0 = qtf.paragraphs[0]
    qr0 = qp0.add_run()
    qr0.text = "一句话回答标题：扩散模型训练动力学由「低维表征压缩（泛化）」与「局部高秩解压缩（记忆）」的竞争主导，受架构瓶颈、全尺度加权平衡与优化器曲率共同支配。"
    qr0.font.name = FONT
    qr0.font.size = Pt(13.2)
    qr0.font.bold = True
    qr0.font.color.rgb = INK

    qp1 = qtf.add_paragraph()
    qp1.space_before = Pt(8)
    qr1 = qp1.add_run()
    qr1.text = "29/29 自动化测试通过 · 4 个 Shift C SHA-256 锁定文件零改动 · 全部代码、论文与可视化已开源推送至分支 shift-d。感谢马老师与各位同学，欢迎提问！"
    qr1.font.name = FONT
    qr1.font.size = Pt(10.5)
    qr1.font.color.rgb = MUTED

    set_notes(s, """[9:10-10:00] 最后留一页简洁的工程决策清单：每一项修复方案我们都并列写清了适用场景、全新种子实证收益、以及先证伪测出的明确失效边界。
一句话收尾：扩散训练动力学本质是低维表征压缩与局部高秩解压缩的竞争。全套 29 项单元测试与 SHA-256 零泄露审计已全部通过。谢谢马毅老师和各位同学，欢迎批评指正！""")

    # =========================================================================
    # BACKUP SLIDE B1: ZERO-LEAKAGE AUDIT & THRESHOLD SUBTLETIES (CLEAN SWISS)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "Q&A 备用页 B1 · 实验卫生与阈值细节", "三层零泄露锁校验 & 为何 U-Net 抄袭 17.1% 却触发 0/3 严格 τ_mem", "B1 / 2")

    add_open_table(
        s, 0.50, 1.15, 12.333, 2.55,
        ["隔离层级", "种子池", "冻结 / 防护机制", "自动化校验覆盖"],
        [
            ["Tier 1 · Pilot 冻结", "Seed 0", "确定 JVP 坐标、探针频率与 12 单元 Exp. 4 网格", "docs/PILOT_FREEZE.json SHA-256 锁定"],
            ["Tier 2 · 锁定验证", "101–105 / 101–103", "390 次运行一次性发布评分，绝不用于调参", "test_confirmation_archive.py 4 文件锁校验"],
            ["Tier 3 · 全新扩展", "201–205 / 201–203", "201 次表征几何与因果修复；代码硬拒绝锁定种子", "29/29 pytest (HW3 MCR²<1e-10, GPU对齐)"],
        ],
        col_widths=[2.1, 2.0, 4.4, 3.833],
        font_sz=9.6,
        accent_cols={0: INK, 3: TEAL},
    )

    add_takeaway_strip(
        s,
        [
            ("为何 CIFAR U-Net 抄袭 17.1% 却触发 0/3 严格 τ_mem？", "N=1k 下 U-Net 1%-FPR 原始抄袭率达 15.0%–18.6% (均值 17.10%, Fisher p<10⁻¹¹², 最近邻距离腰斩 43→22)，但抄袭集中在 277–373 张原型图，使 unique_fraction=0.368–0.400 略低于事前 0.50 门控。故需联合汇报抄袭率与唯一近邻覆盖。", RED),
            ("为何 0/42 CIFAR 运行跨过 τ_gen 与 τ_over？", "① CIFAR-10 对标干净图像 x 而非解析后验 m*，不可约贝叶斯噪底使 R_val/R(0) 卡在 0.46 > 0.25；② 26/42 运行触发损失判据 τ_cand，但 0/42 通过 1 步 JVP 门控 τ_over，正是 C1 曲率 + C3 动量翻转了单步内积符号。", INDIGO),
        ],
        top=4.15, height=2.55, title_sz=11.8, body_sz=10.5,
    )
    add_footer(s, "详细审计见 paper/appendix.tex Appendix C & F 及 tests/test_confirmation_archive.py、tests/test_extensions_phase{1,2}.py。")
    set_notes(s, """[Q&A Backup B1] 如评委追问零泄露验证或 CIFAR 阈值边界，直接切此页：清晰展示三层种子隔离、4 文件 SHA-256 锁，以及 unique_fraction=0.37–0.40 区分原型集中抄袭与均匀记忆的启示。""")

    # =========================================================================
    # BACKUP SLIDE B2: FIXED-WEIGHT SAMPLER SEPARATION (DE BRUIJN / C5)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "Q&A 备用页 B2 · 去噪与采样分离 (De Bruijn / C5)", "固定同一套权重：随机采样降低 U-Net KID 却略抬升 DiT KID", "B2 / 2")
    add_pic_fit(s, BASE_FIGS / "solutions_synthetic.png", 0.45, 1.04, 12.43, 3.45)

    add_open_table(
        s, 0.50, 4.65, 7.15, 2.15,
        ["架构 (N=5k, 锁定 101–103)", "采样器 (配对初噪, 69 NFE)", "KID (↓)", "Cov% (↑)", "Affinity"],
        [
            ["UNet32 · EDM", "Heun-35 (确定性 ODE)", "0.0372", "41.7", "0.521"],
            ["UNet32 · EDM", "Stochastic EDM (SDE)", "0.0320 (3/3胜)", "42.3", "0.530"],
            ["DiT-S/4 · EDM", "Heun-35 (确定性 ODE)", "0.0451", "31.1", "0.517"],
            ["DiT-S/4 · EDM", "Stochastic EDM (SDE)", "0.0478 (混杂)", "30.5", "0.501"],
        ],
        col_widths=[1.85, 2.15, 1.25, 0.95, 0.95],
        font_sz=9.2,
        accent_cols={2: TEAL},
    )
    add_takeaway_strip(
        s,
        [
            ("De Bruijn / 失效源 C5 启示", "保持权重与 5,000 个初始噪声完全不变，仅切换 ODE→SDE 就在 U-Net (3/3 改善) 与 DiT (略恶化) 上产生相反效果——证明训练期标量 MSE 风险与逆向采样动力学本质分离。", INK),
        ],
        top=4.68, height=2.10, left=7.90, total_w=4.93, title_sz=11.4, body_sz=10.3,
    )
    add_footer(s, "上图：合成端三大修复方案全景 (全新种子 201–205)；下表：CIFAR-10 N=5k 锁定验证集 101–103，固定权重等算力 69 NFE 配对初噪对照。")
    set_notes(s, """[Q&A Backup B2] 如评委追问训练期去噪损失与生成质量的关系，展示固定权重下的 C5 采样器分离实证与合成端完整方案对比图。""")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved redesigned visual-first PPTX ({len(prs.slides)} slides): {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
