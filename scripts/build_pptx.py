"""Build the editable 16:9 Chinese+English DATA 8014 Final Presentation (.pptx).

Option A (Format 2): 12 Main Slides (~10 min) + 2 Q&A Backup Slides = 14 slides.
Dynamically reads fresh-seed W-CIFAR & M2 metrics from results/ext_cifar/ and
embeds 300-DPI PNG figures from results/figs/ with exact aspect-ratio preservation
plus complete 10-minute Chinese presenter notes in every slide's Notes pane.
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
FIGS = ROOT / "results/figs"
CIFAR = ROOT / "results/ext_cifar"
OUT_PPTX = ROOT / "docs/DATA8014_Final_Presentation.pptx"

# Unified visual palette (exact match to matplotlib + LaTeX slides.pdf)
NAVY = RGBColor(0x19, 0x2D, 0x46)
TEAL = RGBColor(0x00, 0x7D, 0x76)
TEAL_BG = RGBColor(0xE6, 0xF4, 0xF2)
ORANGE = RGBColor(0xC4, 0x56, 0x1A)
ORANGE_BG = RGBColor(0xFD, 0xF0, 0xE8)
PURPLE = RGBColor(0x6B, 0x4C, 0x9A)
PURPLE_BG = RGBColor(0xF3, 0xEF, 0xFA)
SLATE = RGBColor(0x5A, 0x6B, 0x7E)
SLATE_BG = RGBColor(0xF1, 0xF5, 0xF9)
RULE_COL = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1E, 0x29, 0x3B)

FONT_CN = "Microsoft YaHei"


def load_live_wcifar() -> dict[str, str]:
    """Load live fresh-seed W-CIFAR stats (auto-updates from seed-201 gate to 3-seed means)."""
    ev_files = sorted(glob.glob(str(CIFAR / "*/eval_metrics.csv")))
    ev = pd.concat([pd.read_csv(f) for f in ev_files], ignore_index=True)

    stats: dict[str, float | int | str] = {}
    min_seeds = 99
    for arm, pfx in [
        ("w_unet_edm", "ue"),
        ("w_unet_minsnr", "um"),
        ("w_unet_annealed", "ua"),
        ("w_dit_edm", "de"),
        ("w_dit_minsnr", "dm"),
        ("w_dit_annealed", "da"),
    ]:
        sub = ev[ev.arm == arm]
        n = len(sub)
        min_seeds = min(min_seeds, n)
        km = float(sub["kid"].mean())
        ks = float(sub["kid"].std()) if n > 1 else float("nan")
        cm = 100.0 * float(sub["coverage_k5"].mean())
        rm = float(sub["R_test"].mean())
        pm = 100.0 * float(sub["pixel_copy_rate"].mean())
        stats[f"{pfx}_n"] = n
        stats[f"{pfx}_kid"] = km
        stats[f"{pfx}_kid_s"] = f"{km:.4f}"
        stats[f"{pfx}_kid_pm"] = f"{km:.4f}±{ks:.4f}" if np.isfinite(ks) else f"{km:.4f}"
        stats[f"{pfx}_cov"] = f"{cm:.1f}%"
        stats[f"{pfx}_rtest"] = f"{rm:.4f}"
        stats[f"{pfx}_copy"] = f"{pm:.2f}%"

    rec = 100.0 * (stats["um_kid"] - stats["ua_kid"]) / max(stats["um_kid"] - stats["ue_kid"], 1e-9)
    stats["rec_pct"] = f"{rec:.0f}%"
    stats["avg_edm"] = f"{0.5 * (stats['ue_kid'] + stats['de_kid']):.4f}"
    stats["avg_min"] = f"{0.5 * (stats['um_kid'] + stats['dm_kid']):.4f}"
    stats["avg_ann"] = f"{0.5 * (stats['ua_kid'] + stats['da_kid']):.4f}"
    stats["seed_lbl"] = "3个全新种子 201–203" if min_seeds >= 3 else f"seed 201 gate (n={min_seeds})"
    return {k: str(v) for k, v in stats.items()}


def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # Top dual accent ribbon
    bar1 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(9.33), Inches(0.08))
    bar1.fill.solid()
    bar1.fill.fore_color.rgb = NAVY
    bar1.line.fill.background()
    bar2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(9.33), Inches(0), Inches(4.003), Inches(0.08))
    bar2.fill.solid()
    bar2.fill.fore_color.rgb = TEAL
    bar2.line.fill.background()
    return slide


def add_header(slide, tag: str, title: str, num: str) -> None:
    tb = slide.shapes.add_textbox(Inches(0.42), Inches(0.16), Inches(11.3), Inches(0.76))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = tag
    r0.font.name = FONT_CN
    r0.font.size = Pt(10.5)
    r0.font.bold = True
    r0.font.color.rgb = TEAL
    p1 = tf.add_paragraph()
    p1.space_before = Pt(1)
    r1 = p1.add_run()
    r1.text = title
    r1.font.name = FONT_CN
    r1.font.size = Pt(20)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    nb = slide.shapes.add_textbox(Inches(11.8), Inches(0.32), Inches(1.1), Inches(0.4))
    ntf = nb.text_frame
    ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
    np0 = ntf.paragraphs[0]
    np0.alignment = PP_ALIGN.RIGHT
    nr = np0.add_run()
    nr.text = num
    nr.font.name = FONT_CN
    nr.font.size = Pt(11.5)
    nr.font.bold = True
    nr.font.color.rgb = SLATE

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.42), Inches(0.95), Inches(12.49), Inches(0.018))
    line.fill.solid()
    line.fill.fore_color.rgb = RULE_COL
    line.line.fill.background()


def add_setting_bar(slide, text: str) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.42), Inches(6.92), Inches(12.49), Inches(0.46))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = SLATE_BG
    box.line.color.rgb = RULE_COL
    box.line.width = Pt(0.75)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    r_lbl = p.add_run()
    r_lbl.text = "实验 Setting 与判定条件："
    r_lbl.font.name = FONT_CN
    r_lbl.font.size = Pt(9.2)
    r_lbl.font.bold = True
    r_lbl.font.color.rgb = NAVY
    r_txt = p.add_run()
    r_txt.text = text
    r_txt.font.name = FONT_CN
    r_txt.font.size = Pt(9.0)
    r_txt.font.color.rgb = DARK


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: Sequence[str],
    border: RGBColor,
    bg: RGBColor,
    title_sz: float = 12.0,
    body_sz: float = 10.2,
    bullet_prefix: str = "• ",
) -> None:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg
    shape.line.color.rgb = border
    shape.line.width = Pt(1.25)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.13)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.09)
    tf.margin_bottom = Inches(0.07)

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_CN
    r0.font.size = Pt(title_sz)
    r0.font.bold = True
    r0.font.color.rgb = border

    for idx, line in enumerate(bullets):
        p = tf.add_paragraph()
        p.space_before = Pt(3.5 if idx == 0 else 2.8)
        p.line_spacing = 1.16
        # Support optional "**bold lead:** rest" syntax
        if line.startswith("**") and "**" in line[2:]:
            end = line.index("**", 2)
            lead, rest = line[2:end], line[end + 2 :]
            r_pre = p.add_run()
            r_pre.text = bullet_prefix
            r_pre.font.name = FONT_CN
            r_pre.font.size = Pt(body_sz)
            r_pre.font.bold = True
            r_pre.font.color.rgb = border
            r_b = p.add_run()
            r_b.text = lead
            r_b.font.name = FONT_CN
            r_b.font.size = Pt(body_sz)
            r_b.font.bold = True
            r_b.font.color.rgb = NAVY
            r_t = p.add_run()
            r_t.text = rest
            r_t.font.name = FONT_CN
            r_t.font.size = Pt(body_sz)
            r_t.font.color.rgb = DARK
        else:
            r = p.add_run()
            r.text = f"{bullet_prefix}{line}"
            r.font.name = FONT_CN
            r.font.size = Pt(body_sz)
            r.font.color.rgb = DARK


def add_pic_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    """Insert image centered inside (left, top, max_w, max_h) preserving exact aspect ratio."""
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


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float] | None = None,
    font_sz: float = 9.2,
    highlight_rows: set[int] | None = None,
    warn_cells: set[tuple[int, int]] | None = None,
    good_cells: set[tuple[int, int]] | None = None,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths is not None:
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw)

    # Header row
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.05)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT_CN
        r.font.size = Pt(font_sz)
        r.font.bold = True
        r.font.color.rgb = WHITE

    hi = highlight_rows or set()
    wc = warn_cells or set()
    gc = good_cells or set()
    for i, row in enumerate(rows):
        bg = TEAL_BG if i in hi else (WHITE if i % 2 == 0 else SLATE_BG)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_CN
            r.font.size = Pt(font_sz)
            is_bold = (i in hi) or ((i, j) in wc) or ((i, j) in gc)
            r.font.bold = is_bold
            if (i, j) in wc:
                r.font.color.rgb = ORANGE
            elif (i, j) in gc:
                r.font.color.rgb = TEAL
            else:
                r.font.color.rgb = NAVY if is_bold else DARK


def set_notes(slide, text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = text.strip()


def build_deck() -> Path:
    wc = load_live_wcifar()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # =========================================================================
    # SLIDE 1: TITLE & CORE THESIS (0:00 - 0:40)
    # =========================================================================
    s = new_slide(prs)
    pill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.68), Inches(7.6), Inches(0.40))
    pill.adjustments[0] = 0.2
    pill.fill.solid()
    pill.fill.fore_color.rgb = TEAL_BG
    pill.line.color.rgb = TEAL
    pill.line.width = Pt(1.0)
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = pp.add_run()
    pr.text = "DATA 8014 (Fall 2026) · 马毅老师《深度表征学习》课程结课汇报"
    pr.font.name = FONT_CN
    pr.font.size = Pt(11.5)
    pr.font.bold = True
    pr.font.color.rgb = TEAL

    tb = s.shapes.add_textbox(Inches(0.55), Inches(1.28), Inches(12.2), Inches(1.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "What Governs the Training Dynamics of Diffusion Models?"
    r.font.name = FONT_CN
    r.font.size = Pt(31)
    r.font.bold = True
    r.font.color.rgb = NAVY
    p2 = tf.add_paragraph()
    p2.space_before = Pt(8)
    r2 = p2.add_run()
    r2.text = "扩散模型训练动力学的表征几何剖析：从编码率 / MCR² 病因诊断到可证伪因果修复"
    r2.font.name = FONT_CN
    r2.font.size = Pt(17)
    r2.font.color.rgb = SLATE

    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(3.22), Inches(3.2), Inches(0.055))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    ab = s.shapes.add_textbox(Inches(0.55), Inches(3.42), Inches(12.0), Inches(0.75))
    atf = ab.text_frame
    ap0 = atf.paragraphs[0]
    ar0 = ap0.add_run()
    ar0.text = "汇报人：Yadong Liu    Siyi Qian    Wenzhe Wang"
    ar0.font.name = FONT_CN
    ar0.font.size = Pt(14)
    ar0.font.bold = True
    ar0.font.color.rgb = NAVY
    ap1 = atf.add_paragraph()
    ap1.space_before = Pt(4)
    ar1 = ap1.add_run()
    ar1.text = "零泄露三层实验体系：390 次 SHA-256 锁定验证实验 (seeds 101–105/101–103) + 201 次全新种子表征几何与因果干预实验 (201–205/201–203)"
    ar1.font.name = FONT_CN
    ar1.font.size = Pt(10.8)
    ar1.font.color.rgb = SLATE

    cards_s1 = [
        ("1. 低维表征压缩 vs. 解压缩", "泛化期高噪有效秩压缩 4×、中噪自发涌现 MCR² 峰；记忆期低噪编码率暴涨 3.6× + Voronoi 雅可比坍缩。", TEAL, TEAL_BG),
        ("2. 参数共享与架构瓶颈", "线性读出层共享颠倒模态学习顺序；U-Net 空间跳连绕过 8×8 瓶颈导致秩膨胀 3.7× 与 17% 像素抄袭。", NAVY, SLATE_BG),
        ("3. 噪声加权几何失衡", "静态 Min-SNR-5 使极端噪声箱权重饥饿 >2,000× 并在跨架构上反转；余弦退火 Annealed MSNR 双向修复。", ORANGE, ORANGE_BG),
        ("4. 优化器曲率与动量旋转", "单步线性 JVP 幅度预测崩溃 (RMSE 288–712)；仅校准后的 K=50 活体 Adam 影子推演在全队列取得正 R²。", PURPLE, PURPLE_BG),
    ]
    for i, (ct, cb, ec, fc) in enumerate(cards_s1):
        add_card(s, 0.55 + i * 3.10, 4.45, 2.94, 2.15, ct, [cb], ec, fc, title_sz=11.5, body_sz=9.8, bullet_prefix="")

    add_setting_bar(s, "统一 EDM 连续噪声去噪框架；所有表征几何分析与因果修复均严格运行于全新隔离种子 (201–205 / 201–203)，零测试集泄露。")
    set_notes(s, """[0:00-0:40] 各位老师、同学好！今天汇报我们 DATA 8014《深度表征学习》结课项目：What Governs the Training Dynamics of Diffusion Models?
扩散模型用同一组参数横跨四个数量级的噪声尺度做去噪。我们从马毅老师课程核心的“低维表征压缩与编码率缩减 (MCR²)”视角出发，通过 390 次锁定验证实验与 201 次全新种子因果实验，系统回答：训练动力学由低维压缩/解压缩、架构瓶颈、加权几何与优化器曲率四者共同主导，并给出每个病因的可证伪因果修复与清晰失效边界。""")

    # =========================================================================
    # SLIDE 2: TASK, DATASETS, ARCHITECTURES & SETTING (0:40 - 1:30)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "1. 任务设定与实验架构 · TASK & EXPERIMENTAL SETTING", "数据集、模型谱系与三层零泄露实验 Setting", "2 / 12")
    add_pic_fit(s, FIGS / "arch_overview.png", 0.42, 1.04, 12.49, 4.00)
    add_card(
        s, 0.42, 5.12, 6.12, 1.72, "数据集与模态基准（严格配对对照）",
        [
            "**64D 合成分布 (σ∈[0.01, 80], 10 噪声箱)：** 协方差严格相等的 Gauss-Spec vs. NonGauss-4thPair (λ_i∝i^-1.5, 精确解析后验 m*)；新增表征对照 Gauss-LowRank (r=8 信号子空间占 95% 方差) 与 GMM-Cross (K=8 簇)。",
            "**CIFAR-10 (32×32, 无水平翻转, σ∈[0.004, 160])：** 训练集规模 N∈{1k, 5k, 10k, 40k}；4 个径向 2D DCT 频环作为图像模态；每训练池独立通道标准化。",
        ],
        NAVY, SLATE_BG, title_sz=11.0, body_sz=9.4,
    )
    add_card(
        s, 6.79, 5.12, 6.12, 1.72, "训练配置、采样器与三层零泄露种子隔离",
        [
            "**优化与采样：** 统一 EDM 预条件 (E_q[w_F]=1)。合成: Adam 1e-3, 30k 步, Heun-30；CIFAR-10: Adam 2e-4, batch 128, 50k 步 (BF16 训练 / FP32 探针与 Heun-35 评估), 离线 InceptionV3 计算 KID/Coverage。",
            "**三层零泄露协议：** Seed 0 (预实验冻结) → 101–105/101–103 (4 文件 SHA-256 锁定验证集) → 201–205/201–203 (全新种子表征几何与因果干预，代码硬拦截锁定种子)。",
        ],
        TEAL, TEAL_BG, title_sz=11.0, body_sz=9.4,
    )
    add_setting_bar(s, "合成模型阶梯 M1(41.6k)→M2a/M2b(固定特征)→M3(381.2k)→M3SplitHead(414.1k, +8.6%)→M4(1.14M, +200%)；CIFAR-10 等算力对比 UNet32(11.61M, 1.51 GMACs) vs. DiT-S/4(25.04M, 1.40 GMACs) + 等参 BottleneckedUNet32。")
    set_notes(s, """[0:40-1:30] 先把整体实验 setting 说清楚。我们搭建了合成 64D + 自然图像 CIFAR-10 双轨对照体系：
左边是 64D 合成模型阶梯，从线性 M1、冻结特征 M2b 到共享 MLP M3、仅拆读出头的 M3SplitHead(+8.6% 参数) 与三独立塔 M4(+200%)；数据涵盖协方差完全相同的 Gauss vs NonGauss，以及对应课程的 LowRank(r=8) 与 GMM-Cross(K=8)。
右边是 CIFAR-10 上计算量对齐的两大主流扩散架构：11.61M 的 UNet32(含 32×32 和 16×16 空间跳连) 对比 25.04M 的 DiT-S/4(4×4 Patchify 形成 8×8 全局注意力瓶颈，无空间跳连)，外加精确保持 11.61M 参数的 BottleneckedUNet32 消融族。整个工程遵守三层种子零泄露隔离。""")

    # =========================================================================
    # SLIDE 3: STATUS QUO & FOUR ANOMALIES (1:30 - 2:15)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "2. 任务现状与核心矛盾 · STATUS QUO & FOUR ANOMALIES", "四大反常现象击穿“单一理论”对扩散训练动力学的解释", "3 / 12")
    add_card(
        s, 0.42, 1.15, 6.12, 2.70, "反常 1：模态学习顺序在神经网络中完全颠倒",
        [
            "**线性 M1：** 主模态 (1–4) 先收敛，10 步减半误差，尾部模态 (33–64) 需 52 步。",
            "**共享 MLP M3：** 顺序彻底反转！主模态拖慢至 **86 步**，尾部反而仅需 **20 步**；拆分为三塔 M4 后主模态提速 **2.5–2.9×** (86→30, 60→24)。",
            "**同目标方差对照 (qw)：** 即使保持总体期望损失完全不变，仅改采样分布仍把 M3 主模态从 86 拖慢到 **192 步** → 纯期望目标理论不成立。",
        ],
        ORANGE, ORANGE_BG, title_sz=12.0, body_sz=10.3,
    )
    add_card(
        s, 6.79, 1.15, 6.12, 2.70, "反常 2：静态加权 Min-SNR-5 在跨架构上正负号反转",
        [
            "**CIFAR-10 N=5,000：** 从 EDM 切换到 Min-SNR-5，在 **U-Net 上显著恶化** (KID 0.0372→0.0546, Cov -9.8 pp, 3/3 种子一致)，却在 **DiT-S/4 上显著改善** (KID 0.0451→0.0332, Cov +8.4 pp, 3/3 一致)。",
            "**代理与真实目标脱钩：** 两者测试去噪风险 R_test 却*同时变差* (0.256→0.303; 0.246→0.261) → 标量去噪风险无法预测生成质量。",
        ],
        TEAL, TEAL_BG, title_sz=12.0, body_sz=10.3,
    )
    add_card(
        s, 0.42, 4.02, 6.12, 2.72, "反常 3：等算力架构在像素抄袭上相差 14 倍",
        [
            "**CIFAR-10 N=1,000 (50k 步)：** 参数更少的 **UNet32 (11.61M)** 出现 **17.10%** 原始像素抄袭 (覆盖 277–373 张训练图，Fisher p < 10^-112)。",
            "**等算力 DiT-S/4 (25.04M)：** 始终贴近 1% 校准底噪 (**1.17%** 抄袭率)，且生成 KID 更优 (0.0600 vs. 0.0773)。",
            "**核心追问：** 为什么参数量不足一半的 U-Net 反而比 DiT 剧烈记忆 14 倍？",
        ],
        PURPLE, PURPLE_BG, title_sz=12.0, body_sz=10.3,
    )
    add_card(
        s, 6.79, 4.02, 6.12, 2.72, "反常 4：一阶 JVP 幅度预测崩溃，方向排序却反超基线",
        [
            "**预注册 RMSE 全面失败：** 未校准单步 JVP 在全部 5 个锁定队列上大幅爆炸 (**RMSE 287.8–711.6** vs. 局部趋势 0.29–2.98)。",
            "**方向排序 4/5 胜出：** 次级指标 Spearman 相关性在 4/5 队列反超局部趋势 (CIFAR 分叉达 **+0.550** vs. +0.283，而 1 步经验探针反转至 -0.422)。",
            "**过拟合检出失效：** 要求单步 JVP 佐证 (τ_over) 漏检了 **41/50** 真实过拟合轨迹。",
        ],
        NAVY, SLATE_BG, title_sz=12.0, body_sz=10.3,
    )
    add_setting_bar(s, "以上四大反常全部来自 SHA-256 锁定验证集 (330 次合成 seeds 101–105 + 60 次 CIFAR-10 seeds 101–103)。接下来先给出严格数学与事件条件定义，再逐一解构病因与因果修复。")
    set_notes(s, """[1:30-2:15] 在锁定验证集上，我们观测到四个击穿教科书直觉的反常现象：
第一，共享神经网络把线性谱学习顺序完全倒置，且同目标方差对照仍拖慢 2.2 倍；
第二，静态 Min-SNR-5 在 U-Net 上伤害生成质量、在 DiT 上却提升生成质量，而两者去噪 loss 同时变差；
第三，CIFAR-10 N=1000 时，11.6M 的 U-Net 像素抄袭 17.1%，而 25M 的 DiT 几乎不抄袭 (1.17%)；
第四，单步 JVP 幅度预测 RMSE 高达 288–712，方向排序却在 4/5 队列赢过局部趋势。这逼着我们深入表征几何与优化动力学找真病因。""")

    # =========================================================================
    # SLIDE 4: FORMAL DEFINITIONS, CONDITIONS & METHODOLOGY (2:15 - 3:05)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "3. 整体定义、判定条件与方法论 · DEFINITIONS & METHODOLOGY", "EDM 坐标、跨噪声 JVP 算子、DATA 8014 编码率几何与五类事件条件", "4 / 12")
    add_pic_fit(s, FIGS / "methodology_diagram.png", 0.42, 1.04, 12.49, 4.02)
    add_card(
        s, 0.42, 5.14, 6.12, 1.70, "目标风险与前瞻预测的严格数学口径",
        [
            "**基准风险 R：** 在固定 log-uniform σ 且 w_F=1 下评估；合成数据对标精确贝叶斯后验均值 m*(y,σ)（剥离不可约噪声），CIFAR-10 对标干净图像 x。",
            "**预测目标 y_vb(τ,H)：** log[(Q^test_vb(τ+H)+e_vb)/(Q^test_vb(τ)+e_vb)]，步长 H=2k(合成)/5k(CIFAR)，稳定项 e_vb=max(1e-4 Q^probe(0), 1e-15)；严格对照 zero_pred (R²=0) 与局部趋势 Baseline 3/3b。",
        ],
        NAVY, SLATE_BG, title_sz=10.8, body_sz=9.3,
    )
    add_card(
        s, 6.79, 5.14, 6.12, 1.70, "DATA 8014 表征探针与抄袭校准条件",
        [
            "**对齐 384D 图像表征：** UNet32 8×8 瓶颈特征 hm 空间池化 vs. DiT-S/4 末层 64 token 均值；全部行向量先投影至单位球面 z̃_i=z_i/‖z_i‖₂（消除尺度混杂），计算 ε=0.5 编码率 R_0.5、MCR² ΔR_0.5 与有效秩 r_eff。",
            "**1%-FPR 抄袭与持续记忆 τ_mem：** 在独立 val_cal 上拟合 1%-FPR 的 d₁/d₂ 阈值；τ_mem 需同时满足 抄袭率≥3%、Fisher 精确检验 p<10^-3 且唯一匹配训练样本占比 uniq≥0.5。",
        ],
        PURPLE, PURPLE_BG, title_sz=10.8, body_sz=9.3,
    )
    add_setting_bar(s, "五个核心事件全部为事前锁定或确定性在线判定：τ_50 (连续3点≤50%初错)、τ_gen (R_val≤15%初值)、τ_cand (连续3个500步区间训练降+验证升)、τ_over (τ_cand 后 1k 步内 1步 JVP 验证内积>0)、τ_mem (校准抄袭)。")
    set_notes(s, """[2:15-3:05] 为了确保后面所有结论可复现、可证伪，这一页统一亮出我们的数学定义与事件条件：
左柱是 EDM 坐标与内联 FP32 跨噪声 JVP 算子，外加精确保留 Adam 动量与 RNG 状态的分叉协议，并显式审计 C1–C5 五类失效源；
右柱直接对接 DATA 8014 课程 HW3/Ch.4：对单位球面归一化后的隐层表征计算精确 Base-2 编码率 R_0.5、类条件编码率缩减 MCR² ΔR_0.5、谱熵有效秩 r_eff 与 Hutchinson 输入雅可比 RMS；下方列出 τ_50、τ_gen、τ_cand、τ_over 与 τ_mem 五个事件的精确判定阈值。""")

    # =========================================================================
    # SLIDE 5: ETIOLOGY I — LEARNING ORDER & SPLIT-HEAD (3:05 - 3:50)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "4. 病因 I：学习顺序与参数共享 · LEARNING ORDER & READOUT CONFLICT", "跨噪声共享颠倒模态顺序；仅 +8.6% 拆分读出头定位冲突来源", "5 / 12")
    add_pic_fit(s, FIGS / "acquisition.png", 0.42, 1.10, 6.75, 4.15)
    add_card(
        s, 0.42, 5.34, 6.75, 1.45, "锁定验证集现象（seeds 101–105，Adam 1e-3）",
        [
            "线性 M1 先学主模态 (10 vs. 52 步)；共享 MLP M3 彻底倒置 (86 vs. 20 步)；三独立塔 M4 (+200% 参数) 消除跨塔梯度耦合，主模态提速 **2.5–2.9×** (86→30, 60→24)，但终态 R_test 几乎相同 (0.01512)。",
        ],
        NAVY, SLATE_BG, title_sz=10.6, body_sz=9.4, bullet_prefix="",
    )

    add_card(
        s, 7.35, 1.10, 5.56, 1.62, "可证伪推论与局部消融实验 (M3SplitHead)",
        [
            "**假设：** M3 早期主模态拖慢主要来自不同噪声尺度的梯度在*末层线性读出头*激烈竞争。",
            "**设计：** 保持 M3 四层主干 100% 共享，仅将末层线性读出拆为 3 个按 σ 路由的读出头（仅 +8.6% 参数：414k vs. 381k / M4 1.14M）。",
        ],
        TEAL, TEAL_BG, title_sz=10.8, body_sz=9.4,
    )
    add_table(
        s, 7.35, 2.82, 5.56, 2.48,
        ["分布", "模型 (参数量)", "主模态 τ_50", "尾模态 τ_50", "主频峰度 RMSE"],
        [
            ["Gauss", "M3 EDM (381k)", "70", "20", "0.148"],
            ["Gauss", "SplitHead (+8.6%)", "30", "20", "0.150"],
            ["Gauss", "M4 (+200%)", "32", "20", "0.172"],
            ["NonGauss", "M3 EDM (381k)", "58", "20", "0.113"],
            ["NonGauss", "SplitHead (+8.6%)", "22", "20", "0.353"],
            ["NonGauss", "M4 (+200%)", "18", "22", "0.112"],
        ],
        col_widths=[0.95, 1.85, 0.90, 0.90, 0.96],
        font_sz=8.8,
        highlight_rows={1, 4},
        good_cells={(1, 2), (4, 2)},
        warn_cells={(4, 4)},
    )
    add_card(
        s, 7.35, 5.40, 5.56, 1.38, "诚实边界（反例先报）",
        [
            "SplitHead 用仅 +8.6% 参数复现了 M4 **90–100%** 的早期提速 (70→30, 58→22)，成功定位冲突；但硬边界分段切头会损伤 NonGauss 四阶累积量峰度 (**0.113→0.353**)，需软门控才能无损迁移。",
        ],
        ORANGE, ORANGE_BG, title_sz=10.6, body_sz=9.3, bullet_prefix="",
    )
    add_setting_bar(s, "左图：锁定种子 101–105；右表：全新种子 201–205 (Module S-W, 5 种子均值, 30k 步, Heun-30 采样评估主频 1–4 阶峰度 RMSE)。")
    set_notes(s, """[3:05-3:50] 先看病因一：为什么共享神经网络会反转谱学习顺序？
我们提出可证伪假设：早期跨噪声梯度冲突主要集中在最后一层线性读出头。在全新种子 201–205 上构造 M3SplitHead：四层主干完全共享，只把末层读出拆为 3 个噪声头（仅增 8.6% 参数，远小于 M4 的 +200%）。
结果 SplitHead 恢复了 M4 90–100% 的早期主模态提速（Gauss 70→30，NonGauss 58→22），直接把早期冲突定位到了线性读出层！但我们也诚实报告反例：在 NonGauss 上，硬边界切头反而恶化了主频峰度 RMSE（0.113→0.353），说明硬切分在高阶非高斯分布上存在代价。""")

    # =========================================================================
    # SLIDE 6: DATA 8014 REPRESENTATION EVIDENCE (3:50 - 4:45)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "5. DATA 8014 表征几何证据 · REPRESENTATION GEOMETRY", "隐层表征自发涌现中噪 MCR² 峰与 4× 低维子空间压缩", "6 / 12")
    add_pic_fit(s, FIGS / "rep_geometry.png", 0.42, 1.04, 12.49, 3.65)

    add_card(
        s, 0.42, 4.78, 4.02, 2.04, "A. 中噪自发涌现 MCR² 峰 (GMM-Cross)",
        [
            "原始含噪输入 (18.4→6.9) 与冻结随机特征 M2b (43.4→26.3) 的簇可分性随噪声单调衰减。",
            "端到端训练的 M3/M4 在中噪分化区 (bin 4) 自发形成**倒 U 形 MCR² 尖峰**：ΔR_0.5 = **68.8–70.4 bits** (相对 43.8% vs. M2b 32.2%)，超额风险降 **6×** (0.0094 vs. 0.0576)。",
        ],
        TEAL, TEAL_BG, title_sz=10.6, body_sz=9.3,
    )
    add_card(
        s, 4.65, 4.78, 4.02, 2.04, "B. 4× 低维子空间压缩 (wang2026lowdim)",
        [
            "在 rank-8 的 Gauss-LowRank 上，冻结特征 M2b 无法滤除 56D 正交噪声 (高噪 r_eff = **78.3**，输出仅保留 **46.2%** 信号能量)。",
            "训练后 M3/M4 将高噪有效秩压缩 **4×** 至 **19.8–21.1**，逼近最优贝叶斯投影 (**97%** 信号能量，超额风险降 **14×**：0.0053 vs. 0.0738)。",
        ],
        NAVY, SLATE_BG, title_sz=10.6, body_sz=9.3,
    )
    add_card(
        s, 8.88, 4.78, 4.03, 2.04, "C. 跨尺度 CKA 耦合与记忆解压缩预警",
        [
            "**线性 CKA(低噪, 中噪)：** 共享 M3 越训越耦合 (0.849→**0.900**)，三塔 M4 主动分化专精 (0.692→**0.586**；LowRank 上 **0.362** vs. 0.632)。",
            "**右图 C 衔接：** 跨过记忆边界后，原本被压缩的低噪表征发生剧烈**解压缩** (79→287 bits) 与雅可比坍缩！",
        ],
        PURPLE, PURPLE_BG, title_sz=10.6, body_sz=9.3,
    )
    add_setting_bar(s, "全新种子 201–205 (Modules R1/R2, 5 种子均值±SD)；读出前隐层特征 Z_σ 单位球面归一化 (ε=0.5, Base-2 bits)；GMM-Cross (K=8 簇)、Gauss-LowRank (r=8 信号, 56D 噪底)、NonGauss (w=512, bin 1)。")
    set_notes(s, """[3:50-4:45] 这一页是全片最直接呼应马毅老师 DATA 8014 课程的核心表征几何证据！我们在全新种子上直接探针测量读出层前的隐层表征：
图 A (GMM-Cross, K=8)：原始输入和冻结特征 M2b 的 MCR² 随噪声单调下降，但端到端训练的 M3/M4 无需任何显式 MCR² 损失，竟在中噪语义分化区 bin 4 自发涌现出 68.8–70.4 bits 的倒 U 形 MCR² 峰值！
图 B (Gauss-LowRank, r=8)：直接印证 wang2026lowdim——固定特征 M2b 在高噪下有效秩高达 78.3、过滤不了 56D 正交噪声，而训练表征将有效秩压缩 4 倍到 19.8，几乎达到最优贝叶斯子空间投影 (97% 信号能量)。同时跨尺度 CKA 直接定量显示 M3 跨尺度耦合、M4 跨尺度专精。""")

    # =========================================================================
    # SLIDE 7: ETIOLOGY II & FIX — WEIGHTING STARVATION & ANNEALED MSNR (4:45 - 5:35)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "6. 病因 II 与修复：噪声加权几何 · WEIGHTING STARVATION & ANNEALING", "静态 Min-SNR-5 令极端噪声箱饥饿 >2,000×；余弦退火双向修复", "7 / 12")
    add_pic_fit(s, FIGS / "interventions.png", 0.42, 1.08, 5.95, 3.65)
    add_card(
        s, 0.42, 4.84, 5.95, 1.96, "精确求积诊断：极端噪声箱饥饿与梯度方差效应",
        [
            "**权重严重坍缩 (E_q[w_F]=1)：** 静态 Min-SNR-5 将 **89.0%** (64D) 与 **91.9%** (CIFAR-10) 的权重集中在中噪 bins 3–5，导致最低噪 bin 0 与最高噪 bin 9 饥饿 **2,340×–4,680×**。",
            "**同目标方差控制 (qw)：** 仅改变噪声采样分布并精确配平权重使期望损失不变，M3 主模态仍从 86 拖慢至 **192 步**，证明梯度方差同样主导动力学。",
        ],
        ORANGE, ORANGE_BG, title_sz=10.8, body_sz=9.4,
    )

    add_card(
        s, 6.56, 1.08, 6.35, 1.38, "因果修复方案：Annealed MSNR (余弦 Min-SNR → EDM，精确 E_q[w_F]=1)",
        [
            "w_ann(τ,σ) = α(τ) w_MinSNR(σ) + (1-α(τ)) w_EDM(σ)，其中 α(τ)=½(1+cos πτ/T) 并实时重归一化：早期享受中噪快收敛，后期恢复极端噪声箱全覆盖精修。",
        ],
        TEAL, TEAL_BG, title_sz=10.6, body_sz=9.4, bullet_prefix="",
    )
    add_table(
        s, 6.56, 2.55, 6.35, 2.75,
        ["分布", "加权策略 (M3, 381k)", "主模态 τ_50", "R_test (↓)", "R_bin0", "R_bin9"],
        [
            ["Gauss", "M3 EDM", "70", "0.00461", "0.00081", "0.00066"],
            ["Gauss", "Min-SNR-5 (静态)", "10", "0.00650", "0.00455", "0.00841"],
            ["Gauss", "Floored MSNR (0.25)", "10", "0.00454", "0.00125", "0.00185"],
            ["Gauss", "Annealed MSNR", "10", "0.00449", "0.00083", "0.00103"],
            ["NonGauss", "M3 EDM", "58", "0.01504", "0.00382", "0.00157"],
            ["NonGauss", "Min-SNR-5 (静态)", "10", "0.01634", "0.00762", "0.00703"],
            ["NonGauss", "Annealed MSNR", "10", "0.01466", "0.00398", "0.00173"],
        ],
        col_widths=[0.95, 1.95, 0.85, 0.90, 0.85, 0.85],
        font_sz=8.6,
        highlight_rows={3, 6},
        good_cells={(3, 3), (6, 3)},
        warn_cells={(1, 3), (1, 4), (1, 5), (5, 3), (5, 4), (5, 5)},
    )
    add_card(
        s, 6.56, 5.40, 6.35, 1.40, "验证收益：合成全臂最低风险 + CIFAR-10 跨架构最优均值",
        [
            "在 Gauss (4/5 种子) 与 NonGauss (5/5 种子，主频峰度 0.113→0.075) 均取得**全 6 臂最低 R_test**，彻底消除静态 Min-SNR 的 5–13× 极端箱误差。CIFAR-10 N=5k (" + wc["seed_lbl"] + ") 跨架构平均 KID 最优 (**" + wc["avg_ann"] + "** vs. EDM " + wc["avg_edm"] + " / Min-SNR " + wc["avg_min"] + ")。",
        ],
        NAVY, SLATE_BG, title_sz=10.6, body_sz=9.2, bullet_prefix="",
    )
    add_setting_bar(s, "左图：锁定种子 101–105 (90 次干预)。右表：全新种子 201–205 (Module S-W, 381k M3, 30k 步)；CIFAR-10 N=5k 详细对照见第 9 页。")
    set_notes(s, """[4:45-5:35] 病因二针对噪声加权。通过精确求积我们发现：在保持 E_q[w_F]=1 的统一标尺下，静态 Min-SNR-5 把 89–92% 的权重死死锁在中噪 bins 3–5，令极端箱 bin 0 和 bin 9 饥饿 2,340 到 4,680 倍！这就是为什么它在合成上抬高了 5–13 倍极端箱风险，在 CIFAR U-Net 上又重创精细像素恢复。
基于病因，我们设计余弦退火 Annealed MSNR：早期用 Min-SNR 抢占主模态 (70→10 步)，后期平滑退火回 EDM 补齐极端噪声箱。在全新种子上，它在 Gauss 和 NonGauss 上双双拿到全 6 臂最低 R_test，并将在第 9 页看到它同时解救了 CIFAR-10 U-Net 并刷出 DiT 最佳 KID。""")

    # =========================================================================
    # SLIDE 8: ETIOLOGY III — EDGE OF MEMORIZATION & CAUSAL STOP (5:35 - 6:25)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "7. 病因 III：记忆边界与早停 · EDGE OF MEMORIZATION", "100% 严格时序 τ_gen < τ_cand < τ_mem、3.6× 编码率暴涨与因果早停", "8 / 12")
    add_pic_fit(s, FIGS / "phase.png", 0.42, 1.08, 6.00, 3.62)
    add_card(
        s, 0.42, 4.80, 6.00, 2.00, "锁定验证集相变时序（60 次实验，100% 严格有序）",
        [
            "**15/15** 同时泛化与过拟合的运行满足 τ_gen < τ_cand。",
            "**30/30** 持续抄袭运行均在抄袭前触发 τ_cand（中位提前量 **8,750 步**）；另有 20/50 过拟合者在 30k 步前未抄袭 → τ_cand 是**必要先行信号**。",
            "要求单步探针佐证 (τ_over) 会漏检 **41/50** 真实过拟合者（C1 曲率 + C3 动量旋转）。",
        ],
        NAVY, SLATE_BG, title_sz=10.6, body_sz=9.4,
    )

    add_card(
        s, 6.60, 1.08, 6.31, 1.70, "表征几何病因（全新种子 201–205，NonGauss w=512，低噪 bin 1）",
        [
            "τ_cand=1k 之前，N=256 与 N=5k 同步压缩编码率 (168–194 → 69–79 bits, r_eff≈21)。",
            "越过 τ_cand 后，泛化 N=5k 保持压缩 (116 bits, 雅可比平直 0.985)；记忆 N=256 (47.9% 抄袭) 发生**剧烈解压缩**：R_0.5 **暴涨 3.6× (79→287 bits)**、有效秩 **飙升 6.4× (21.7→138.5)**、Δ_tv R 翻正至 **+34.7 bits**，且训练点输入雅可比坍缩 (**0.989→0.520**)，精确印证 Voronoi 记忆盆地几何 (buchanan2025edge)！",
        ],
        ORANGE, ORANGE_BG, title_sz=10.5, body_sz=9.1,
    )
    add_table(
        s, 6.60, 2.86, 6.31, 2.48,
        ["单元 (Dist, N, W)", "30k 抄袭 (阳/5)", "30k R_test", "τ_cand 步", "停 τ_cand 抄袭", "因果 val-min", "val-min R_test"],
        [
            ["Gauss, 256, 256", "20.9% (5/5)", "0.865", "1.6k", "1.3% (0/5)", "0.6% (0/5)", "0.025"],
            ["NG, 256, 512", "47.9% (5/5)", "1.090", "1.0k", "1.2% (0/5)", "0.5% (0/5)", "0.037"],
            ["NG, 512, 256", "7.7% (5/5)", "0.547", "3.4k", "1.1% (0/5)", "0.6% (0/5)", "0.028"],
            ["NG, 1k, 512", "6.1% (5/5)", "0.301", "5.4k", "1.0% (0/5)", "0.4% (0/5)", "0.024"],
            ["NG, 5k, 512 (对照)", "0.7% (0/5)", "0.018", "30.0k", "0.7% (0/5)", "0.5% (0/5)", "0.016"],
        ],
        col_widths=[1.48, 1.05, 0.72, 0.65, 0.85, 0.84, 0.72],
        font_sz=8.2,
        highlight_rows={1},
        warn_cells={(0, 1), (1, 1), (2, 1), (3, 1)},
        good_cells={(0, 4), (1, 4), (1, 5), (1, 6), (2, 4), (3, 4)},
    )
    add_card(
        s, 6.60, 5.44, 6.31, 1.36, "因果早停方案 (Module S-M)：清零 31/31 抄袭且零误伤泛化对照",
        [
            "在线监测 τ_cand 或因果 val-min (零未来偷看) 将 8 个单元的抄袭阳性从 **31/40 清零至 0/40**，NonGauss N=256 抄袭 47.9%→0.5%、R_test 降 30×、MMD² 降 2.8×，节省 **73–93%** 算力，N=5k 泛化对照 **0 误触发**。",
        ],
        TEAL, TEAL_BG, title_sz=10.5, body_sz=9.2, bullet_prefix="",
    )
    add_setting_bar(s, "左图：锁定种子 101–105 (Exp. 4, 60 次)。右表：全新种子 201–205 (Modules R2 + S-M, 8 单元×5 种子 = 40 次)；因果 val-min 仅回滚至 τ_cand+1k 前观测到的最低验证集检查点。")
    set_notes(s, """[5:35-6:25] 病因三揭示“记忆边界”的底层表征几何！
在锁定验证集 60 次有限样本实验中，泛化→过拟合→抄袭的严格时序 τ_gen < τ_cand < τ_mem 100% 成立，且 τ_cand 中位提前 8,750 步预警全部 30/30 次抄袭。
全新种子 R2 探针看到惊人的物理画面：τ_cand 之前，记忆组和泛化组都在压缩表征 (79 bits)；跨过 τ_cand 之后，泛化组保持低编码率与平直雅可比，而记忆组低噪编码率暴涨 3.6 倍到 287 bits、有效秩飙升 6.4 倍，且训练点局部雅可比坍缩至 0.52——这就是局部 Voronoi 记忆盆地的直接几何签名！利用 τ_cand 在线因果早停，清零了 31/31 次合成抄袭且节省 73–93% 算力。""")

    # =========================================================================
    # SLIDE 9: NATURAL IMAGES (CIFAR-10) — BOTTLENECK PROOF & WEIGHTING (6:25 - 7:25)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "8. 自然图像验证 (CIFAR-10) · CAUSAL BOTTLENECK & WEIGHTING", "归零 U-Net 双空间跳连使有效秩对齐 DiT (3.7×) 并削减 61% 抄袭", "9 / 12")
    add_pic_fit(s, FIGS / "cifar_solutions.png", 0.42, 1.02, 12.49, 3.12)

    add_table(
        s, 0.42, 4.22, 7.18, 2.58,
        ["M2 消融臂 (N=1k, 参数)", "策略", "种子", "KID↓", "Cov%", "像素抄袭%", "中噪 r_eff", "低噪 Δ_tv R"],
        [
            ["U-Net (11.6M, 32+16跳连)", "50k", "3", "0.0696", "26.6", "16.92", "117.9", "+0.18"],
            ["U-Net no-skip32 (单拆h1)", "50k", "1", "0.0625", "29.2", "19.66", "108.5", "+0.88"],
            ["U-Net no-skip32+16 (纯8×8)", "50k", "3", "0.0693", "30.6", "6.61", "32.1", "+9.43"],
            ["U-Net (11.6M)", "停 τ_cand", "3", "0.0799", "24.2", "0.66", "40.9", "+1.16"],
            ["DiT-S/4 (25.0M, 8×8全局)", "50k", "3", "0.0550", "29.5", "0.90", "28.0", "-2.43"],
            ["DiT-S/4 (25.0M)", "停 τ_cand", "3", "0.0951", "17.9", "0.22", "19.1", "+0.50"],
        ],
        col_widths=[2.12, 0.80, 0.46, 0.72, 0.62, 0.84, 0.80, 0.82],
        font_sz=8.2,
        highlight_rows={2},
        warn_cells={(0, 5), (0, 6), (1, 5), (5, 3)},
        good_cells={(2, 4), (2, 5), (2, 6), (3, 5), (4, 3), (4, 5), (4, 6)},
    )
    add_card(
        s, 7.75, 4.22, 5.16, 2.58, "先证伪 → 再立因果：架构即表征瓶颈",
        [
            "**先证伪单跳连假设：** 仅归零 32×32 跳连 h1 (no-skip32) 或加 Dropout(0.5) 均*失败* (抄袭 19.7%/22.5%)，因为 16×16 跳连 h2 仍绕过瓶颈。",
            "**3/3 种子因果证实：** 等参归零双跳连 h1+h2 (11.61M) 将 U-Net 384D 中噪有效秩暴降 **3.67× (117.9→32.1 ≈ DiT 28.0)**，抄袭降 **61%**、R_test 降 **41%**、Cov 升 **+4.0 pp**；残余 6.6% vs. 0.9% 对应低噪 Δ_tv R (+9.43 vs. -2.43)。",
            "**W-CIFAR (N=5k, " + wc["seed_lbl"] + ")：** Annealed 在 U-Net 上 3/3 击败 Min-SNR (" + wc["um_kid_s"] + "→" + wc["ua_kid_s"] + "，且 2/3 略胜 EDM " + wc["ue_kid_s"] + ")，在 DiT 达最佳 KID (**" + wc["da_kid_s"] + "** vs. " + wc["de_kid_s"] + "/" + wc["dm_kid_s"] + ")，跨架构均 KID 最优 (**" + wc["avg_ann"] + "**)！",
        ],
        TEAL, TEAL_BG, title_sz=10.4, body_sz=8.9,
    )
    add_setting_bar(s, "全新种子 201–203 (严格隔离锁定 101–103)，CIFAR-10 32×32 无翻转，BF16 训练 / FP32 Heun-35 评估 (5k 样本)，离线 InceptionV3。早停边界：停 τ_cand 将 U-Net 抄袭压降 26× (7.5k步)，但伤害慢记忆 DiT (KID 0.055→0.095)。")
    set_notes(s, """[6:25-7:25] 现在回答反常 3 与反常 2 的自然图像因果验证！
先看 M2 (CIFAR-10 N=1000, 3 个全新种子)：我们遵守先证伪铁律——先测试只去掉 32×32 跳连 h1 或对其加 Dropout，结果失败 (抄袭 19.7%/22.5%)，因为 16×16 跳连 h2 仍在绕过 8×8 瓶颈。随后我们在精确保持 11.61M 参数量下同时归零 h1 和 h2 (no-skip32+16)：3/3 种子一致地将 U-Net 的 384D 中噪有效秩骤降 3.67 倍 (117.9→32.1)，几乎精准对齐 DiT 的 28.0，同时削减 61% 像素抄袭、降低 41% 测试风险并提升 Coverage +4.0 pp！
同时看边界：τ_cand 早停虽把 U-Net 抄袭压降 26 倍且省 6.7× 算力，但绝不能盲目套在慢记忆 DiT 上，否则 KID 从 0.055 恶化到 0.095。右图 W-CIFAR N=5k 同样证实 Annealed MSNR 挽救 U-Net 并刷出 DiT 最佳 KID。""")

    # =========================================================================
    # SLIDE 10: ETIOLOGY IV & REPAIR — JVP BREAKDOWN & K=50 SHADOW (7:25 - 8:15)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "9. 病因 IV 与修复：前瞻预测 · JVP BREAKDOWN & K=50 SHADOW ROLLOUT", "单步 JVP 为何幅度崩溃？唯有校准后 K=50 活体 Adam 影子推演达正 R²", "10 / 12")
    add_pic_fit(s, FIGS / "forecast.png", 0.42, 1.08, 6.50, 3.85)
    add_card(
        s, 0.42, 5.02, 6.50, 1.78, "单步线性化失效病因：正二阶曲率 (C1) + Adam 动量旋转 (C3)",
        [
            "恒定学习率平台期 (τ≥1k)，**100%** 模态-噪声箱存在正曲率残差，抵消每步线性 JVP 降幅的 **54–94%**；同时 Adam 一阶动量使实时更新与边际梯度余弦相似度仅 **0.072**。",
            "直接将单步导数线性外推 H=2k–5k 步，必然导致幅度爆炸 (**RMSE 288–712**)，也解释了为何单步 JVP 漏检 41/50 过拟合。",
        ],
        ORANGE, ORANGE_BG, title_sz=10.6, body_sz=9.4,
    )

    add_table(
        s, 7.08, 1.08, 5.83, 3.12,
        ["预测器 (全新种子 201–205)", "Exp3 路径", "Exp3 分叉", "Exp4 路径", "平均 ρ"],
        [
            ["zero_pred (零基线 R²=0)", "0.588", "0.737", "0.604", "—"],
            ["局部趋势 Baseline 3/3b", "2.638", "2.108", "2.307", "-0.004"],
            ["原始 1-step JVP", "614.8", "394.1", "495.8", "+0.330"],
            ["因果校准 1-step JVP", "0.802", "0.813", "0.689", "+0.298"],
            ["幂律外推 K=50 shadow", "17.1", "19.8", "13.6", "+0.350"],
            ["因果校准 K=50 shadow", "0.547", "0.692", "0.586", "+0.335"],
        ],
        col_widths=[2.33, 0.88, 0.88, 0.88, 0.86],
        font_sz=8.6,
        highlight_rows={5},
        good_cells={(5, 1), (5, 2), (5, 3)},
        warn_cells={(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2), (4, 3)},
    )
    add_card(
        s, 7.08, 4.30, 5.83, 2.50, "修复验证与诚实失效边界 (Module S-P)",
        [
            "**先报证伪：** 不仅原始 JVP 与幂律外推失败，连**因果校准单步 JVP (0.689–0.813)** 也全部输给零基线 zero_pred (0.588–0.737)，说明仅做标量缩放无法补救曲率+动量缺失。",
            "**唯一正 R² 胜者：** 仅 **K=50 活体 Adam 影子推演 + 因果岭校准** (2.5% 算力开销，比特级恢复状态) 在 3/3 队列击败 zero_pred (Exp3 5/5 胜，Exp4 4/5 胜)。",
            "**过拟合佐证近乎翻三倍：** [τ_cand, τ_cand+1k] 窗口检出从 1 步 JVP 的 **5/25 (20%)** 跃升至 **14/25 (56%)** (≥τ_cand 达 23/25)，直接反证 C1+C3！",
            "**诚实上限：** 单条带噪 50 步推演在单调爬升的 Exp4 Task 2 风险 AUROC 上仍逊于 1k 步局部趋势 (**0.600** vs. 0.940)。",
        ],
        TEAL, TEAL_BG, title_sz=10.5, body_sz=8.9,
    )
    add_setting_bar(s, "左图：锁定种子 101–105/101–103 (H=2k 合成 / 5k CIFAR)。右表：全新种子 201–205 (Module S-P, 5 种子均值)，严格因果岭回归仅使用历史起点数据拟合。")
    set_notes(s, """[7:25-8:15] 病因四解剖单步 JVP 为何幅度崩溃。在恒定学习率平台期，100% 的模态-噪声项存在正二阶曲率抵消 54–94% 的线性步长，叠加 Adam 动量旋转 (余弦仅 0.072)，导致直接外推误差爆炸。
我们设计了比特级保存与恢复 Adam 状态和 RNG 的 K=50 步活体影子推演，并坚持把零预测基线 zero_pred 摆在第一行：可以看到原始 JVP、幂律外推、甚至因果校准后的单步 JVP 全都输给 zero_pred！只有校准后的 K=50 活体 Adam 影子推演在全部三个队列拿到正 R²，并把过拟合窗口佐证率从 5/25 提升近三倍到 14/25。同时我们诚实报告它的边界：单条 50 步推演方差较大，在单调过拟合的 Exp4 Task 2 AUROC 上仍不如平滑的 1k 步局部趋势。""")

    # =========================================================================
    # SLIDE 11: UNIFIED DATA 8014 SYNTHESIS (8:15 - 9:05)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "10. DATA 8014 统一理论图景 · UNIFIED REPRESENTATION FRAMEWORK", "表征压缩—解压缩动力学与四大因果杠杆的统一机理图", "11 / 12")
    add_pic_fit(s, FIGS / "unified_mechanism.png", 0.42, 1.04, 12.49, 4.02)

    add_card(
        s, 0.42, 5.14, 6.12, 1.70, "与马毅老师 DATA 8014 课程四大理论支柱精准呼应",
        [
            "**Ch. 2 / HW1–2 (低维子空间, wang2026lowdim)：** 端到端扩散表征将高噪正交噪声有效秩压缩 4×，匹配最优贝叶斯投影 (97% vs. 固定特征 46%)。",
            "**Ch. 4 / HW3 (编码率与 MCR²)：** 中噪语义分化自发极大化类间编码率缩减 ΔR_0.5 (69–70 bits)；跨越记忆边界等价于低噪表征的失控解压缩 (3.6× 暴涨)。",
        ],
        TEAL, TEAL_BG, title_sz=10.8, body_sz=9.4,
    )
    add_card(
        s, 6.79, 5.14, 6.12, 1.70, "架构即隐式正则化 & 去噪—采样分离 (HW4 / De Bruijn)",
        [
            "**Ch. 5 / HW4 (瓶颈与 CRATE 几何, buchanan2025edge)：** Patchified 全局注意力强制低秩瓶颈 (r_eff=28)；U-Net 空间跳连绕过压缩 (r_eff=118→17% 抄袭)；归零双跳连闭合秩鸿沟 (32.1)。",
            "**De Bruijn 恒等式警示：** 标量 MSE 去噪风险不能替代逆向采样质量 (C5) 与表征几何诊断。",
        ],
        NAVY, SLATE_BG, title_sz=10.8, body_sz=9.4,
    )
    add_setting_bar(s, "统一回答课程主题：扩散训练动力学 = 低维表征压缩 (泛化) 与局部 Voronoi 解压缩 (记忆) 的竞争，由架构瓶颈、加权平衡与优化器曲率共同调控。")
    set_notes(s, """[8:15-9:05] 这张总图把我们的全部发现收束为 DATA 8014 统一的“表征压缩—解压缩动力学”框架：
训练沿时间轴经历三阶段——泛化期完成低维子空间压缩与中噪 MCR² 涌现；过拟合拐点 τ_cand 提前预警且需 K=50 影子推演消除曲率盲区；记忆期发生低噪编码率暴涨与 Voronoi 雅可比坍缩，而 U-Net 空间跳连充当了绕过瓶颈的“记忆捷径”。下方四大因果杠杆分别精准作用于对应环节。""")

    # =========================================================================
    # SLIDE 12: CONCLUSION, PLAYBOOK & LIMITATIONS (9:05 - 10:00)
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "11. 结论、工程决策手册与研究边界 · CONCLUSION & PLAYBOOK", "四大因果杠杆适用场景、实证收益与明确失效边界", "12 / 12")
    add_table(
        s, 0.42, 1.12, 12.49, 3.65,
        ["因果杠杆", "推荐适用场景", "全新种子实证收益", "明确失效边界 / 诚实局限"],
        [
            [
                "Annealed MSNR\n(余弦退火加权)",
                "跨架构默认多尺度加权，替代静态 Min-SNR",
                "合成 6 臂最低 R_test (Gauss 4/5, NG 5/5)；CIFAR 3-seed 在 U-Net (" + wc["ua_kid_s"] + ") 与 DiT (" + wc["da_kid_s"] + ") 均达最低平均 KID (均值 " + wc["avg_ann"] + ", Cov 40.0%)",
                "CIFAR 测试去噪风险 R_test 仍略高于纯 EDM (0/3 种子)；U-Net 覆盖率略低于纯 EDM (" + wc["ua_cov"] + " vs. " + wc["ue_cov"] + ") 且跨种子方差略大",
            ],
            [
                "双空间跳连瓶颈\n(no-skip32+16)",
                "中小样本 U-Net 防像素级记忆抄袭",
                "等参 (11.61M) 降中噪有效秩 3.67× (118→32)，砍抄袭 61%、降 R_test 41%、升 Cov +4.0 pp (3/3 种子)",
                "仅拆单跳连 h1 完全无效 (19.7% 抄袭)；与 DiT 仍存 6.6% vs. 0.9% 低噪瓶颈残余差",
            ],
            [
                "因果 τ_cand 早停\n(在线监测回滚)",
                "快记忆 regime（MLP、强跳连 U-Net）",
                "清零 31/31 合成抄袭 (0/40 阳性)，U-Net 抄袭压降 26× (0.66%)，省 73–93% 算力，N=5k 零误触",
                "严禁盲目用于慢记忆 DiT：会伤害生成质量 (KID 0.055→0.095, Cov 29.5%→17.9%)",
            ],
            [
                "K=50 活体影子\n(因果岭校准)",
                "干预分叉幅度前瞻预测 & 过拟合佐证",
                "唯一在 3/3 队列击败 zero_pred (R²>0) 的方法；窗口过拟合佐证翻近 3 倍 (5/25→14/25)",
                "单条带噪 50 步推演在单调爬升的 Exp4 Task 2 AUROC 上逊于 1k 步局部趋势 (0.60 vs. 0.94)",
            ],
        ],
        col_widths=[1.95, 2.55, 4.10, 3.89],
        font_sz=9.0,
        good_cells={(0, 2), (1, 2), (2, 2), (3, 2)},
        warn_cells={(0, 3), (1, 3), (2, 3), (3, 3)},
    )
    add_card(
        s, 0.42, 4.98, 6.12, 1.82, "一句话回答论文题目",
        [
            "扩散模型训练动力学由**低维表征压缩（泛化）**与**局部高秩解压缩（记忆）**的竞争主导，并受**架构瓶颈（跳连 vs. 全局注意力）**、**全尺度噪声加权平衡**与**优化器二阶曲率/动量**共同支配。",
        ],
        TEAL, TEAL_BG, title_sz=11.2, body_sz=10.2, bullet_prefix="",
    )
    add_card(
        s, 6.79, 4.98, 6.12, 1.82, "可复现性与科研规范审计",
        [
            "**零泄露防线：** 4 个 SHA-256 锁定验证文件全程零改动；全部新表征与方案仅跑全新隔离种子 (201–205 / 201–203)。",
            "**工程验证：** 全套 **29/29** pytest 自动化测试通过（含 HW3 MCR² 解析精度 <1e-10、GPU 对齐与锁校验），代码与报告推送至分支 `shift-d`。谢谢各位老师与同学，欢迎提问！",
        ],
        NAVY, SLATE_BG, title_sz=11.2, body_sz=9.6,
    )
    set_notes(s, """[9:05-10:00] 最后一页给出面向实践者的决策手册：每个干预方案我们都并列写清了“何时用、全新种子实证收益、以及明确失效边界”。
一句话总结我们的全部研究：扩散训练动力学本质上是低维表征压缩（泛化）与局部高秩解压缩（记忆）的竞争，由架构瓶颈、加权几何和优化器曲率共同调节。全部 29/29 自动化测试与 SHA-256 零泄露审计已通过。感谢马毅老师和各位同学，欢迎提问！""")

    # =========================================================================
    # BACKUP SLIDE B1: ZERO-LEAKAGE AUDIT & THRESHOLD SUBTLETIES
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "Q&A 备用页 B1 · ZERO-LEAKAGE AUDIT & THRESHOLD DETAILS", "三层零泄露锁校验 & CIFAR-10 阈值边界解析", "B1 / 2")
    add_card(
        s, 0.42, 1.15, 6.12, 2.68, "三层种子隔离与 4 文件 SHA-256 防篡改锁",
        [
            "**Tier 1 (Seed 0 预实验冻结)：** 确定 JVP 坐标、探针频率与 12 单元 Exp. 4 网格，冻结于 `docs/PILOT_FREEZE.json`。",
            "**Tier 2 (锁定验证 101–105 / 101–103)：** 经 `run_shift_c.py` 与 `prospective_eval.py` 一次性发布，4 个核心文件由 `test_confirmation_archive.py` 校验 SHA-256。",
            "**Tier 3 (全新种子 201–205 / 201–203)：** `ext_cifar_solutions.py` 内置硬校验，直接拒绝锁定种子 {0, 101, 102, 103}。",
        ],
        NAVY, SLATE_BG, title_sz=11.2, body_sz=9.6,
    )
    add_card(
        s, 0.42, 4.00, 6.12, 2.75, "29/29 自动化单元测试覆盖清单",
        [
            "**18 项原主线测试：** Shift A/B/C 动力学、求积、探针与 4 文件 SHA-256 锁定验证。",
            "**7 项 Phase-1 扩展测试：** HW3 解析 MCR² 精度 (<1e-10)、E_q[w_F]=1 精确归一、BatchedEDMMLP 与单模型 Adam 等价性 (<1e-4)、GPU 探针/影子比特级状态恢复。",
            "**4 项 Phase-2 CIFAR 测试：** BottleneckedUNet32 精确 11.61M 同参、384D 特征有限性、CIFAR 调度归一与锁定种子拦截。",
        ],
        TEAL, TEAL_BG, title_sz=11.2, body_sz=9.6,
    )
    add_card(
        s, 6.79, 1.15, 6.12, 2.68, "为何 CIFAR U-Net 抄袭 17.1% 却触发 0/3 严格 τ_mem？",
        [
            "N=1,000 下 U-Net 三种子像素抄袭率为 15.0%、17.6%、18.6%（均值 **17.10%** vs. 对照 0.84%，Fisher p < 10^-112，被标记样本中位最近邻距离 d₁ 腰斩 43→22，训练亲和度 0.601）。",
            "抄袭集中在 277–373 张“原型训练图”，导致 `unique_fraction` = **0.368–0.400**，略低于事前设定的 0.50 防坍缩启发式门控。",
            "**方法论启示：** 必须联合汇报 1%-FPR 抄袭率、Fisher p 与唯一近邻覆盖率，以区分“原型集中抄袭”与“全集均匀记忆”。",
        ],
        ORANGE, ORANGE_BG, title_sz=11.2, body_sz=9.6,
    )
    add_card(
        s, 6.79, 4.00, 6.12, 2.75, "为何 0/42 CIFAR 运行触发 τ_gen 与 τ_over？",
        [
            "**τ_gen (0/42)：** 与拥有精确贝叶斯后验均值 m* 的合成数据不同，CIFAR-10 对标干净像素 x，图像自身不可约贝叶斯噪声使 R_val/R_val(0) 存在约 **0.46** 的下界，高于 0.25 阈值。",
            "**τ_over (0/42)：** 26/42 运行（含全部 N=1k 模型 3/3）均触发了基于损失的 τ_cand，但 0/42 通过 1 步 JVP 验证门控——正是因为 C1 曲率 + C3 Adam 动量翻转了单步内积符号。",
        ],
        PURPLE, PURPLE_BG, title_sz=11.2, body_sz=9.6,
    )
    add_setting_bar(s, "审计代码位置：tests/test_confirmation_archive.py::test_release_sources、tests/test_extensions_phase{1,2}.py 及 paper/appendix.tex Appendix F。")
    set_notes(s, """[Q&A Backup B1] 如评委追问零泄露验证或为何 CIFAR U-Net 抄袭 17.1% 但严格 τ_mem 计数为 0，直接切此页：说明 unique_fraction=0.37–0.40 刚好低于 0.50 门控，反映了原型集中抄袭；并说明干净图像不可约噪声下界 0.46 解释了 τ_gen。""")

    # =========================================================================
    # BACKUP SLIDE B2: SAMPLER SEPARATION (C5) & FULL SYNTHETIC SOLUTIONS
    # =========================================================================
    s = new_slide(prs)
    add_header(s, "Q&A 备用页 B2 · SAMPLER SEPARATION (C5) & SYNTHETIC SUMMARY", "固定权重下的采样器分离 (De Bruijn / C5) 与合成方案全景图", "B2 / 2")
    add_pic_fit(s, FIGS / "solutions_synthetic.png", 0.42, 1.04, 12.49, 3.45)
    add_table(
        s, 0.42, 4.62, 6.70, 2.15,
        ["模型 (N=5k, 锁定 101–103)", "损失", "采样器 (配对初噪, 69 NFE)", "KID (↓)", "Cov% (↑)", "Affinity"],
        [
            ["U-Net (11.6M)", "EDM", "Heun-35 (确定性 ODE)", "0.0372", "41.7", "0.521"],
            ["U-Net (11.6M)", "EDM", "Stochastic EDM (SDE)", "0.0320", "42.3", "0.530"],
            ["DiT-S/4 (25.0M)", "EDM", "Heun-35 (确定性 ODE)", "0.0451", "31.1", "0.517"],
            ["DiT-S/4 (25.0M)", "EDM", "Stochastic EDM (SDE)", "0.0478", "30.5", "0.501"],
        ],
        col_widths=[1.75, 0.65, 1.90, 0.80, 0.80, 0.80],
        font_sz=8.6,
        highlight_rows={1},
        good_cells={(1, 3), (1, 4), (2, 3)},
        warn_cells={(3, 3)},
    )
    add_card(
        s, 7.30, 4.62, 5.61, 2.15, "De Bruijn / 失效源 C5 机理启示",
        [
            "在**完全相同的训练权重**与完全配对的 5,000 个初始噪声隐变量下，仅将确定性 Heun-35 改为随机 EDM 采样器：",
            "U-Net 的 KID 在 **3/3 种子上全部降低** (0.0372→0.0320)，而 DiT-S/4 的 KID 反而升高 (0.0451→0.0478，种子符号混杂)。",
            "这从实验上直接确立了训练期 MSE 去噪风险与逆向采样动力学的根本分离。",
        ],
        NAVY, SLATE_BG, title_sz=10.8, body_sz=9.4,
    )
    add_setting_bar(s, "上图：全新种子 201–205 合成修复全景 (Modules S-W / S-M / S-P)。下表：锁定种子 101–103，CIFAR-10 N=5,000，50k 步，69 NFE 等算力配对采样对照。")
    set_notes(s, """[Q&A Backup B2] 如评委追问训练期去噪损失与生成质量为何脱钩，切此页展示固定权重、配对初始噪声下的 C5 采样器分离对照，同时附带合成端三大修复方案 (S-W / S-M / S-P) 的完整可视化汇总图。""")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved editable PPTX ({len(prs.slides)} slides): {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
