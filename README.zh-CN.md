# 扩散模型训练动力学的核心支配机制研究（DATA 8014）

> 🌐 **语言切换 / Language**: [English (`README.md`)](README.md) | **简体中文**  
> **课程项目**：DATA 8014（2026 秋季，SLAI · 马毅老师《深度表征学习》）— *What Governs the Training Dynamics of Diffusion Models?*（**Shift D 全量完结：高维表征几何、11 项先证伪因果修复、9.0 页终稿论文与双格式极简视觉 PPT**）  
> **团队成员**：刘亚东（Yadong Liu）· 钱思伊（Siyi Qian）· 王文哲（Wenzhe Wang）  
> **最新进展（分支 `shift-d`）**　Shift A/B/C（**390 次 SHA-256 锁定验证实验**）与 **Shift D**（全新隔离种子 `201–205` / `201–203` 上 **201 次表征几何与因果修复实验**）全部完成并通过验真（**`29/29 pytest` 全绿**，4 个锁定发布文件零改动）。
>
> 📄 **[终版 9 页论文 PDF](paper/main.pdf)** · 🖥️ **[17 页纯英文矢量幻灯片 PDF](paper/slides.pdf)** · 📊 **[可编辑纯英文 PPTX](docs/DATA8014_Final_Presentation.pptx)** · 📈 **[中文结果总榜](docs/RESULTS_SUMMARY.zh-CN.md#5-全新种子-data-8014-表征几何诊断与因果修复shift-dseeds-201205--201203)** · 🗣️ **[汇报讲稿](docs/PRESENTATION.md)**
> **硬件要求**：**单张 `≥ 6 GB` 显存 CUDA GPU 即可复现**（峰值显存：64D `0.03 GB`、`M5a` UNet `2.28 GB`、`M5b` `DiT-S/4` `3.69 GB`；零 DDP；支持双卡 RTX 5090 进程级并行）

---

## 📚 项目文档导航总表（点击直达各模块）

为了让三位成员在不同棒次快速找到所需信息，我们将**已验证结果、角色执行手册、交接记录、数学总规范与决策日志**拆分为独立模块文档，统一在此索引：

| 文档模块 | 双语入口 | 核心内容 | 主要面向 | 当前状态 |
| :--- | :---: | :--- | :---: | :---: |
| **已验证结果与核心结论汇总** | [简体中文](docs/RESULTS_SUMMARY.zh-CN.md) \| [EN](docs/RESULTS_SUMMARY.md) | **动态战报**：Shift A（`F1–F4`）、Shift C（390 次锁定验证）及 **Shift D（201 次全新种子 DATA 8014 表征几何与因果修复）** | 全员 / 评审查阅 | `Shift D 已验证` |
| **分角色执行手册与接力指南** | [简体中文](docs/SHIFT_GUIDES.zh-CN.md) \| [EN](docs/SHIFT_GUIDES.md) | **谁做什么 & 怎么接手**：`Member A/B/C/Finale` 职责总表、**第二棒 5 步无痛接手实操**、Days 4–6 依赖顺序与第三棒接手说明 | 第二棒 / 第三棒 | `执行中` |
| **第一棒完整交接文档（`HANDOFF_1`）** | [简体中文](docs/HANDOFF_1.zh-CN.md) \| [EN](docs/HANDOFF_1.md) | **Shift A → Shift B 交接详情**：`$DIFF_SHARED_DIR` 精确路径、数据切分 SHA-256 校验和、核心实测指标与 Member B 检查清单 | 第二棒必读 | `已完成` |
| **实验与工程总规范（`EXPERIMENTAL_SPEC`）** | [简体中文](docs/EXPERIMENTAL_SPEC.zh-CN.md) \| [EN](docs/EXPERIMENTAL_SPEC.md) | **唯一真相源（Rev. 4+）**：可证伪中心问题 `RQ1–RQ3`、显式成立条件 `C1–C5`、数学/探针修复及**零 `TBD` 总实验设置矩阵（§6）** | 全员 | `已锁定 (Rev. 4+)` |
| **10 天接力执行计划（`PROJECT_PLAN`）** | [EN](docs/PROJECT_PLAN.md) | 锚定日期的 10 天 SLAI 排期（`12.6–12.15`）、Tier A / 论文版 `Tier B3+` 里程碑与附录压测规划 | 全员 | `已锁定 (Rev. 4+)` |
| **决策与实机测速日志（`DECISION_LOG`）** | [EN](docs/DECISION_LOG.md) | 已锁定方法学决策（`D-001`–`D-009`）、Day 1 实机测速、Pilot 冻结锁定表（§3）与各棒 AI 工具使用记录 | 全员 | `持续更新` |
| **顶会文献对齐表（`LITERATURE_MAP`）** | [EN](docs/LITERATURE_MAP.md) | 2021–2026 顶会相关工作映射、已核验出版元数据及 Related Work 差异化定位 | 第三棒写作用 | `已完成` |
| **交接文档标准模板（`HANDOFF_TEMPLATE`）** | [EN](docs/HANDOFF_TEMPLATE.md) | 供第二棒在 12 月 11 日晚撰写 `docs/HANDOFF_2.md` 使用的标准化交接模板 | 第二棒（Day 6） | `模板就绪` |
| **终版 9.0 页论文（`paper/main.pdf`）** | [PDF](paper/main.pdf) \| [main.tex](paper/main.tex) | 官方 ICLR 2027 模板（正文精确 **9.0 页** + 13 页文献/附录，零溢出零未定义引用） | 评审 + 全员 | `Shift D 终稿` |
| **10 分钟纯英文极简视觉双格式 PPT** | [矢量 PDF](paper/slides.pdf) \| [可编辑 PPTX](docs/DATA8014_Final_Presentation.pptx) | **纯英文 17 页（13 主汇报 + 2 备用 + 14 项全实验总表 + 末页回归主题四大法则总结）**：3D 球面流形、Gram/CKA/JVP 热力图、真实 CIFAR-10 去噪/复制画廊与英文计时演讲备注 | 结课汇报 + 全员 | `Shift D 终稿` |
| **零基础中文全景解读与答辩手册** | [中文 PDF](docs/DATA8014_Project_Guide_zh.pdf) \| [LaTeX](docs/DATA8014_Project_Guide_zh.tex) | **无代号大白话通俗讲义**：零基础扩散入门、双战场设计、全项目 14 项试错脉络、17 页 PPT 逐页上台讲稿与 10 个马毅老师视角模拟答辩 Q&A | 零基础速通 / 答辩演练 | `Shift D 终稿` |

---

## 1. 整体研究路线图

### 中心可证伪问题
> *在连续时间 EDM 预条件去噪器 $D_{\theta(\tau)}(x_\sigma,\sigma)$（64D 合成 $\sigma\in[10^{-2}, 80]$；CIFAR-10 $\sigma\in[0.004, 160]$，$\sigma_{\rm data}=1$）的**优化训练轴 $\tau$**上，**模态分辨的验证集跨噪声耦合算子 $I^{\rm val}_{v,b\leftarrow a}(\tau)$** 在多大程度上能够解释并前瞻预测（i）统计模态习得顺序、（ii）训练设计干预 $(q, w, \text{架构})$ 下的模态响应，以及（iii）有限样本总体风险恶化拐点 $\tau_{\rm over}$；又有哪些精确动力学条件（`C1–C5`）决定了它的有效域与失效边界？*

### 端到端 10 天科研与接力流程图

```mermaid
flowchart TD
    Q["中心问题: C1-C5 显式条件下的 RQ1-RQ3"] --> A["Shift A (Days 1-3, 已完成): 精确理论, M1-M4, Exp 1 (26 Pilot + 60 Confirm), A+1..4, Tier B3+ 测速"]
    A --> B["第二棒  先导规则冻结和 390 条训练轨迹及分叉"]
    B --> C["第三棒  12 月 14 日独立评测、配对比较、图表与论文"]
    C --> D["Shift D (已完成, 分支 shift-d): DATA 8014 表征几何 (R1/R2)、全新种子 201-205/201-203 11项先证伪方案、9页终稿论文与 17 页纯英文极简视觉双格式 PPT"]
    D --> E["Finale: 确认钱思伊贡献条目并完成现场 10 分钟课程汇报"]
```

### 三大可操作子问题（`RQ1–RQ3`）与五条成立/失效条件（`C1–C5`）
完整数学形式化与零 `TBD` 超参数设置见 [`docs/EXPERIMENTAL_SPEC.zh-CN.md`](docs/EXPERIMENTAL_SPEC.zh-CN.md) §0–§6：

1. **RQ1 — 模态习得与干预机制（Exp 1–3）**：在严格去混杂的优化器三轴（**轴 1A** `Full-GD` 精确 ODE 理论、**轴 1B** 统一 `Adam lr=1e-3, B=64` 下的 `M1–M4` 表征梯队、**轴 1C** `SGD` vs. `Adam` 桥接）及匹配 $F$-空间有效步长（$\mathbb{E}_q[w_F]=1$）下，数据协方差谱、协方差匹配的四阶累积量与跨噪声参数共享（$I_{v,b\leftarrow a}$，在线 FP32 eager 模式 10-JVP 探测）如何共同支配模态习得时间 $\tau_i(\rho)$（双分辨率早期网格）及 `EDM` / `Min-SNR-5` / `q_low` / `qw-control` / 去耦 `M4` / `M5a` UNet vs. `M5b` `DiT-S/4` 下的干预响应？
2. **RQ2 — 前瞻预测力与失效边界（Task 1a / 1b / 2）**：从 $\tau \ge \tau_{\rm start}=1{,}000$ 起，采用预注册对数指数预测器（64D $H=2{,}000$ / CIFAR-10 $H=5{,}000$，`val_probe` 输入 → 锁定 `test`/总体目标，跨 5 个合成配对 seed `101–105` 与 3 个 CIFAR-10 配对 seed `101–103`），何时 $I^{\rm val}_{v,b\leftarrow a}$ 显著优于 **Baselines 1, 2, 3 与 3b（对角 $qw$ 缩放局部斜率）**（严格在 `is_canonical_grid == 1` 子网格上评估），又在何处受曲率噪声底（**C1**）、Rich 特征漂移（**C2**）与优化器预条件（**C3**）制约？
3. **RQ3 — 去噪器过拟合 vs. 逆向采样记忆解耦（Exp 4 & CIFAR-10）**：跨嵌套 $(N, W)$，训练期去噪器过拟合（$\tau_{\rm over}$，定义于 $w_{\rm train}$ 匹配的 $L_{\rm val}$ 并由 $\langle\nabla L_{\rm val}^{(w_{\rm train})}, \overline{\Delta\theta}\rangle > 0$ 交叉验证）与按 `(dist, N, seed)` 在 `val_cal` 校准的生成复制率拐点（$\tau_{\rm mem}$，两样本检验 + 欠拟合守卫）及离线 Heun-ODE 分布质量（多尺度 RBF-MMD / KID / Coverage / 等池 Affinity）何时一致、何时被逆向采样解耦（**C5**）？

**实验主次分级（严格聚焦 ≤ 9.0 页正文 + 不限页附录）**：
- **合成核心主轴**：协方差完全一致的对比组 `Gauss-Spec`（$\alpha=1.5$）vs. `NonGauss-4thPair`（$\kappa_4=-1.3122$）。
- **合成结构对照**：平坦谱 `Gauss-Spec`（$\alpha=0.5$）、低秩子空间 `Gauss-LowRank`（$r\in\{8,16\}$）、跨坐标非线性 `GMM-Cross`（$K=8$）。
- **真实图像核心（已锁定论文版 `Tier B3+`）**：**42 full CIFAR-10 runs + 18 短期 Task 1b 分叉**（`M5a` 11.61M UNet vs. `M5b` 25.04M `DiT-S/4`，**`-7.1% ≤ ±15%` 算力对齐**，峰值显存 `3.69 GB`；$N\in\{1\text{k},5\text{k},10\text{k},40\text{k}\}$，关闭水平翻转，四个径向 DCT 频段，离线 NFE 匹配 Heun-35 PF-ODE vs. EDM SDE）。
- **附录深度压测（`A+/B+/C+`）**：`A+1..4`（已完成）、`B+1..2`（扩展图像缩放与 ODE/SDE 解耦）、`C+1..2`（机制引导在线调度器与离线早停分析）。

---

## 2. 每个人做什么 — 10 天三人接力分工总表

逐日依赖顺序与交付细节见 **[`docs/SHIFT_GUIDES.zh-CN.md`](docs/SHIFT_GUIDES.zh-CN.md)** 与 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)：

| 棒次与日期 | 负责人 | 核心科研与工程职责 | 当前状态 | 交付门控 / 交接产物 |
| :--- | :---: | :--- | :---: | :--- |
| **Shift A（第一棒）**<br>`Days 1–3`（12.6–12.8） | **Member A**<br>（刘亚东） | Rev. 4+ 规范（`RQ1–RQ3`、`C1–C5`、总设置表）、环境与缓存、论文版 `M5a`/`M5b` 实机测速、4 分布精确 $m^*$ 与零泄露切分、400k 双分辨率 ODE、`M1–M4`、双分辨率训练器与离线 Heun ODE/SDE、在线 FP32 Exp 2 探针（10-JVP + step-0 修复）、**26 Pilot + 60 Confirm Exp 1**、**4 套 3-seed 压测 `A+1..4`** | **`[x] 已完成`** | `7/7 pytest`、GPU `smoke_test`、`HANDOFF_1` 与 `RESULTS_SUMMARY` 已推送 `origin/master` |
| **Shift B** | 王文哲 | 实验 2–4、图像训练、先导规则冻结和确认训练 | 已完成 | [交接](docs/HANDOFF_2.md) |
| **Shift C** | 王文哲 | 独立测试、配对比较、图表、论文与答辩初稿 | **`[x] 已完成`** | [中文交接](docs/HANDOFF_3.zh-CN.md) |
| **Shift D**<br>（分支 `shift-d`） | **刘亚东** | **紧扣马毅老师 DATA 8014 深度表征学习（Ch. 2–6 / HW1–HW4）**：模块 `R1`/`R2`（3D MCR² 球面流形、低秩 4× 截断、记忆期编码率暴涨与 Voronoi 坍缩）、`S-W`/`S-M`/`S-P`（172 次新种子合成实验）、`M2` CIFAR-10 跳连瓶颈因果手术与 384D 谱坍缩（11 次）、`W-CIFAR` 完整 3-seed 跨架构加权（18 次）、9.0 页终稿论文与 17 页纯英文极简视觉双格式 PPT | **`[x] 已完成`** | `29/29 pytest`、4 锁零变动、[`paper/main.pdf`](paper/main.pdf)、[`paper/slides.pdf`](paper/slides.pdf)、[`DATA8014_Final_Presentation.pptx`](docs/DATA8014_Final_Presentation.pptx) |
| **Finale（收口）** | **全员** | 确认钱思伊在 `paper/main.tex` 中的具体贡献表述并完成 10 分钟现场汇报 | **`[ ] 就绪`** | **最终提交与结课答辩** |

*(请钱思伊与王文哲在 Day 4 开始前于 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2 和 [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §4 确认谁任 Member B / Member C。)*

---

## 3. 已取得的核心成果（Shift A 阶段性结论）

截至目前，已有 **26-run Rev. 4 Pilot（`seed 0`）**、**60-run 多 Seed Confirmation（`12` 条件 × `5` 配对 seed `101–105`，严格仅评 `val_target` & `val_cal`，`test` 100% 锁定）** 与 **4 套 3-Seed 附录压测（`A+1..4`）** 全部跑完核验，直接确立了 4 条核心动力学结论。完整分表与待 Shift B/C 补齐的问题见 **[`docs/RESULTS_SUMMARY.zh-CN.md`](docs/RESULTS_SUMMARY.zh-CN.md)**（[English](docs/RESULTS_SUMMARY.md)）：

| # | 已验证核心结论（直接回答“什么支配扩散训练动力学”） | 关键实测指标 | 对应产物 |
| :-: | :--- | :--- | :--- |
| **F1** | **不存在单一普适的“高方差先学”谱偏置**：线性去噪器严格服从协方差谱排序，但现代 EDM+LayerNorm 神经去噪器（`M3`）在所有优化器下早期均呈**谱顺序倒置** | `M1-GD`（轴 1A）：`tau50(band_1_4 / band_33_64) = 10.0 / 70.0`（**7.0×** 正向偏置，5/5 seed；ODE 误差 `<4e-4`）· `M1-Adam`：`10.0 / 52.0`（**5.2×**）· `M3-SGD`（轴 1C）：`1850 / 450`（**4.1× 倒置**）· `M3-Adam`：`86.0 / 20.0`（`Gauss`）、`60.0 / 20.0`（`NonGauss`）；`Adam` 压低 `R*` **3.7×** | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`a2_summary.csv`](results/ext_A/a2_optimizer_spectrum/a2_summary.csv)<br>[`fig_exp1_modes.pdf`](results/figs_shift_a/fig_shift_a_exp1_modes.pdf) |
| **F2** | **跨噪声参数共享（负迁移）是拖慢主模的直接可干预瓶颈**：按噪声区间拆分为 3 座独立塔（`M4`，匹配活跃算力）可直接清零跨塔泄漏并将主模习得加速 **2.5–2.9×** | `M4` 在 **10/10** Confirmation 上跨塔影响严格 **`0.000000`**（`M3` 有 `32.8%–34.3%` 有害跨箱负迁移）· `tau50_band_1_4`：`86.0 → 30.0`（**2.87×**，`Gauss` 5/5 全胜）；`60.0 → 24.0`（**2.50×**，`NonGauss` 4 胜 1 平）· 最低非高斯 $E_{\rm nl} = 0.00218 \pm 0.00016$ | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`fig_exp2_audit.pdf`](results/figs_shift_a/fig_shift_a_exp2_audit.pdf) |
| **F3** | **4 阶非高斯结构习得受“Rich 特征演化（`C2`）+ 谱方差集中度”双重门控**：线性/Lazy 模型彻底高斯化，NTK 漂移驱动 **7.7×** 风险差，高维度使主模峰度恢复优化 **4.15×** | `M1-GD` `R*` 暴涨 **27.8×**（`0.00046 → 0.01279`, `Kurt=1.309`）· `GMM-Cross` 神经 `M3/M4` 将 $E_{\rm nl}$ 砍掉 **5.0–5.3×** · `A+1`（$\alpha: 4\to 0.25$）：NTK 漂移 `0.61→32.0` 压低 4 阶风险 **7.7×**（`0.0247→0.0032`）· `A+3`（$d: 32\to 128$）：`M3` `top-4` 峰度 RMSE 优化 **4.15×**（`0.624→0.150`） | [`a1_summary.csv`](results/ext_A/a1_lazy_rich/a1_summary.csv)<br>[`a3_summary.csv`](results/ext_A/a3_dim_scaling/a3_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |
| **F4** | **一阶跨噪声切空间理论在 $\kappa_{\rm rms} \approx 1$ 处存在锐利曲率信噪比相界（`C1`）**：早期 1-step 探针与 10-JVP 高度重合（`+0.996`），进入恒定步长噪声底后反转（`-0.579`） | `A+4`（360 探针点，3 seed × 5 模型 × 5 ckpt）：线性区（$\kappa<0.3$，`n=94`）`corr = +0.996`，符号 **`95.5%`** · 过渡区（$0.3\le\kappa<1.0$，`n=75`）`corr = +0.932`，符号 **`86.1%`** · 噪声底（$\kappa\ge 1.0$，`n=131`）`corr = -0.579`，符号 **`58.0%`**；`81–86%` 曲率残差为正 | [`a4_summary.csv`](results/ext_A/a4_c1_curvature_snr/a4_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |

- **论文版 CIFAR-10 扩散骨干实机测速（已锁定 `Tier B3+`）**：`M5a` 标准 UNet（`base_ch=96`, **11.61M**, `1,510M MACs/img`, `59.0 steps/s`, FP32 10-JVP `9.81 s`, 峰值 **`2.28 GB`**）vs. 标准 `M5b` `DiT-S/4`（`dim=384, d=12, h=6`, **25.04M**, `1,403M MACs/img`, **`-7.1% ≤ ±15%` 算力对齐**, `47.6 steps/s`, FP32 10-JVP `19.75 s`, 峰值 **`3.69 GB`**）→ 完整 36-run `Tier B3+` 单张 RTX 5090 约 `14.6 h`（双卡约 `7.3 h`）。

### Shift D 核心成果 — DATA 8014 表征几何与 11 项先证伪因果方案（全新种子 `201–205` / `201–203`）

以下全部诊断与干预均严格运行于**全新隔离种子**（零泄露至锁定验证集 `101–105` / `101–103`，4 个 SHA-256 锁定文件零触碰；详见 [`docs/RESULTS_SUMMARY.zh-CN.md`](docs/RESULTS_SUMMARY.zh-CN.md) 第 5 节）：

| DATA 8014 课程支柱 | 表征机制 / 试错演进链 | 全新种子实证结果（核心收益与诚实失效边界） | 代表视觉图 |
| :--- | :--- | :--- | :---: |
| **Ch. 4 / HW3 · MCR²** | 中噪自发 MCR² 涌现（`GMM-Cross`, $K=8$） | 训练后 `M3`/`M4` 零显式正则即在中噪 bin 4 自发形成 **8×8 块对角 Gram 矩阵与 3D 孤立子空间簇**（$\Delta R_{0.5}=\mathbf{68.8\text{–}70.4\text{ bits}}$ vs. 冻结 `M2b` `40.4` / 原始输入 `14.1`，超额风险降 **6×**）。 | [`pres_02`](results/figs/pres_v2/pres_02_mcr2_manifold_gram.png) |
| **Ch. 2 / HW1 · 低维子空间**（`wang2026lowdim`） | 高噪低秩滤波（`r=8`）+ `M3SplitHead`（`+8.6%`） | `M3`/`M4` 在 `r=8` 处形成锐利暗断层，有效秩压缩 **4×**（`78.3→19.8–21.1`，**97%** 贝叶斯信号能量 vs. `M2b` `46%`，风险降 **14×**）；`M3SplitHead` 复现 `M4` `90–100%` 主模提速（`70→30`, `58→22`），边界为硬切头损伤 NonGauss 峰度（`0.113→0.353`）。 | [`pres_03`](results/figs/pres_v2/pres_03_lowrank_cka_heatmaps.png) |
| **噪声加权饥饿修复**（`S-W` + `W-CIFAR`） | `Min-SNR-5` (✗) → `Floored MSNR` (△) → **`Annealed MSNR` (✓)** | 静态 `Min-SNR-5` 令极端箱饥饿 `2,340×–4,680×`；`Floored MSNR`（$c=0.25$）砍半尾延迟（`148→76`）；**`Annealed MSNR`** 拿下合成 6 臂最低 $R_{\rm test}$ 与 CIFAR-10 $N=5\text{k}$ 完整 3-seed 双架构最低 KID（U-Net `0.0381` vs `0.0531`/`0.0389`；DiT `0.0327` vs `0.0334`/`0.0459`；均值 **`0.0354`**，Cov **`40.0%`**）；诚实边界为标量 $R_{\rm test}$ 略高于纯 EDM（`0/3`）。 | [`pres_05`](results/figs/pres_v2/pres_05_noise_strip_weighting.png) |
| **§3.3 / HW2 · 记忆边界**（`buchanan2025edge`） | 编码率暴涨 + Voronoi 坍缩 + **在线因果早停（`S-M`）** | 跨过 $\tau_{\rm cand}=1\text{k}$ 后，记忆 `N=256` 编码率暴涨 **3.6×**（`79→287 bits`）、有效秩飙升 **6.4×**（`22→139`）、Train/Val 隐空间撕裂、雅可比坍缩（`0.99→0.52`）；因果早停清零 **31/31** 合成抄袭（`47.9%→0.5%`，省 `73–93%` 算力，`N=5k` 零误触）。 | [`pres_04`](results/figs/pres_v2/pres_04_mem_rank_voronoi.png) |
| **Ch. 5 / HW4 · CRATE 瓶颈**（`M2`） | `no_skip32` (✗) → `skip32_drop05` (✗/△) → **`no_skip32_16` (✓)** | **先证伪**：单拆 `h1`（`19.7%`）与单加 `Dropout2d(0.5)`（50k `22.5%`，但 `+早停` Pareto 占优 `0.32%`）均未阻断抄袭。**3/3 种子因果证实**：等参归零 **双跳连 `h1+h2`**（11.61M）将 U-Net 384D 中噪秩暴降 **3.67×**（`117.9→32.1 ≈ DiT 28.0`），抄袭降 **61%**、$R_{\rm test}$ 降 **41%**、Cov **+4.0 pp**；早停降 U-Net 抄袭 **26×**（`0.66%`）但**伤害**慢记忆 DiT（`KID 0.055→0.095`）。 | [`pres_07b`](results/figs/pres_v2/pres_07b_cifar_copy_and_384d.png) |
| **前瞻预测曲率修复**（`S-P`） | `JVP` (✗) → `校准 JVP` (✗) → `幂律/原始影子` (✗) → **`校准 K=50 影子` (✓)** | 原始 JVP（`394–615`）、校准 JVP（`0.69–0.81`）、幂律外推（`13.6–19.8`）与未校准 `K=20/50` 影子全败给 `zero_pred`（`0.59–0.74`）；**唯有 `shadow_K50_cal`** 在 `3/3` 队列达正 $R^2$（`0.547`/`0.692`/`0.586`）并将过拟合佐证翻近 3 倍（`5/25→14/25`）；边界为 Task 2 AUROC 仍输局部趋势（`0.60 vs 0.94`）。 | [`pres_06`](results/figs/pres_v2/pres_06_jvp_heatmap_curvature.png) |

---

## 4. 如何复核确认实验与 Shift D 扩展

1. [B 的交接记录](docs/HANDOFF_2.md)和[先导冻结锁](docs/PILOT_FREEZE.json)保留了训练与冻结状态；[C 的交接记录](docs/HANDOFF_3.zh-CN.md)记录了 12 月 14 日一次性测试解锁（4 个核心锁定文件受 SHA-256 校验保护）。
2. **全量单测、图表与双格式 PPT 复现（无需 GPU）**：
   ```bash
   # 全套 29 项单元测试（18 项原主线+SHA-256 锁校验 + 7 项 Phase-1 + 4 项 Phase-2）
   OMP_NUM_THREADS=1 pytest -q tests/

   # 重建 Shift D 表格、论文图、PPT 视觉主图与纯英文可编辑 .pptx
   OMP_NUM_THREADS=1 python scripts/extension_tables.py
   OMP_NUM_THREADS=1 python scripts/extension_figures.py
   OMP_NUM_THREADS=1 python scripts/slide_schematics.py
   OMP_NUM_THREADS=1 python scripts/generate_presentation_visuals.py --only 1 2 3 4 5 6 8
   OMP_NUM_THREADS=1 python scripts/build_pptx.py

   # 使用 Tectonic 离线重编 9 页终稿论文与 17 页 16:9 矢量幻灯片
   tectonic -X compile paper/main.tex --only-cached
   tectonic -X compile paper/slides.tex --only-cached
   ```
3. **重跑 Shift D 全新种子 GPU 实验**（合成 `201–205`；CIFAR-10 `201–203`）：
   - 合成表征几何与三大修复：`src/extensions/ext_rep_geometry.py`（`R1`）与 `src/extensions/ext_solutions.py`（`sw` / `sm`+`R2` / `sp`，依托 `src/extensions/batched_mlp.py` 多 seed GPU 并行）；
   - CIFAR-10 瓶颈消融与跨架构加权：`src/extensions/ext_cifar_solutions.py`（`M2` 与 `W-CIFAR`，内置硬校验拒绝锁定种子 `{0, 101, 102, 103}`）；
   - 真实 CIFAR-10 去噪/复制画廊素材：`scripts/capture_cifar_visuals.py` → `scripts/generate_presentation_visuals.py --only 7`。

## 5. 环境配置与单卡优先运行规范

```bash
conda create -n diffdyn python=3.11 -y
conda activate diffdyn
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 1. 基础 GPU / BF16 / 磁盘检查与 M3/M5a/M5b 实机测速
python scripts/check_env_5090.py --benchmark

# 2. 单卡 2 分钟全量自检（7/7 单元测试 + GPU 端到端）
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU python scripts/smoke_test.py --device cuda:0
```

- **单卡优先 + 可选多卡进程级加速（零 DDP）**：全部模型（含 25M `DiT-S/4` 的 FP32 10-JVP 探针）单卡峰值显存 `< 4 GB`，默认 `cuda:0` 即可跑通；若有多卡，可通过 `CUDA_VISIBLE_DEVICES=0,1` 或 `--gpus 0,1` 配合 `--resume` 并行跑不同 seed/条件。
- **在线训练与离线采样隔离**：训练循环内只保留标量日志与必须读取实时 Adam 状态的 FP32 在线 Exp 2 探针（eager 模式作用于 `model._orig_mod`）；Heun PF-ODE / SDE 采样、InceptionV3 KID、Coverage/Affinity 与 $d_1/d_2$ 复制检测全部通过 `scripts/eval_offline.py` 离线执行。

---

## 6. 仓库结构

```text
.
├── README.md / README.zh-CN.md      # 项目总控台：文档导航表、研究路线、分工、成果与接手指南（英 / 中）
├── requirements.txt                 # 锁定依赖（PyTorch 2.8.0+cu128 + torch-fidelity）
├── .gitignore / .gitattributes      # 排除权重/原始张量/数据；强制 LF 换行符
├── docs/
│   ├── README.md                    # 文档总索引（英 / 中）
│   ├── RESULTS_SUMMARY.md / .zh-CN.md    # 已验证结论（F1-F4）、核心汇总表与待定论问题
│   ├── SHIFT_GUIDES.md / .zh-CN.md       # 分角色职责总表与第二/三棒接手实操手册
│   ├── HANDOFF_1.md / .zh-CN.md          # Shift A -> Shift B 完整交接文档与共享目录路径
│   ├── EXPERIMENTAL_SPEC.md / .zh-CN.md  # Rev. 4+ 单一真相源：RQ1-RQ3、C1-C5 与零 TBD 总设置矩阵
│   ├── PROJECT_PLAN.md              # 10 天 SLAI 接力排期（Rev. 4+）
│   ├── DECISION_LOG.md              # 锁定决策（D-001~D-009）、实机测速、确认锁定与 AI 工具日志
│   ├── LITERATURE_MAP.md            # 2021-2026 顶会文献映射与差异化定位
│   └── HANDOFF_TEMPLATE.md          # 供 12 月 11 日晚撰写 HANDOFF_2.md 使用的标准模板
├── paper/                           # 终版 9.0 页 DATA 8014 论文（main.pdf）与 17 页纯英文矢量幻灯片（slides.pdf）
├── proposal/                        # 11 月 8 日已提交开题报告（历史归档，保持不动）
├── configs/                         # 26 份 Rev. 4 Exp 1 Pilot 配置 + smoke_test.yaml
├── scripts/                         # 实验脚本、确认/扩展制表绘图、capture_cifar_visuals.py、generate_presentation_visuals.py、build_pptx.py
├── src/                             # 核心实现（data, models, theory, engine, probes, analysis）+ extensions/（R1/R2, S-W/S-M/S-P, M2/W-CIFAR）
├── tests/                           # 29 项自动化单元测试（18 项原主线+锁校验 + 7 项 Phase-1 + 4 项 Phase-2；29/29 全绿）
└── results/                         # 紧凑 CSV/Parquet/JSON 汇总（confirmation/, ext_solutions/, ext_cifar/）与 figs/pres_v2/
```

---

## 7. DATA 8014 最终提交合规检查表

- [x] **论文排版（`paper/main.tex`）**：官方 ICLR 2027 模板，填写 `DATA 8014` 课程元信息，`\maketitle` 后覆盖页眉，清除全部开题报告残留。
- [x] **页数红线**：正文精确 **9.0 页**（含置于 `\clearpage\bibliography{references}` 之前的 **Member Contributions** 与 **Use of AI Tools**），全篇 22 页零溢出、零未定义引用。
- [x] **文献与零泄露锁**：24 条引用全部核验；4 个 Shift C SHA-256 锁定文件零改动；Shift D 全部实验严守全新独立种子 `201–205` / `201–203`（`29/29 pytest` 全绿）。
- [x] **仓库清洁度**：`shift-d` 分支干净无硬编码凭据、无模型权重、无 `data` 软链与大体积二进制文件。
- [x] **纯英文双格式极简视觉汇报 PPT**：17 页 `paper/slides.pdf` 与 `docs/DATA8014_Final_Presentation.pptx`（页面与 10 分钟演讲备注均纯英文；含 3D 球面流形、Gram/CKA/JVP 热力图、真实 CIFAR-10 去噪/复制画廊、DATA 8014 Ch. 2–6 / HW1–HW4 对齐、14 项全实验汇总总表及末页回归主题四大法则收束）。
- [ ] **最终提交前核对**：与钱思伊核对 `paper/main.tex` 中 `Member Contributions` 具体分工条目并完成联排。
