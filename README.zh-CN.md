# 扩散模型训练动力学的核心支配机制研究（DATA 8014）

> 🌐 **语言切换 / Language**: [English (`README.md`)](README.md) | **简体中文**  
> **课程项目**：DATA 8014（2026 秋季，SLAI · 马毅老师《深度表征学习》）— *What Governs the Training Dynamics of Diffusion Models?*（**Shift D 全量完结：高维表征几何、11 项先证伪因果修复、9.0 页终稿论文与双格式极简视觉 PPT**）  
> **团队成员**：刘亚东（Yadong Liu）· 钱思伊（Siyi Qian）· 王文哲（Wenzhe Wang）  
> **最新进展（分支 `shift-d`）**　Shift A/B/C（**390 次 SHA-256 锁定验证实验**）与 **Shift D**（全新隔离种子 `201–205` / `201–203` 上 **199 次主训练 + 120 次预测分叉**，并融合钱思伊 `codex/siyi` 独立 64D 对照）全部完成并通过验真（**`29/29 pytest` 全绿**，4 个锁定发布文件零改动）。
>
> 📄 **[终版 9 页论文 PDF](paper/main.pdf)** · 🖥️ **[17 页纯英文矢量幻灯片 PDF](paper/slides.pdf)** · 📊 **[可编辑纯英文 PPTX](docs/DATA8014_Final_Presentation.pptx)** · 📈 **[中文结果总榜](docs/RESULTS_SUMMARY.zh-CN.md#5-全新种子-data-8014-表征几何诊断与因果修复shift-dseeds-201205--201203)** · 🗣️ **[汇报讲稿](docs/PRESENTATION.md)**
> **硬件要求**：**单张 `≥ 6 GB` 显存 CUDA GPU 即可复现**（峰值显存：64D `0.03 GB`、`M5a` UNet `2.28 GB`、`M5b` `DiT-S/4` `3.69 GB`；零 DDP；支持双卡 RTX 5090 进程级并行）

---

## 📚 项目文档导航总表（点击直达各模块）

为了让三位成员在不同棒次快速找到所需信息，我们将**已验证结果、角色执行手册、交接记录、数学总规范与决策日志**拆分为独立模块文档，统一在此索引：

| 文档模块 | 双语入口 | 核心内容 | 主要面向 | 当前状态 |
| :--- | :---: | :--- | :---: | :---: |
| **已验证结果与核心结论汇总** | [简体中文](docs/RESULTS_SUMMARY.zh-CN.md) \| [EN](docs/RESULTS_SUMMARY.md) | **动态战报**：Shift A（`F1–F4`）、Shift C（390 次锁定验证）及 **Shift D（199 次全新种子父模型拟合 + 120 条预测分叉：DATA 8014 表征几何与定向干预）** | 全员 / 评审查阅 | `Shift D 已验证` |
| **分角色执行手册与接力指南** | [简体中文](docs/SHIFT_GUIDES.zh-CN.md) \| [EN](docs/SHIFT_GUIDES.md) | **谁做什么 & 怎么接手**：`Member A/B/C/Finale` 职责总表、**第二棒 5 步无痛接手实操**、Days 4–6 依赖顺序与第三棒接手说明 | 第二棒 / 第三棒 | `执行中` |
| **第一棒完整交接文档（`HANDOFF_1`）** | [简体中文](docs/HANDOFF_1.zh-CN.md) \| [EN](docs/HANDOFF_1.md) | **Shift A → Shift B 交接详情**：`$DIFF_SHARED_DIR` 精确路径、数据切分 SHA-256 校验和、核心实测指标与 Member B 检查清单 | 第二棒 / 评审 | `已完成` |
| **第二棒交接与先导冻结（`HANDOFF_2`）** | [EN](docs/HANDOFF_2.md) \| [PILOT\_FREEZE](docs/PILOT_FREEZE.json) | **Shift B 交接与冻结锁**（源自 `codex/shift-b`，已完整合入 `shift-d`）：Seed 0 选型冻结（JVP + 12 格 Exp 4）、Exp 2 审计（`cos=0.072`）与 390 条确认轨迹训练 | 第三棒 / 评审 | `已完成` |
| **第三棒交接与锁定评测（`HANDOFF_3`）** | [简体中文](docs/HANDOFF_3.zh-CN.md) \| [协议](docs/SHIFT_C_PROTOCOL.md) | **Shift C 交接与一次性测试解锁**（源自 `codex/shift-c`，已完整合入 `shift-d`）：12 月 14 日 4 文件 SHA-256 锁定测试发布、配对预测评分与 CIFAR-10 诊断 | 全员 / 评审 | `已完成（锁定）` |
| **实验与工程总规范（`EXPERIMENTAL_SPEC`）** | [简体中文](docs/EXPERIMENTAL_SPEC.zh-CN.md) \| [EN](docs/EXPERIMENTAL_SPEC.md) | **唯一真相源（Rev. 4+）**：可证伪中心问题 `RQ1–RQ3`、显式成立条件 `C1–C5`、数学/探针修复及**零 `TBD` 总实验设置矩阵（§6）** | 全员 | `已锁定 (Rev. 4+)` |
| **10 天接力执行计划（`PROJECT_PLAN`）** | [EN](docs/PROJECT_PLAN.md) | 锚定日期的 10 天 SLAI 排期（`12.6–12.15`）、Tier A / 论文版 `Tier B3+` 里程碑与附录压测规划 | 全员 | `已锁定 (Rev. 4+)` |
| **决策与实机测速日志（`DECISION_LOG`）** | [EN](docs/DECISION_LOG.md) | 已锁定方法学决策（`D-001`–`D-009`）、Day 1 实机测速、Pilot 冻结锁定表（§3）与各棒 AI 工具使用记录 | 全员 | `持续更新` |
| **顶会文献对齐表（`LITERATURE_MAP`）** | [EN](docs/LITERATURE_MAP.md) | 2021–2026 顶会相关工作映射、已核验出版元数据及 Related Work 差异化定位 | 第三棒写作用 | `已完成` |
| **交接文档标准模板（`HANDOFF_TEMPLATE`）** | [EN](docs/HANDOFF_TEMPLATE.md) | 供第二棒在 12 月 11 日晚撰写 `docs/HANDOFF_2.md` 使用的标准化交接模板 | 第二棒（Day 6） | `模板就绪` |
| **钱思伊独立 64D 机制对照精华（`codex/siyi`）** | [EN](docs/SIYI_CONTRIBUTIONS_SUMMARY.md) | **方案 A 轻量融合汇总**：跳连参照/零初始化审计（`86/20 → 108/326`）、99.2% 同比缩放、傅里叶功率-频率解耦、同集换序与 GMM 层间表征分化 | 全员 / 评审 | `已融合（方案 A）` |
| **终版 9.0 页论文（`paper/main.pdf`）** | [PDF](paper/main.pdf) \| [main.tex](paper/main.tex) | 官方 ICLR 2027 模板（正文精确 **9.0 页** + 20 页文献/附录，全篇 29 页，含 Best-Paper 摘要导言、全表加粗/下划线最优次优对比、14 项总表、钱思伊 64D 对照 Table 13 及附录 G 8 图视觉画廊，零溢出） | 评审 + 全员 | `Shift D 终稿` |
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
| **Shift D**<br>（分支 `shift-d`） | **刘亚东** | **紧扣马毅老师 DATA 8014 深度表征学习（Ch. 2–6 / HW1–HW4）**：模块 `R1`/`R2`（3D MCR² 球面流形、低秩 4× 截断、记忆期编码率反弹与局部 Jacobian 趋平）、`S-W`/`S-M`/`S-P`（170 次新种子合成父模型 + 120 条分叉）、`M2` CIFAR-10 跳连瓶颈消融与 384D 谱降维（11 次）、`W-CIFAR` 完整 3-seed 跨架构加权（18 次）、9.0 页终稿论文与 17 页纯英文极简视觉双格式 PPT | **`[x] 已完成`** | `29/29 pytest`、4 锁零变动、[`paper/main.pdf`](paper/main.pdf)、[`paper/slides.pdf`](paper/slides.pdf)、[`DATA8014_Final_Presentation.pptx`](docs/DATA8014_Final_Presentation.pptx) |
| **独立 64D 对照**<br>（分支 `codex/siyi`） | **钱思伊** | **1% 原生损失验收的 64 维直接 $x_0$ 系统对照**（种子 `301–613`）：EDM 跳连参照/零初始化审计（`86/20 → 108/326`）、数据–噪声同比缩放（`99.2%`）、傅里叶功率-频率与 CNN 局部性解耦、同噪声集合换序反转、GMM 层间表征分化与记忆边界 | **`[x] 已完成`** | 按方案 A 轻量融合至 [`SIYI_CONTRIBUTIONS_SUMMARY.md`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md)、论文附录 Table 13 与统一双格式 PPT |
| **Finale（收口）** | **全员** | 统一终稿论文、17 页纯英文双格式 PPT 与 10 分钟现场汇报联排 | **`[x] 就绪`** | **最终提交与结课答辩** |

*(请钱思伊与王文哲在 Day 4 开始前于 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2 和 [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §4 确认谁任 Member B / Member C。)*

---

## 3. 全流程已验证核心成果（`Shift A → Shift B → Shift C → Shift D`）

> **分支血缘说明**：本分支 `shift-d` 直接拉取并延续自 `codex/shift-c`（已完整包含 `codex/shift-b` 与 `master`），Shift A / B / C / D 的全部代码、交接文档、SHA-256 锁定评测数据（`results/confirmation/`）与全新种子扩展产物（`results/ext_solutions/`、`results/ext_cifar/`）均完整保留在当前分支中。

### 3.1 Shift A 核心成果 — 模态习得、参数共享与 `C1/C2` 机制基础（`60` Confirm + `A+1..4`）

截至目前，已有 **26-run Rev. 4 Pilot（`seed 0`）**、**60-run 多 Seed Confirmation（`12` 条件 × `5` 配对 seed `101–105`，严格仅评 `val_target` & `val_cal`，`test` 100% 锁定）** 与 **4 套 3-Seed 附录压测（`A+1..4`）** 全部跑完核验，直接确立了 4 条核心动力学结论。完整分表与待 Shift B/C 补齐的问题见 **[`docs/RESULTS_SUMMARY.zh-CN.md`](docs/RESULTS_SUMMARY.zh-CN.md)**（[English](docs/RESULTS_SUMMARY.md)）：

| # | 已验证核心结论（直接回答“什么支配扩散训练动力学”） | 关键实测指标 | 对应产物 |
| :-: | :--- | :--- | :--- |
| **F1** | **谱习得顺序高度依赖参照基线与表征机制**：线性去噪器严格按协方差谱排序；共享 EDM+LayerNorm `M3` 在第 0 步口径下呈表观倒置（`86 vs. 20`），实为随机输出层将尾部初值抬高 `2.55×` 所致，改用固定 EDM 跳连参照（`108 vs. 326`）或零初始化输出层（`122 vs. 428`）即恢复高方差优先（[`codex/siyi`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md)） | `M1-GD`（轴 1A）：`tau50(1–4 / 33–64) = 10.0 / 70.0`（**7.0×**，5/5 seed；ODE 误差 `<4e-4`）· `M1-Adam`：`10.0 / 52.0`（**5.2×**）· `M3-Adam`：`86.0 / 20.0`（初值参照）→ **`108 / 326`**（跳连参照）/ **`122 / 428`**（零初值）；`Adam` 压低 `R*` **3.7×** | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`SIYI_CONTRIBUTIONS_SUMMARY.md`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md)<br>[`fig_exp1_modes.pdf`](results/figs_shift_a/fig_shift_a_exp1_modes.pdf) |
| **F2** | **跨噪声参数共享（负迁移）是拖慢主模的直接可干预瓶颈**：按噪声区间拆分为 3 座独立塔（`M4`，匹配活跃算力）可直接清零跨塔泄漏并将主模习得加速 **2.5–2.9×** | `M4` 在 **10/10** Confirmation 上跨塔影响严格 **`0.000000`**（`M3` 有 `32.8%–34.3%` 有害跨箱负迁移）· `tau50_band_1_4`：`86.0 → 30.0`（**2.87×**，`Gauss` 5/5 全胜）；`60.0 → 24.0`（**2.50×**，`NonGauss` 4 胜 1 平）· 最低非高斯 $E_{\rm nl} = 0.00218 \pm 0.00016$ | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`fig_exp2_audit.pdf`](results/figs_shift_a/fig_shift_a_exp2_audit.pdf) |
| **F3** | **4 阶非高斯结构习得受“Rich 特征演化（`C2`）+ 谱方差集中度”双重门控**：线性/Lazy 模型彻底高斯化，NTK 漂移驱动 **7.7×** 风险差，高维度使主模峰度恢复优化 **4.15×** | `M1-GD` `R*` 暴涨 **27.8×**（`0.00046 → 0.01279`, `Kurt=1.309`）· `GMM-Cross` 神经 `M3/M4` 将 $E_{\rm nl}$ 砍掉 **5.0–5.3×** · `A+1`（$\alpha: 4\to 0.25$）：NTK 漂移 `0.61→32.0` 压低 4 阶风险 **7.7×**（`0.0247→0.0032`）· `A+3`（$d: 32\to 128$）：`M3` `top-4` 峰度 RMSE 优化 **4.15×**（`0.624→0.150`） | [`a1_summary.csv`](results/ext_A/a1_lazy_rich/a1_summary.csv)<br>[`a3_summary.csv`](results/ext_A/a3_dim_scaling/a3_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |
| **F4** | **一阶跨噪声切空间理论在 $\kappa_{\rm rms} \approx 1$ 处存在锐利曲率信噪比相界（`C1`）**：早期 1-step 探针与 10-JVP 高度重合（`+0.996`），进入恒定步长噪声底后反转（`-0.579`） | `A+4`（360 探针点，3 seed × 5 模型 × 5 ckpt）：线性区（$\kappa<0.3$，`n=94`）`corr = +0.996`，符号 **`95.5%`** · 过渡区（$0.3\le\kappa<1.0$，`n=75`）`corr = +0.932`，符号 **`86.1%`** · 噪声底（$\kappa\ge 1.0$，`n=131`）`corr = -0.579`，符号 **`58.0%`**；`81–86%` 曲率残差为正 | [`a4_summary.csv`](results/ext_A/a4_c1_curvature_snr/a4_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |

- **论文版 CIFAR-10 扩散骨干实机测速（已锁定 `Tier B3+`）**：`M5a` 标准 UNet（`base_ch=96`, **11.61M**, `1,510M MACs/img`, `59.0 steps/s`, FP32 10-JVP `9.81 s`, 峰值 **`2.28 GB`**）vs. 标准 `M5b` `DiT-S/4`（`dim=384, d=12, h=6`, **25.04M**, `1,403M MACs/img`, **`-7.1% ≤ ±15%` 算力对齐**, `47.6 steps/s`, FP32 10-JVP `19.75 s`, 峰值 **`3.69 GB`**）→ 完整 36-run `Tier B3+` 单张 RTX 5090 约 `14.6 h`（双卡约 `7.3 h`）。

### 3.2 Shift B 核心成果 — 先导规则冻结、Exp 2 审计与 390 条确认轨迹训练（源自 `codex/shift-b`）

详见 [`docs/HANDOFF_2.md`](docs/HANDOFF_2.md) 与 [`docs/PILOT_FREEZE.json`](docs/PILOT_FREEZE.json)（Shift B 全程严守 `test` 切分零解锁）：

| Shift B 里程碑 | 覆盖范围与运行量 | 核心验证结果 | 对应产物 |
| :--- | :--- | :--- | :--- |
| **Seed 0 先导训练与规则冻结** | `4` 条 Exp 2 + `54` 条 Exp 3（`18` 主轨+`36` 分叉）+ `30` 格 Exp 4 + `2` 条 CIFAR-10（`+6` 分叉） | 在解锁确认集前，按验证 RMSE 锁定 JVP 速度变体（`354.04 vs 390.60`）与 `12` 个相变边界 Exp 4 单元。 | [`PILOT_FREEZE.json`](docs/PILOT_FREEZE.json)<br>[`pilot_forecasts.csv`](results/confirmation/pilot/pilot_forecasts.csv) |
| **Exp 2 探针与剪切基底审计** | 复用 `26` 条 Shift A 轨迹 + 单位化 `L²(q)` 剪切基底对照（`seed 0`） | 实测经验/JVP 相关性中位数：SGD `0.962`、Adam `0.768`、GD `0.473`；**Adam 实际步与冻结预条件方向余弦仅 `0.072`**（`C3`）；剪切基底令尾部 $\tau_{50}$ 从 `70 → 60`。 | [`HANDOFF_2.md`](docs/HANDOFF_2.md)<br>[`exp2_probe_run_summary.csv`](results/confirmation/pilot/exp2_probe_run_summary.csv) |
| **390 次确认轨迹全量训练** | **330 条合成**（`90` Exp 3 + `180` 分叉 + `60` Exp 4，seeds `101–105`）+ **60 条 CIFAR-10**（`42` 完整 + `18` 分叉，seeds `101–103`） | 全部 `180` 合成分叉与 `18` 图像分叉逐位恢复模型权重、Adam 一/二阶矩与 RNG 状态，并打通离线 Heun-35 ODE vs. 69-NFE SDE 评测流水线。 | [`HANDOFF_2.md`](docs/HANDOFF_2.md)<br>[`results/confirmation/val_target/`](results/confirmation/val_target/overall.csv) |

### 3.3 Shift C 核心成果 — 12 月 14 日锁定测试解锁与四大反常确立（源自 `codex/shift-c`）

12 月 14 日执行一次性独立测试解锁（`results/confirmation/test/`，**4 个核心文件受 SHA-256 锁定保护**；详见 [`docs/HANDOFF_3.zh-CN.md`](docs/HANDOFF_3.zh-CN.md) 与 [`docs/SHIFT_C_PROTOCOL.md`](docs/SHIFT_C_PROTOCOL.md)）：

| Shift C 锁定验证发现 | 独立测试集定量证据（`101–105` / `101–103`） | 对应产物 |
| :--- | :--- | :--- |
| **1 步 JVP 幅度崩溃 vs. 跨模态排序胜出** | 未校准 1 步 JVP 在全部 `5/5` 队列主指标 **RMSE** 惨败给局部趋势（`287.8–711.6` vs `0.29–2.98`，因 `C1` 正曲率抵消 `54–94%`），但次级 **Spearman 排序**在 `4/5` 队列胜出（`+0.28..+0.550`，CIFAR 分叉 `+0.550 vs +0.283`），且 Task 2 风险告警 **AUROC** 在 Exp 3（`0.876 vs 0.552`）与 CIFAR（`0.892 vs 0.806`）领先。 | [`overall.csv`](results/confirmation/test/overall.csv)<br>[`per_seed.csv`](results/confirmation/test/per_seed.csv)<br>[`per_run.csv`](results/confirmation/test/per_run.csv) |
| **100% 严格时序律（`τ_gen < τ_cand < τ_mem`）与探针漏检** | `60` 条有限数据轨迹中，纯损失过拟合（`τ_cand`）触发 `50/60`，涵盖 **30/30** 全部持续复制轨迹且 **100% 严格提前**（中位提前 **`8,750` 步**）；叠加 1 步探针门控（`τ_over`）漏检 `41/50`（仅 `9/60` 通过，CIFAR 为 `0/42`）。$N=256$ 时宽度 `64→512` 使复制率从 `0.96% → 48.00%`。 | [`outcomes.csv`](results/confirmation/test/outcomes.csv)<br>[`samples.csv`](results/confirmation/test/samples.csv) |
| **CIFAR-10 `N=5k`：Min-SNR 架构反转 & ODE/SDE 分离** | `Min-SNR-5` 使 **U-Net** `3/3` 变差（`KID 0.0372 → 0.0546`，Cov `-9.8 pp`），却让 **DiT-S/4** `3/3` 改善（`KID 0.0451 → 0.0332`，Cov `+8.4 pp`），而两者测试去噪风险均升高。固定同一套权重（69 NFE）将 Heun ODE 换随机 SDE，U-Net `3/3` 改善（`0.0320`）、DiT 略差（`0.0478`）。 | [`samples.csv`](results/confirmation/test/samples.csv)<br>[`HANDOFF_3.zh-CN.md`](docs/HANDOFF_3.zh-CN.md) |
| **CIFAR-10 `N=1k`：等算力架构像素复制相差 14 倍** | 50k 步时，参数更小的 **U-Net**（`11.61M`）像素复制率高达 **`17.10%`**（每 seed 命中 `277–373` 张原型图，Fisher $p < 10^{-112}$，Affinity `0.601`，仅因 `unique_fraction=0.37–0.40 < 0.50` 未判严格阳性），而算力对齐的 **DiT-S/4**（`25.04M`）仅 **`1.17%`** 且 KID 更优（`0.0600 vs 0.0773`）。 | [`samples.csv`](results/confirmation/test/samples.csv)<br>[`manifest.json`](results/confirmation/test/manifest.json) |

### 3.4 Shift D 核心成果 — DATA 8014 表征几何与 11 项先证伪因果方案（全新种子 `201–205` / `201–203`）

以下全部诊断与干预均严格运行于**全新隔离种子**（零泄露至锁定验证集 `101–105` / `101–103`，4 个 SHA-256 锁定文件零触碰；详见 [`docs/RESULTS_SUMMARY.zh-CN.md`](docs/RESULTS_SUMMARY.zh-CN.md) 第 5 节）：

| DATA 8014 课程支柱 | 表征机制 / 试错演进链 | 全新种子实证结果（核心收益与诚实失效边界） | 代表视觉图 |
| :--- | :--- | :--- | :---: |
| **Ch. 4 / HW3 · MCR²** | 中噪自发 MCR² 涌现（`GMM-Cross`, $K=8$） | 训练后 `M3`/`M4` 零显式正则即在中噪 bin 4 自发形成 **8×8 块对角 Gram 矩阵与 3D 孤立子空间簇**（$\Delta R_{0.5}=\mathbf{68.8\text{–}70.4\text{ bits}}$ vs. 冻结 `M2b` `40.4` / 原始输入 `14.1`，超额风险降 **6×**）。 | [`pres_02`](results/figs/pres_v2/pres_02_mcr2_manifold_gram.png) |
| **Ch. 2 / HW1 · 低维子空间**（`wang2026lowdim`） | 高噪低秩滤波（`r=8`）+ `M3SplitHead`（`+8.6%`） | `M3`/`M4` 在 `r=8` 处形成锐利暗断层，有效秩压缩 **4×**（`78.3→19.8–21.1`，**97%** 贝叶斯信号能量 vs. `M2b` `46%`，风险降 **14×**）；`M3SplitHead` 复现 `M4` `90–100%` 主模提速（`70→30`, `58→22`），边界为硬切头损伤 NonGauss 峰度（`0.113→0.353`）。 | [`pres_03`](results/figs/pres_v2/pres_03_lowrank_cka_heatmaps.png) |
| **噪声加权饥饿修复**（`S-W` + `W-CIFAR`） | `Min-SNR-5` (✗) → `Floored MSNR` (△) → **`Annealed MSNR` (✓)** | 静态 `Min-SNR-5` 将 bin 0 / bin 9 平均残差权重压低 `461×/945×`；`Floored MSNR`（$c=0.25$）砍半尾延迟（`148→76`）；**`Annealed MSNR`** 拿下合成 6 臂最低 $R_{\rm test}$ 与 CIFAR-10 $N=5\text{k}$ 三种调度最低均值 Heun-35 KID（U-Net `0.0381`：3/3 胜 Min-SNR、2/3 胜 EDM；DiT `0.0327`：3/3 胜 EDM、2/3 胜 Min-SNR；均值 **`0.0354`**，Cov **`40.0%`**）；边界为标量 $R_{\rm test}$ 弱于纯 EDM（`0/3`）。 | [`pres_05`](results/figs/pres_v2/pres_05_noise_strip_weighting.png) |
| **§3.3 / HW2 · 记忆边界**（`buchanan2025edge`） | 编码率反弹 + 局部平坦化 + **离线因果回滚（`S-M`）** | `N=256` 低噪 $R_{0.5}$ 在 0.5k 步压至 `78.6 bits`，到 $\tau_{\rm cand}=1\text{k}$ 已反弹至 `126.8`，16k 达峰 `287.1`（8k 最大差 `+34.7`），30k 终值 `284.5`（差 `+22.6`，雅可比 `0.99→0.52`）；离线回滚清零 **31/31** 合成阳性（`47.9%→1.2%` $\tau_{\rm cand}$ / `0.5%` `val-min`，风险最多降 `34.6×`），仅 $\tau_{\rm cand}$ 保持 `N=5k` 在 30k 步。 | [`pres_04`](results/figs/pres_v2/pres_04_mem_rank_voronoi.png) |
| **Ch. 5 / HW4 · 跳连瓶颈**（`M2`） | `no_skip32` (✗) → `skip32_drop05` (✗/△) → **`no_skip32_16` (✓)** | **s201 配对门控**（同种子基线 `18.74%`，KID `0.0770`）：单拆 `h1`（`19.66%`）与单加 `Dropout2d(0.5)`（50k `22.54%`，`+回滚` `0.32%`/KID `0.0721`）均未降 50k 标记率。**3 种子验证**：名义等参归零 **双跳连 `h1+h2`**（11.61M）将 U-Net 384D 中噪秩降 **3.67×**（`117.9→32.1 ≈ DiT 28.0`），像素标记降 **61%**、$R_{\rm test}$ 降 **41%**、Cov **+4.0 pp**；离线 $\tau_{\rm cand}$ 回滚（均值 7.5k、8.5k 检出，名义省 83% 步）降 U-Net 标记 **26×**（`0.66%`）但**伤害** DiT（`KID 0.055→0.095`）。 | [`pres_07b`](results/figs/pres_v2/pres_07b_cifar_copy_and_384d.png) |
| **重放前瞻预测**（`S-P`） | `JVP` (✗) → `校准 JVP` (✗) → `幂律/原始影子` (△) → **`校准 K=50 重放` (✓)** | 原始 JVP（`394–615`）、校准 JVP（`0.69–0.81`）、幂律外推（`13.6–19.8`）全败给 `zero_pred`（`0.59–0.74`）；原始 `K=20` 在 Exp 4 微胜（`0.602 vs 0.604`）。**唯有 `shadow_K50_cal`** 在 `3/3` 队列平均 RMSE 胜 `zero_pred`（`0.547`/`0.692`/`0.586`，零相对技能 `+0.056..+0.135`），未校准原始 `K=50` 将过拟合窗口佐证提升 **2.8×**（`5/25→14/25`）；边界为依赖特权 RNG 重放且 10/30 合格 Exp 4 Task 2 AUROC 仍输局部趋势（`0.60 vs 0.94`）。 | [`pres_06`](results/figs/pres_v2/pres_06_jvp_heatmap_curvature.png) |

### 3.5 钱思伊独立 64D 机制对照精华（源自 `codex/siyi` · 方案 A 轻量融合）

钱思伊在 `origin/codex/siyi` 分支（自 `bcf09bb` 不含至 `ad35bee` 含共 21 个提交、`189.74 MiB`）完成了 EDM 验证复现（`101–105`）与 1% 原生损失验收的 64 维直接 $x_0$ 对照研究（种子 `301–305`、`401–409`、`501–503`、`611–613`）；核心已验证机制整理至 [`docs/SIYI_CONTRIBUTIONS_SUMMARY.md`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md) 与论文附录 Table 13：

- **EDM 跳连参照与零初始化复现**：`101–105` 上 20 次 CPU EDM 复现并由 `301–305` 诊断佐证，查明原第 0 步倒置（`86 vs. 20`）系随机输出层将尾方向初值误差抬高至跳连基线 **2.55×** 所致；改用固定 EDM 跳连参照（`108 vs. 326`）或零初始化输出层（`122 vs. 428`，5/5）恢复头部先于尾部顺序。
- **数据–噪声同比缩放与有效暴露**：数据与噪声同步缩放使 10k 归一化 MSE 跨尺度极差缩小 **99.2%**（99.3% 为贝叶斯下限对齐）；6 种静态 VE 调度按弱方向 $\mathrm{SNR}\ge 1$ 暴露对过程误差严格满足 **Spearman $\rho=-1.0$**（3/3），但简单暴露比（`1.69×`）远低估真实时间比（`66×`）。
- **傅里叶功率-频率解耦与 CNN 局部性**：互换低/高频功率（`1.8/0.2 ↔ 0.2/1.8`）使 MLP（`100/2,000 → 2,000/100`）与局部 CNN（`100/200 → 200/75`）达标顺序同步翻转；保持参数不变打乱 CNN 空间位置使弱频带残差暴涨 **17×**（`0.0079 → 0.1357`）。
- **同噪声集合换序反转**：前 800 步 51,200 个 $\sigma$ 抽样排序后完全一致，仅互换前/后 400 步偏好使 800 步生成谱误差分化（`401–403` 三种子 `0.814 vs. 2.259`；`401–406` 六种子 `0.814 vs. 2.089`，6/6 低噪先组反弹）；虚拟 1 步同号率 **57.6%**（`140/243`）。
- **GMM 层间表征分化与记忆边界**：$N=256$（`501–503`）下宽度 `128→384` 将 50% 强近邻命中提前 **5.33×**（`16k→3k`）；2k→30k 记忆飙升至 99.4% 时第 2 块类别读出仍升 **+1.22 pp**、末层降 **−1.93 pp**；中噪减半仅延迟起步（`4.5k→6.5k`，30k 仍达 ~99%），单差距 $G$ 跨分布预测失败（MAE `5.48 → 34.6 pp`）。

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
│   ├── RESULTS_SUMMARY.md / .zh-CN.md    # 全流程已验证结论（Shift A-D）、核心汇总表与待定论问题
│   ├── SHIFT_GUIDES.md / .zh-CN.md       # 分角色职责总表与第二/三棒接手实操手册
│   ├── HANDOFF_1.md / .zh-CN.md          # Shift A -> Shift B 完整交接文档与共享目录路径
│   ├── HANDOFF_2.md / PILOT_FREEZE.json  # Shift B 交接文档、Seed 0 先导冻结锁与 390 条轨迹训练记录
│   ├── HANDOFF_3.zh-CN.md / SHIFT_C_PROTOCOL.md # Shift C 12 月 14 日锁定测试解锁与评测协议
│   ├── EXPERIMENTAL_SPEC.md / .zh-CN.md  # Rev. 4+ 单一真相源：RQ1-RQ3、C1-C5 与零 TBD 总设置矩阵
│   ├── PROJECT_PLAN.md / DECISION_LOG.md # 10 天接力排期、锁定决策与 AI 工具日志
│   ├── LITERATURE_MAP.md / PRESENTATION.md # 2021-2026 顶会文献映射与答辩提纲
│   ├── SIYI_CONTRIBUTIONS_SUMMARY.md     # 钱思伊 codex/siyi 独立 64D 机制对照精华汇总
│   ├── DATA8014_Final_Presentation.pptx  # 纯英文 17 页可编辑 PowerPoint（含英文计时演讲备注）
│   └── DATA8014_Project_Guide_zh.pdf     # 23 页零基础中文全景解读、17 页逐页讲稿与马毅老师模拟 Q&A 手册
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
- [x] **页数红线**：正文精确 **9.0 页**（含置于 `\clearpage\bibliography{references}` 之前的 **Member Contributions** 与 **Use of AI Tools**），含 14 项总表、钱思伊 64D 对照 Table 13 与附录 G 8 图视觉画廊，全篇 29 页零溢出、零未定义引用。
- [x] **文献与零泄露锁**：24 条引用全部核验；4 个 Shift C SHA-256 锁定文件零改动；Shift D 全部实验严守全新独立种子 `201–205` / `201–203`（`29/29 pytest` 全绿）。
- [x] **仓库清洁度**：`shift-d` 分支干净无硬编码凭据、无模型权重、无 `data` 软链与大体积二进制文件。
- [x] **纯英文双格式极简视觉汇报 PPT**：17 页 `paper/slides.pdf` 与 `docs/DATA8014_Final_Presentation.pptx`（页面与 10 分钟演讲备注均纯英文；含 3D 球面流形、Gram/CKA/JVP 热力图、真实 CIFAR-10 去噪/复制画廊、DATA 8014 Ch. 2–6 / HW1–HW4 对齐、14 项全实验汇总总表及末页回归主题四大法则收束）。
- [x] **全员贡献与署名核验**：刘亚东、王文哲及钱思伊（`codex/siyi` 独立 64D 机制对照与参照审计）的已验证分工均已完整写入 `paper/main.tex`、附录 Table 13 与 `docs/SIYI_CONTRIBUTIONS_SUMMARY.md`，可直接进入 10 分钟答辩联排。
