# 扩散模型训练动力学的核心支配机制研究（DATA 8014）

> 🌐 **语言切换 / Language**: [English (`README.md`)](README.md) | **简体中文**  
> **课程项目**：DATA 8014（2026 秋季，SLAI）— *What Governs the Training Dynamics of Diffusion Models?*（**Rev. 4+ 统一问题、显式条件 `C1–C5` 与零 `TBD` 总设置矩阵**）  
> **团队成员**：刘亚东（Yadong Liu）· 钱思伊（Siyi Qian）· 王文哲（Wenzhe Wang）  
> **确定赛程**：**10 天三人接力（`12 月 6 日 – 12 月 15 日`，`12 月 16 日 = 最终报告提交与汇报`）**（`3 + 3 + 3 + 1` 结构）  
> **当前接力状态**：**`[x] Shift A（第一棒：刘亚东）已全部完成并验证通过`** → **`[ ] Shift B（第二棒）可随时无痛接手`**  
> **硬件要求**：**单张 `≥ 6 GB` 显存的 CUDA GPU 即可跑通全部核心与图像实验**（实测峰值显存：64D 合成 `0.03 GB`、论文版 `M5a` UNet `2.28 GB`、论文版 `M5b` `DiT-S/4` `3.69 GB`；零 DDP 依赖；多卡 `--gpus 0,1` 仅作可选加速）

---

## 📚 项目文档导航总表（点击直达各模块）

为了让三位成员在不同棒次快速找到所需信息，我们将**已验证结果、角色执行手册、交接记录、数学总规范与决策日志**拆分为独立模块文档，统一在此索引：

| 文档模块 | 双语入口 | 核心内容 | 主要面向 | 当前状态 |
| :--- | :---: | :--- | :---: | :---: |
| **已验证结果与核心结论汇总** | [简体中文](docs/RESULTS_SUMMARY.zh-CN.md) \| [EN](docs/RESULTS_SUMMARY.md) | **动态战报**：已坐实的 4 条动力学结论（`F1–F4`）、60-run Exp 1 Confirmation 总表、`Tier B3+` 实机测速与剩余待定论问题 | 全员 / 评审查阅 | `Shift A 已验证` |
| **分角色执行手册与接力指南** | [简体中文](docs/SHIFT_GUIDES.zh-CN.md) \| [EN](docs/SHIFT_GUIDES.md) | **谁做什么 & 怎么接手**：`Member A/B/C/Finale` 职责总表、**第二棒 5 步无痛接手实操**、Days 4–6 依赖顺序与第三棒接手说明 | 第二棒 / 第三棒 | `执行中` |
| **第一棒完整交接文档（`HANDOFF_1`）** | [简体中文](docs/HANDOFF_1.zh-CN.md) \| [EN](docs/HANDOFF_1.md) | **Shift A → Shift B 交接详情**：`$DIFF_SHARED_DIR` 精确路径、数据切分 SHA-256 校验和、核心实测指标与 Member B 检查清单 | 第二棒必读 | `已完成` |
| **实验与工程总规范（`EXPERIMENTAL_SPEC`）** | [简体中文](docs/EXPERIMENTAL_SPEC.zh-CN.md) \| [EN](docs/EXPERIMENTAL_SPEC.md) | **唯一真相源（Rev. 4+）**：可证伪中心问题 `RQ1–RQ3`、显式成立条件 `C1–C5`、数学/探针修复及**零 `TBD` 总实验设置矩阵（§6）** | 全员 | `已锁定 (Rev. 4+)` |
| **10 天接力执行计划（`PROJECT_PLAN`）** | [EN](docs/PROJECT_PLAN.md) | 锚定日期的 10 天 SLAI 排期（`12.6–12.15`）、Tier A / 论文版 `Tier B3+` 里程碑与附录压测规划 | 全员 | `已锁定 (Rev. 4+)` |
| **决策与实机测速日志（`DECISION_LOG`）** | [EN](docs/DECISION_LOG.md) | 已锁定方法学决策（`D-001`–`D-009`）、Day 1 实机测速、Pilot 冻结锁定表（§3）与各棒 AI 工具使用记录 | 全员 | `持续更新` |
| **顶会文献对齐表（`LITERATURE_MAP`）** | [EN](docs/LITERATURE_MAP.md) | 2021–2026 顶会相关工作映射、已核验出版元数据及 Related Work 差异化定位 | 第三棒写作用 | `已完成` |
| **交接文档标准模板（`HANDOFF_TEMPLATE`）** | [EN](docs/HANDOFF_TEMPLATE.md) | 供第二棒在 12 月 11 日晚撰写 `docs/HANDOFF_2.md` 使用的标准化交接模板 | 第二棒（Day 6） | `模板就绪` |
| **ICLR 2027 最终报告工作区（`paper/`）** | [main.tex](paper/main.tex) \| [README](paper/README.md) | 官方 ICLR 2027 模板（**正文严守 ≤ 9.0 页** + 附录不限页），已同步 Rev. 4+ 框架与零旧稿残留 | 第三棒 + 全员 | `脚手架就绪` |

---

## 1. 整体研究路线图

### 中心可证伪问题
> *在连续时间 EDM 预条件去噪器 $D_{\theta(\tau)}(x_\sigma,\sigma)$（64D 合成 $\sigma\in[10^{-2}, 80]$；CIFAR-10 $\sigma\in[0.004, 160]$，$\sigma_{\rm data}=1$）的**优化训练轴 $\tau$**上，**模态分辨的验证集跨噪声耦合算子 $I^{\rm val}_{v,b\leftarrow a}(\tau)$** 在多大程度上能够解释并前瞻预测（i）统计模态习得顺序、（ii）训练设计干预 $(q, w, \text{架构})$ 下的模态响应，以及（iii）有限样本总体风险恶化拐点 $\tau_{\rm over}$；又有哪些精确动力学条件（`C1–C5`）决定了它的有效域与失效边界？*

### 端到端 10 天科研与接力流程图

```mermaid
flowchart TD
    Q["中心问题: C1-C5 显式条件下的 RQ1-RQ3"] --> A["Shift A (Days 1-3, 已完成): 精确理论, M1-M4, Exp 1 (26 Pilot + 60 Confirm), A+1..4, Tier B3+ 测速"]
    A --> B["Shift B (Days 4-6, 下一棒): Exp 2 M1 对照, Exp 3 + 180 多视野分叉, Exp 4 6x4 相图, CIFAR-10 Tier B3+ (36 Runs + 18 Forks), prospective_eval 与主速度锁定"]
    B --> C["Shift C (Days 7-9): 12月12日一次性解锁 test, 逐 Seed Task 1a/1b/2 评估, 4 张正文矢量图, 编译 paper/main.tex (<= 9.0页)"]
    C --> D["Finale (Day 10 -> 12月16日): 全员交叉审计, 汇总 Sec 7-8 贡献与 AI 记录, Q&A 彩排与正式提交"]
```

### 三大可操作子问题（`RQ1–RQ3`）与五条成立/失效条件（`C1–C5`）
完整数学形式化与零 `TBD` 超参数设置见 [`docs/EXPERIMENTAL_SPEC.zh-CN.md`](docs/EXPERIMENTAL_SPEC.zh-CN.md) §0–§6：

1. **RQ1 — 模态习得与干预机制（Exp 1–3）**：在严格去混杂的优化器三轴（**轴 1A** `Full-GD` 精确 ODE 理论、**轴 1B** 统一 `Adam lr=1e-3, B=64` 下的 `M1–M4` 表征梯队、**轴 1C** `SGD` vs. `Adam` 桥接）及匹配 $F$-空间有效步长（$\mathbb{E}_q[w_F]=1$）下，数据协方差谱、协方差匹配的四阶累积量与跨噪声参数共享（$I_{v,b\leftarrow a}$，在线 FP32 eager 模式 10-JVP 探测）如何共同支配模态习得时间 $\tau_i(\rho)$（双分辨率早期网格）及 `EDM` / `Min-SNR-5` / `q_low` / `qw-control` / 去耦 `M4` / `M5a` UNet vs. `M5b` `DiT-S/4` 下的干预响应？
2. **RQ2 — 前瞻预测力与失效边界（Task 1a / 1b / 2）**：从 $\tau \ge \tau_{\rm start}=1{,}000$ 起，采用预注册对数指数预测器（64D $H=2{,}000$ / CIFAR-10 $H=5{,}000$，`val_probe` 输入 → 锁定 `test`/总体目标，跨 5 个合成配对 seed `101–105` 与 3 个 CIFAR-10 配对 seed `101–103`），何时 $I^{\rm val}_{v,b\leftarrow a}$ 显著优于 **Baselines 1, 2, 3 与 3b（对角 $qw$ 缩放局部斜率）**（严格在 `is_canonical_grid == 1` 子网格上评估），又在何处受曲率噪声底（**C1**）、Rich 特征漂移（**C2**）与优化器预条件（**C3**）制约？
3. **RQ3 — 去噪器过拟合 vs. 逆向采样记忆解耦（Exp 4 & CIFAR-10）**：跨嵌套 $(N, W)$，训练期去噪器过拟合（$\tau_{\rm over}$，定义于 $w_{\rm train}$ 匹配的 $L_{\rm val}$ 并由 $\langle\nabla L_{\rm val}^{(w_{\rm train})}, \overline{\Delta\theta}\rangle > 0$ 交叉验证）与按 `(dist, N, seed)` 在 `val_cal` 校准的生成复制率拐点（$\tau_{\rm mem}$，两样本检验 + 欠拟合守卫）及离线 Heun-ODE 分布质量（多尺度 RBF-MMD / KID / Coverage / 等池 Affinity）何时一致、何时被逆向采样解耦（**C5**）？

**实验主次分级（严格聚焦 ≤ 9.0 页正文 + 不限页附录）**：
- **合成核心主轴**：协方差完全一致的对比组 `Gauss-Spec`（$\alpha=1.5$）vs. `NonGauss-4thPair`（$\kappa_4=-1.3122$）。
- **合成结构对照**：平坦谱 `Gauss-Spec`（$\alpha=0.5$）、低秩子空间 `Gauss-LowRank`（$r\in\{8,16\}$）、跨坐标非线性 `GMM-Cross`（$K=8$）。
- **真实图像核心（已锁定论文版 `Tier B3+`）**：**36 full CIFAR-10 runs + 18 短期 Task 1b 分叉**（`M5a` 11.61M UNet vs. `M5b` 25.04M `DiT-S/4`，**`-7.1% ≤ ±15%` 算力对齐**，峰值显存 `3.69 GB`；$N\in\{1\text{k},5\text{k},10\text{k},40\text{k}\}$，关闭水平翻转，零泄露 2D 径向傅里叶环，离线 NFE 匹配 Heun-35 PF-ODE vs. EDM SDE）。
- **附录深度压测（`A+/B+/C+`）**：`A+1..4`（已完成）、`B+1..2`（扩展图像缩放与 ODE/SDE 解耦）、`C+1..2`（机制引导在线调度器与离线早停分析）。

---

## 2. 每个人做什么 — 10 天三人接力分工总表

逐日依赖顺序与交付细节见 **[`docs/SHIFT_GUIDES.zh-CN.md`](docs/SHIFT_GUIDES.zh-CN.md)** 与 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)：

| 棒次与日期 | 负责人 | 核心科研与工程职责 | 当前状态 | 交付门控 / 交接产物 |
| :--- | :---: | :--- | :---: | :--- |
| **Shift A（第一棒）**<br>`Days 1–3`（12.6–12.8） | **Member A**<br>（刘亚东） | Rev. 4+ 规范（`RQ1–RQ3`、`C1–C5`、总设置表）、环境与缓存、论文版 `M5a`/`M5b` 实机测速、4 分布精确 $m^*$ 与零泄露切分、400k 双分辨率 ODE、`M1–M4`、双分辨率训练器与离线 Heun ODE/SDE、在线 FP32 Exp 2 探针（10-JVP + step-0 修复）、**26 Pilot + 60 Confirm Exp 1**、**4 套 3-seed 压测 `A+1..4`** | **`[x] 已完成`** | `7/7 pytest`、GPU `smoke_test`、`HANDOFF_1` 与 `RESULTS_SUMMARY` 已推送 `origin/master` |
| **Shift B（第二棒）**<br>`Days 4–6`（12.9–12.11） | **Member B**<br>（待确认：钱思伊 / 王文哲） | **Exp 2**（`M1` $L^2(q)$ 固定张成对照）、**Exp 3 Tier A**（3 分布 × 干预：`12` Pilot / `60` Confirm + `36` Pilot / `180` Confirm 多视野 $H\in\{1\text{k},2\text{k},4\text{k}\}$ Task 1b 分叉）、**Exp 4**（per-`(dist,N,seed)` `val_cal` 复制检测器 + 密集 `6×4` 二维相图：`60` Confirm）、**CIFAR-10 `Tier B3+`**（`M5a` UNet & `M5b` `DiT-S/4`：`36` runs + `18` forks + 离线 ODE vs. SDE）、最小 `prospective_eval.py`（Pilot `seed 0` JVP vs. 1-step 审计与主速度锁定） | **`[ ] 下一棒`** | `DECISION_LOG.md` §3 主预测速度锁定、Confirmation 启动、`HANDOFF_2.md`（12.11 晚） |
| **Shift C（第三棒）**<br>`Days 7–9`（12.12–12.14） | **Member C**<br>（待确认：钱思伊 / 王文哲） | 汇总全部 Confirmation 结果、**12 月 12 日一次性解锁 `test` 集**、完成 **Task 1a/1b & Task 2** 全量评估（逐 seed 报告与配对 $\Delta_s$，对比 Baselines 1/2/3/3b）、绘制 4 张紧凑正文矢量 PDF + 附录图表、撰写并编译 **`paper/main.tex`（正文严守 ≤ 9.0 页 + 附录不限页）**、仓库清理与汇报 PPT 初稿 | **`[ ] 待开展`** | 干净 `paper/main.pdf`（≤ 9.0 页，零 `??`）、更新 `RESULTS_SUMMARY`、PPT 初稿 |
| **Finale（全员收口）**<br>`Day 10`（12.15）→ 12.16 | **全员（A + B + C）** | 全员交叉核对公式/符号/表格结论；从各棒日志汇总 **Member Contributions (§7)** 与 **Use of AI Tools (§8)**；45–60 分钟答辩 Q&A 彩排 | **`[ ] 待开展`** | **12 月 16 日 SLAI 最终报告、代码库提交与现场汇报** |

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

---

## 4. 接下来的人如何立刻接手

### 第二棒（Member B，`Shift B`，Days 4–6 / `12 月 9–11 日`）— 5 步无痛上手
完整代码入口与依赖顺序见 **[`docs/SHIFT_GUIDES.zh-CN.md`](docs/SHIFT_GUIDES.zh-CN.md)** 与 **[`docs/HANDOFF_1.zh-CN.md`](docs/HANDOFF_1.zh-CN.md)**：

1. **拉取代码并登记分工**：
   ```bash
   git pull origin master
   ```
   在 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2 与 [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §4 中填好 `Member B` / `Member C` 姓名。
2. **激活环境并指向团队共享权重/数据目录**（已镜像至全员可访问的 `/afs2/202612/260010204/data8014-proj`，内含 CIFAR-10 `341 MB`、双份 InceptionV3 权重 `196 MB`、26 Pilot `600 MB` 与 60 Confirm `1.7 GB`）：
   ```bash
   export DIFF_SHARED_DIR=/afs2/202612/260010204/data8014-proj
   export TORCH_HOME=$DIFF_SHARED_DIR/torch_cache
   export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
   ln -sfn "$DIFF_SHARED_DIR/data" data
   conda activate diffdyn
   ```
3. **跑一遍 2 分钟单卡自检（`cuda:0` 单卡足够）**：
   ```bash
   python scripts/smoke_test.py --device cuda:0
   ```
   确认看到 `7 passed`（0 警告）与 `[smoke_test] ALL CHECKS PASSED`。
4. **按依赖顺序推进 Days 4–6 模块**（详见 [`docs/SHIFT_GUIDES.zh-CN.md`](docs/SHIFT_GUIDES.zh-CN.md) §2 第 4 步与 [`docs/EXPERIMENTAL_SPEC.zh-CN.md`](docs/EXPERIMENTAL_SPEC.zh-CN.md) §6.3）：
   - **Day 4（12 月 9 日）**：**Exp 2** `M1` $L^2(q)$ 单位范数固定张成对照（`NoiseRBFBasis.transform_basis(M)`）→ **Exp 3 Tier A** 三分布干预（`Gauss-Spec`、`NonGauss-4thPair`、`GMM-Cross`：`12` Pilot / `60` Confirm；直接复用 Shift A `M3`/`M4` EDM 基线）+ **4k 步多视野 Task 1b 分叉**（$H\in\{1\text{k},2\text{k},4\text{k}\}$，`36` Pilot / `180` Confirm）。
   - **Day 5（12 月 10 日）**：**Exp 4** 离线 per-`(dist,N,seed)` `val_cal` 复制检测器（`src/probes/exp4_memorization.py`）+ 密集 `6×4` $(N\times W)$ 二维相图（`60` Confirm runs）→ 将 `scripts/check_env_5090.py` 中已测速验证的 `M5a`/`M5b` 移入 `src/models/image_edm.py` + 2D 径向傅里叶环（关闭 hflip）+ 离线 Heun-35 ODE / EDM SDE + KID/Coverage/Affinity + $d_1/d_2$。
   - **Day 6（12 月 11 日）**：实现最小 `src/analysis/prospective_eval.py`（严格 $\tau \ge 1{,}000$；Baselines 1/3/3b 严格筛选 `is_canonical_grid == 1`），在 Pilot `seed 0` 上审计 `v_hat_val_jvp` 与 `v_hat_val_emp` 并在 [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §3 锁定主预测速度；启动剩余 Confirmation 长跑（容器未装 `tmux` 时使用 `nohup ... > run.log 2>&1 &`），更新 [`docs/RESULTS_SUMMARY.zh-CN.md`](docs/RESULTS_SUMMARY.zh-CN.md) 并撰写 `docs/HANDOFF_2.md`。
5. **绝对红线**：
   - **Shift B 全程严禁评估 `test` 集**（`results/split_manifest.json` SHA-256 `70c126ae...`，保留至 **12 月 12 日**一次性解锁）。
   - **严禁把大文件提交进 Git**（`*.pt`、`probes/`、`mode_curves.npz`、`samples/`、`data/` 与 `ProjectGuidelines.pdf` 均已 `.gitignore`，保持跟踪的 `results/` `< 5 MB`）。

### 第三棒预告（Member C，`Shift C`，Days 7–9 / `12 月 12–14 日`）
在 `docs/HANDOFF_2.md` 就绪后拉取仓库，于 **12 月 12 日**执行 `scripts/eval_offline.py --allow-test-unlock` **一次性解锁 `test` 集**，运行全量逐 seed `prospective_eval.py`（5 合成 + 3 CIFAR-10 seed 全部逐一报告，零跨检查点伪重复 $p$ 值），绘制 4 张正文矢量 PDF 与附录图表，编译 **`paper/main.tex`（严守 ≤ 9.0 页正文，零 `??`）**，更新 `docs/RESULTS_SUMMARY` 并完成汇报 PPT 初稿，迎接 **12 月 15 日全员彩排**。

---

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
├── paper/                           # ICLR 2027 最终报告工作区（main.tex 严守 <= 9.0 页正文）
├── proposal/                        # 11 月 8 日已提交开题报告（历史归档，保持不动）
├── configs/                         # 26 份 Rev. 4 Exp 1 Pilot 配置 + smoke_test.yaml
├── scripts/                         # check_env_5090.py, run_exp.py, eval_offline.py, run_shift_a_suite.py, smoke_test.py
├── src/                             # 核心实现（data, models, theory, engine, probes, analysis）+ 隔离 extensions/
├── tests/                           # 7 项核心数学与工程单元测试（pytest 7/7 全绿）
└── results/                         # 摘要 CSV/Parquet/JSON 与矢量 PDF（< 5 MB；权重/探针已 git-ignore）
```

---

## 7. DATA 8014 最终提交合规检查表

- [ ] **论文排版（`paper/main.tex`）**：使用官方 ICLR 2027 LaTeX 模板（`paper/iclr2027_conference.sty`），填写 `DATA 8014` 课程元信息，`\maketitle` 后覆盖页眉，清除全部开题报告残留。
- [ ] **页数红线**：正文严格 **≤ 9.0 页**（含置于 `\clearpage\bibliography{references}` 之前的 **Member Contributions (§7)** 与 **Use of AI Tools (§8)**）；所有 `A+/B+/C+` 深度压测严格放至不限页数的附录。
- [ ] **文献核验（`paper/references.bib`）**：全部文献键（含 `wang2026lowdim` JMLR 27(179) 与核验后的 `gu2023memorization` TMLR 2025、`ho2022video` NeurIPS 2022）正确引用，零 `??` 报错。
- [ ] **零泄露与统计诚实**：`test` 集严锁至 **Day 7（12 月 12 日）** 一次性解锁；全部 5 合成（`101–105`）与 3 CIFAR-10（`101–103`）配对 seed 逐一汇报并给配对差值（严禁跨检查点伪重复 $p$ 值）；诚实记录失效边界。
- [ ] **仓库清洁度**：私有仓库干净无硬编码凭据与大体积二进制文件，`ProjectGuidelines.pdf`、`.zip`、模型权重与临时草稿完全排除在 Git 历史之外。
- [ ] **全员汇报一致（12 月 16 日）**：三位成员于 12 月 15 日完成联排，均能清晰阐述核心思想、数学公式与实验结论。
