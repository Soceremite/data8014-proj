# 实验与工程总规范（`DATA 8014`，Rev. 4+ — 统一问题、显式条件与总设置矩阵）

> 🌐 **语言切换 / Language**: [English](EXPERIMENTAL_SPEC.md) | **简体中文**  
> **Rev. 4+ 单一真相源（零 `TBD`、单卡优先、10 天 SLAI 赛程 `12.6–12.15`，`12.16` 最终提交）**：本规范与英文原版 [`EXPERIMENTAL_SPEC.md`](EXPERIMENTAL_SPEC.md) 逐条严格对齐，完整确立了 **（1）单一可证伪中心问题（RQ1–RQ3）与主次分级**、**（2）五条显式数学成立条件与失效边界（`C1–C5`）**、**（3）代码实测的零 `TBD` 总实验设置矩阵（§6）**。

---

## 0. 形式化问题定义与实验分级

### 0.1 研究对象与时间轴严格分离
设 $X_0 \sim p$ 于 $\mathbb{R}^d$（标准化至 $\frac{1}{d}\operatorname{tr}(\mathrm{Cov}(X_0)) = \sigma_{\rm data}^2 = 1$），前向加噪过程为 $X_\sigma = X_0 + \sigma\epsilon$（$\epsilon\sim\mathcal{N}(0,I_d)$，$\sigma\in[\sigma_{\min},\sigma_{\max}]$）。我们研究 EDM 预条件去噪器
$$D_{\theta(\tau)}(x_\sigma,\sigma) = c_{\rm skip}(\sigma)x_\sigma + c_{\rm out}(\sigma)F_{\theta(\tau)}\!\big(c_{\rm in}(\sigma)x_\sigma,\, c_{\rm noise}(\sigma)\big)$$
在**优化训练轴 $\tau$**（更新步数 $k\in\{0,\dots,T\}$ 与轮数 $kB/N$）上使用统一 $\frac{1}{2d}$ $F$-归一化目标（$\mathbb{E}_q[w_F]=1$）的训练动力学，并严格区别于固定 Heun PF-ODE 采样器的**逆向采样轴 $t$**。

### 0.2 中心可证伪问题
> **中心问题**：*在共享参数扩散去噪器 $D_{\theta(\tau)}(x_\sigma,\sigma)$ 的训练过程中，模态分辨的验证集跨噪声耦合算子 $I^{\rm val}_{v,b\leftarrow a}(\tau)$——即来自噪声分箱 $a$ 的预条件参数更新通过共享权重诱导的噪声分箱 $b$ 上模态 $v$ 误差的边际变化——在多大程度上支配（i）统计模态习得顺序、（ii）训练设计干预 $(q, w, \text{架构})$ 下的模态级响应，以及（iii）有限样本总体风险恶化拐点 $\tau_{\rm over}$；又有哪些精确动力学条件界定了其有效域与失效边界？*

### 0.3 三个可操作子问题（1 对 1 对应 Exp 1–4 与前瞻预测任务）
- **RQ1（习得与干预机制 — Exp 1, 2, 3）**：在匹配优化器几何与匹配有效步长（$\mathbb{E}_q[w_F]=1$）下，数据协方差谱、四阶非高斯累积量与跨噪声共享算子 $I_{v,b\leftarrow a}$ 如何共同决定模态习得时间 $\tau_i(\rho)$ 及 $(q, w, \text{架构})$ 干预下的模态增益与负迁移？
- **RQ2（前瞻预测力与失效边界 — Task 1a, 1b, 2）**：在预注册对数指数预测器（严格由 `val_probe` 输入预测锁定 `test`/总体目标）下，$I^{\rm val}_{v,b\leftarrow a}(\tau)$ 在哪些机制区间显著优于强局部验证斜率基线（`Baseline 3` / `3b`），又如何被曲率噪声底（**C1**）、Rich 特征核漂移（**C2**）与优化器预条件（**C3**）限定预测视野？
- **RQ3（训练风险 vs. 逆向采样记忆 — Exp 4 & CIFAR-10）**：跨样本量 $N$ 与模型宽度 $W$，训练期去噪器过拟合（$\tau_{\rm over}$，由 $\langle\nabla L_{\rm val}^{(w_{\rm train})}, \overline{\Delta\theta}\rangle > 0$ 信号指示）与校准后的生成复制拐点（$\tau_{\rm mem}$）及分布质量（多尺度 RBF-MMD / KID / Coverage / 等池 Affinity）是同步演化还是被逆向采样几何解耦（**C5**）？

### 0.4 主次实验分级（严守 ≤ 9.0 页 ICLR 正文聚焦度）
1. **合成核心主轴（正文主线）**：协方差矩阵 $(U,\Lambda)$ 完全相同的对比分布对 `Gauss-Spec`（$\alpha=1.5$）vs. `NonGauss-4thPair`（$\alpha=1.5, \mu_0=0.9, \kappa_4=-1.3122$）。
2. **合成结构对照（正文紧凑子图 + 附录全曲线）**：平坦谱 `Gauss-Spec`（$\alpha=0.5$）、低秩子空间 `Gauss-LowRank`（$r\in\{8,16\}$）、跨坐标非线性 `GMM-Cross`（$K=8$）。
3. **自然图像迁移核心（论文版 `Tier B3+`：36 full runs + 18 分叉）**：标准化 CIFAR-10（`32×32×3`，$\sigma\in[0.004,160]$，关闭水平翻转，零泄露 2D 径向傅里叶环模态，$N_{\max}=40{,}000$；单张 `≥ 6 GB` GPU 即可完整运行，峰值显存 `3.69 GB`）。
4. **附录深度压测（`A+1..4 / B+2 / C+1..2`）**：严格归入无页数限制的 Appendix，直接对应检验 **C1**（`A+4`）、**C2**（`A+1`）、**C3**（`A+2`）、维度缩放（`A+3`）与 **C5**（`B+2`）。

---

## 1. 五条显式成立条件与失效边界（`C1–C5`）

| 编号 | 显式条件名称 | 数学 / 操作定义 | 有效域 vs. 失效机制（含实证锚点） |
| :-: | :--- | :--- | :--- |
| **`C1`** | **局部线性化与曲率信噪比** | 有限 1-step 探针近似一阶方向导数当且仅当二阶曲率比满足：<br>$\kappa_{v,b\leftarrow a}(\tau) := \frac{\frac{1}{2}|\Delta\theta_a^\top H_{v,b}(\tau)\Delta\theta_a|}{|\langle\nabla Q_{v,b}(\tau), \Delta\theta_a\rangle|} \ll 1$ | 早中期欠拟合区严格成立（`A+4`: $\kappa<0.3$ 时 `corr=+0.996`）；恒定步长收敛至噪声底后 $\nabla Q\to 0$ 而单箱梯度仍有方差，正二阶曲率压倒一阶项（$\kappa\ge 1$ 时 `corr` 反转至 `-0.579`）。*规范*：同步记录 10-JVP (`v_hat_val_jvp`) 与 1-step (`v_hat_val_emp`)，在 Pilot 上审计后锁定主方案。 |
| **`C2`** | **视野 $H$ 内切核低漂移** | 固定特征 ODE 速率与常核预测在视野 $H$ 内成立当且仅当：<br>$\delta_K(\tau, H) := \frac{\|K_\theta(\tau+H) - K_\theta(\tau)\|_F}{\|K_\theta(\tau)\|_F} \ll 1$ | 线性/固定特征模型严格成立（$\delta_K\equiv 0$）；Rich 神经训练中特征演化解锁 4 阶累积量与跨坐标模式（`A+1`: NTK 漂移 `0.61→186.3` 带来 **7.7×** 风险差），同时缩短线性有效预测视野。 |
| **`C3`** | **优化器几何、准静态预条件与 EDM 尺度** | (a) 跨模型架构/表征对比须在**相同优化器**下进行（拆分为轴 1A `Full-GD` vs. 轴 1B `Adam lr=1e-3`）；<br>(b) 冻结预条件 Adam $\Delta\theta_a^{\rm precond}=-\eta P_\tau g_a$ 需在 $\hat v_{\tau-1}$ 初始化后（**$\tau \ge \tau_{\rm start}=1{,}000$**）且 $H\gg(1-\beta_1)^{-1}=10$、$P_\tau$ 准静态下成立；<br>(c) EDM $c_{\rm skip}=(\sigma^2+1)^{-1}$ 与高方差主模 $\lambda_1\gg 1$ 及 LayerNorm 交互。 | 避免 `M1 (GD)` 直接与 `M3 (Adam)` 混杂比较；修复 `step=0` 尺度不一致（用 `v0_est` 统一缩放）；`A+2` 实证 `M3` 在 EDM×LayerNorm 下全优化器均呈早期谱倒置，而 `Adam` 将 `R*` 压低 3.7×。 |
| **`C4`** | **$F$-空间有效步长归一化与权重分离** | 所有 $(q, w)$ 干预严格强制 $\mathbb{E}_q[w_F]=\mathbb{E}_q[c_{\rm out}^2 w_{x_0}]=1$ 及有界重要比 $q_0/q_{\rm low}\in[0.59, 3.33]$；真有限样本过拟合 $\tau_{\rm over}$ 严格定义于 **$w_{\rm train}$ 匹配**的 $L_{\rm val}^{(w_{\rm train})}$，与固定 $w_{\rm eval}=1/c_{\rm out}^2$ 的 $R_*$ 分离。 | 消除 $x_0$-空间归一化引发的 45.4× EDM vs. Min-SNR-5 有效步长混杂，以及 $w_{\rm train}\neq w_{\rm eval}$ 在 $N=\infty$ 时制造的伪过拟合。 |
| **`C5`** | **训练轴（$\tau$）与逆向采样轴（$t$）边界** | 固定确定性 Heun PF-ODE 采样器（$\sigma_{\max}$ 满足 $\lambda_1/\sigma_{\max}^2\ll 1$：64D `0.42%`，CIFAR-10 `<3%`），使用原始权重 $\theta(\tau)$（无 EMA，关闭几何数据增强）。 | $R_*$ 控制 $\tau$ 轴去噪估计误差；生成复制率（$\tau_{\rm mem}$）与 MMD/KID 额外依赖 PF-ODE 数值积分与有限样本局部密度几何，两者可发生解耦。 |

---

## 2–5. 核心数学约定、零泄露切分与前瞻协议摘要

- **统一 $\frac{1}{2d}$ 损失与无抵消 $F_{\rm target}$**：$\mathcal{L}(\theta)=\frac{1}{2d}\mathbb{E}[w_F(\sigma)\|F_\theta-F_{\rm target}\|_2^2]$，$F_{\rm target}=(\sigma x_0-\epsilon)/\sqrt{\sigma^2+1}$（FP32 直算），$\mathbb{E}_q[w_F]=1$（EDM 对应 $w_F\equiv 1$；Min-SNR-5 按 $x_0$-空间定义并在 $F$-空间归一化；有界 `q_low` 满足 $q_{1..5}=0.17, q_{6..10}=0.03$）。
- **零泄露五分切分（单元测试 Test 6 强制校验）**：
  - 64D 合成：`train`（$N=5\text{k}$，Exp 4 嵌套 $128..\infty$）、`val_probe`（2k，Exp 2 & Baseline 3/3b）、`val_target`（2k，Pilot 目标）、`val_cal`（20k，per-`(dist,N,seed)` 1% FPR 复制校准）、**锁定 `test`（10k，12 月 12 日前禁触）**。
  - CIFAR-10：`train` 池 **40k**（嵌套 $1\text{k}\subset 5\text{k}\subset 10\text{k}\subset 40\text{k}$，纯 2D 径向傅里叶环零 PCA 消耗）、`val_probe`（2.5k）、`val_target`（2.5k）、`val_cal`（5k）、**官方锁定 `test`（10k）**。
- **7 项核心单元测试（`tests/test_core.py`，7/7 全绿）**：FP64 Tweedie 精确后验（`<1e-10`）、ODE/GD 匹配（`<1e-4`）、FP64 $x_0$/$F$-空间梯度等价（`<1e-6`）、$\mathbb{E}_q[w_F]=1$ 与 $qw$ 不变性、$L^2(q)$ 固定张成不变性、零泄露切分、过拟合符号 + 冻结预条件 Adam 线性度 + `step=0` 恒等干预一致（`<1e-6`）。
- **前瞻预测协议（Task 1a / 1b / 2）**：起点 **$\tau \ge 1{,}000$**，预注册对数指数公式 $\widehat{\log\frac{Q(\tau+H)+\varepsilon}{Q(\tau)+\varepsilon}} = H\hat v/(Q+\varepsilon)$（$\varepsilon=10^{-4}Q(0)$）；Task 1a/1b 主指标为 **RMSE**，Task 2 主指标为 **AUROC**；**Baselines 1 / 3 / 3b 严格在 500 步标准子网格（`is_canonical_grid == 1`）上拟合最近 $m=3$ 点**；全部 Confirmation seed（合成 `101–105`，CIFAR-10 `101–103`）逐一配对报告，严禁跨检查点伪重复 $p$ 值。

---

## 6. 总实验设置矩阵（单一真相源 — 零 `TBD`）

### 6.1 表 1：代码实测模型、参数量与优化器注册表

| 模型 ID | 域 | 精确架构与参数化 | 精确参数量（可训练） | 算力 / 科学角色 | 优化器、学习率、批大小与精度（零 WD、零裁剪、恒定 LR） |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`M1`** | 64D | EDM 残差线性：10 个单位 $L^2(q)$ 对数 RBF $\otimes [\tilde x_\sigma; 1]$（$P=650$, `init_std=0`） | **41,600** (41,600) | 精确 ODE/GD 理论基线；4 阶负对照 | • **轴 1A**：`Full-GD lr=0.25` ($\eta\lambda_{\max}\le 0.31$), FP32<br>• **轴 1B**：`Adam lr=1e-3, B=64`, FP32 |
| **`M2a`** | 64D | EDM 残差固定 Hermite：64 线性 + top-8 标准化 PCA 单变量 $h_2,h_3$ + 偏置 $\otimes 10$ RBF（$P=810$） | **51,840** (51,840) | 单变量固定特征非线性对照（嵌套 `M1`） | • **轴 1A**：`Full-GD lr=0.25`, FP32<br>• **轴 1B**：`Adam lr=1e-3, B=64`, FP32 |
| **`M2b`** | 64D | 冻结 3 层随机 MLP（`W=256, trunk_seed=42`）+ EDM 残差线性读出 | 314,880 (**16,384**) | `M3` 的 Lazy 随机核对应模型 | • **轴 1B**：`Adam lr=1e-3, B=64`, FP32 |
| **`M3`** | 64D | 4 层残差 EDM-MLP（LayerNorm + SiLU + 正弦 $\log\sigma$, `time_dim=64`），$W\in\{64,\mathbf{256},512\}$ | `W=64`: **33,920**<br>**`W=256`: 381,248**<br>`W=512`: **1,417,792** | 核心跨噪声共享神经去噪器 | • **轴 1B**：`Adam lr=1e-3, B=64`, FP32<br>• **轴 1C**：`SGD (mom=0) lr=0.05, B=64`, FP32 |
| **`M4`** | 64D | 3 座独立全宽 `M3 (W=256)` 塔；硬切分边界 $\sigma\in\{0.1482, 5.3971\}$ = 分箱 `{1–3},{4–7},{8–10}` | **1,143,744** 总计（**381,248** 活跃/样本） | 零跨塔共享架构对照（与 `M3` 严格匹配单样本 FLOPs） | • **轴 1B**：`Adam lr=1e-3, B=64`, FP32 |
| **`M5a`** | CIFAR-10 | 论文版 3 级 UNet（`32→16→8`, **`base_ch=96`**），GroupNorm(8) + SiLU + FiLM + 4 头 `8×8` 注意力 + EDM | **11.61M** (11.61M) | **`1,510.2M MACs/img`**（`59.0 steps/s`，峰值 `2.28 GB`）；卷积图像骨干 | `Adam`, **`lr=2e-4`**, `B=128`, `T=50k`, BF16 训练 / FP32 探针 |
| **`M5b`** | CIFAR-10 | 标准 **`DiT-S/4`**（`4×4` 切块 64 token，**`dim=384, depth=12, heads=6, time_dim=128`**, AdaLN + EDM） | **25.04M** (25.04M) | **`1,402.7M MACs/img`**（**`-7.1% ≤ ±15%` 算力对齐**，`47.6 steps/s`，峰值 `3.69 GB`） | `Adam`, **`lr=2e-4`**, `B=128`, `T=50k`, BF16 训练 / FP32 探针 |

### 6.2 表 2：锁定日志网格、探针检查点、视野与阈值总表

| 设置项 | 64D 合成（Tier A） | CIFAR-10 图像（论文版 Tier B3+） |
| :--- | :--- | :--- |
| **总步数 $T$ 与批大小 $B$** | $T = 30{,}000$，$B = 64$ | $T = 50{,}000$，$B = 128$ |
| **双分辨率标量日志网格** | `0..200 @ 10`、`250..2000 @ 50`、`2500..30000 @ 500`（113 点；500 倍数标 `is_canonical_grid=1`） | `0..2000 @ 100`、`2500..50000 @ 500`（117 点；500 倍数标 `is_canonical_grid=1`） |
| **在线探针与权重检查点** | **17 点**：`[0,500,1k,1.5k,2k,3k,4k,6k,8k,10k,12k,15k,18k,21k,24k,27k,30k]` | **15 点**：`[0,500,1k,2k,4k,6k,10k,15k,20k,25k,30k,35k,40k,45k,50k]` |
| **Exp 1 习得时间 $\tau_i(\rho)$** | $\rho\in\{0.50, 0.20\}$，双分辨率网格连续 **3** 点达标（ODE 同网格同规则） | 4 个 2D 径向傅里叶环相对下降 `0.50, 0.20`，连续 3 点达标 |
| **前瞻起点 $\tau_{\rm start}$ 与视野 $H$** | **$\tau \ge 1{,}000$**，主视野 **$H = 2{,}000$**（分叉同步评 **$H\in\{1\text{k},2\text{k},4\text{k}\}$**） | **$\tau \ge 1{,}000$**，主视野 **$H = 5{,}000$**（`0.1*T`） |
| **Baseline 1/3/3b 窗口** | 严格取 `is_canonical_grid == 1` 上最近 $m=3$ 点（`tau-1000, tau-500, tau`） | 严格取 `is_canonical_grid == 1` 上最近 $m=3$ 点 |
| **Task 1b 分叉检查点** | **4 点**：$\tau_{\rm fork}\in\{1\text{k}, 2\text{k}, 4\text{k}, 8\text{k}\}$（每条跑 4k 步覆盖 $H=1\text{k}/2\text{k}/4\text{k}$） | **3 点**：$\tau_{\rm fork}\in\{2\text{k}, 10\text{k}, 20\text{k}\}$（`M5a` & `M5b` 各跑 5k 步） |
| **Exp 4 $\tau_{\rm gen}$ 与 $\tau_{\rm mem}$** | $\tau_{\rm gen}$: $R_*(\tau)/R_*(0)\le 0.15$（3 标准点）；$\tau_{\rm mem}$: 超额 $\ge +2\%$ + 两样本 $p<10^{-3}$ + 欠拟合守卫 | $\tau_{\rm gen}$: $L_{\rm val}^{(w_{\rm eval})}(\tau)/L_{\rm val}^{(w_{\rm eval})}(0)\le 0.25$；同 $\tau_{\rm mem}$ 规则 |
| **离线 Heun PF-ODE 采样器** | 30 步（59 NFEs），$\sigma: 80\to 10^{-2}$，$M=5{,}000$ | 35 步（69 NFEs），$\sigma: 160\to 0.004$，`gen_bs=256`，$M=5{,}000$ + 离线 SDE 对比 |
| **不重叠 Seed 注册表** | Pilot: `0` · Confirm: **`101–105`**（5 配对 seed，独立数据集） | Confirm: **`101–103`**（3 配对 seed，`val_cal=5k`，锁定 `test=10k`） |

### 6.3 表 3：分实验受控变量与工作量总表

| 实验模块 | 自变量（变化因子） | 严格固定控制项 | 精确规模（Pilot / Confirm） | 主指标与证伪检验 |
| :--- | :--- | :--- | :--- | :--- |
| **Exp 1A/1B/1C** | 1A: `M1/M2a (GD)`；1B: `M1–M4 (Adam 1e-3)`；1C: `M3 SGD vs Adam` | $N=5\text{k}, B=64, T=30\text{k}$, `q_0`, `EDM`, 双分辨率网格 | **已完成**：26 Pilot + **60 Confirm**（12 条件 × 5 seed） | ODE 误差 `<4e-4`、$\tau_i(0.5/0.2)$、$E_{\rm nl}$、峰度 RMSE |
| **Exp 2** | 检查点 $\tau$（`train` vs `val_probe`, JVP vs 1-step）；`M1` 固定张成基变换 $A$ | 固定张成（$D_{\beta^*}$ 不变）；17 点 FP32 急切探针 | 2 个基变换 `M1` + 全量在线探针审计 + `A+4`（360 点已完成） | $I^{\rm val}_{v,b\leftarrow a}$ 偏移与 **C1** 相变曲线 |
| **Exp 3 + Task 1b** | **3 分布**（`Gauss`, `NonGauss`, `GMM`）× `{EDM, Min-SNR-5, q_low, qw-ctrl}` & `{M3,M4}×{EDM,MinSNR}` | `Adam 1e-3, B=64, N=5k`, $\mathbb{E}_q[w_F]=1$, 4 分叉点 | 12 Pilot + **60 Confirm**；36 Pilot + **180 多视野分叉**（$H\in\{1,2,4\}\text{k}$） | 模态迁移矩阵 + Task 1b RMSE vs. **Baseline 3b** |
| **Exp 4** | `NonGauss` 密集 **`6×4`** 相图 $N\in\{128..\infty\}\times W\in\{64..512\}$ + `Gauss` 6 点 $N$ 切片 | `M3`, `Adam 1e-3, B=64, EDM`, Heun-30, per-$N$ `val_cal` 校准 | 29 新 Pilot + **60 Confirm**（12 核心相变格 × 5 seed） | 二维 $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ 相图、Task 2 AUROC、多尺度 MMD |
| **CIFAR-10 `Tier B3+`** | `{M5a,M5b}×{EDM,MinSNR,q_low}`（18）+ 双架构 $N\in\{1,10,40\}\text{k}$（12）+ `qw`/容量（6）+ 18 分叉 | `Adam 2e-4, B=128, T=50k`, 关翻转, 2D 傅里叶环, Heun-35/SDE | **36 full runs + 18 forks**（单卡 RTX 5090 ~14.6 h / 双卡 ~7.3 h，峰值 `3.69 GB`） | Task 1a/1b RMSE、Task 2 AUROC、KID、Coverage、Affinity、$d_1/d_2$、ODE vs SDE |
