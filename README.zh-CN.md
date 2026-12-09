# 扩散模型训练动力学的核心支配机制研究（DATA 8014）

> 🌐 **语言切换 / Language**: [English](README.md) | **简体中文**  
> **课程项目**：DATA 8014（2026 秋季，SLAI）— *What Governs the Training Dynamics of Diffusion Models?*（**Rev. 4+ 统一问题、显式条件与总设置矩阵版**）  
> **团队成员**：刘亚东（Yadong Liu）· 钱思伊（Siyi Qian）· 王文哲（Wenzhe Wang）  
> **确定赛程**：**10 天三人接力（`12 月 6 日 – 12 月 15 日`，`12 月 16 日 = 最终报告提交与汇报`）**（`3 + 3 + 3 + 1` 结构，交接合并至前两棒末晚）  
> **硬件要求**：**单张 `≥ 6 GB` 显存的 CUDA GPU 即可完整跑通全部核心与图像实验**（实测峰值显存：64D 合成 `0.03 GB`、论文版 `M5a` UNet `2.28 GB`、论文版 `M5b` `DiT-S/4` `3.69 GB`；零 DDP 依赖；多卡仅作可选 `--gpus` 并行加速）

---

## 0. 当前接力状态与 Shift A → Shift B 交接入口

> **Shift A（第一棒：刘亚东）— 已全部完成并验证通过（`master`）** → **待 Shift B（第二棒：请在 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2 确认钱思伊 / 王文哲分工）接手**

- **交接必读文档（中英双语齐备）**：
  1. **第一棒交接文档**：[简体中文版 `docs/HANDOFF_1.zh-CN.md`](docs/HANDOFF_1.zh-CN.md) | [English `docs/HANDOFF_1.md`](docs/HANDOFF_1.md)（全部产出路径、核心发现、共享存储与第二棒清单）
  2. **实验与数学总规范（单一真相源，零 `TBD`）**：[简体中文版 `docs/EXPERIMENTAL_SPEC.zh-CN.md`](docs/EXPERIMENTAL_SPEC.zh-CN.md) | [English `docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md)（§0 中心问题、§1 显式条件 **C1–C5**、§6 总实验设置矩阵）
  3. **决策与实机测速日志**：[`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) · **10 天执行计划**：[`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)
- **第一棒（Shift A）已完成并验证的核心交付**：
  - **Rev. 4+ 规范收口与论文脚手架**：聚焦 1 个可证伪中心问题（RQ1–RQ3）与 5 条显式成立/失效条件（**C1–C5**），补全无 `TBD` 总设置矩阵，同步更新 `paper/main.tex`（§1、§3、§4 受控变量总表、§6）。
  - **论文版 CIFAR-10 扩散骨干实机测速（`Tier B3+` 锁定）**：`M5a` 标准 UNet（`base_ch=96`, **11.61M**, `1,510M MACs/img`, `59.0 steps/s`, 峰值 `2.28 GB`）vs. 标准 `M5b` `DiT-S/4`（`dim=384, d=12, h=6`, **25.04M**, `1,403M MACs/img`, **`-7.1% ≤ ±15%` 算力对齐**, `47.6 steps/s`, 峰值 `3.69 GB`）。
  - **核心修复 + 26-Run Exp 1 Pilot + 60-Run Exp 1 Confirmation（`12` 条件 × `5` seed `101–105`，`test` 严格 100% 锁定）**：落地双分辨率早期日志（`0..200 @ 10, 250..2000 @ 50, 2500..30000 @ 500` + `is_canonical_grid=1`）、修复 `step=0` Adam 探针尺度一致性、400k 双分辨率精确 ODE 误差 `< 4e-4`；5-seed 确认 `M1-GD` 严格 **7.0×** 谱偏置、3 塔去耦 `M4` 跨塔泄漏严格 **`0.0`**（10/10）并将 `band_1_4` 加速 **2.50–2.87×**。
  - **四套 3-Seed 附录深度压测（`A+1..4`）与 3 张矢量图**：`A+1` NTK 漂移（33 runs，**7.7×** 4 阶风险差）、`A+2` 优化器谱重塑（30 runs）、`A+3` 跨维度 `d∈{32,64,128}`（36 runs，`top-4` 峰度 RMSE 优化 **4.15×**）、`A+4` **C1** 曲率信噪比相变（360 探针点：$\kappa<0.3$ 时 `corr=+0.996` → $\kappa\ge 1$ 塌缩至 `-0.579`），归档于 `results/ext_A/` 与 `results/figs_shift_a/`。
- **第二棒接手前 2 分钟单卡自检命令**：
  ```bash
  export DIFF_SHARED_DIR=/path/to/shared_diffdyn   # 实验室服务器精确路径见 docs/HANDOFF_1.zh-CN.md
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
  conda activate diffdyn
  python scripts/smoke_test.py --device cuda:0     # 7/7 单元测试 + GPU 端到端全流程（约 2 分钟）
  ```
- **第二棒（Shift B）核心任务入口（详见 [`docs/HANDOFF_1.zh-CN.md`](docs/HANDOFF_1.zh-CN.md) §4）**：
  1. **Exp 2 固定张成对照**：在 `M1` 上运行 $L^2(q)$ 单位范数非正交噪声基变换对照。
  2. **Exp 3 Tier A（3 分布）+ 多视野 Task 1b 分叉**：在 `Gauss-Spec`、`NonGauss-4thPair`、`GMM-Cross` 上完成全套干预（`12` Pilot / `60` Confirm）及 4k 步多视野分叉（同步评测 $H\in\{1\text{k},2\text{k},4\text{k}\}$，`36` Pilot / `180` Confirm）。
  3. **Exp 4 密集 `6×4` 二维相图**：离线 per-`(dist, N, seed)` `val_cal` 复制检测校准 + 单侧两样本检验 + 欠拟合守卫，覆盖 $N\in\{128..\infty\}\times W\in\{64..512\}$（`60` Confirm runs）。
  4. **CIFAR-10 论文版 `Tier B3+`（36 full runs + 18 forks + 离线 NFE 匹配 ODE vs. SDE 解耦）** 与最小 `src/analysis/prospective_eval.py`（Baselines 1/3/3b 严格筛选 `is_canonical_grid == 1` 且评估起点 $\tau \ge 1{,}000$；在 Pilot `seed 0` 上审计 `v_hat_val_jvp` 与 `v_hat_val_emp`）。
  5. **零泄露铁律**：`test` 集在 **Day 7（12 月 12 日）** 前严禁接触（校验和见 `results/split_manifest.json`，SHA-256 `70c126ae...`）。

---

## 1. 形式化问题定义、显式成立条件与实验分级

### 中心可证伪问题
> *在连续时间 EDM 预条件去噪器 $D_{\theta(\tau)}(x_\sigma,\sigma)$（64D 合成 $\sigma\in[10^{-2}, 80]$；CIFAR-10 $\sigma\in[0.004, 160]$，$\sigma_{\rm data}=1$）的**优化训练轴 $\tau$**上，**模态分辨的验证集跨噪声耦合算子 $I^{\rm val}_{v,b\leftarrow a}(\tau)$** 在多大程度上能够解释并前瞻预测（i）统计模态习得顺序、（ii）训练设计干预 $(q, w, \text{架构})$ 下的模态响应，以及（iii）有限样本总体风险恶化拐点 $\tau_{\rm over}$；又有哪些精确动力学条件决定了它的有效域与失效边界？*

我们将其拆解为 **3 个可操作子问题**，并在 **5 条显式数学条件（`C1–C5`）** 下开展检验（完整形式化定义见 [`docs/EXPERIMENTAL_SPEC.zh-CN.md`](docs/EXPERIMENTAL_SPEC.zh-CN.md) §0–§1）：

1. **RQ1 — 模态习得与干预机制（Exp 1–3）**：在匹配优化器几何（**轴 1A** `Full-GD` 精确 ODE 理论 vs. **轴 1B** 统一 `Adam lr=1e-3, B=64` 下的 `M1–M4` 表征梯队 vs. **轴 1C** `SGD` 与 `Adam` 桥接）及匹配 $F$-空间有效步长（$\mathbb{E}_q[w_F]=1$）下，数据协方差谱、四阶累积量与跨噪声参数共享如何共同决定模态习得时间 $\tau_i(\rho)$ 及干预增益/负迁移？
2. **RQ2 — 前瞻预测力与失效边界（Task 1a / 1b / 2）**：从 $\tau \ge \tau_{\rm start}=1{,}000$ 起，使用预注册对数指数预测器（64D $H=2{,}000$ / CIFAR-10 $H=5{,}000$，严格用 `val_probe` 预测锁定 `test`/总体目标，跨 5 个合成 seed `101–105` 与 3 个 CIFAR-10 seed `101–103`），何时 $I^{\rm val}_{v,b\leftarrow a}$ 显著优于 **Baselines 1, 2, 3 与 3b（对角 $qw$ 缩放局部斜率）**，又在何处受曲率噪声底（**C1**）、Rich 特征漂移（**C2**）与优化器预条件（**C3**）制约？
3. **RQ3 — 去噪器过拟合 vs. 逆向采样记忆解耦（Exp 4 & CIFAR-10）**：跨嵌套规模 $(N, W)$，训练期去噪器过拟合（$\tau_{\rm over}$，定义于 $w_{\rm train}$ 匹配的 $L_{\rm val}$ 并由 $\langle\nabla L_{\rm val}^{(w_{\rm train})}, \overline{\Delta\theta}\rangle > 0$ 交叉验证）与校准后的生成复制率拐点（$\tau_{\rm mem}$）及离线 Heun-ODE 分布质量（多尺度 RBF-MMD / KID / Coverage / 等池 Affinity）何时一致、何时被逆向采样解耦（**C5**）？

**主次实验分级（严守 ≤ 9.0 页 ICLR 正文聚焦度）**：
- **合成核心主轴**：协方差完全一致的对比组 `Gauss-Spec`（$\alpha=1.5$）vs. `NonGauss-4thPair`（$\kappa_4=-1.3122$）。
- **合成结构对照**：平坦谱 `Gauss-Spec`（$\alpha=0.5$）、低秩子空间 `Gauss-LowRank`（$r\in\{8,16\}$）、跨坐标非线性 `GMM-Cross`（$K=8$）。
- **真实图像核心（锁定论文版 `Tier B3+`）**：36 full runs + 18 短期分叉 + 离线 NFE 匹配 ODE vs. SDE（`M5a` 11.61M UNet vs. `M5b` 25.04M `DiT-S/4`，`-7.1%` 算力对齐，$N\in\{1\text{k},5\text{k},10\text{k},40\text{k}\}$，关闭水平翻转，采用零泄露 2D 径向傅里叶环模态；单卡 RTX 5090 ~14.6 h / 双卡 ~7.3 h）。
- **唯一总设置表**：所有超参、网格与运行数见 [`docs/EXPERIMENTAL_SPEC.zh-CN.md`](docs/EXPERIMENTAL_SPEC.zh-CN.md) §6 与 [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §3。

---

## 2. 环境配置与单卡优先运行规范

```bash
conda create -n diffdyn python=3.11 -y
conda activate diffdyn
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 1. 基础 GPU / BF16 / 磁盘检查与实机基准测速
python scripts/check_env_5090.py --benchmark

# 2. 单卡 2 分钟全量自检（7/7 单元测试 + GPU 端到端）
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU python scripts/smoke_test.py --device cuda:0
```

- **灵活硬件策略**：全部模型（含 25M `DiT-S/4` 的 FP32 10-JVP 探针）单卡峰值显存 `< 4 GB`，默认 `cuda:0` 单卡即可跑通；若有多卡，可通过 `CUDA_VISIBLE_DEVICES=0,1` 或 `--gpus 0,1` 做进程级加速（无需 DDP）。
- **在线训练与离线采样隔离**：训练循环内只保留标量日志与必须读取实时 Adam 状态的 FP32 在线 Exp 2 探针；Heun PF-ODE / SDE 采样、InceptionV3 KID、Coverage/Affinity 与 $d_1/d_2$ 复制检测全部通过 `scripts/eval_offline.py` 离线执行。
- **跨棒共享存储（`$DIFF_SHARED_DIR`）**：大型 `.pt` 权重、原始 `probes/`、`mode_curves.npz` 与 `data/` 均 git-ignore 并存放在共享目录中；Git 仓库只提交代码、YAML 配置与 `< 5 MB` 摘要表/矢量 PDF。

---

## 3. 10 天三人接力总表（`12 月 6 日 – 12 月 15 日`，`12 月 16 日提交汇报`）

| 阶段与日期 | 负责 | 核心主线（Tier A 全解析合成 + 论文版 Tier B3+ CIFAR-10） | 附录深度压测（严格放 Appendix） | 验收 / 交接状态 |
| :--- | :---: | :--- | :--- | :--- |
| **Days 1–3**<br>（12.6–12.8） | **Member A**<br>（刘亚东） | Rev. 4+ 规范/C1–C5/总设置表、论文版 `M5a`/`M5b` 测速、4 分布精确 $m^*$ 与零泄露切分、400k 双分辨率 ODE、`M1–M4`、双分辨率训练器、Heun ODE/SDE、**26 Pilot + 60 Confirm Exp 1**、FP32 在线 Exp 2 探针 | **A+1..4**（3-seed）：NTK 漂移（C2）、优化器谱重塑（C3）、跨维度 `d∈{32,64,128}`、**C1** 曲率相变 | **[x] 全部完成并已提交（`7/7` 单测 + `smoke_test` + `HANDOFF_1`）** |
| **Days 4–6**<br>（12.9–12.11） | **Member B**<br>（待确认） | **Exp 2**（`M1` $L^2(q)$ 固定张成对照）、**Exp 3**（3 分布 × 干预 + 180 多视野 $H\in\{1\text{k},2\text{k},4\text{k}\}$ 分叉）、**Exp 4**（密集 `6×4` 二维相图 + per-$N$ `val_cal` 复制校准）、**CIFAR-10 论文版 `Tier B3+`**（36 runs + 18 forks + 离线 ODE/SDE）、最小 `prospective_eval.py` 与 Pilot 锁定 | **B+1**：`Tier B3+` 扩展缩放全表<br>**B+2**：固定 checkpoint ODE vs. SDE 解耦（C5） | Pilot 锁定写入 `DECISION_LOG.md` + `HANDOFF_2.md`（12.11 晚） |
| **Days 7–9**<br>（12.12–12.14） | **Member C**<br>（待确认） | 汇总 5-seed 合成 + 3-seed CIFAR-10、**12 月 12 日一次性解锁 `test` 集**、全量前瞻预测评估（Task 1a/1b/2 vs. Baselines 1/2/3/3b，逐 seed 报告）、4 张紧凑正文矢量图 + 附录图表、编译 ICLR 2027 报告 **`paper/main.tex`（正文严守 ≤ 9.0 页）**、仓库清理与汇报 PPT | **C+1**：机制引导在线噪声调度器<br>**C+2**：离线早停 $\hat\tau_{\rm stop}$ 与 2D 相图分析 | 干净 `paper/main.pdf`（≤ 9 页）+ 可复现仓库 |
| **Day 10**<br>（12.15 → 12.16） | **全员 A+B+C** | 全员交叉审计公式/符号/表格、汇总 **Member Contributions (§7)** 与 **Use of AI Tools (§8)**、45–60 分钟 Q&A 彩排 → **12 月 16 日最终提交与汇报** | 全部已完成扩展严格归入 **Appendix** | **SLAI 12 月 16 日正式提交** |

---

## 4. 仓库结构与文档索引

```text
.
├── README.md / README.zh-CN.md      # 项目主页与接力交接入口（英 / 中）
├── requirements.txt                 # 锁定依赖（PyTorch 2.8.0+cu128 + torch-fidelity）
├── docs/
│   ├── README.md                    # 文档总索引（英 / 中）
│   ├── EXPERIMENTAL_SPEC.md / .zh-CN.md  # Rev. 4+ 单一真相源：RQ1-RQ3、C1-C5 与总设置矩阵
│   ├── HANDOFF_1.md / .zh-CN.md     # Shift A -> Shift B 完整交接文档（英 / 中）
│   ├── DECISION_LOG.md              # 锁定决策（D-001~D-009）、实机测速、确认参数与 AI 工具日志
│   ├── PROJECT_PLAN.md              # 10 天接力执行计划（Rev. 4+）
│   └── LITERATURE_MAP.md            # 2021-2026 顶会文献映射与差异化定位
├── paper/                           # ICLR 2027 最终报告工作区（main.tex 严守 <= 9.0 页正文）
├── proposal/                        # 11 月 8 日已提交开题报告（历史归档，保持不动）
├── configs/                         # 26 份 Rev. 4 Exp 1 Pilot 配置 + smoke_test.yaml
├── scripts/                         # check_env_5090.py, run_exp.py, eval_offline.py, run_shift_a_suite.py, smoke_test.py
├── src/                             # 核心实现（data, models, theory, engine, probes, analysis）+ 隔离 extensions/
├── tests/                           # 7 项核心数学与工程单元测试（pytest 7/7 全绿）
└── results/                         # 摘要 CSV/Parquet/JSON 与矢量 PDF（< 5 MB；权重/探针已 git-ignore）
```
