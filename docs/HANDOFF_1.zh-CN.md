# 第一棒交接文档（`HANDOFF_1.zh-CN.md`：Member A → Member B — Rev. 4+ 加码完成版）

> 🌐 **语言切换 / Language**: [English](HANDOFF_1.md) | **简体中文**  
> **Shift A 已全部完成（`Days 1–3`，2026 年 12 月 6–8 日）**：Rev. 4+ 问题/条件/设置重构、单卡优先策略、论文版 CIFAR-10 扩散骨干实机测速（`M5a` 11.61M UNet vs. `M5b` 25.04M `DiT-S/4`，`-7.1%` 算力对齐，`Tier B3+` 36 runs 锁定）、26-run 无混杂 Exp 1 Pilot（双分辨率早期日志 + 轴 1A/1B/1C + 400k 双分辨率精确 ODE）、**60-run Exp 1 多 seed Confirmation（12 条件 × 5 seed `101–105`，`test` 严格锁定）**、**4 套 3-seed 附录深度压测（`A+1`–`A+4`）**、3 张矢量 PDF、7/7 单元测试与 GPU 端到端冒烟测试全部通过并已推送至 `origin/master`。

---

## 基本元数据
- **交出人**：刘亚东（Yadong Liu，Member A / Shift A）
- **接收人**：Member B（请在 [`docs/PROJECT_PLAN.md`](PROJECT_PLAN.md) §1.2 与 [`docs/DECISION_LOG.md`](DECISION_LOG.md) §4 确认钱思伊 / 王文哲分工）
- **交接日期**：`2026-12-09`
- **Git 分支与代码状态**：`master`（已推送至 `git@github.com:Soceremite/data8014-proj.git`，工作区 `clean`）
- **Conda 环境**：`diffdyn`（`/lyd/miniconda/envs/diffdyn`，Python `3.11.18`，PyTorch `2.8.0+cu128`，torchvision `0.23.0+cu128`，`torch-fidelity 0.3.0`）
- **硬件要求**：**单张 `≥ 6 GB` 显存 CUDA GPU 即可完整运行**（实测峰值显存：64D `0.03 GB`、`M5a` UNet `2.28 GB`、`M5b` `DiT-S/4` `3.69 GB`；默认 `--gpus 0`，多卡仅作可选加速）
- **团队共享大文件目录（`$DIFF_SHARED_DIR`）**：`/afs2/202612/260010204/data8014-proj`（全员可访问的 AFS2 共享目录；已完整镜像 `data/cifar10`、`torch_cache/hub/checkpoints` InceptionV3 权重与 Shift A `results/{pilot_exp1,confirm_exp1}`，全部赋予 `a+rX` 可读权限且 `results/` 与 `ckpts/` 可写）
- **离线 Inception 权重缓存（`$TORCH_HOME`）**：`/afs2/202612/260010204/data8014-proj/torch_cache`（含 `inception_v3_google-0cc3c7bd.pth` 与 `weights-inception-2015-12-05-6726825d.pth`，已验证 100% 离线加载）
- **锁定 `test` 集完整性**：`[x] 已核验` — 全部 26 Pilot、60 Confirmation 与 100+ 扩展实验**零次触碰 `test` 集**（保留至 Day 7 / 12 月 12 日一次性解锁）。

---

## 1. 已完成交付清单与文件路径

| 模块 | 状态 | Seed | 配置 / 脚本路径 | Git 跟踪摘要路径（`results/` 共 `4.79 MB < 5 MB`） | 共享目录大文件路径（`$DIFF_SHARED_DIR/...`，git-ignore） |
| :--- | :---: | :---: | :--- | :--- | :--- |
| Rev. 4+ 问题、条件（**C1–C5**）与总设置矩阵 | `[x] 完成` | — | `docs/EXPERIMENTAL_SPEC{.md,.zh-CN.md}`、`docs/DECISION_LOG.md`、`paper/main.tex` | 零 `TBD`、代码实测参数量与受控变量总表 | — |
| Conda `diffdyn` 与离线缓存 | `[x] 完成` | — | `requirements.txt` | — | `$DIFF_SHARED_DIR/data/cifar10`（软链接 `data/cifar10`）+ `TORCH_HOME=$DIFF_SHARED_DIR/torch_cache`（torchvision 与 `torch-fidelity` InceptionV3 权重） |
| 论文版 CIFAR-10 实机测速与 `Tier B3+` 锁定 | `[x] 完成` | — | `scripts/check_env_5090.py --benchmark --gen-bs 256 --dual-gpu` | `docs/DECISION_LOG.md` §2（`M5a` 11.61M `59.0 steps/s` vs `M5b` 25.04M `47.6 steps/s`，**`-7.1%` FLOPs**，峰值 `3.69 GB`） | — |
| 单元测试（`tests/test_core.py`） | `[x] 7/7 通过` | — | `tests/test_core.py`、`pytest.ini` | 含 Rev. 4 `step=0` Adam 尺度一致性校验（`< 1e-6`，`19.7s`，0 警告） | — |
| GPU 端到端冒烟测试 | `[x] 通过` | `0` | `scripts/smoke_test.py`、`configs/smoke_test.yaml` | `M3` CLI + `--resume` + `M1` GD + `M4` + Heun ODE/SDE（单卡 `cuda:0`） | — |
| Exp 1 Pilot 套件（26 runs：轴 1A/1B/1C，双分辨率） | `[x] 完成` | `0` | `configs/pilot_exp1_*.yaml`（26 份）、`scripts/run_shift_a_suite.py` | `results/shift_a_exp1_pilot_summary.{csv,parquet}`、`results/figs_shift_a/fig_shift_a_{exp1_modes,exp2_audit}.pdf` | `$DIFF_SHARED_DIR/results/pilot_exp1/pilot_exp1_*/{ckpts,probes,mode_curves.npz}`（`600 MB`） |
| 精确 1/(2d) ODE / 离散 GD 基线（400k，双分辨率） | `[x] 完成` | `0` | `src/analysis/exp1_analysis.py` | `results/exp1_exact_ode_baselines.json`（7 个 `M1`/`M2a` 模型 `gd_vs_ode = 1.44e-4..3.82e-4`） | — |
| **Exp 1 多 Seed Confirmation（60 runs = 12 条件 × 5 seed，`test` 锁定）** | `[x] 完成` | `101–105` | `scripts/run_shift_a_suite.py --stage confirm_exp1` | `results/shift_a_exp1_confirm_val_summary.{csv,parquet}`（仅用 `val_target`/`val_cal`；60/60 `all_finite=True`） | `$DIFF_SHARED_DIR/results/confirm_exp1/exp1_*_seed10{1..5}/`（`1.7 GB`） |
| **扩展 `A+1`**（3-seed Lazy-to-Rich NTK 漂移 — **C2**，33 runs） | `[x] 完成` | `0, 101, 102` | `src/extensions/ext_a.py --module a1` | `results/ext_A/a1_lazy_rich/a1_{summary,summary_per_seed,ntk_trajectory}.csv` | — |
| **扩展 `A+2`**（3-seed 优化器谱重塑 — **C3**，30 runs） | `[x] 完成` | `0, 101, 102` | `src/extensions/ext_a.py --module a2` | `results/ext_A/a2_optimizer_spectrum/a2_{summary,summary_per_seed,curves}.csv` | — |
| **扩展 `A+3`**（3-seed 跨维度 `d∈{32,64,128}`，36 runs） | `[x] 完成` | `0, 101, 102` | `src/extensions/ext_a.py --module a3` | `results/ext_A/a3_dim_scaling/a3_{summary,summary_per_seed}.csv` | — |
| **扩展 `A+4`**（3-seed **C1** 曲率信噪比相变，360 探针点） | `[x] 完成` | `0, 101, 102` | `src/extensions/ext_a.py --module a4` | `results/ext_A/a4_c1_curvature_snr/a4_{summary,c1_sweep_per_seed}.csv`、4 联图 `results/figs_shift_a/fig_shift_a_extensions.pdf` | — |

- **数据切分校验和**：[`results/split_manifest.json`](../results/split_manifest.json)（SHA-256：`70c126aea381b0ddf05c09799a4e6375dcffcd6cf90dee851f311824f427b5e4`）。

---

## 2. 第二棒接手 2 分钟单卡自检命令

```bash
export DIFF_SHARED_DIR=/afs2/202612/260010204/data8014-proj
export TORCH_HOME=$DIFF_SHARED_DIR/torch_cache
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
ln -sfn "$DIFF_SHARED_DIR/data" data
conda activate diffdyn
python scripts/smoke_test.py --device cuda:0
```
- **预期输出**：`7 passed`（0 警告）后输出 `[smoke_test] ALL CHECKS PASSED`（约 2 分钟，单卡即可）。

---

## 3. 核心科学发现（60-Run 确认 + 4 套 3-Seed 压测实证）

1. **无混杂谱偏置 vs. EDM×LayerNorm 早期谱倒置 vs. `M4` 去耦加速（串联 Exp 1–3 与 C3）**：
   - **轴 1A（`M1` Full-GD 精确 ODE）**：5/5 seed 呈现严格 **7.0×** 经典谱偏置（`tau50`: `band_1_4 = 10.0 ± 0.0` vs. `band_33_64 = 70.0 ± 0.0`；`Gauss R* = 0.00046 ± 0.00001` vs. `NonGauss R* = 0.01279 ± 0.00023`，**27.8×** 风险差）。
   - **轴 1B（同优化器 `Adam lr=1e-3, B=64` 下的 `M1–M4` 梯队）**：
     - `M1-Adam`（`10.0 / 52.0`，**5.2×**）与 `M2a-Adam`（`10.0 / 60.0`，**6.0×**，5/5 seed 峰度 RMSE 降至 `1.227 ± 0.011`）保持正向谱偏置，但恒定 LR 小批量噪声底显著高于神经模型（`R* = 0.0183 / 0.0302`）。
     - 共享主干 **`M3`** 将 `NonGauss` 非线性风险降 **1.69×**（`0.00386 → 0.00228`）、`GMM-Cross` 降 **5.0×**（`0.0338 → 0.00671`），但 EDM $c_{\rm skip}$（$\lambda_1=27.08\gg 1$）× LayerNorm 与跨噪声负迁移导致 `band_1_4` 滞后于 `band_33_64`（`86.0 / 20.0` Gauss；`60.0 / 20.0` NonGauss；`SGD lr=0.05` 下为 `1850 / 450`）。
     - 3 塔去耦 **`M4`** 在 10/10 Confirmation run 上实现**严格 `0.0` 跨塔泄漏**，并将 `band_1_4` 的 $\tau_{0.5}$ **加速 2.87×（Gauss `86→30`, 5/5 配对全胜）与 2.50×（NonGauss `60→24`, 4 胜 1 平）**，同时取得最低非高斯非线性风险（`0.00218 ± 0.00016`）。
2. **条件 `C1` 曲率信噪比相变（`A+4`，360 探针点）**：
   - 在 $\kappa_{\rm rms} = \|\Delta L_{\rm emp} - \Delta L_{\rm JVP}\|_F / \|\Delta L_{\rm JVP}\|_F \approx 1$ 处出现锐利相变：
     - **线性区（$\kappa_{\rm rms} < 0.3$，`n=94`）**：`corr = +0.996`，符号一致率 **`95.5%`**；
     - **过渡区（$0.3 \le \kappa_{\rm rms} < 1.0$，`n=75`）**：`corr = +0.932`，符号一致率 **`86.1%`**；
     - **曲率噪声底（$\kappa_{\rm rms} \ge 1.0$，`n=131`）**：`corr = -0.579`，符号一致率 **`58.0%`**。
   - 81–86% 的曲率差项为正（验证正定二阶项 $\frac{1}{2}\Delta\theta^\top H\Delta\theta > 0$）；`B_probe` 放大 8×（`128→1024`）仅小幅改变 $\kappa$（`1.48→1.31`），说明主导因素是恒定步长噪声底处的步长 × Hessian 曲率。
   - **给第二棒的直接建议**：在 `prospective_eval.py` 中务必在 Pilot `seed 0` 上同时评估曲率无关的 `v_hat_val_jvp` 与有限步 `v_hat_val_emp`，再锁定 Confirmation 主预测速度。
3. **条件 `C2` Lazy-to-Rich NTK 漂移（`A+1`，3-seed，33 runs）**：$\alpha \in [0.10, 4.00]$ 驱动 Mode-1 NTK 漂移从 `186.3 → 0.61` 单调下降，4 阶累积量非线性风险变化 **7.7×**（`0.0032 → 0.0247`）；宽度 $W \in [64, 1024]$ 验证 $O(1/\sqrt{W})$ 衰减（`5.72 → 0.89`）。
4. **条件 `C3` 优化器谱重塑（`A+2`，3-seed，30 runs）**：10-step 细网格确认 `M1` 正向谱展宽 `5.0–7.3×`，而 `M3` 在所有优化器下早期均呈 EDM×LayerNorm 谱倒置（`0.12–0.39`），`Adam` 将 `R*` 压低 **3.7×**（`0.0211 → 0.0058`）并将 `band_1_4` 加速约 **16×**。
5. **跨维度缩放定律（`A+3`，`d∈{32,64,128}`，3-seed，36 runs）**：`M1-GD` 谱展宽随维度增长（`10/30 → 10/67 → 20/133`）；`NonGauss` 上 `M3` 的 `top-4` 峰度 RMSE 随维度升高单调优化 **4.15×**（`0.624 → 0.357 → 0.150`），尾半部始终保持高斯化（`1.32–1.42`）。

---

## 4. 第二棒（Member B）待办清单（严格按 Rev. 4+ 总设置表）

所有超参、网格、运行数与判定标准均已无歧义锁定于 [`docs/EXPERIMENTAL_SPEC.zh-CN.md`](EXPERIMENTAL_SPEC.zh-CN.md) §6 与 [`docs/DECISION_LOG.md`](DECISION_LOG.md) §3：
- [ ] **确认 Member B / C 人员映射**并更新 `docs/PROJECT_PLAN.md` §1.2 与 `docs/DECISION_LOG.md` §4。
- [ ] **Exp 2 固定张成对照**：在 `M1`（`Gauss-Spec`、`NonGauss-4thPair`）上调用 `NoiseRBFBasis.transform_basis(M)` 完成 $L^2(q)$ 单位范数非正交基变换对照。
- [ ] **Exp 3 Tier A（3 分布）+ 多视野 Task 1b 分叉**：在 `Gauss-Spec`、`NonGauss-4thPair`、`GMM-Cross` 上完成 `{EDM, Min-SNR-5, q_low, qw-control}` 及 `2×2 {M3, M4} × {EDM, Min-SNR-5}`（`12` Pilot / `60` Confirm）；从 $\tau_{\rm fork}\in\{1\text{k},2\text{k},4\text{k},8\text{k}\}$ 分叉跑 **4,000 步**（同步评估 $H\in\{1\text{k},2\text{k},4\text{k}\}$；`36` Pilot / `180` Confirm）。
- [ ] **Exp 4 密集 `6×4` 二维相图**：实现离线 per-`(dist, N, seed)` `val_cal` 复制检测（单侧两样本检验 $p<10^{-3}$ + 植入复制召回门控 + 欠拟合守卫），跑 `NonGauss-4thPair` 的 $N\in\{128,256,512,1\text{k},5\text{k},\infty\}\times W\in\{64,128,256,512\}$（24 格 Pilot + `Gauss` 6 点切片；`12` 核心边界格 × 5 seed = `60` Confirm runs）。
- [ ] **CIFAR-10 论文版 `Tier B3+`（36 full runs + 18 forks + 离线 ODE vs. SDE）**：复用 `scripts/check_env_5090.py` 已验架构实现 `M5a` UNet（`base_ch=96, 11.61M`）与 `M5b` `DiT-S/4`（`dim=384, d=12, h=6, 25.04M`），采用零泄露 2D 径向傅里叶环（$N_{\max}=40\text{k}$）、关闭水平翻转、离线 Heun-35 + NFE 匹配 EDM SDE 解耦（**C5**）+ InceptionV3 KID/Coverage/Affinity + 像素/特征 $d_1/d_2$（单卡 `cuda:0` 即可跑通；注：容器未装 `tmux`，后台长跑建议 `nohup ... > run.log 2>&1 &`）。
- [ ] **最小 `src/analysis/prospective_eval.py`**：Baselines 1/3/3b 严格过滤 `is_canonical_grid == 1`（500 步标准子网格）且起点 $\tau \ge 1{,}000$；在 Pilot `seed 0` 上审计 `v_hat_val_jvp` 与 `v_hat_val_emp` 并在 `DECISION_LOG.md` §3 锁定主方案。
