# 分角色执行手册与接力操作指南（`SHIFT_GUIDES.zh-CN.md`）

> 🌐 **语言切换 / Language**: [English](SHIFT_GUIDES.md) | **简体中文**  
> 本手册清晰规定 10 天三人接力（`12 月 6 日 – 12 月 15 日`，`12 月 16 日提交汇报`）中**每个人精确负责什么**以及**下一棒如何 5 步无痛接手**。所有超参数、网格与实验规模以 [`EXPERIMENTAL_SPEC.zh-CN.md`](EXPERIMENTAL_SPEC.zh-CN.md) §6 为唯一真相源。

---

## 1. 成员分工总表（`Member A` / `Member B` / `Member C` / 全员收尾）

| 棒次与日期 | 负责人 | 核心科研与工程职责 | 当前状态 | 交付门控 / 交接产物 |
| :--- | :---: | :--- | :---: | :--- |
| **Shift A（第一棒）**<br>`Days 1–3`（12.6–12.8） | **Member A**<br>（刘亚东） | Rev. 4+ 规范重构（`RQ1–RQ3`、`C1–C5`、零 `TBD` 总设置矩阵）、环境与缓存、论文版 `M5a`/`M5b` 实机测速、4 分布精确 $m^*$ 与零泄露切分、400k 双分辨率 ODE、`M1–M4`、双分辨率训练器与离线 Heun ODE/SDE、FP32 在线 Exp 2 探针（10-JVP + step-0 修复）、**26 Pilot + 60 Confirm Exp 1**、**4 套 3-seed 压测 `A+1..4`** | **`[x] 已完成`** | `7/7 pytest`、GPU `smoke_test`、`HANDOFF_1` 与 `RESULTS_SUMMARY` 已推送 `origin/master` |
| **Shift B（第二棒）**<br>`Days 4–6`（12.9–12.11） | **Member B**<br>（待确认：钱思伊 / 王文哲） | **Exp 2**（`M1` $L^2(q)$ 固定张成对照）、**Exp 3 Tier A**（3 分布 × 干预 + 36 Pilot / 180 Confirm 多视野 $H\in\{1\text{k},2\text{k},4\text{k}\}$ Task 1b 分叉）、**Exp 4**（离线 per-`(dist,N,seed)` `val_cal` 复制检测器 + `6×4` 二维相图）、**CIFAR-10 论文版 `Tier B3+`**（`M5a` UNet & `M5b` `DiT-S/4` 36 runs + 18 forks + 离线 ODE vs. SDE）、最小 `prospective_eval.py`（在 Pilot `seed 0` 上审计 JVP vs. 1-step 并锁定主速度） | **`[ ] 下一棒`** | `DECISION_LOG.md` §3 主预测速度锁定、Confirmation 任务启动、`HANDOFF_2.md`（12.11 晚） |
| **Shift C（第三棒）**<br>`Days 7–9`（12.12–12.14） | **Member C**<br>（待确认：钱思伊 / 王文哲） | 汇总全部 Confirmation 结果、**Day 7（12 月 12 日）一次性解锁 `test` 集**、完成 **Task 1a/1b & Task 2** 全量评估（逐 seed 对比 Baselines 1/2/3/3b）、绘制 4 张紧凑正文矢量 PDF + 附录图表、撰写并编译 **`paper/main.tex`（正文严守 ≤ 9.0 页 + 附录不限页）**、仓库清理与汇报 PPT 初稿 | **`[ ] 待开展`** | 干净 `paper/main.pdf`（≤ 9.0 页，零 `??`）、更新 `RESULTS_SUMMARY`、PPT 初稿 |
| **Finale（全员收口）**<br>`Day 10`（12.15）→ 12.16 | **全员（A + B + C）** | 全员交叉核对公式/符号/图表结论；汇总 **Member Contributions (§7)** 与 **Use of AI Tools (§8)**；45–60 分钟答辩 Q&A 彩排 | **`[ ] 待开展`** | **12 月 16 日 SLAI 最终报告、代码库提交与现场汇报** |

---

## 2. 第二棒（Member B）如何立刻无痛接手（5 步实操）

### 第 1 步 — 拉取最新代码并确认分工（5 分钟）
```bash
git pull origin master
```
在 [`docs/PROJECT_PLAN.md`](PROJECT_PLAN.md) §1.2 与 [`docs/DECISION_LOG.md`](DECISION_LOG.md) §4 中填好 `Member B` / `Member C` 姓名。

### 第 2 步 — 激活环境与共享权重/数据目录（2 分钟）
团队共享目录 `$DIFF_SHARED_DIR`（已完整镜像离线 CIFAR-10 `341 MB`、torchvision & `torch-fidelity` 双份 InceptionV3 权重 `196 MB`、26 Pilot 权重/探针 `600 MB` 与 60 Exp 1 Confirm `1.7 GB`）位于 `/afs2/202612/260010204/data8014-proj`（详见 [`docs/HANDOFF_1.zh-CN.md`](HANDOFF_1.zh-CN.md)）：
```bash
export DIFF_SHARED_DIR=/afs2/202612/260010204/data8014-proj
export TORCH_HOME=$DIFF_SHARED_DIR/torch_cache
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
ln -sfn "$DIFF_SHARED_DIR/data" data
conda activate diffdyn
```

### 第 3 步 — 运行 2 分钟单卡自检（单张 `≥ 6 GB` GPU 足够）
```bash
python scripts/smoke_test.py --device cuda:0
```
确认输出 `7 passed`（0 警告）和 `[smoke_test] ALL CHECKS PASSED`。*(硬件策略：全部模型含论文版 `M5a` UNet `2.28 GB` 与 `M5b` `DiT-S/4` `3.69 GB` 均可在单卡 `cuda:0` 流畅运行，多卡 `--gpus 0,1` 仅为可选加速。)*

### 第 4 步 — 按依赖顺序执行第二棒模块（Days 4–6）
1. **Day 4（12 月 9 日）— Exp 2 固定张成对照 + Exp 3 Tier A + 多视野 Task 1b 分叉**：
   - 调用 `src/models/linear_fixed.py` 中已实现的 `NoiseRBFBasis.transform_basis(M)`，在 `Gauss-Spec` 与 `NonGauss-4thPair` 上跑 `M1` $L^2(q)$ 非正交基变换对照。
   - 在 **3 个分布（`Gauss-Spec`、`NonGauss-4thPair`、`GMM-Cross`）** 上执行 Exp 3 干预（`Adam lr=1e-3, B=64, E_q[w_F]=1`）：`Min-SNR-5`、`q_low`、`qw-control` 与 `M4 × Min-SNR-5`（`12` Pilot / `60` Confirm；直接复用 Shift A 已跑完的 `M3`/`M4` EDM 基线！）。
   - 从 $\tau_{\rm fork}\in\{1\text{k}, 2\text{k}, 4\text{k}, 8\text{k}\}$ 分叉跑 **4,000 步**（单次分叉同时记录 $H\in\{1\text{k}, 2\text{k}, 4\text{k}\}$ 三个视野！），覆盖 3 分布 × 3 干预（`36` Pilot / `180` Confirm）。
2. **Day 5（12 月 10 日）— Exp 4 密集 `6×4` 二维相图 + CIFAR-10 论文版 `Tier B3+` 流水线**：
   - 在 `src/probes/exp4_memorization.py` 实现离线复制检测（per-`(dist, N, seed)` `val_cal` 1% FPR 阈值 $\tau_{\rm copy}$、植入复制召回门控 $\ge 95\%$ at $\delta=0$ / $\ge 80\%$ at $0.25\tilde d_1$、单侧两样本检验 $p<10^{-3}$、欠拟合守卫）。
   - 在 `NonGauss-4thPair` 上跑 $N\in\{128, 256, 512, 1\text{k}, 5\text{k}, \infty\}\times W\in\{64, 128, 256, 512\}$（24 格 Pilot + `Gauss` 6 点切片；`12` 核心边界格 × 5 seed = `60` Confirm runs）。
   - 将 `scripts/check_env_5090.py` 中已测速验证的 `M5a`（`base_ch=96, 11.61M`）与 `M5b`（`DiT-S/4, dim=384, d=12, h=6, 25.04M`）移入 `src/models/image_edm.py`；实现零泄露 2D 径向傅里叶环（$N_{\max}=40\text{k}$）、关闭水平翻转，以及离线 Heun-35 + NFE 匹配 EDM SDE（`S_churn=40`）+ InceptionV3 KID/Coverage/Affinity + 像素/特征 $d_1/d_2$。
3. **Day 6（12 月 11 日）— 最小 `prospective_eval.py`、主速度锁定与启动 Confirmation**：
   - 实现 `src/analysis/prospective_eval.py`：严格从 **$\tau \ge 1{,}000$** 开始评估，Baselines 1/3/3b 严格过滤 **`is_canonical_grid == 1`**（500 步标准子网格），在 Pilot `seed 0` 上对比 `v_hat_val_jvp` 与 `v_hat_val_emp`（对应条件 `C1`）并在 [`DECISION_LOG.md`](DECISION_LOG.md) §3 锁定主方案。
   - 启动剩余 Exp 3/4 与 `Tier B3+` CIFAR-10 Confirmation（`36 full runs + 18 forks`；注：本容器未装 `tmux`，长跑请用 `nohup ... > run.log 2>&1 &`），更新 `RESULTS_SUMMARY.zh-CN.md` 并撰写 `docs/HANDOFF_2.md`。

### 第 5 步 — 绝对不可触碰的红线
- **Shift B 全程严禁评估 `test` 集**（保留至 Day 7 / 12 月 12 日由 Member C 一次性解锁）。
- **严禁把大文件提交进 Git**（`*.pt`、`probes/`、`mode_curves.npz`、`samples/`、`data/` 与 `ProjectGuidelines.pdf` 均已 `.gitignore`，保持跟踪的 `results/` `< 5 MB`，原始文件存 `$DIFF_SHARED_DIR`）。

---

## 3. 第三棒（Member C）在 Day 7（12 月 12–14 日）如何接手

1. **拉取仓库并阅读 `docs/HANDOFF_2.md`**：检查全部 Confirmation 任务已正常结束，在 **Day 7（12 月 12 日）** 使用 `scripts/eval_offline.py --allow-test-unlock` **一次性解锁 `test` 集**完成最终独立评估。
2. **运行全量前瞻预测评估（`src/analysis/prospective_eval.py`）**：输出全部 5 个合成 seed（`101–105`）和 3 个 CIFAR-10 seed（`101–103`）的逐 seed 配对结果、差值 $\Delta_s$ 与均值 $\pm$ 标准差（**严禁跨检查点伪重复 $p$ 值**）。
3. **绘制 4 张正文矢量 PDF 并编译 `paper/main.tex`（严守 ≤ 9.0 页正文）**：
   - 正文（含 `Member Contributions` 与 `Use of AI Tools`，位于 `\clearpage\bibliography{references}` 之前）严格控制在 **≤ 9.0 页**；所有 `A+1..4`、`B+1..2`、`C+1..2` 与完整逐 seed 表格全部放在不限页数的 `\appendix`。
   - 编译命令：`cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`（核验零 `??` 引用与页数）。
4. **更新 `RESULTS_SUMMARY` 并完成汇报 PPT 初稿**，准备 **12 月 15 日全员交叉审计与 Q&A 彩排**。
