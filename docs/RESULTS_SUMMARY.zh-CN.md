# 已验证结果与核心结论汇总（`RESULTS_SUMMARY.zh-CN.md`）

> 🌐 **语言切换 / Language**: [English](RESULTS_SUMMARY.md) | **简体中文**  
> **动态战报**：系统汇总所有直接回答 *“What Governs the Training Dynamics of Diffusion Models?”* 的定量结果。第一棒（Shift A）数据已**全部完成并核验**（`test` 集仍保持 **100% 锁定**，留待 Day 7 / 12 月 12 日一次性解锁）；第二、三棒完成后直接在 §4 追加新结果即可。

---

## 1. 截至目前已坐实的 4 条核心动力学结论（Shift A 已验证）

全部 4 条结论均由 **26-run Rev. 4 Pilot（`seed 0`）**、**60-run 多 Seed Confirmation（`12` 条件 × `5` 配对 seed `101–105`，严格仅在 `val_target` & `val_cal` 上评估）** 与 **4 套 3-Seed 附录压测（`A+1..4`）** 实证支撑：

| # | 核心科学结论（直接回答“什么支配扩散训练动力学”） | 实测关键指标（已验证） | 对应数据与矢量图 |
| :-: | :--- | :--- | :--- |
| **F1** | **不存在单一普适的“高方差先学”谱偏置**：线性/固定特征去噪器严格按协方差谱习得，但现代 EDM+LayerNorm 神经去噪器（`M3`）在所有优化器下早期均呈**谱顺序倒置** | • `M1-GD`（轴 1A）：`tau50(band_1_4 / band_33_64) = 10.0 / 70.0`（**7.0×** 正向谱偏置，5/5 seed 一致；精确 ODE 误差 `<4e-4`）<br>• `M1-Adam`（轴 1B）：`10.0 / 52.0`（**5.2×**）<br>• `M3-SGD`（轴 1C）：`1850 / 450`（**4.1× 倒置**）；`M3-Adam`：`86.0 / 20.0`（`Gauss`）、`60.0 / 20.0`（`NonGauss`）；`Adam` 将 `R*` 压低 **3.7×**（`0.0211 → 0.0058`） | [`shift_a_exp1_confirm_val_summary.csv`](../results/shift_a_exp1_confirm_val_summary.csv)<br>[`a2_summary.csv`](../results/ext_A/a2_optimizer_spectrum/a2_summary.csv)<br>[`fig_shift_a_exp1_modes.pdf`](../results/figs_shift_a/fig_shift_a_exp1_modes.pdf) |
| **F2** | **跨噪声参数共享引发的负迁移是拖慢高方差主模的直接可干预瓶颈**：按噪声区间拆分为 3 座独立塔（`M4`，匹配活跃算力）可直接消除跨塔负迁移，将主模习得加速 **2.5–2.9×** | • `M4` 在 **10/10** Confirmation run 上跨塔影响严格为 **`0.000000`**（`M3` 有 `32.8%–34.3%` 有害跨箱负迁移）<br>• `tau50_band_1_4` 加速（`M3 → M4`）：`86.0 → 30.0`（**2.87×**，`Gauss` 5/5 seed 全胜）；`60.0 → 24.0`（**2.50×**，`NonGauss` 4 胜 1 平）<br>• 取得全梯队最低非高斯非线性风险：`0.00218 ± 0.00016` | [`shift_a_exp1_confirm_val_summary.csv`](../results/shift_a_exp1_confirm_val_summary.csv)<br>[`fig_shift_a_exp2_audit.pdf`](../results/figs_shift_a/fig_shift_a_exp2_audit.pdf) |
| **F3** | **高阶非高斯结构（4 阶累积量）的习得受“Rich 特征演化（`C2`）+ 谱方差集中度”双重门控**：线性/Lazy 模型失效；NTK 漂移驱动 **7.7×** 风险差；高维度使主模峰度恢复优化 **4.15×** | • 线性 `M1-GD` 在协方差匹配的 `NonGauss-4thPair` 上 `R*` 暴涨 **27.8×**（`0.00046 → 0.01279`），样本完全高斯化（`Kurt = 1.309`）<br>• `GMM-Cross` 上单变量 `M2a` 几乎无效（`0.0296` vs `0.0338`），神经 `M3`/`M4` 将非线性误差砍掉 **5.0–5.3×**（`0.00671`）<br>• `A+1`（$\alpha: 4.0 \to 0.25$）：NTK 漂移 `0.61 → 32.0` 使 4 阶风险降 **7.7×**（`0.0247 → 0.0032`）；宽度 $W\in[64,1024]$ 服从 $O(1/\sqrt{W})$<br>• `A+3`（$d: 32\to 64\to 128$）：`M3` `top-4` 峰度 RMSE 优化 **4.15×**（`0.624 → 0.357 → 0.150`），尾半部始终高斯化（`1.32–1.42`） | [`a1_summary.csv`](../results/ext_A/a1_lazy_rich/a1_summary.csv)<br>[`a3_summary.csv`](../results/ext_A/a3_dim_scaling/a3_summary.csv)<br>[`fig_shift_a_extensions.pdf`](../results/figs_shift_a/fig_shift_a_extensions.pdf) |
| **F4** | **一阶跨噪声切空间理论在 $\kappa_{\rm rms} \approx 1$ 处存在锐利曲率信噪比相界（`C1`）**：早中期 1-step 探针与 10-JVP 高度重合（`+0.996`），进入恒定步长噪声底后发生反转（`-0.579`） | • `A+4`（360 探针点，3 seed × 5 模型 × 5 ckpt × $\eta, B_{\rm probe}$）：<br>&nbsp;&nbsp;- **线性区（$\kappa_{\rm rms}<0.3$，`n=94`）**：`corr = +0.996`，符号一致 **`95.5%`**<br>&nbsp;&nbsp;- **过渡区（$0.3\le\kappa_{\rm rms}<1.0$，`n=75`）**：`corr = +0.932`，符号一致 **`86.1%`**<br>&nbsp;&nbsp;- **曲率噪声底（$\kappa_{\rm rms}\ge 1.0$，`n=131`）**：`corr = -0.579`，符号一致 **`58.0%`**<br>• `81–86%` 曲率残差为正（验证 $\frac{1}{2}\Delta\theta^\top H\Delta\theta > 0$）；`B_probe` 放大 8×（`128→1024`）仅小幅降 $\kappa: 1.48\to 1.31$ | [`a4_summary.csv`](../results/ext_A/a4_c1_curvature_snr/a4_summary.csv)<br>[`fig_shift_a_extensions.pdf`](../results/figs_shift_a/fig_shift_a_extensions.pdf) |

---

## 2. Exp 1 多 Seed Confirmation 总表（`seeds 101–105`，60 Runs，`test` 严格锁定）

以下全部为 5 个独立配对 seed（`101–105`）在 `val_target` / `val_cal` 上的均值 $\pm$ 标准差（60/60 全部 `all_finite = True`）：

| 条件 | 实验轴 | $R_*$ (`val_target`) | 非线性风险 $E_{\rm nl}$ | Heun 峰度 RMSE | $\tau_{0.5}(\text{band}_{1\text{-}4})$ | $\tau_{0.5}(\text{band}_{33\text{-}64})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gauss-Spec` · `M1 (Full-GD)` | 1A | `0.00046 ± 0.00001` | `0.00000 ± 0.00000` | `0.066 ± 0.004` | `10.0` | `70.0` |
| `NonGauss-4thPair` · `M1 (Full-GD)` | 1A | `0.01279 ± 0.00023` | `0.00386 ± 0.00006` | `1.309 ± 0.014` | `10.0` | `70.0` |
| `Gauss-Spec` · `M1 (Adam 1e-3)` | 1B | `0.01831 ± 0.00073` | `0.00000 ± 0.00000` | `0.066 ± 0.004` | `10.0` | `52.0` |
| `NonGauss-4thPair` · `M1 (Adam 1e-3)` | 1B | `0.03024 ± 0.00064` | `0.00386 ± 0.00006` | `1.311 ± 0.012` | `10.0` | `52.0` |
| `NonGauss-4thPair` · `M2a (Adam 1e-3)` | 1B | `0.03225 ± 0.00092` | `0.00564 ± 0.00048` | `1.227 ± 0.011` | `10.0` | `60.0` |
| `NonGauss-4thPair` · `M2b (Adam 1e-3)` | 1B | `0.06946 ± 0.00079` | `0.01299 ± 0.00021` | `1.337 ± 0.014` | 未达标 | 未达标 |
| `Gauss-Spec` · `M3 (Adam 1e-3)` | 1B | `0.00490 ± 0.00022` | `0.00101 ± 0.00012` | `0.091 ± 0.008` | `86.0` | `20.0` |
| `NonGauss-4thPair` · `M3 (Adam 1e-3)` | 1B | `0.01512 ± 0.00057` | `0.00228 ± 0.00014` | `1.287 ± 0.011` | `60.0` | `20.0` |
| `Gauss-Spec` · `M4 (3塔去耦, Adam)` | 1B | `0.00510 ± 0.00047` | `0.00105 ± 0.00007` | `0.117 ± 0.013` | **`30.0`** | `20.0` |
| `NonGauss-4thPair` · `M4 (3塔去耦, Adam)` | 1B | `0.01512 ± 0.00052` | **`0.00218 ± 0.00016`** | `1.302 ± 0.013` | **`24.0`** | `20.0` |
| `Gauss-LowRank (r=8)` · `M3 (Adam)` | 1B | `0.00535 ± 0.00038` | `0.00104 ± 0.00004` | `0.099 ± 0.004` | — | — |
| `GMM-Cross (K=8)` · `M3 (Adam)` | 1B | `0.00937 ± 0.00044` | `0.00671 ± 0.00026` | `0.179 ± 0.031` | — | — |

---

## 3. 论文版 CIFAR-10 扩散骨干实机测速（单张 `≥ 6 GB` GPU 即可流畅运行）

| 模型 | 参数量 | 前向 MACs/img | 训练速度 (`B=128`, BF16) | FP32 10-JVP 探针 | 峰值显存 | 36-Run `Tier B3+` 预计耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M5a` 标准 UNet (`base_ch=96`)** | `11.61M` | `1,510.2M` | `59.0 steps/s` | `9.81 s/ckpt` | **`2.28 GB`** | 单卡 ~14.6 h / 双卡 ~7.3 h |
| **`M5b` 标准 `DiT-S/4` (`dim=384, d=12, h=6`)** | `25.04M` | `1,402.7M` (**`-7.1%`**) | `47.6 steps/s` | `19.75 s/ckpt` | **`3.69 GB`** | 算力对齐 **通过**（`≤ ±15%`） |

---

## 4. 待 Shift B 与 Shift C 补齐的剩余核心结论

| 待解决研究问题 / 模块 | 负责人 | 状态 | 目标产出 |
| :--- | :---: | :---: | :--- |
| **Exp 2 固定张成对照（`M1` $L^2(q)$ 基变换）** | Member B | `[ ] 待开展` | 验证 $D_{\beta^*}$ 不变（`<1e-5`）而 $I_{v,b\leftarrow a}$ 与 $\tau_i(\rho)$ 发生可预测偏移 |
| **Exp 3 Tier A 干预 + 180 多视野 Task 1b 分叉** | Member B | `[ ] 待开展` | `Min-SNR-5`、`q_low`、`qw-control`、`{M3,M4}×{EDM,MinSNR}` 在 3 分布上的因果重塑及 $H\in\{1\text{k},2\text{k},4\text{k}\}$ 衰减曲线 |
| **Exp 4 密集 `6×4` $(N\times W)$ 二维相图** | Member B | `[ ] 待开展` | per-`(dist,N,seed)` `val_cal` 校准下的 $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ 分离曲线与 2D 相图 |
| **CIFAR-10 论文版 `Tier B3+`（36 runs + 18 forks + ODE/SDE）** | Member B / C | `[ ] 待开展` | `M5a` UNet vs. `M5b` `DiT-S/4` 4 点 $N$-缩放、2D 傅里叶频段、KID/Coverage/Affinity/$d_1/d_2$、**C5** ODE vs. SDE 解耦 |
| **最终前瞻评估（12 月 12 日一次性解锁 `test`）** | Member C | `[ ] 待开展` | 逐 seed 报告 Task 1a/1b RMSE & Task 2 AUROC vs. Baselines 1/2/3/3b，并完成 `paper/main.tex`（≤ 9 页正文） |
