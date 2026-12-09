# Verified Results & Conclusions Log (`RESULTS_SUMMARY.md`)

> 🌐 **Language / 语言切换**: **English** | [简体中文 (`RESULTS_SUMMARY.zh-CN.md`)](RESULTS_SUMMARY.zh-CN.md)  
> **Living Scoreboard**: Records all verified quantitative outcomes supporting *"What Governs the Training Dynamics of Diffusion Models?"*. Shift A entries are **complete and verified** (`test` split remains **100% locked** until Day 7 / Dec. 12); Shift B and Shift C append their verified rows below upon completion.

---

## 1. Executive Conclusions Established So Far (Shift A — Verified)

All four conclusions below are verified on **26 Rev. 4 Pilot runs (`seed 0`)**, **60 Multi-Seed Confirmation runs (`12 conditions × 5 paired seeds 101–105`, evaluated strictly on `val_target` & `val_cal`)**, and **four 3-seed Appendix stress tests (`A+1..4`, `seeds 0, 101, 102`)**:

| # | Core Finding (Answering *"What Governs Training Dynamics?"*) | Quantitative Evidence (Verified) | Linked Artifact / Figure |
| :-: | :--- | :--- | :--- |
| **F1** | **No single universal variance-ordered spectral bias**: linear/fixed-feature denoisers obey strict covariance-ordered rates, whereas EDM-preconditioned LayerNorm neural denoisers (`M3`) exhibit **early spectral inversion** across all optimizers | • `M1-GD` (`Axis 1A`): `tau50(band_1_4 / band_33_64) = 10.0 / 70.0` (**7.0×** forward bias, 5/5 seeds; exact ODE match `<4e-4`)<br>• `M1-Adam` (`Axis 1B`): `10.0 / 52.0` (**5.2×**)<br>• `M3-SGD` (`Axis 1C`): `1850 / 450` (**4.1× inverted**); `M3-Adam`: `86.0 / 20.0` (`Gauss`), `60.0 / 20.0` (`NonGauss`); `Adam` cuts `R*` by **3.7×** (`0.0211 → 0.0058`) | [`shift_a_exp1_confirm_val_summary.csv`](../results/shift_a_exp1_confirm_val_summary.csv)<br>[`a2_summary.csv`](../results/ext_A/a2_optimizer_spectrum/a2_summary.csv)<br>[`fig_shift_a_exp1_modes.pdf`](../results/figs_shift_a/fig_shift_a_exp1_modes.pdf) |
| **F2** | **Cross-noise parameter sharing (negative transfer) is a direct, removable bottleneck on top-mode speed**: isolating noise intervals (`M4`, 3 towers, matched active FLOPs) eliminates cross-tower interference and speeds top-band learning by **2.5–2.9×** | • `M4` max cross-tower influence = **`0.000000`** across **10/10** Confirmation runs (vs. `M3` `32.8%–34.3%` harmful off-diagonal bin pairs)<br>• `tau50_band_1_4` speedup (`M3 → M4`): `86.0 → 30.0` (**2.87×**, 5/5 paired wins on `Gauss`); `60.0 → 24.0` (**2.50×**, 4 wins / 1 tie on `NonGauss`)<br>• Lowest `NonGauss` nonlinear risk: `0.00218 ± 0.00016` | [`shift_a_exp1_confirm_val_summary.csv`](../results/shift_a_exp1_confirm_val_summary.csv)<br>[`fig_shift_a_exp2_audit.pdf`](../results/figs_shift_a/fig_shift_a_exp2_audit.pdf) |
| **F3** | **Higher-order (4th-cumulant) recovery is jointly gated by Rich feature evolution (`C2`) and spectral variance concentration**: linear/lazy models fail; rich NTK drift drives a **7.7×** risk shift; higher dimension sharpens top-4 recovery by **4.15×** | • `M1-GD` on covariance-matched `NonGauss-4thPair`: `R*` jumps **27.8×** (`0.00046 → 0.01279`), completely Gaussianized (`Kurt = 1.309`)<br>• On `GMM-Cross`, univariate `M2a` barely beats `M1` (`0.0296` vs `0.0338`), whereas neural `M3`/`M4` cut nonlinear error by **5.0–5.3×** (`0.00671`)<br>• `A+1` ($\alpha: 4.0 \to 0.25$): NTK drift `0.61 → 32.0` cuts 4th-cumulant risk **7.7×** (`0.0247 → 0.0032`); width $W\in[64,1024]$ decays as $O(1/\sqrt{W})$<br>• `A+3` ($d: 32\to 64\to 128$): `M3` `top-4` kurtosis RMSE improves **4.15×** (`0.624 → 0.357 → 0.150`), while tail half remains Gaussianized (`1.32–1.42`) | [`a1_summary.csv`](../results/ext_A/a1_lazy_rich/a1_summary.csv)<br>[`a3_summary.csv`](../results/ext_A/a3_dim_scaling/a3_summary.csv)<br>[`fig_shift_a_extensions.pdf`](../results/figs_shift_a/fig_shift_a_extensions.pdf) |
| **F4** | **First-order cross-noise tangent theory has a sharp Curvature-SNR phase boundary at $\kappa_{\rm rms} \approx 1$ (`C1`)**: 1-step probes align almost identically with 10-JVP early (`+0.996`), then invert at the constant-LR noise floor (`-0.579`) | • `A+4` (360 probes, 3 seeds × 5 models × 5 ckpts × $\eta, B_{\rm probe}$):<br>&nbsp;&nbsp;- **Linear ($\kappa_{\rm rms}<0.3$, `n=94`)**: `corr = +0.996`, sign agree **`95.5%`**<br>&nbsp;&nbsp;- **Transition ($0.3\le\kappa_{\rm rms}<1.0$, `n=75`)**: `corr = +0.932`, sign agree **`86.1%`**<br>&nbsp;&nbsp;- **Noise floor ($\kappa_{\rm rms}\ge 1.0$, `n=131`)**: `corr = -0.579`, sign agree **`58.0%`**<br>• `81–86%` of curvature residuals are positive ($\frac{1}{2}\Delta\theta^\top H\Delta\theta > 0$); 8× larger `B_probe` (`128→1024`) only shifts $\kappa: 1.48\to 1.31$ | [`a4_summary.csv`](../results/ext_A/a4_c1_curvature_snr/a4_summary.csv)<br>[`fig_shift_a_extensions.pdf`](../results/figs_shift_a/fig_shift_a_extensions.pdf) |

---

## 2. Exp 1 Multi-Seed Confirmation Summary Table (`seeds 101–105`, 60 Runs, `test` LOCKED)

All metrics evaluated strictly on `val_target` and `val_cal` (mean $\pm$ std across 5 independent paired seeds `101–105`; `all_finite = True` on 60/60 runs):

| Condition | Axis | $R_*$ (`val_target`) | Nonlinear Risk $E_{\rm nl}$ | Heun Kurtosis RMSE | $\tau_{0.5}(\text{band}_{1\text{-}4})$ | $\tau_{0.5}(\text{band}_{33\text{-}64})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gauss-Spec` · `M1 (Full-GD)` | 1A | `0.00046 ± 0.00001` | `0.00000 ± 0.00000` | `0.066 ± 0.004` | `10.0` | `70.0` |
| `NonGauss-4thPair` · `M1 (Full-GD)` | 1A | `0.01279 ± 0.00023` | `0.00386 ± 0.00006` | `1.309 ± 0.014` | `10.0` | `70.0` |
| `Gauss-Spec` · `M1 (Adam 1e-3)` | 1B | `0.01831 ± 0.00073` | `0.00000 ± 0.00000` | `0.066 ± 0.004` | `10.0` | `52.0` |
| `NonGauss-4thPair` · `M1 (Adam 1e-3)` | 1B | `0.03024 ± 0.00064` | `0.00386 ± 0.00006` | `1.311 ± 0.012` | `10.0` | `52.0` |
| `NonGauss-4thPair` · `M2a (Adam 1e-3)` | 1B | `0.03225 ± 0.00092` | `0.00564 ± 0.00048` | `1.227 ± 0.011` | `10.0` | `60.0` |
| `NonGauss-4thPair` · `M2b (Adam 1e-3)` | 1B | `0.06946 ± 0.00079` | `0.01299 ± 0.00021` | `1.337 ± 0.014` | unreached | unreached |
| `Gauss-Spec` · `M3 (Adam 1e-3)` | 1B | `0.00490 ± 0.00022` | `0.00101 ± 0.00012` | `0.091 ± 0.008` | `86.0` | `20.0` |
| `NonGauss-4thPair` · `M3 (Adam 1e-3)` | 1B | `0.01512 ± 0.00057` | `0.00228 ± 0.00014` | `1.287 ± 0.011` | `60.0` | `20.0` |
| `Gauss-Spec` · `M4 (3-Tower, Adam)` | 1B | `0.00510 ± 0.00047` | `0.00105 ± 0.00007` | `0.117 ± 0.013` | **`30.0`** | `20.0` |
| `NonGauss-4thPair` · `M4 (3-Tower, Adam)` | 1B | `0.01512 ± 0.00052` | **`0.00218 ± 0.00016`** | `1.302 ± 0.013` | **`24.0`** | `20.0` |
| `Gauss-LowRank (r=8)` · `M3 (Adam)` | 1B | `0.00535 ± 0.00038` | `0.00104 ± 0.00004` | `0.099 ± 0.004` | — | — |
| `GMM-Cross (K=8)` · `M3 (Adam)` | 1B | `0.00937 ± 0.00044` | `0.00671 ± 0.00026` | `0.179 ± 0.031` | — | — |

---

## 3. Hardware Benchmark Summary (Paper-Grade CIFAR-10 `Tier B3+` — Single GPU Sufficient)

| Model | Params | Fwd MACs/img | Train Speed (`B=128`, BF16) | FP32 10-JVP Probe | Peak VRAM | 36-Run `Tier B3+` Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M5a` UNet (`base_ch=96`)** | `11.61M` | `1,510.2M` | `59.0 steps/s` | `9.81 s/ckpt` | **`2.28 GB`** | `~14.6 h` (1× RTX 5090) / `~7.3 h` (2×) |
| **`M5b` `DiT-S/4` (`dim=384, d=12, h=6`)** | `25.04M` | `1,402.7M` (**`-7.1%`**) | `47.6 steps/s` | `19.75 s/ckpt` | **`3.69 GB`** | FLOPs match **PASS** (`≤ ±15%`) |

---

## 4. Open Questions & Results Remaining for Shift B & Shift C

| Research Question / Block | Owner | Status | Target Deliverable |
| :--- | :---: | :---: | :--- |
| **Exp 2 Fixed-Span Control (`M1` $L^2(q)$ transform)** | Member B | `[ ] Pending` | Verify invariant $D_{\beta^*}$ (`<1e-5`) while shifting $I_{v,b\leftarrow a}$ & $\tau_i(\rho)$ |
| **Exp 3 Tier A Interventions + 180 Multi-$H$ Task 1b Forks** | Member B | `[ ] Pending` | Causal effects of `Min-SNR-5`, `q_low`, `qw-control`, `{M3,M4}×{EDM,MinSNR}` across 3 dists; $H\in\{1\text{k},2\text{k},4\text{k}\}$ decay curves |
| **Exp 4 Dense `6×4` $(N\times W)$ Phase Diagram** | Member B | `[ ] Pending` | Separate $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ curves & 2D heatmap with per-`(dist,N,seed)` `val_cal` calibration |
| **CIFAR-10 Paper-Grade `Tier B3+` (36 runs + 18 forks + ODE/SDE)** | Member B / C | `[ ] Pending` | ConvNet (`M5a`) vs. `DiT-S/4` (`M5b`) 4-point $N$-scaling, 2D Fourier modes, KID, Coverage, Affinity, $d_1/d_2$, `C5` ODE vs. SDE |
| **Final Prospective Evaluation (`test` Unlocked Once Dec. 12)** | Member C | `[ ] Pending` | Per-seed Task 1a/1b RMSE & Task 2 AUROC vs. Baselines 1/2/3/3b + honest predictive-limits table in `paper/main.tex` §6 |
