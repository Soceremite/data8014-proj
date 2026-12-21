# Verified Results & Conclusions Log (`RESULTS_SUMMARY.md`)

> 🌐 **Language / 语言切换**: **English** | [简体中文 (`RESULTS_SUMMARY.zh-CN.md`)](RESULTS_SUMMARY.zh-CN.md)  
> Sections 1–3 preserve the A-stage validation record. Section 4 reports the completed confirmation runs and the Dec. 14 test evaluation.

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

## 2. Exp 1 Multi-Seed Confirmation Summary Table (`seeds 101–105`, 60 Runs, validation only)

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

## 4. Confirmation results (Updated After Full Cross-Audit)

The B jobs completed on [the documented matrix](HANDOFF_2.md). The [release protocol](SHIFT_C_PROTOCOL.md) covers 90 intervention trajectories, 180 forks, 60 phase trajectories, 42 image trajectories and 18 image forks. The first two experiments retain their validation outcomes. The release covers Experiments 3 and 4 and CIFAR-10.

- **Learning order & architecture-dependent loss reversal**: In the seed-0 fixed-span validation control, tail half-time fell from 70 to 60 updates in both distributions. Among five non-Gaussian M3 confirmation seeds, Min-SNR changed leading and tail half-times from 60 and 20 to 10 and 134 updates while mean final test risk increased from 0.01518 to 0.01647; on split-tower M4, leading half-time instead slowed from 24 to 54 updates. On Gaussian M3, the expectation-preserving `qw` control still slowed leading modes to 192 updates (vs. 86 EDM, 168 biased low-noise sampling), ruling out expected-objective-only accounts.
- **Finite-sample overfitting vs. copying (`tau_over_candidate` vs. `tau_over` vs. `tau_mem`)**: Across the 60 finite-data validation histories, 23 reached $\tau_{\rm gen}$, **50/60 triggered loss-based denoising overfit ($\tau_{\rm cand}$)**, and **30/60 triggered sustained copying ($\tau_{\rm mem}$)**. Crucially, **30/30 copying runs exhibited loss-based denoising overfit beforehand** ($\tau_{\rm cand} < \tau_{\rm mem}$ in 30/30 cases, median lead 8,750 updates; final $R_{\rm test}=0.30$--$1.05$), while 20/50 overfitting runs never crossed the copying threshold by 30k steps. Adding the first-order probe gate ($\tau_{\rm over}$, inside $[\tau_{\rm cand}, \tau_{\rm cand}+1{,}000]$) dropped detected overfit from 50 to 9 runs (6 overlapping copying; 5 fell in sparse probe gaps and 36 had negative first-order inner product under constant-LR curvature/momentum). Mean realized test FPR was 1.025%.
- **CIFAR-10 `Tier B3+` architecture inversion & `N=1,000` pixel copying**: At $N=5{,}000$ and 50k updates (Heun vs. 5,000 test references), switching from EDM to Min-SNR worsened U-Net KID ($0.0372\to 0.0546$, Coverage $-9.8$ pp) while improving DiT-S/4 KID ($0.0451\to 0.0332$, Coverage $+8.4$ pp) on 3/3 seeds, even though test denoising risk rose for both ($0.256\to 0.303$; $0.246\to 0.261$). At $N=1{,}000$, U-Net reached **17.10% raw pixel copying** (15.04--18.64%, 277--373 distinct training images/seed, Fisher $p<10^{-112}$, Affinity 0.601) and was filtered only by the heuristic `unique_fraction >= 0.5` collapse gate (`0.368--0.400`), whereas DiT stayed near the 1% calibration floor (1.17%, Affinity 0.542, KID 0.0600 vs. 0.0773). On fixed EDM weights (69 NFEs), stochastic sampling improved U-Net KID ($0.0372\to 0.0320$, 3/3 seeds) but slightly raised DiT KID ($0.0451\to 0.0478$, mixed signs).

### Paired test forecasts (Primary RMSE / AUROC & Secondary Spearman $\rho$)

Primary RMSE measures log changes and primary AUROC ranks risk increases; secondary Spearman $\rho$ (from `test/per_run.csv`) measures within-run cross-mode/bin ordering. Local comparator is baseline 3b on forks and 3 elsewhere (5 synthetic / 3 image paired seeds; $H=2\text{k}$ synthetic, $5\text{k}$ CIFAR-10).

| Setting | Task | Runs | JVP | Local | Mean paired $\Delta \pm$ SD | Secondary Spearman $\rho$ (JVP vs. Local, wins) |
| --- | --- | ---: | ---: | ---: | ---: | :--- |
| Exp. 3 | Path RMSE (1a) | 90/90 | 382.57 | 2.20 | $+380.37 \pm 14.83$ | **`+0.319`** vs. `-0.052` ($\Delta=+0.372$, 5/5) |
| Exp. 3 | Fork RMSE (1b) | 180/180 | 287.83 | 1.90 | $+285.93 \pm 14.70$ | **`+0.275`** vs. `-0.001` ($\Delta=+0.276$, 5/5) |
| Exp. 4 | Path RMSE (1a) | 60/60 | 432.80 | 2.30 | $+430.50 \pm 32.32$ | **`+0.303`** vs. `+0.048` ($\Delta=+0.256$, 5/5) |
| CIFAR-10 | Path RMSE (1a) | 42/42 | 711.58 | 2.98 | $+708.60 \pm 26.50$ | `+0.310` vs. **`+0.401`** ($\Delta=-0.091$, 0/3; 1-step `-0.257`) |
| CIFAR-10 | Fork RMSE (1b) | 18/18 | 624.77 | 0.29 | $+624.48 \pm 30.52$ | **`+0.550`** vs. `+0.283` ($\Delta=+0.267$, 3/3; 1-step `-0.422`) |
| Exp. 3 | Risk AUROC (2) | 51/90 | 0.876 | 0.552 | $+0.324 \pm 0.178$ | 5/5 seeds positive |
| Exp. 4 | Risk AUROC (2) | 33/60 | 0.677 | 0.878 | $-0.201 \pm 0.096$ | Reverses on small-$N$ severe-overfit cells (`n5000_w512`: 0.935 vs. 0.550) |
| CIFAR-10 | Risk AUROC (2) | 36/42 | 0.892 | 0.806 | $+0.086 \pm 0.060$ | 3/3 seeds positive (`+0.017` to `+0.127`) |

Uncalibrated JVP loses decisively on magnitude in every cohort because constant-LR positive curvature cancels 54–94% of each linear step and extrapolating by $H=2\text{k}$–$5\text{k}$ amplifies amplitude ~100–1000× (note target $\mathrm{SD}(y)$ is only $0.50$–$0.64$ synthetic / $0.085$ CIFAR-10, so even Baseline 3 has negative $R^2$). Yet directional ordering (Spearman $\rho$) survives on 4 of 5 cohorts. The available origins do not establish an early-stopping rule. See [all comparisons](../results/confirmation/test/overall.csv), [each seed](../results/confirmation/test/per_seed.csv), [sample diagnostics](../results/confirmation/test/samples.csv) and [the report](../paper/main.pdf).
