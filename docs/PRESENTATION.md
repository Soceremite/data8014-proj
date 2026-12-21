# DATA 8014 Presentation Notes — Deep Representation Learning Perspective

Yadong Liu, Siyi Qian and Wenzhe Wang · DATA 8014 (Fall 2026) Final Presentation

These speaking notes align our final presentation directly with **DATA 8014 (Deep Representation Learning)**—connecting low-dimensional subspace compression (`wang2026lowdim`), coding rate $R_\epsilon(Z)$ & MCR² rate reduction $\Delta R_\epsilon$, the edge of memorization (`buchanan2025edge`), and architectural bottlenecks (U-Net spatial skips vs. patchified global-attention DiT-S/4). All new representation-geometry and causal-solution experiments ran strictly on **fresh disjoint seeds** (`201–205` synthetic; `201–203` CIFAR-10) without touching the locked confirmation test release (`101–105` / `101–103`).

---

## Slide 1. Title — What Governs the Training Dynamics of Diffusion Models?
- **Core thesis**: Training trajectories of multi-scale EDM denoisers are governed by four interacting mechanisms rooted in **representation learning**: (1) low-dimensional compression vs. memorization de-compression, (2) cross-noise parameter sharing & architectural bottlenecks, (3) noise-weighting geometry, and (4) optimizer curvature & momentum.
- **Evidence base**: 390 locked confirmation runs (`101–105` / `101–103`) + 200+ fresh-seed representation-geometry & causal-intervention runs (`201–205` / `201–203`).

## Slide 2. Models & Unified EDM Setup
- **Unified Diffusion Framework**: Continuous-$\sigma$ EDM preconditioning trained from scratch (`Heun` ODE sampling; plus fixed-weight `EDM SDE` control).
- **64D Synthetic Ladder**: `M1` (linear time-RBF, 41.6k) → `M2a`/`M2b` (fixed Hermite / frozen random MLP) → `M3` (shared 4-layer MLP, 381k) → `M3SplitHead` (shared trunk + 3 noise readout heads, +8.6% params) → `M4` (3 disjoint towers, +200% params).
- **CIFAR-10 FLOPs-Matched Backbones**: `M5a UNet32` (11.61M, 1.51 GMACs, `32×32` + `16×16` skips + `8×8` bottleneck attn) vs. `M5b DiT-S/4` (25.04M, 1.40 GMACs, `4×4` patches → 64 tokens, 12 global AdaLN blocks, **no spatial skips**), plus exact 11.61M `BottleneckedUNet32` causal skip ablations.

## Slide 3. Representation & Parameter Sharing Invert Learning Order (Fig. 1)
- Linear `M1` halves leading modes first (`10` vs. `52` tail updates); shared neural `M3` inverts order (`86` vs. `20`).
- Splitting noise scales into 3 towers (`M4`, +200% params) accelerates leading modes **2.5–2.9×** (`86→30` Gauss; `60→24` NonGauss).
- **Fresh-seed causal localization (`M3SplitHead`, only +8.6% params)**: recovers **90–100%** of `M4`'s early leading speedup (`70→30` Gauss, `58→22` NonGauss), proving early cross-noise conflict lives mainly at the linear readout—while exposing a NonGauss kurtosis caveat (`0.113→0.353`) from hard head switching.

## Slide 4. Representation Geometry: Spontaneous MCR² & Low-Rank Compression (Fig. 4A–B)
- Measuring unit-normalized hidden representations $Z_\sigma$ via DATA 8014 coding rate $R_{0.5}(Z)$, MCR² $\Delta R_{0.5}(Z\mid\Pi)$, and effective rank $r_{\rm eff}(Z)$ (fresh seeds `201–205`):
  - **`GMM-Cross` ($K=8$ clusters)**: Raw input (`18.4→6.9`) and frozen `M2b` (`43.4→26.3`) lose cluster separation monotonically, whereas trained `M3`/`M4` spontaneously produce a sharp **inverted-U MCR² peak at mid-$\sigma$ speciation bin 4** ($\Delta R_{0.5} = \mathbf{68.8\text{–}70.4\text{ bits}}$ vs. `40.4` frozen `M2b`, `14.1` raw input). Cross-scale CKA proves `M4` specializes low/mid scales (`0.362` on LowRank) where `M3` couples them (`0.632`).
  - **`Gauss-LowRank` ($r=8$, `wang2026lowdim`)**: Frozen `M2b` fails to filter 56D orthogonal noise at high $\sigma$ ($r_{\rm eff}=78.3$, only `46.2%` signal energy), whereas `M3`/`M4` compress rank **4×** ($r_{\rm eff}=19.8\text{–}21.1$), matching Bayes subspace projection (`97%` signal energy, 14× lower $R_*$).

## Slide 5. Crossing the Edge of Memorization Reverses Compression (Figs. 3 & 4C)
- **Locked confirmation (`60` finite-sample runs)**: Strict temporal ordering $\tau_{\rm gen} < \tau_{\rm cand} < \tau_{\rm mem}$ holds **100%** (`15/15` and `30/30`; median lead `8,750` updates). Requiring 1-step probe corroboration ($\tau_{\rm over}$) misses `41/50` true overfitters due to curvature + momentum (`C1+C3`).
- **Fresh-seed representation mechanism (`R2`, `NonGauss N=256, w=512` vs. `N=5k`)**:
  - Before $\tau_{\rm cand}=1\text{k}$, both compress low-$\sigma$ $R_{0.5}$ from `168–194` down to `69–79 bits` ($r_{\rm eff}\approx 21$).
  - Past $\tau_{\rm cand}$, generalizing `N=5k` stays compressed (`116 bits`, flat Jacobian RMS `0.985`), whereas memorizing `N=256` (`47.9%` copy) **explodes 3.6× in coding rate (`79 → 287 bits`)**, jumps **6.4× in effective rank (`21.7 → 138.5`)**, opens a `+34.7`-bit train–val gap, and suffers **Voronoi Jacobian collapse (`0.989 → 0.520`)** (`buchanan2025edge`).
- **Causal solution (`S-M`, fresh seeds `201–205`)**: Online causal early stopping (`stop_tau_cand` / `stop_val_min_causal`) eliminates copying in **31/31** copying runs (`0/40` positives; `47.9% → 1.2%/0.5%`), cuts $R_{\rm test}$ up to 30×, saves 73–93% compute, with zero false triggers on `N=5k`.

## Slide 6. CIFAR-10 $N=1{,}000$: Causal Skip-Bottleneck Ladder & 384D Rank (Fig. 6A)
| Arm (`N=1k`, fresh seeds `201–203`) | Policy | KID ↓ | Cov % | Pix. copy % ↓ | $R_{\rm test}$ ↓ | Mid-$\sigma$ $r_{\rm eff}$ | Low-$\sigma$ $\Delta_{\rm tv} R$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `U-Net` (11.61M, `32+16` skips) | 50k | 0.0696 | 26.6 | **16.92** | 0.789 | **117.9** | +0.18 |
| `U-Net no-skip32` (seed 201 gate) | 50k | 0.0625 | 29.2 | 19.66 | 0.624 | 108.5 | +0.88 |
| **`U-Net no-skip32+16`** (11.61M, pure `8×8`) | 50k | **0.0693** | **30.6** | **6.61 (-61%)** | **0.467** | **32.1 (-3.7×)** | **+9.43** |
| `U-Net` (11.61M) | Stop $\tau_{\rm cand}$ (7.5k) | 0.0799 | 24.2 | **0.66 (-26×)** | **0.254** | **40.9** | +1.16 |
| `DiT-S/4` (25.04M, `8×8` global attn) | 50k | **0.0550** | 29.5 | **0.90** | 0.607 | **28.0** | **-2.43** |
| `DiT-S/4` (25.04M) | Stop $\tau_{\rm cand}$ (9.5k) | 0.0951 | 17.9 | 0.22 | 0.263 | 19.1 | +0.50 |

- **Falsification first**: Zeroing only `32×32` skip `h1` fails (`19.66%` copy) because `16×16` skip `h2` still bypasses the bottleneck.
- **Causal proof**: Zeroing **both** spatial skips (`no_skip32_16`, exact 11.61M params) collapses U-Net's mid-$\sigma$ 384D effective rank **3.67× (`117.9 → 32.1`)**, matching `DiT-S/4` (`28.0`), and cuts pixel copying **61%** (`3/3` seeds) while improving Coverage `+4.0 pp`. Residual copying (`6.6%` vs `0.9%`) maps directly to low-$\sigma$ bottleneck de-compression (`+9.43` vs `-2.43 bits`).
- **Stopping trade-off**: Causal $\tau_{\rm cand}$ stopping slashes U-Net copying **26×** (6.7× compute savings), but hurts slow-memorizing DiT (`KID 0.055 → 0.095`).

## Slide 7. Loss Weighting Inverts Across Architectures — Fixed by Cosine Annealing (Figs. 2 & 6B)
- **Root cause**: Under $\E_q[w_F]=1$, static `Min-SNR-5` puts **89–92%** of total weight in mid-$\sigma$ bins `3–5`, starving bins `0` and `9` by **2,340×–4,680×**.
- **Consequence**: Speeds `M3` leading modes (`60→10`) yet worsens synthetic $R_{\rm test}$ and flips across CIFAR-10 backbones at $N=5\text{k}$ (U-Net KID `0.0372→0.0546`, Cov `-9.8 pp`; DiT KID `0.0451→0.0332`, Cov `+8.4 pp`). Even expectation-preserving $qw$ delays `M3` (`86→192`), proving gradient variance matters.
- **Verified fix (`Annealed MSNR`, cosine Min-SNR → EDM, exact $\E_q[w_F]=1$)**:
  - **64D synthetic (5 fresh seeds)**: Lowest $R_{\rm test}$ of all 6 arms (`0.00449` Gauss `4/5`, `0.01466` NonGauss `5/5`), 5.8–7× leading speedup, removes `5–13×` extreme-bin starvation.
  - **CIFAR-10 $N=5\text{k}$ (3 fresh seeds `201–203`)**: On U-Net, `Annealed MSNR` beats static `Min-SNR-5` on `3/3` seeds (`KID 0.0531 → 0.0381 ± 0.0039`, `Cov 30.3% → 40.2%`) and edges out pure `EDM` (`0.0389 ± 0.0019`, `2/3` seeds); on `DiT-S/4`, it beats `EDM` `3/3` (`0.0459 → 0.0327 ± 0.0031`, `Cov 32.4% → 39.8%`) and `Min-SNR-5` `2/3` (`0.0334 ± 0.0005`), attaining the best cross-architecture average (`KID 0.0354` vs `0.0424` EDM / `0.0432` Min-SNR-5; `Cov 40.0%` vs `37.0%`/`34.7%`), while still trailing pure EDM slightly on scalar `R_test` (`0/3` seeds) and U-Net Coverage (`40.2%` vs `41.6%`).

## Slide 8. Prospective Forecasting: Why 1-Step JVP Fails Magnitude & How $K=50$ Shadow Fixes It (Fig. 5 & Table 6)
- **Locked confirmation**: Uncalibrated 1-step JVP fails RMSE in all 5 cohorts (`288–712` vs. `0.29–2.98` local trends) because positive constant-LR curvature cancels `54–94%` of each linear step; yet JVP beats local trends on secondary Spearman ordering in **4/5 cohorts** (`+0.28` to `+0.55`, vs. `-0.422` for 1-step `emp` on CIFAR forks).
- **Fresh-seed causal repair (`S-P`, 5 seeds)**:
  - `jvp_raw` (`394–615`), `shadow_K50_pow` (`13.6–19.8`), and even `jvp_causal_cal` (`0.689–0.813`) all fail to beat `zero_pred` (`0.588–0.737`).
  - **Only `shadow_K50_cal`** achieves positive $R^2$ across all 3 cohorts (`Exp 3 1a: 0.547 [5/5]`, `Exp 3 1b forks: 0.692 [5/5]`, `Exp 4 1a: 0.586 [4/5]`) and nearly triples window-1k `tau_cand` overfit corroboration (`5/25 → 14/25`, confirming `C1+C3`).
  - **Honest limit**: A single noisy 50-step rollout still loses to 1,000-step local trends on monotonic Exp. 4 Task 2 risk AUROC (`0.600` vs. `0.940`).

## Slide 9. Synthesis & Takeaways for DATA 8014
1. **Generalization = Compression; Memorization = De-compression**: Directly measured via $R_\epsilon(Z)$, MCR² $\Delta R_\epsilon$, $r_{\rm eff}$, and Voronoi Jacobian collapse on both synthetic and CIFAR-10 models.
2. **Architecture IS a Representation Bottleneck**: Removing U-Net's multi-scale skips matches DiT's mid-$\sigma$ effective rank (`32.1` vs `28.0`) and removes 61% of its pixel copying at matched parameters.
3. **Principled Practical Fixes with Clear Boundaries**: `Annealed MSNR` cures extreme-bin starvation; causal $\tau_{\rm cand}$ early stopping stops copying in fast-memorizing models (`31/31` synthetic, `26×` U-Net) without hurting generalizing controls (but shouldn't be applied blindly to slow-memorizing DiTs); $K=50$ calibrated shadow rollouts beat `zero_pred` where 1-step JVP cannot.

## Backup Slides (Q&A)
- **Zero-leakage test discipline**: 4 SHA-256 locked Shift C release files untouched; all extensions strictly on disjoint seeds `201–205` / `201–203` (`29/29` automated tests passing).
- **Sampler separation at fixed weights**: Heun-35 vs. Stochastic EDM (`69 NFE`, paired initial noise) lowers U-Net KID (`0.0372 → 0.0320`, 3/3) while raising DiT KID (`0.0451 → 0.0478`), illustrating De Bruijn's MSE-denoiser vs. reverse-sampler separation.
