# Siyi Qian's Independent Controlled Studies & Reference Audits (`codex/siyi`)

> **Integration mode**: Lightweight essence integration (**Scheme A**). Full raw logs, 488 `.npz` trajectories, 2,408 CSVs, and 178 plots (`189.74 MB`, 4,457 files across 21 commits ending at `ad35bee`) remain cleanly archived on branch `origin/codex/siyi` without bloating `shift-d`. This document records the verified findings, seed isolation, and exact numbers distilled into the unified final report ([`paper/main.pdf`](../paper/main.pdf)) and presentation ([`paper/slides.pdf`](../paper/slides.pdf), [`docs/DATA8014_Final_Presentation.pptx`](DATA8014_Final_Presentation.pptx)).

---

## 1. Provenance, Scope & Zero-Leakage Audit

- **Author & Branch**: Siyi Qian (`siyi chien`), branch `origin/codex/siyi` (branched from `bcf09bb`, 21 commits `ed14791..ad35bee`).
- **Locked-file integrity**: Zero modifications to all 4 SHA-256 locked confirmation files (`results/confirmation/test/manifest.json`, `docs/PILOT_FREEZE.json`, `scripts/run_shift_c.py`, `src/analysis/prospective_eval.py`), `paper/`, or core shared models.
- **Default setup**: 64D synthetic data (`N=5,000`, batch 64, Adam `1e-3`, direct $x_0$ MSE on 4-block residual MLP width 256, plus 1D circular CNN kernel-9, linear time-interpolated models, and width/depth/norm ablations), certified under a strict **1% native train & validation loss plateau gate** (last-30% three-window drift and log-trend change all $<1\%$, initialized from scratch with empty Adam state).
- **Seed isolation**: Independent fresh seeds `301–305` (convergence/reference protocol), `401–406` (Part I–IV scale, recovery, cross-noise, representation), `501–503` (joint width/representation/memorization & single-coordinate non-Gaussian strength), and `611–613` (Fourier frequency-vs-power decoupling). The only use of seeds `101–105` was a read-only `val_target` reference-baseline audit (`results/siyi_m3_check`), with zero test-set tuning.

---

## 2. Five Verified Findings Distilled into the Unified Paper & Deck

### 2.1 Reference-Baseline Audit of Apparent Neural Spectral Inversion (`results/siyi_m3_check`, `docs/SIYI_DESIGN_REVIEW.md`, `docs/SIYI_AXIS.md`)
- **Critical scientific correction**: Measuring half-time $\tau_{50}$ relative to **step-0 error** produced the apparent reversal in shared EDM neural M3 (**86 steps** for top-4 modes vs. **20 steps** for bottom-32 tail modes, seeds `101–105`).
- **Root cause**: Random output-layer initialization adds noise on top of the EDM skip connection, inflating tail step-0 error to **2.55×** the EDM skip baseline (`risk_over_skip = 2.549` median on seeds `301–305`). At step 20, tail error is still **1.076×** worse than the trivial EDM skip baseline—so the 20-step halving merely washes out random output noise rather than acquiring tail features.
- **Controlled reversal**:
  - Anchoring $\tau_{50}$ to the fixed **EDM skip baseline error** flips the order back to **108 steps (top-4) vs. 326 steps (bottom-32)** (5/5 seeds `101–105`).
  - **Zero-initializing the output layer** (`zero` weights and bias) yields **122 steps (top-4) vs. 428 steps (bottom-32)** (5/5 seeds).
  - Orthogonal basis rotation vs. coordinate-aligned covariance (`docs/SIYI_AXIS.md`, seeds `401–403`) preserves head–tail separation on M3 (`0.00582/0.05588` vs. `0.00532/0.05092` at 10k).

### 2.2 SNR Unifies Scale Effects, While Feature Scale & Optimization Extend Beyond Exposure Counts (`docs/SIYI_SYNTHESIS_RESULTS.md`, `docs/SIYI_RECOVERY_RESULTS.md`)
- **Three-mechanism conceptual framework**: Single-step task progress is organized into **Signal Availability ($A_i$)** × **Training Allocation ($q_k w_k$)** × **Learning Efficiency ($K_i$)**, with a distribution-unified **effective training exposure** $E_i(u,K)$ (fraction of draws where the Bayes posterior explains $\ge 50\%$ of directional variance; equivalent to $\mathrm{SNR}\ge 1$ for Gaussians).
- **Matched data–noise scaling**: Scaling data std by `0.5 / 1 / 2` at fixed $\sigma$ gives 10k normalized MSE `0.4692 / 0.3921 / 0.3174`; scaling $\sigma$ identically shrinks cross-scale spread by **99.2%** (`0.3934 / 0.3921 / 0.3923`), of which **99.3%** reflects Bayes floor alignment.
- **Six static VE sampling/schedule policies** (Linear, Cosine, High-biased, Exponential/log-uniform, Truncated Log-normal, Low-biased; seeds `401–403`): weak-mode $P(\mathrm{SNR}\ge 1)$ ranges from `0.35%` to `59.78%` and ranks 100–10k log-step mean error with exact **Spearman $\rho = -1.0$** in 3/3 seeds (with 79.0%–82.9% of Cosine/Linear excess tail error concentrated in the lowest 3 noise bins).
- **Beyond pure SNR counting**: On the standard spectrum, strong/weak $\mathrm{SNR}\ge 1$ exposure ratio is only **1.69×** (`62.97%` vs. `37.35%`), whereas observed $\le 0.10$ threshold time ratio is **66×** (`50` vs. `3,300` steps)—demonstrating that absolute MSE scale and optimization dynamics dominate simple exposure counts.

### 2.3 Fourier Power-vs-Frequency Decoupling & CNN Locality Limit (`docs/SIYI_FOURIER_RESULTS.md`)
- On 64D stationary periodic Gaussian signals (72 runs certified at 1%, seeds `611–613`), swapping low-frequency (`k=1..14`) and high-frequency (`k=18..31`) power between `1.8 / 0.2` and `0.2 / 1.8` at fixed total trace:
  - **MLP** ($\le 0.10$ persistent threshold) cleanly flips from **100 / 2,000** to **2,000 / 100** steps (flat spectrum: **150 / 150**).
  - **Local 1D circular CNN** (kernel 9, 1,297 params) also flips from **100 / 200** to **200 / 75** (flat: **100 / 100**).
- **Locality bottleneck**: Randomly permuting spatial input positions while keeping CNN parameters and initialization identical inflates weak-band residual error **17×** (`0.00792 → 0.13566`), proving that power governs ordering while architectural receptive field caps recoverability.

### 2.4 Exact-Multiset Noise-Order Reversal & Cross-Noise Interference (`docs/SIYI_CROSS_RESULTS.md`)
- Swapping 85/15 high-noise vs. low-noise bias across steps `0–400` and `400–800` so that all **51,200** $\sigma$ draws up to step 800 form an **identical multiset** (verified per seed) still yields divergent step-800 generated spectral error (**0.814** high-first vs. **2.259** low-first; weak-mode error `0.2405` vs. `0.2974`; 6/6 paired seeds degrade low-noise risk `0.0443 → 0.0929` when switching from low-noise to high-noise).
- Across **153/153** condition × seed × stage checkpoints, adjacent-bin gradient cosine exceeds distant-bin cosine (10k direct-$x_0$: `0.420` vs. `-0.008`). Updating solely on high-noise bin 9 for 20 steps increases low-noise region error by `+0.1194`, and virtual 1-step predictions agree in sign with actual 1-step changes on only **57.6%** of non-self pairs (independently corroborating Shift C's 1-step tangent breakdown).

### 2.5 Layer-Divergent Readout, Capacity-Scaled Memorization & Cross-Distribution Predictor Boundary (`docs/SIYI_JOINT_RESULTS.md`, `docs/SIYI_45_RESULTS.md`, `docs/SIYI_SYNTHESIS_EVIDENCE.md`)
- On 8-class 64D GMM (20% between-class variance, direct $x_0$, seeds `501–503`, Heun-30 strong-neighbor ratio $d_1/d_2 < 1/3$):
  - **Mid-noise readout gain**: At bin 6 ($\sigma\approx 1.40$), Block-2 linear probe beats noisy input by **+8.46 pp** (`72.69% → 81.15%`; independent 4,096-sample replication `+7.09 pp`), whereas at 50%/80% class separation low-noise inputs saturate near 100% (no universal absolute-accuracy mid-noise peak).
  - **Width accelerates memorization 5.33×**: At $N=256$ under identical sampling, widening $128 \to 256 \to 384$ drops 50% strong-hit onset from **16,000 → 4,500 → 3,000 steps**.
  - **Layer-divergent evolution on the same weights**: From 2k to 30k steps on $W=256, N=256$, strong-neighbor hits surge `12.01% → 99.41%` while **Block-2 class readout still rises +1.22 pp** and **pre-output last-layer readout falls −1.93 pp** (vs. $N=5,000$ non-memorizing control: `+5.76` and `+4.81 pp` in both layers).
  - **Mid-noise halving & cross-distribution gap failure (negative boundaries)**: Halving mid-noise bins 4–7 (40% → 20%, with or without importance reweighting) delays 50% onset (`4.5k → 6.5k`) yet still reaches `98.5%–98.8%` at 30k with no stable advantage at matched validation MSE. Similarly, using train–val MSE gap $G$ predicts in-distribution GMM memorization with MAE `5.48 pp` (vs. `15.94 pp` by step), but collapses to **34.1–34.6 pp** out-of-distribution on spectral Gaussian / bimodal data.

---

## 3. Complementary Division Across Team Branches

| Dimension | `shift-d` (Yadong Liu + Wenzhe Wang Shifts A–D) | `codex/siyi` (Siyi Qian Independent Studies) |
| :--- | :--- | :--- |
| **Core Lens** | Representation compression vs. de-compression (MCR$^2$, effective rank, Voronoi collapse) + CIFAR-10 causal fixes | Signal Availability × Training Allocation × Learning Efficiency on 1%-loss-certified 64D direct-$x_0$ controls |
| **Unique Verified Evidence** | 390 locked runs (incl. 60 CIFAR-10 UNet vs. DiT) + 201 fresh-seed MCR$^2$, dual-skip surgery (`-61%` copy), annealed MSNR, $K{=}50$ shadow rollouts | Reference-baseline audit (`86/20 → 108/326`), 99.2% scale matching, Fourier power-vs-frequency flip, identical-multiset order reversal, GMM layer-divergent readout |
| **Archive Location** | Active branch `shift-d` (`paper/main.pdf`, `paper/slides.pdf`, `docs/DATA8014_Final_Presentation.pptx`) | Remote branch `origin/codex/siyi` (`docs/SIYI_SYNTHESIS_RESULTS.md`, `docs/Training_Dynamics_of_Diffusion_Models.pptx`) |
