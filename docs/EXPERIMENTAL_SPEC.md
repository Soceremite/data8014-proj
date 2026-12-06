# Experimental & Engineering Specification (`DATA 8014`)

This specification resolves all mathematical, numerical, hardware, dataset, model, and testing details so Shifts A, B, and C can implement against a single unambiguous contract.

---

## 1. Seven Audited Pitfalls & Mandatory Engineering Fixes

| # | Pitfall / Bug Found During Audit | Mandatory Fix Locked Into This Spec |
| :-: | :--- | :--- |
| 1 | **$10^4\times$ loss & $H_D$ conditioning blow-up across $\sigma \in [10^{-2}, 10]$** under raw $x_0$-MSE with unnormalized $x_\sigma$ | Always normalize inputs $\tilde{x}_\sigma = x_\sigma / \sqrt{\sigma_{\rm data}^2 + \sigma^2}$; use EDM skip/out preconditioning for neural models (and optional EDM-residual form for linear/fixed-feature, which preserves exact quadratic ODE); report **per-bin relative excess risk** $\Delta R_b / R_b$ alongside weighted total loss. |
| 2 | **Single-matrix linear model $W x_\sigma + b$ cannot represent $\sigma$-dependent Gaussian Bayes denoiser**; naive unfactored $H_D \in \mathbb{R}^{40960\times 40960}$ OOMs (~13 GB) | Use **noise-basis tensor-product linear model** $D_\beta(x_\sigma,\sigma) = \sum_{m=1}^{10} e_m(\sigma)(W_m \tilde{x}_\sigma + b_m)$ with shared feature map $\phi(z) = e(\sigma)\otimes[\tilde{x}_\sigma;1] \in \mathbb{R}^{650}$. Then $H_D$ is block-diagonal with a single $650\times 650$ block (eigendecomposition `< 0.05 s`) and cleanly enables fixed-span $e(\sigma)$ ablations. |
| 3 | **Full output-vector empirical NTK OOMs** ($256 \times 64 = 16{,}384$ outputs $\to >1$ GB/ckpt) | Compute **mode-projected Jacobian / per-bin mode gradients** $g_{v,b} = \nabla_\theta E_{v,b}$ (10 bins × 8 modes = 80 backward passes, `< 0.5 s`, negligible VRAM), directly matching `proposal/README.txt` directional-sensitivity probes. |
| 4 | **Unbounded Cartesian CIFAR-10 grid (>100 runs) risks schedule blow-up** | Even on 2× RTX 5090, prioritize a **Tiered CIFAR-10 Run Matrix**: 6–10 mandatory transfer runs first (~1.5–2h), expanding to full 30–40 run matrix (~5–7h overnight) only once Pilot thresholds freeze on Day 8. |
| 5 | **Mixing EMA weights with raw training weights $\theta(\tau)$** breaks correspondence with gradient flow, Exp 2 gradient inner products, and $\frac{dR_*}{d\tau}$ | Evaluate all Core dynamics (Exp 1–4) strictly on **raw weights $\theta(\tau)$** (constant LR baseline). Log EMA only as an explicit secondary ablation in CIFAR-10 Appendix if desired. |
| 6 | **Running C+1 online adaptive scheduling on heavy CIFAR-10 sweeps during Day 10** risks delaying paper writing | Scope **C+1** to **64D synthetic** first (~30 min total for 3 seeds × 4 methods), adding a single 5k CIFAR-10 verification run only if Day 10 finishes ahead of schedule. |
| 7 | **Saving full checkpoints + Adam state every 500 steps** blows up disk space (>100 GB) | Log scalars every 500 steps to Parquet/CSV; save **model weights only** (no optimizer state) at **18–20 preset log+linear checkpoints** (total disk ~15–30 GB). |

---

## 2. Hardware, Compute & Storage Budget

### Target Setup: **2 × NVIDIA RTX 5090 (2 × 32 GB GDDR7 = 64 GB VRAM)**
- **Critical Environment Requirement**: RTX 5090 uses Blackwell architecture (`sm_120`). Install **PyTorch ≥ 2.7 / 2.8 with CUDA 12.8 (`cu128`)** and run `python scripts/check_env_5090.py` on Day 1.
- **Parallelism Rule**: Use **job-level parallelism** (`CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1` running separate seeds/configs concurrently). Do **NOT** use DDP (single-run VRAM `< 6 GB`; job-level parallelism gives true 2× throughput and exact determinism).
- **Runtime Estimates on 2 × RTX 5090 (BF16 + `torch.compile`)**:
  - Full 64D synthetic Core + 3 seeds + A+1/A+2 + B+2 + C+1/C+2: **~30–60 min total wall-clock** (~3–5 GB disk).
  - 1 full CIFAR-10 run (50k–100k updates, 3M–5M params, 20 checkpoints × 5k Heun ODE samples + Exp 2 probe): **~12–20 min per GPU** $\implies$ **5–8 runs/hour across 2 GPUs** (~5–7h wall-clock for 30–40 run full matrix).
- **Recommended Disk Free Space**: **≥ 50 GB** (all checkpoints & logs stay in `~15–30 GB`).

### Fallback Reference (If Any Member Runs Locally Without 5090)

| Tier | Scope | Minimum GPU | Est. Wall-Clock | Disk |
| :--- | :--- | :--- | :--- | :--- |
| Tier 1 | Synthetic Core only | 8-core CPU or 6–8 GB GPU (3060/4060/T4) | 1–1.5h GPU (4–6h CPU) | 3–5 GB |
| Tier 2 | Synthetic Core + A+/B+2/C+ | 8–16 GB GPU (3060/4060/T4) | 2.5–4h | 5–8 GB |
| Tier 3 | Dual Pillar (+ CIFAR-10 6–10 runs) | 16–24 GB GPU (T4/3090/4090) | 2.5–8h | 12–20 GB |
| **Tier 4 (Ours)** | **Full Dual Pillar + All Extensions (30–40 CIFAR-10 runs)** | **2 × RTX 5090 (64 GB)** | **~6–8h total** | **20–35 GB** |

---

## 3. Datasets & Exact Splits

### 3.1 64D Synthetic Distributions ($d = 64$, normalized so $\frac{1}{d}\mathrm{tr}(\Sigma) = \sigma_{\rm data}^2 = 1$)
Forward corruption: $x_\sigma = x_0 + \sigma\epsilon$, $\epsilon \sim \mathcal{N}(0, I_{64})$, $\sigma \in [10^{-2}, 10]$ (SNR spans $[10^{-2}, 10^4]$). All four distributions have **exact closed-form posterior means $m^*(x_\sigma, \sigma) = \mathbb{E}[X_0 \mid X_\sigma = x_\sigma]$**:

1. **`Gauss-Spec` (Anisotropic Power-Law Gaussian)**
   - $X_0 \sim \mathcal{N}(0, \Sigma)$, $\Sigma = U \Lambda U^\top$, $\lambda_k \propto k^{-\alpha}$ with $\alpha \in \{0.5, 1.5\}$, normalized to $\sum_{k=1}^{64}\lambda_k = 64$, random orthogonal rotation $U$.
   - Exact posterior: $m^*(x_\sigma, \sigma) = \Sigma(\Sigma + \sigma^2 I)^{-1} x_\sigma$.
2. **`Gauss-LowRank` (Low-Rank Subspace Gaussian — links to `wang2026lowdim`)**
   - Signal rank $r \in \{8, 16\}$ carries 95% of total variance; remaining $64-r$ orthogonal coordinates carry 5% isotropic floor (prevents singular covariance).
   - Exact posterior: same closed-form Gaussian formula.
3. **`NonGauss-4thPair` (Covariance-Matched Fourth-Cumulant Pair — core Exp 1 control)**
   - Paired directly with `Gauss-Spec` using the **identical eigenbasis $U$ and eigenvalues $\Lambda$** ($\mathrm{Cov}(X_0) = \Sigma$ identically!).
   - Latent eigen-coordinates $Z'_j \stackrel{\rm i.i.d.}{\sim} \frac{1}{2}\mathcal{N}(+\mu_0, 1-\mu_0^2) + \frac{1}{2}\mathcal{N}(-\mu_0, 1-\mu_0^2)$ with $\mu_0 = 0.9$, giving unit variance and excess kurtosis $\kappa_4 = -2\mu_0^4 \approx -1.31$ (vs. $0$ for Gaussian).
   - Because isotropic noise $\sigma\epsilon$ is rotation-invariant, $Y_\sigma = U^\top X_\sigma = \Lambda^{1/2} Z' + \sigma\tilde\epsilon$ decouples across all 64 coordinates:
     $$m^*(x_\sigma, \sigma) = U \left(\lambda_j^{1/2} \mathbb{E}\big[Z'_j \mid (U^\top x_\sigma)_j\big]\right)_{j=1}^{64}$$
     where each 1D conditional mean is a 2-term closed-form Gaussian-mixture posterior (machine precision, $O(d)$ speed).
4. **`GMM-Cross` (Cross-Coordinate Nonlinear Gaussian Mixture)**
   - $X_0 \sim \sum_{k=1}^{8} \pi_k \mathcal{N}(\mu_k, \Sigma_k)$ scaled to match total covariance $\Sigma_{\rm tot} = \sum_k \pi_k(\Sigma_k + \mu_k\mu_k^\top)$ with $\frac{1}{d}\mathrm{tr}(\Sigma_{\rm tot}) = 1$.
   - Exact posterior: $\tilde\pi_k(x_\sigma) \propto \pi_k \mathcal{N}(x_\sigma; \mu_k, \Sigma_k + \sigma^2 I)$, $m^*(x_\sigma,\sigma) = \sum_k \tilde\pi_k(x_\sigma)[\mu_k + \Sigma_k(\Sigma_k+\sigma^2 I)^{-1}(x_\sigma - \mu_k)]$.

- **Strict Disjoint Splits (Seeded & Unit-Tested)**:
  - **Train**: Pilot $N = 5{,}000$; Exp 4 nested sizes $N \in \{256, 1{,}024, 5{,}000\}$ + **fresh population stream ($N = \infty$)**.
  - **Validation**: $N_{\rm val} = 5{,}000$ disjoint draws (includes a dedicated fixed 1,024-sample paired eval buffer for Exp 2, strictly disjoint from Exp 2 update batches).
  - **Test / Population Reference**: $N_{\rm test} = 10{,}000$ disjoint draws (locked for final metrics & copy-detector FPR calibration).

### 3.2 CIFAR-10 Natural Image Transfer (`32×32×3`, standardized per-channel to mean 0, std 1 $\implies \sigma_{\rm data} = 1$)
- Partition the 50,000 official training images into a **disjoint 10,000-image stratified validation pool** and a **40,000-image training pool**.
- Construct **nested training subsets**: $N = 1{,}000 \subset 5{,}000 \subset 20{,}000 \subset 40{,}000$.
- **Official 10,000-image test set**: strictly locked until final Day 9 evaluation.

---

## 4. Exact Model Specifications

All EDM-preconditioned models use $\sigma_{\rm data} = 1$ with:
$$c_{\rm in}(\sigma) = \frac{1}{\sqrt{\sigma^2 + 1}}, \quad c_{\rm skip}(\sigma) = \frac{1}{\sigma^2 + 1}, \quad c_{\rm out}(\sigma) = \frac{\sigma}{\sqrt{\sigma^2 + 1}}, \quad c_{\rm noise}(\sigma) = \frac{1}{4}\ln\sigma$$
$$D_\theta(x_\sigma, \sigma) = c_{\rm skip}(\sigma) x_\sigma + c_{\rm out}(\sigma) F_\theta\!\left(c_{\rm in}(\sigma) x_\sigma,\, c_{\rm noise}(\sigma)\right)$$

| ID | Domain | Architecture Details | Params | Role |
| :--- | :--- | :--- | :---: | :--- |
| **`M1` Linear** | 64D | 10 unit-norm log-spaced RBF noise basis functions $e(\sigma) \in \mathbb{R}^{10}$; $D_\beta(x_\sigma,\sigma) = \sum_{m=1}^{10} e_m(\sigma)(W_m \tilde{x}_\sigma + b_m)$ (also supports EDM-residual linear-in-$\beta$ variant) | ~41.6K<br>($H_D: 650\times 650$) | Exact ODE/GD baseline; 4th-cumulant negative control; fixed-span $e(\sigma)$ sharing ablation |
| **`M2a` Fixed-Hermite** | 64D | Degree 1–3 normalized Hermite polynomials on top $r=16$ signal/random projections interacted with $e(\sigma)$ ($P \le 256$ total features); trainable linear readout $\beta \in \mathbb{R}^{P\times 64}$ | ~16.4K<br>($H_D: 256\times 256$) | Fixed-feature nonlinear recovery check |
| **`M2b` Frozen-MLP** | 64D | Frozen random 3-layer MLP ($W=256$) feature extractor + trainable linear readout $\beta \in \mathbb{R}^{256\times 64}$ | ~16.4K trainable | Direct frozen-kernel counterpart to trainable `M3` |
| **`M3` Trainable MLP** | 64D | 4-layer Residual MLP (SiLU + LayerNorm + sinusoidal $\log\sigma$ FiLM/concat) with EDM preconditioning; widths $W \in \{64, \mathbf{256}, 512\}$ | 20K / **230K** / 850K | Core neural denoiser (Exp 1–4, A+1, A+2, C+1, C+2) |
| **`M4` Decoupled-MLP** | 64D | Compute-matched 4-layer MLP splitting $\sigma \in [10^{-2}, 10]$ into 3 disjoint noise-interval output heads (low / mid / high $\sigma$) | ~240K | Exp 3 low-sharing architecture & B+2 causal decoupling |
| **`M5a` Compact UNet** | CIFAR-10 | 3-level UNet (`32→16→8`), base channels `32` (Pilot) / `64` (Wide), ResBlocks + $\log\sigma$ FiLM + bottleneck self-attention, EDM preconditioning | ~2.5M / ~9M | Convolutional image diffusion backbone |
| **`M5b` Patch-MLP / ViT-lite** | CIFAR-10 | `4×4` patchify (64 tokens), dim `192` (Pilot) / `320` (Wide), depth `6`, MLP-Mixer or attention blocks with AdaLN-$\log\sigma$, compute-matched to `M5a` | ~2.5M / ~9M | Non-convolutional image diffusion backbone |

---

## 5. Training, Probing & 3-Tier Testing Protocol

### 5.1 Noise Bins, Weightings & Optimizers
- **10 Fixed Log-Spaced Noise Bins**: $B_1, \dots, B_{10}$ partitioning $\log_{10}\sigma \in [-2, 1]$.
- **Noise Sampling $q(\sigma)$**: Baseline log-uniform vs. low-noise-focused $q_{\rm low}$ (e.g., truncated LogNormal centered at $\sigma = 0.25$).
- **Loss Weighting $w(\sigma)$**:
  - Baseline uniform (under EDM residual scale) vs. prediction-consistent **Min-SNR-5** ($w(\sigma) \propto \min(\sigma_{\rm data}^2/\sigma^2, 5)$).
  - **Strict Normalization**: $\mathbb{E}_{\sigma\sim q}[w(\sigma)] = 1$ verified numerically in unit tests.
  - **$qw$-Invariant Variance Control**: When switching $q_0 \to q_{\rm low}$, set $w'(\sigma) = \frac{q_0(\sigma)}{q_{\rm low}(\sigma)} w_0(\sigma)$ (renormalized) so $q_{\rm low}(\sigma) w'(\sigma) \equiv q_0(\sigma) w_0(\sigma)$ pointwise!
- **Training Schedule & Checkpoints**:
  - Synthetic: 20k–30k steps (batch 256, constant LR; plus Full-batch GD / SGD / Adam comparisons).
  - CIFAR-10: 50k–100k steps (batch 128–256, BF16 + `torch.compile`, constant LR with short warmup).
  - Scalar metrics logged every **500 updates**; **18–20 model-only checkpoints** saved on a log+linear grid (e.g., `0, 50, 100, 250, 500, 1k, 2k, 5k, 10k, 15k, 20k, ..., T_max`).

### 5.2 Tier 1 — Mandatory Unit Tests (`tests/test_core.py`, Day 1 Gate)
1. `test_posterior_exactness`: All 4 synthetic closed-form $m^*$ match $10^5$-sample Monte Carlo estimator within relative error $< 10^{-3}$.
2. `test_ode_matches_gd`: `M1` & `M2a` under small-step Full-batch GD match analytical ODE $\beta(\tau)$ and $\frac{dR_*}{d\tau}$ within $< 10^{-4}$.
3. `test_weight_normalization_and_qw`: Assert $|\mathbb{E}_q[w] - 1| < 10^{-3}$ and $qw$-compensated expected objective matches baseline within $< 10^{-3}$.
4. `test_fixed_span_invariance`: Verify invertible transformation of $e(\sigma)$ in `M1` leaves global optimum $D_{\beta^*}$ invariant ($< 10^{-5}$) while changing $H_D$ spectrum.
5. `test_split_disjointness`: Assert zero index overlap across Train, Val, Exp2-Eval, and Test pools.

### 5.3 Tier 2 — Core Metrics for Experiments 1–4
- **Exp 1 (Mode Acquisition)**:
  - Mode excess risk: $E_v(\tau) = \mathbb{E}[(v^\top (D_{\theta(\tau)} - m^*))^2]$ across eigenmodes $v_i$;
  - Nonlinear error after regressing out optimal linear component;
  - Generated 4th-cumulant error (from 5,000 Heun ODE samples);
  - Acquisition time $\tau_i(\rho)$: first checkpoint where $E_{v_i}(\tau)/E_{v_i}(0) \le \rho$ holds for **3 consecutive checkpoints**;
  - CIFAR-10 proxies: fixed PCA subspace modes & 2D-Fourier radial frequency bands.
- **Exp 2 (Mode-Resolved Cross-Noise Influence)**:
  - At each saved checkpoint $\tau$, clone $\theta_\tau \to \theta'$, take 1 step on noise bin $a$, measure both $\Delta L_{b\leftarrow a}$ and **mode-resolved $\Delta E_{v, b\leftarrow a}$** on independent paired train & validation draws vs. unchanged clone.
  - Compare empirical tensor against SGD first-order prediction $-\eta\langle\nabla E_{v,b}, \nabla L_a\rangle$ (and actual preconditioned update inner product for Adam) via Pearson/Spearman correlation and cosine error.
- **Exp 3 (Interventions)**:
  - Re-measure Exp 1 $\tau_i$ ratios, Exp 2 influence shifts, Exp 4 $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ shifts, and mode-projected Jacobian/NTK drift; log parameter count & compute.
- **Exp 4 (Generalization, Overfitting, Calibrated Copying, Sample Quality)**:
  - Fixed sampler: **30–35 step Heun 2nd-order ODE** generating 5,000 samples (B+2 varies ODE vs. SDE churn & step counts at fixed overfitted checkpoint).
  - $\tau_{\rm gen}$: excess risk $R_*$ (or held-out proxy) below Pilot-frozen threshold for 3 consecutive evals.
  - $\tau_{\rm over}$: **3 consecutive evals** where $R_*$ / val loss deteriorates while train loss decreases; cross-check against $\frac{dR_*}{d\tau} > 0$ and $\langle\nabla L_{\rm val}, \Delta\theta\rangle < 0$.
  - $\tau_{\rm mem}$ (**Calibrated Copy Detector**): Search **full training set** for nearest-neighbor ratio $r_{\rm NN}(\hat{x}) = d_1(\hat{x}) / d_2(\hat{x})$ (Euclidean on 64D; L2 + Inception/CLIP embedding on CIFAR-10). Calibrate threshold $\tau_{\rm copy}$ at **1% false-positive rate** using independent $N_{\rm test}$ draws; verify recall by inserting 5% exact + Gaussian-perturbed training examples into generated sets.
  - Distributional quality: Synthetic covariance error, 4th-cumulant error, RBF-MMD; CIFAR-10 **KID, Coverage, and Train/Val Affinity** computed with **strictly equal reference-pool sizes** (e.g., 5,000 vs. 5,000).

### 5.4 Tier 3 — Joint Prospective Prediction Test (Day 9 Confirmation Criterion)
Using Pilot-frozen thresholds & forecast horizon $\Delta\tau$ on **independent 3-seed Confirmation runs**:
1. **Future Mode-Rate & Intervention Forecast**: Predict $\Delta E_v(\tau \to \tau+\Delta\tau)$ and relative speedup rankings across Exp 3 interventions using held-out mode-resolved cross-noise influence & $H_D$/Jacobian predictors (evaluate Spearman $\rho$, $R^2$, RMSE).
2. **Population-Risk Turning-Point Forecast**: Predict sign of $\Delta R_*(\tau \to \tau+\Delta\tau)$ and early warning lead-time for $\tau_{\rm over}$ (evaluate AUROC / F1 / lead-time error).
3. **Mandatory Baselines**: Compare head-to-head (paired-seed mean ± std) against:
   - **Baseline 1**: Recent training-loss slope;
   - **Baseline 2**: Naive total-loss gradient similarity $\langle \nabla L_{\rm train}, \nabla L_{\rm train}\rangle$ / scalar cross-bin loss inner product without mode resolution or held-out split.
