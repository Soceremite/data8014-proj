# Experimental & Engineering Specification (`DATA 8014`, Rev. 2)

> **Revision 2 (Peer-Review Hardened)**: Fixes all 6 critical review findings prior to Day 1 launch — (1) overfitting sign & inline Adam optimizer-state probe, (2) exact trajectory-matched $\beta(\tau)$ acquisition-time scoring (fixing the factor-of-2 & mode-mixing mismatch), (3) explicit $x_0$-space vs. EDM $F$-space loss-weighting equivalence & unit test, (4) explicit prospective-prediction equations, 1 frozen primary metric, and strong validation-mode trend-extrapolation baseline, (5) zero-leakage `val_cal` split & statistical $\tau_{\rm mem}$ onset rule, and (6) real target-GPU benchmarking before choosing unconfounded 6/12/18-run CIFAR-10 tiers.

---

## 1. Audited Pitfalls & Mandatory Engineering Fixes

| # | Pitfall / Bug Identified | Mandatory Fix Locked Into This Spec |
| :-: | :--- | :--- |
| 1 | **Overfitting sign error & Adam offline probe impossibility**: for actual update $\Delta\theta = \theta_{k+1} - \theta_k$, $\Delta L_{\rm val} \approx \langle \nabla L_{\rm val}, \Delta\theta\rangle$ is **positive** (not negative!) when validation loss worsens; and Adam's actual step requires live $(m_k, v_k)$ moment buffers | Lock deterioration criterion to $\langle \nabla L_{\rm val}, \Delta\theta\rangle > 0$ (equivalently $\langle \nabla L_{\rm val}, \nabla L_{\rm train}\rangle < 0$ for plain SGD). Execute Exp 2 probes **inline during training** at preset checkpoints (cloning $\theta_k$ and snapshotting live $(m_k, v_k)$ in RAM — exact for Adam and zero extra optimizer disk cost!). |
| 2 | **Factor-of-2 & mode-mixing mismatch in acquisition time**: $\log(1/\rho)/\lambda_i$ is single-eigenmode *amplitude* decay, whereas squared error decays as $e^{-2\lambda_i \tau}$ (time $\log(1/\rho)/(2\lambda_i)$), and real data directions mix multiple eigenmodes with non-zero floor $E_v(\infty)$ | Never compare raw $\log(1/\rho)/\lambda_i$ directly against squared excess risk. Always solve the exact theoretical trajectory $\beta(\tau)$ (ODE / discrete GD) first, then evaluate the **identical projection, squared risk $E_v(\tau)$, and threshold rule** used in experiments. |
| 3 | **EDM residual MSE vs. $x_0$-space Min-SNR weighting confusion**: uniform MSE on EDM residual $F_\theta$ equals $w_{x_0}(\sigma) = 1/c_{\rm out}^2(\sigma)$ in $x_0$-space, NOT $w_{x_0}=1$ | Define **all loss weights strictly in $x_0$-space** as the single source of truth: $\mathcal{L} = \mathbb{E}[w_{x_0}(\sigma)\|D_\theta - x_0\|^2]$. When computed in $F$-space, multiply $\|F_\theta - F_{\rm target}\|^2$ by $w_F(\sigma) = c_{\rm out}^2(\sigma)\, w_{x_0}(\sigma)$, verified by unit test `test_x0_vs_F_space_equivalence` on identical batches (loss + gradients). |
| 4 | **$10^4\times$ input/loss conditioning blow-up & naive $H_D$ / NTK OOM** across $\sigma \in [10^{-2}, 10]$ | Standardize input $\tilde{x}_\sigma = x_\sigma/\sqrt{\sigma_{\rm data}^2 + \sigma^2}$; use noise-basis tensor-product `M1` Linear with block-diagonal $H_D \in \mathbb{R}^{650\times 650}$ (`<0.05 s`); use **mode-projected Jacobian / per-bin mode gradients** instead of full $(Bd)\times(Bd)$ NTK; report per-bin normalized excess risk $\Delta R_b/R_b$ alongside weighted loss. |
| 5 | **Underspecified prospective predictor & missing strong local baseline** | Lock explicit linear/exponential prospective predictor equations mapping $I^{\rm val}_{v, b\leftarrow a}(\tau)$ to $\widehat{\Delta E}_{v,b}(\tau\to\tau+H)$ (§5.4), freeze **one primary metric per task** after Pilot, and benchmark against **3 baselines** including **same-mode recent validation slope extrapolation** across 3 independent paired seeds reported individually. |
| 6 | **Test-set leakage in copy-detector calibration & missing $\tau_{\rm mem}$ statistical rule** | Split a dedicated **`val_cal`** partition out of the validation pool for 1% FPR calibration; keep the official/synthetic test set **100% locked** for independent final evaluation only. Define $\tau_{\rm mem}$ strictly via excess above background ($\hat p_{\rm copy} - p_0 \ge \delta_{\rm mem}$) + binomial significance ($p < 10^{-3}$) sustained for 3 consecutive checkpoints. |
| 7 | **Unbenchmarked GPU throughput & confounded 6-run CIFAR-10 grid** + raw $\theta(\tau)$ vs. EMA mismatch | Run `python scripts/check_env_5090.py --benchmark` on the actual target GPUs on Day 1 to measure true step/probe/Heun-sampling speeds before locking CIFAR-10 scope. Use clean **unconfounded factorial CIFAR-10 tiers** (6 runs = 1 arch × 2 weights × 3 seeds; 12 runs = 2 archs × 2 weights × 3 seeds). Evaluate all dynamics strictly on raw $\theta(\tau)$ (not EMA). |

---

## 2. Hardware, Benchmarking & Scoped Compute Policy

- **Critical Principle**: Do **not** commit to CIFAR-10 step counts or run counts from back-of-the-envelope guesses. On **Day 1**, run the built-in benchmark on the actual target server (`2 × RTX 5090`, PyTorch ≥ 2.7 / CUDA 12.8 `cu128`, `sm_120`):
  ```bash
  python scripts/check_env_5090.py --benchmark
  ```
  It empirically times:
  1. 64D MLP (`W=256`): training steps/s, 1 full 10-bin Exp 2 probe, and 5,000-sample 30-step Heun ODE generation;
  2. 32×32 Compact UNet (~3M params, BF16): training steps/s, 1 full 10-bin Exp 2 probe, and 5,000-image 35-step Heun ODE generation (`69` NFEs/image $\implies 345\text{K}$ image-forwards per checkpoint; note 20 checkpoints $\approx 6.9\text{M}$ single-image forwards!).
- **Dual-GPU Parallelism**: Use job-level parallelism (`CUDA_VISIBLE_DEVICES=0` and `1` for separate seeds/conditions; no DDP).
- **Storage Discipline**: Log scalars every 500 updates to Parquet/CSV. Run Exp 2 probes **inline during training** at **15–20 preset checkpoints** (saving raw model weights only, no optimizer states to disk $\implies$ keeps total disk `< 25 GB`).
- **Benchmark-Gated Experiment Tiers**:
  - **Tier A — Minimum Conclusive Synthetic Core (100% Mandatory, Works Even on Single 8 GB GPU)**: `Gauss-Spec` vs. `NonGauss-4thPair` + `M1` Linear & `M3` Trainable MLP (plus `M2` Fixed-Feature) $\to$ exact $\beta(\tau)$ trajectory + inline Exp 2 probe + EDM/$x_0$-Min-SNR/$qw$ interventions + Exp 4 calibrated $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ + 3-seed prospective evaluation vs. 3 baselines.
  - **Tier B1 — Clean Unconfounded CIFAR-10 Level 1 (6 Runs)**: `1 architecture (Compact UNet) × 2 weightings (EDM canonical vs. x0-Min-SNR-5) × 3 paired seeds` at fixed $N = 5{,}000$.
  - **Tier B2 — Clean Unconfounded CIFAR-10 Level 2 (12 Runs, if benchmark fits)**: `2 architectures (Compact UNet vs. Patch-MLP/ViT-lite) × 2 weightings × 3 paired seeds` at $N = 5{,}000$.
  - **Tier B3 — CIFAR-10 Scaling Contrast (18+ Runs, only if benchmark confirms comfortable overnight budget)**: Add $N \in \{1{,}000, 40{,}000\}$ memorization scaling (`+6` runs for 3 seeds each).

---

## 3. Datasets & Zero-Leakage Splits

### 3.1 64D Synthetic Distributions ($d = 64$, normalized $\frac{1}{d}\mathrm{tr}(\Sigma) = \sigma_{\rm data}^2 = 1$)
Forward corruption: $x_\sigma = x_0 + \sigma\epsilon$, $\epsilon \sim \mathcal{N}(0, I_{64})$, $\sigma \in [10^{-2}, 10]$ ($\mathrm{SNR} = \sigma_{\rm data}^2/\sigma^2 \in [10^{-2}, 10^4]$). All four distributions admit **exact closed-form $m^*(x_\sigma,\sigma) = \mathbb{E}[X_0 \mid X_\sigma = x_\sigma]$**:

1. **`Gauss-Spec` (Anisotropic Power-Law Gaussian)**: $\Sigma = U\Lambda U^\top$, $\lambda_k \propto k^{-\alpha}$ ($\alpha \in \{0.5, 1.5\}$), $\sum_k \lambda_k = 64$, random orthogonal $U$; $m^*(x_\sigma,\sigma) = \Sigma(\Sigma+\sigma^2 I)^{-1}x_\sigma$.
2. **`Gauss-LowRank` (Low-Rank Subspace Gaussian — `wang2026lowdim`)**: Signal rank $r \in \{8, 16\}$ holds 95% variance; orthogonal $64-r$ dimensions hold 5% isotropic floor.
3. **`NonGauss-4thPair` (Covariance-Matched Fourth-Cumulant Pair)**: Identical $(U, \Lambda)$ to `Gauss-Spec` ($\mathrm{Cov}(X_0) = \Sigma$ identically), with independent eigen-coordinates $Z'_j \sim \frac{1}{2}\mathcal{N}(+\mu_0, 1-\mu_0^2) + \frac{1}{2}\mathcal{N}(-\mu_0, 1-\mu_0^2)$ ($\mu_0=0.9$, $\kappa_4 = -2\mu_0^4 \approx -1.31$ vs. $0$). By rotational invariance of $\sigma\epsilon$, the 64D posterior decouples into 64 independent 1D closed-form mixtures rotated back by $U$:
   $$m^*(x_\sigma,\sigma) = U\left(\lambda_j^{1/2}\mathbb{E}\big[Z'_j \mid (U^\top x_\sigma)_j\big]\right)_{j=1}^{64}$$
4. **`GMM-Cross` (Cross-Coordinate Nonlinear GMM)**: $K = 8$ Gaussian components scaled to match total covariance $\frac{1}{d}\mathrm{tr}(\Sigma_{\rm tot}) = 1$, exact $O(Kd^2)$ closed-form posterior.

- **Zero-Leakage Synthetic Splits (Unit-Tested Disjointness)**:
  - **`train`**: Pilot $N = 5{,}000$; Exp 4 nested $N \in \{256, 1{,}024, 5{,}000\}$ + fresh population stream ($N=\infty$).
  - **`val_monitor`** ($3{,}000$ samples): Held-out risk monitoring, Exp 2 paired evaluation pool (1,024 fixed draws disjoint from update batches), and Pilot threshold selection.
  - **`val_cal`** ($2{,}000$ samples): **Dedicated strictly to copy-detector 1% FPR threshold calibration** (zero overlap with `train`, `val_monitor`, or `test`!).
  - **`test`** ($10{,}000$ samples): **100% locked until Day 9 final reporting** (used for final generalization metrics and independent check of realized copy-detector FPR).

### 3.2 CIFAR-10 Natural Image Transfer (`32×32×3`, per-channel standardized to mean 0, std 1 $\implies \sigma_{\rm data} = 1$)
- Partition the 50,000 official training images into **40,000 training pool** (nested $N = 1{,}000 \subset 5{,}000 \subset 40{,}000$) + **5,000 `val_monitor`** + **5,000 `val_cal`** (dedicated to copy-detector FPR calibration & validation KID/affinity reference pool).
- **Official 10,000-image test set**: **100% locked** until Day 9 final evaluation (never touched for calibration, model selection, or early stopping).

---

## 4. Model Specifications & Unified $x_0$-Space Weighting

### 4.1 EDM Preconditioning ($\sigma_{\rm data} = 1$)
$$c_{\rm in}(\sigma) = \frac{1}{\sqrt{\sigma^2+1}},\quad c_{\rm skip}(\sigma) = \frac{1}{\sigma^2+1},\quad c_{\rm out}(\sigma) = \frac{\sigma}{\sqrt{\sigma^2+1}},\quad c_{\rm noise}(\sigma) = \frac{1}{4}\ln\sigma$$
$$D_\theta(x_\sigma,\sigma) = c_{\rm skip}(\sigma)x_\sigma + c_{\rm out}(\sigma)F_\theta\!\big(c_{\rm in}(\sigma)x_\sigma, c_{\rm noise}(\sigma)\big)$$

| Model ID | Domain | Architecture & Parameterization | Params | Scientific Role |
| :--- | :--- | :--- | :---: | :--- |
| **`M1` Linear** | 64D | 10 unit-norm log-spaced RBF noise basis $e(\sigma)$; $D_\beta(x_\sigma,\sigma) = \sum_{m=1}^{10} e_m(\sigma)(W_m \tilde{x}_\sigma + b_m)$ (supports EDM-residual linear-in-$\beta$ form too) | ~41.6K<br>($H_D: 650\times 650$) | Exact ODE/GD trajectory baseline; 4th-cumulant negative control; fixed-span $e(\sigma)$ sharing control |
| **`M2a` Fixed-Hermite** | 64D | Degree 1–3 normalized Hermite features on top $r=16$ projections interacted with $e(\sigma)$ ($P \le 256$); linear readout $\beta \in \mathbb{R}^{P\times 64}$ | ~16.4K<br>($H_D: 256\times 256$) | Fixed-feature nonlinear recovery check |
| **`M2b` Frozen-MLP** | 64D | Frozen random 3-layer MLP ($W=256$) + linear readout $\beta \in \mathbb{R}^{256\times 64}$ | ~16.4K trainable | Direct lazy-kernel counterpart to `M3` |
| **`M3` Trainable MLP** | 64D | 4-layer Residual MLP (SiLU + LayerNorm + sinusoidal $\log\sigma$ conditioning) with EDM preconditioning; $W \in \{64, \mathbf{256}, 512\}$ | 20K / **230K** / 850K | Core neural denoiser |
| **`M4` Decoupled-MLP** | 64D | Compute-matched 4-layer MLP with 3 disjoint noise-interval heads (low / mid / high $\sigma$) | ~240K | Exp 3 low-sharing architecture & B+2 causal decoupling |
| **`M5a` Compact UNet** | CIFAR-10 | 3-level UNet (`32→16→8`), base ch `32`/`64`, ResBlocks + $\log\sigma$ FiLM + bottleneck attention, EDM preconditioning | ~2.5M / ~9M | Conv image diffusion backbone |
| **`M5b` Patch-MLP / ViT-lite** | CIFAR-10 | `4×4` patchify (64 tokens), dim `192`/`320`, depth `6`, AdaLN-$\log\sigma$, compute-matched to `M5a` | ~2.5M / ~9M | Non-conv image diffusion backbone |

### 4.2 Unified $x_0$-Space Loss Weighting (Eliminates EDM vs. Min-SNR Ambiguity)
All objectives are defined strictly in **$x_0$-space**:
$$\mathcal{L}(\theta) = \mathbb{E}_{x_0, \sigma \sim q, \epsilon}\!\left[w_{x_0}(\sigma)\,\|D_\theta(x_\sigma,\sigma) - x_0\|^2\right] = \mathbb{E}\!\left[\underbrace{c_{\rm out}^2(\sigma)\, w_{x_0}(\sigma)}_{w_F(\sigma)}\,\|F_\theta - F_{\rm target}\|^2\right]$$
where $F_{\rm target} = (x_0 - c_{\rm skip}(\sigma)x_\sigma)/c_{\rm out}(\sigma)$ and every $w_{x_0}$ is normalized so $\mathbb{E}_{\sigma\sim q}[w_{x_0}(\sigma)] = 1$:

1. **EDM Canonical Weighting** (baseline): $w_{x_0}^{\rm EDM}(\sigma) \propto 1/c_{\rm out}^2(\sigma) = (\sigma^2 + \sigma_{\rm data}^2)/(\sigma^2 \sigma_{\rm data}^2)$ $\iff$ **uniform $w_F(\sigma) \equiv 1$ in $F$-space**.
2. **Prediction-Consistent Min-SNR-5 ($x_0$-space)**: $w_{x_0}^{\rm MinSNR}(\sigma) \propto \min(\sigma_{\rm data}^2/\sigma^2, 5)$ $\iff$ **$w_F(\sigma) \propto c_{\rm out}^2(\sigma)\min(\sigma_{\rm data}^2/\sigma^2, 5)$ in $F$-space**.
3. **$qw$-Invariant Variance Control**: When shifting sampling $q_0 \to q_{\rm low}$, set $w'_{x_0}(\sigma) \propto \frac{q_0(\sigma)}{q_{\rm low}(\sigma)} w_{x_0}(\sigma)$ (normalized to $\mathbb{E}_{q_{\rm low}}[w'_{x_0}] = 1$) so $q_{\rm low}(\sigma) w'_{x_0}(\sigma) \equiv q_0(\sigma) w_{x_0}(\sigma)$ pointwise.
4. *(Optional diagnostic contrast)* Raw uniform $x_0$-MSE $w_{x_0}^{\rm unif}(\sigma) = 1$ (explicitly labeled as high-$\sigma$-dominated contrast).

---

## 5. Three-Tier Verification, Experiment & Prospective Prediction Protocol

### 5.1 Tier 1 — Mandatory Unit Tests (`tests/test_core.py`, Day 1 Gate)
1. `test_posterior_exactness`: All 4 synthetic closed-form $m^*$ match $10^5$-sample Monte Carlo within relative error $< 10^{-3}$.
2. `test_ode_matches_gd`: `M1` & `M2a` under small-step Full-batch GD match exact ODE trajectory $\beta(\tau)$ and exact trajectory-evaluated $E_v(\tau)$ & $\frac{dR_*}{d\tau}$ within $< 10^{-4}$.
3. `test_x0_vs_F_space_equivalence`: On identical batches, computing $\mathcal{L}(\theta)$ in $x_0$-space with $w_{x_0}(\sigma)$ vs. $F$-space with $w_F(\sigma) = c_{\rm out}^2(\sigma) w_{x_0}(\sigma)$ yields identical scalar losses and parameter gradients (`atol < 1e-6`) for both EDM canonical and Min-SNR-5 weights.
4. `test_weight_normalization_and_qw`: Assert $|\mathbb{E}_q[w_{x_0}] - 1| < 10^{-3}$ and $qw$-compensated expected objective matches baseline within $< 10^{-3}$.
5. `test_fixed_span_invariance`: Invertible transform of $e(\sigma)$ in `M1` preserves global optimum $D_{\beta^*}$ ($<10^{-5}$) while changing $H_D$ spectrum.
6. `test_split_disjointness`: Zero index overlap across `train`, `val_monitor`, `val_cal`, Exp2-eval buffer, and `test`.
7. `test_overfitting_sign_and_adam_probe`: Verify on a synthetic 2-point overfitting toy problem that $\Delta L_{\rm val} > 0 \iff \langle \nabla L_{\rm val}, \Delta\theta\rangle > 0$, and inline Adam probe matches an actual live Adam step to `< 1e-6`.

### 5.2 Tier 2 — Core Metrics for Experiments 1–4
- **Exp 1 (Exact Trajectory-Matched Mode Acquisition)**:
  - Compute mode excess risk $E_v(\tau) = \mathbb{E}[(v^\top(D_{\theta(\tau)} - m^*))^2]$ (plus nonlinear residual after removing best linear fit, and generated 4th-cumulant error).
  - For linear/fixed-feature theoretical comparison, compute exact $\beta(\tau)$ first, project through the **identical** risk functional $E_v^{\rm theory}(\tau)$, and extract $\tau_i$ via the **identical** 3-consecutive-checkpoint threshold rule (avoiding the $\frac{1}{\lambda_i}$ vs. $\frac{1}{2\lambda_i}$ and mode-mixing bug!).
- **Exp 2 (Inline Mode-Resolved Cross-Noise Influence)**:
  - Executed **inline during training** at 15–20 preset checkpoints: snapshot raw $\theta_\tau$ (and live Adam $(m_\tau, v_\tau)$ in RAM), take 1 update step restricted to noise bin $a \in \{1..10\}$, evaluate both $\Delta L_{b\leftarrow a}$ and **mode-resolved $\Delta E_{v, b\leftarrow a}$** on independent paired `train` and `val_monitor` batches vs. unchanged $\theta_\tau$.
  - Compare empirical tensor against first-order prediction $\langle \nabla E_{v, b}, \Delta\theta_a\rangle$ (where $\Delta\theta_a = -\eta \nabla L_a$ for SGD, or live preconditioned Adam step $\Delta\theta_{{\rm Adam}, a}$).
- **Exp 3 (Interventions)**:
  - Compare EDM canonical vs. $x_0$-Min-SNR-5, $q_0$ vs. $q_{\rm low}$, $qw$-invariant variance control, and architecture / 2×2 interaction at matched compute; re-measure Exp 1, Exp 2, Exp 4, and mode-projected Jacobian/NTK drift.
- **Exp 4 (Generalization, Overfitting, Calibrated Copying, Sample Quality)**:
  - Fixed sampler: 30–35 step Heun ODE generating $M = 5{,}000$ samples (or 2,048 on CIFAR-10 if benchmark dictates; locked in `DECISION_LOG.md`).
  - **$\tau_{\rm gen}$**: Held-out excess risk $R_*$ below Pilot-frozen threshold for 3 consecutive checkpoints.
  - **$\tau_{\rm over}$**: Validation/population risk $R_*$ increases for **3 consecutive checkpoints** while training loss decreases; cross-check against $\frac{dR_*}{d\tau} > 0$ and **$\langle \nabla L_{\rm val}, \Delta\theta\rangle > 0$** (note positive sign!).
  - **$\tau_{\rm mem}$ (Zero-Leakage Calibrated Copy Detector)**:
    - Search **full training set** for nearest-neighbor ratio $r_{\rm NN}(\hat x) = d_1(\hat x) / d_2(\hat x)$.
    - Calibrate threshold $\tau_{\rm copy}$ strictly on **`val_cal`** to target $p_0 = 1\%$ background FPR (verify recall by inserting 5% exact + perturbed training samples; report realized FPR on locked `test` only at final evaluation).
    - Declare $\tau_{\rm mem}$ at the first checkpoint where **both** hold for **3 consecutive checkpoints**: (a) excess copy rate $\hat p_{\rm copy}(\tau) - p_0 \ge \delta_{\rm mem}$ (e.g. $\delta_{\rm mem} = 0.02$, i.e. $\ge 3\%$ vs. $1\%$ background, frozen in Pilot), **and** (b) one-sided binomial test against $H_0: p \le p_0$ has $p < 10^{-3}$.
  - **Sample Quality**: Synthetic covariance/4th-cumulant error + RBF-MMD; CIFAR-10 KID, Coverage, Train/Val Affinity with **equal reference-pool sizes** (`val_cal` during Pilot; locked `test` for final table).

### 5.3 Tier 3 — Explicit Joint Prospective Prediction Test (Frozen Before 3-Seed Confirmation)
At checkpoint $\tau$ with Pilot-frozen forecast horizon $H = \Delta\tau$ steps:
1. **Explicit Cross-Noise Predictor Formula**:
   - **Baseline trajectory forecast**: Using held-out mode-resolved influence tensor $I^{\rm val}_{v, b\leftarrow a}(\tau)$ and bin sampling weights $q_a$, compute predicted per-step mode-error velocity:
     $$\hat{v}_{v, b}(\tau) = \sum_{a=1}^{10} q_a\, I^{\rm val}_{v, b\leftarrow a}(\tau)$$
   - **Prospective intervention response forecast** (predicting a new $(q^{(1)}, w^{(1)})$ regime from baseline $(q^{(0)}, w^{(0)})$ probes before running it):
     $$\hat{v}^{(1)}_{v, b}(\tau) = \sum_{a=1}^{10} q^{(1)}_a \frac{w^{(1)}_a}{w^{(0)}_a}\, I^{\rm val,(0)}_{v, b\leftarrow a}(\tau)$$
     (for Adam, pass reweighted gradient into the live Adam preconditioner).
   - **Horizon mapping** (Pilot chooses **one** form and freezes it in `DECISION_LOG.md`):
     - Log-exponential form: $\widehat{\log(E_{v,b}(\tau+H)/E_{v,b}(\tau))} = H \cdot \hat{v}_{v,b}(\tau) / E_{v,b}(\tau)$, or linear form $\widehat{\Delta E}_{v,b} = H \cdot \hat{v}_{v,b}(\tau)$.
   - **Overfitting risk-direction forecast**: $\widehat{\Delta R}_*(\tau \to \tau+H) = H \sum_b w_{{\rm eval}, b} \sum_a q_a \Delta L^{\rm val}_{b\leftarrow a}(\tau)$ (cross-checked with $H \cdot \langle\nabla L_{\rm val}(\tau), \overline{\Delta\theta}(\tau)\rangle$).
2. **One Frozen Primary Metric per Task** (plus secondary diagnostics):
   - **Task 1 (Mode-rate & intervention prediction)**: **Primary = RMSE of predicted $\log(E_{v,b}(\tau+H)/E_{v,b}(\tau))$** (secondary: Spearman $\rho$, $R^2$).
   - **Task 2 (Risk deterioration / overfitting warning)**: **Primary = AUROC of predicting $\mathbb{I}[\Delta R_*(\tau \to \tau+H) > 0]$** (secondary: lead-time error to $\tau_{\rm over}$).
3. **Three Mandatory Baselines (Evaluated Individually on Each of 3 Independent Paired Seeds + Mean ± Std)**:
   - **Baseline 1**: Recent training-loss slope;
   - **Baseline 2**: Naive scalar training gradient similarity (no mode resolution, no held-out split);
   - **Baseline 3 (Strong Local Trend Baseline)**: **Same validation-mode local slope extrapolation** fitted to the most recent $m = 3$ validation checkpoints of $E_{v,b}$ (isolates the exact marginal predictive gain added by cross-noise information!).
