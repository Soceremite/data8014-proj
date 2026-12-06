# Project Decision Log (Rev. 2)

This document records all **locked methodological decisions** — especially **Day 1 empirical GPU benchmarks** and **Pilot-frozen predictor forms, thresholds, and forecast horizons** — before running independent 3-seed Confirmation experiments.

---

## 1. Day 0 Architecture & Spec Commitments (Locked & Peer-Review Audited)

| Decision ID | Area | Locked Specification | Rationale |
| :--- | :--- | :--- | :--- |
| `D-001` | Forward Process & Scale | $x_\sigma = x_0 + \sigma\epsilon$, $\sigma \in [10^{-2}, 10]$, per-coordinate average variance $\sigma_{\rm data}^2 = 1$ | Aligns $\mathrm{SNR} \in [10^{-2}, 10^4]$ across synthetic and standardized CIFAR-10. |
| `D-002` | Preconditioning & Unified Weight Space | Normalized input $\tilde{x}_\sigma = x_\sigma/\sqrt{\sigma^2+1}$; EDM skip/out preconditioning; **all loss weights defined strictly in $x_0$-space** ($\mathcal{L} = \mathbb{E}[w_{x_0}\|D_\theta - x_0\|^2] = \mathbb{E}[c_{\rm out}^2 w_{x_0}\|F_\theta - F_{\rm target}\|^2]$) with $\mathbb{E}_q[w_{x_0}] = 1$ | Prevents $10^4\times$ conditioning blow-up and eliminates ambiguity between EDM residual MSE ($w_{x_0} \propto 1/c_{\rm out}^2$) and $x_0$-space Min-SNR-5 ($w_{x_0} \propto \min(\mathrm{SNR}, 5)$). |
| `D-003` | Exact Trajectory Scoring | Compute theoretical ODE/GD trajectory $\beta(\tau)$ first, then score with the **exact same projection, squared risk $E_v(\tau)$, and 3-ckpt threshold rule** as experiments | Fixes the $\frac{\log(1/\rho)}{\lambda_i}$ vs. $\frac{\log(1/\rho)}{2\lambda_i}$ amplitude/squared-error factor-of-2 bug and multi-mode mixing. |
| `D-004` | Overfitting Sign & Inline Adam Probe | Overfitting deterioration condition is **$\Delta L_{\rm val} \approx \langle \nabla L_{\rm val}, \Delta\theta\rangle > 0$** (for $\Delta\theta = \theta_{k+1}-\theta_k$; equivalently $\langle\nabla L_{\rm val}, \nabla L_{\rm train}\rangle < 0$ for SGD). Run Exp 2 probes **inline during training** using live $\theta_k$ and live Adam $(m_k, v_k)$ in RAM | Fixes reversed early-stopping sign and ensures exact Adam update steps without saving massive optimizer states to disk. |
| `D-005` | Raw Weights for Dynamics | Evaluate Exp 1–4 dynamics strictly on **raw training weights $\theta(\tau)$** (not EMA) | Matches gradient flow, Exp 2 alignment, and $\frac{dR_*}{d\tau}$ identity. |
| `D-006` | Zero-Leakage Splits & $\tau_{\rm mem}$ Rule | Split dedicated **`val_cal`** out of validation strictly for 1% FPR copy-detector calibration; keep official/synthetic **`test`** 100% locked until Day 9 final evaluation. Require $\hat p_{\rm copy} - p_0 \ge \delta_{\rm mem}$ AND binomial $p < 10^{-3}$ for 3 consecutive checkpoints | Eliminates test-set leakage and prevents false $\tau_{\rm mem}$ triggers from expected 1% (~50/5,000) background noise. |
| `D-007` | Benchmark-First Compute & Clean CIFAR-10 Factorials | Run `python scripts/check_env_5090.py --benchmark` on target GPUs on Day 1 before choosing CIFAR-10 tier: Tier B1 = **6 runs** (1 arch × 2 weights × 3 seeds), Tier B2 = **12 runs** (2 archs × 2 weights × 3 seeds), Tier B3 = **18+ runs** (+ size scaling). Dual-GPU job-level parallelism (`CUDA_VISIBLE_DEVICES=0/1`), no DDP | Prevents unverified throughput assumptions and eliminates confounded 1-seed multi-factor comparisons. |

---

## 2. Day 1 Target-GPU Empirical Benchmark Record (Fill on Day 1)

Run `python scripts/check_env_5090.py --benchmark` on the actual compute server and paste measured numbers before locking CIFAR-10 scope:

| Measured Item | Target GPU (`e.g., RTX 5090`) | Measured Throughput / Wall-Clock | Implied Budget Decision |
| :--- | :---: | :---: | :--- |
| 64D MLP (`W=256`, batch 256) | `TBD` | `TBD steps/s` | |
| 64D 10-bin inline Exp 2 probe | `TBD` | `TBD s / ckpt` | |
| 64D 5,000-sample 30-step Heun ODE | `TBD` | `TBD s / ckpt` | |
| CIFAR-10 UNet (~3M, BF16, batch 128) | `TBD` | `TBD steps/s` | |
| CIFAR-10 10-bin inline Exp 2 probe | `TBD` | `TBD s / ckpt` | |
| CIFAR-10 5,000-img 35-step Heun ODE | `TBD` | `TBD s / ckpt` | Lock sampling budget `M` & `#ckpts` |
| **Selected CIFAR-10 Tier** | — | **`Tier B1 (6 runs) / B2 (12 runs) / B3 (18+ runs)`** | Confirmed by measured wall-clock |

---

## 3. Pilot-Frozen Confirmation Parameters (Fill Before Launching 3-Seed Confirmation)

> **Rule**: Member B locks every row below at the end of Pilot **before** running the 3 independent paired confirmation seeds. Member C evaluates all 3 seeds individually against these frozen choices.

| Frozen Parameter | Synthetic (64D) Value | CIFAR-10 Value | Justification from Pilot |
| :--- | :---: | :---: | :--- |
| **Forecast Horizon $H = \Delta\tau$** | `TBD (e.g., 2,000 steps)` | `TBD (e.g., 5,000 steps)` | |
| **Prospective Predictor Form** | `TBD (log-exp / linear)` | `TBD (log-exp / linear)` | Freeze one explicit formula (§5.3) |
| **Primary Metric (Task 1 — Mode/Intervention)** | `RMSE of log(E(t+H)/E(t))` | `RMSE of log(E(t+H)/E(t))` | Plus Spearman $\rho$ secondary |
| **Primary Metric (Task 2 — Overfitting Risk)** | `AUROC of I[Delta R* > 0]` | `AUROC of I[Delta L_val > 0]` | Plus lead-time secondary |
| **Local Trend Baseline Window $m$** | `3 validation checkpoints` | `3 validation checkpoints` | Strong baseline (same-mode slope) |
| **Exp 1 Acquisition Thresholds $\rho$** | `TBD (e.g., 0.50, 0.20)` | `TBD (PCA/Fourier)` | 3 consecutive checkpoints |
| **Exp 4 $\tau_{\rm gen}$ Threshold** | `TBD` | `TBD` | 3 consecutive checkpoints |
| **Exp 4 $\tau_{\rm mem}$ Excess $\delta_{\rm mem}$** | `TBD (e.g., +0.02 -> >=3%)` | `TBD (e.g., +0.02 -> >=3%)` | On top of `val_cal` 1% FPR + $p<10^{-3}$, 3 ckpts |
| **CIFAR-10 Generation Sample Budget $M$** | `5,000` | `TBD (2,048 or 5,000)` | Matched equal reference-pool size |
