# Project Decision Log

This document records all **locked methodological decisions** — especially **Pilot-frozen thresholds and forecast horizons** — before running independent 3-seed Confirmation experiments, preventing post-hoc threshold tuning.

---

## 1. Day 0 Architecture & Spec Commitments (Locked)

| Decision ID | Area | Locked Specification | Rationale |
| :--- | :--- | :--- | :--- |
| `D-001` | Forward Process & Scale | $x_\sigma = x_0 + \sigma\epsilon$, $\sigma \in [10^{-2}, 10]$, per-coordinate average variance $\sigma_{\rm data}^2 = 1$ | Aligns SNR $\in [10^{-2}, 10^4]$ across synthetic and standardized CIFAR-10. |
| `D-002` | Preconditioning | Normalized input $\tilde{x}_\sigma = x_\sigma / \sqrt{\sigma_{\rm data}^2 + \sigma^2}$; EDM skip/scaling for MLP & image backbones; tensor-product noise-basis Linear/Fixed-Feature with block-diagonal $H_D$ | Prevents $10^4\times$ condition-number explosion at $\sigma=10$ while preserving exact quadratic ODE for linear/fixed-feature models. |
| `D-003` | Weight Normalization | All training weights enforce $\mathbb{E}_{\sigma\sim q}[w(\sigma)] = 1$; $qw$-invariant control sets $w'(\sigma) = \frac{q_0(\sigma)}{q_{\rm new}(\sigma)}w_0(\sigma)$ | Separates expected objective reweighting from Monte Carlo gradient variance cleanly. |
| `D-004` | Dynamics Evaluation Weights | Evaluate Exp 1–4 dynamics on **raw training weights $\theta(\tau)$** (not EMA) | Matches gradient flow, Exp 2 gradient alignment, and $\frac{dR_*}{d\tau}$ identity exactly. |
| `D-005` | Dual-5090 Execution | Job-level parallelism (`CUDA_VISIBLE_DEVICES=0` / `1`), no DDP; PyTorch ≥ 2.7 (`cu128`, `sm_120`) | 2× throughput with 100% seed determinism and zero distributed sync overhead. |
| `D-006` | Checkpoint Policy | Scalar logs every 500 updates; model-only weights saved at 18–20 preset log+linear checkpoints | Keeps total disk usage within 15–30 GB even for full CIFAR-10 matrix. |
| `D-007` | Test Set Isolation | Official CIFAR-10 test set (10k) and synthetic $N_{\rm test}=10{,}000$ pool locked until final Day 9 evaluation | Strictly prevents validation/test leakage. |

---

## 2. Day 8 Pilot-Frozen Confirmation Parameters (To Be Filled Before 3-Seed Confirmation)

> **Rule**: Member B fills this table at the end of Day 7 / morning of Day 8 **before** launching Confirmation seeds. Member C evaluates Confirmation runs strictly against these frozen values.

| Parameter | Synthetic (64D) Frozen Value | CIFAR-10 Frozen Value | Justification from Pilot |
| :--- | :---: | :---: | :--- |
| **Forecast Horizon $\Delta\tau$** | `TBD (e.g., 2,000 steps)` | `TBD (e.g., 5,000 steps)` | |
| **Exp 1 Acquisition Residual Thresholds $\rho$** | `TBD (e.g., 0.50, 0.20)` | `TBD (PCA/Fourier proxy)` | Must hold for 3 consecutive checkpoints |
| **Exp 4 Generalization Threshold ($\tau_{\rm gen}$)** | `TBD (excess risk R*)` | `TBD (held-out proxy)` | Must hold for 3 consecutive checkpoints |
| **Exp 4 Overfitting Criterion ($\tau_{\rm over}$)** | `3 consecutive R* increases while train loss drops` | `3 consecutive val loss increases while train loss drops` | Locked per proposal |
| **Exp 4 Copy-Detector Calibration ($r_{\rm NN} = d_1/d_2$)** | `TBD (calibrated at 1% FPR on N_test)` | `TBD (calibrated at 1% FPR on disjoint val/test)` | Report recall on 5% planted exact/perturbed copies |
| **Selected Confirmation Interventions** | `TBD` | `TBD` | |
| **B+1 CIFAR-10 Scope Confirmed** | — | `TBD (6–10 runs / full 30–40 runs)` | Confirmed against GPU & time budget |
