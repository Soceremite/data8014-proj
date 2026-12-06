# Project Decision Log (Rev. 3 — 10-Day SLAI Locked)

This document records all **locked methodological decisions**, **Day 1 empirical GPU benchmarks**, **Pilot-frozen / a-priori Confirmation parameters**, and **shift-level AI tool usage** (`ProjectGuidelines.pdf` §8) for the confirmed **10-day SLAI schedule (`Dec. 6 – Dec. 15`; `Dec. 16` = Final Report Submission & Presentation)**.

---

## 1. Day 0 Architecture & Spec Commitments (Locked & Pre-Execution Audited)

| Decision ID | Area | Locked Specification (Rev. 3) | Rationale |
| :--- | :--- | :--- | :--- |
| `D-001` | Forward Process, Raised $\sigma_{\max}$ & Bounded $q_{\rm low}$ | $x_\sigma = x_0 + \sigma\epsilon$, $\sigma_{\rm data}=1$; **64D synthetic $\sigma\in[10^{-2}, 80]$**; **CIFAR-10 $\sigma\in[0.004, 160]$** (exact $2\times$ EDM `[0.002, 80]` at $\sigma_{\rm data}=0.5$); 10 equal-width $\log_{10}\sigma$ bins; bounded $q_{\rm low}=0.7 q_{\rm focus}+0.3 q_0$ ($q_0/q_{\rm low}\in[0.59, 3.33]$) | Eliminates 21.3% synthetic and 86–90% CIFAR-10 PF-ODE variance collapse at $\sigma_{\max}=10$, and prevents $qw$-reweighting importance-weight variance blow-up. |
| `D-002` | $\frac{1}{2d}$ Loss, $F$-Space Norm ($\mathbb{E}_q[w_F]=1$), Models `M1`–`M5` | Loss $\mathcal{L}=\frac{1}{2d}\mathbb{E}[w_{x_0}\|D_\theta-x_0\|_2^2]=\frac{1}{2d}\mathbb{E}[w_F\|F_\theta-F_{\rm target}\|_2^2]$; cancellation-free FP32 $F_{\rm target}=(\sigma x_0-\epsilon)/\sqrt{\sigma^2+1}$; **normalize $\mathbb{E}_q[w_F(\sigma)]=1$** ($w_F^{\rm EDM}\equiv 1$); mandatory EDM-residual `M1` with $L^2(q)$ unit-norm RBFs; `M2a` 810 per-mode-standardized features; **`M4` (3 full-width disjoint towers, ~690K) in Tier A** | Eliminates $45.4\times$ EDM vs. Min-SNR-5 step-size confound, $9{,}902\times$ direct-`M1` blow-up, $1.65\times 10^5\times$ `M2a` $H_3$ explosion, $32\times$ ODE/PyTorch factor mismatch, and restores proposal architecture commitment in Tier A. |
| `D-003` | Exact Trajectory Scoring & Grouped Modes $V$ | Solve exact ODE/GD $\beta(\tau)$ under $\frac{1}{2d}$ moments first, then evaluate via the **identical** risk functional $E_{v,b}(\tau)$ and 3-ckpt threshold rule. Use grouped mode sets $V$ (4 spectral bands / subspaces / **data-independent 2D radial Fourier rings** on CIFAR-10), bin-center exact linear projection for nonlinear residual, and standardized excess kurtosis RMSE | Prevents factor-of-2 / mode-mixing mismatch, rotational non-uniqueness, PCA leakage, and raw $\kappa_4$ mode-1 dominance ($260{,}000\times$). |
| `D-004` | Overfitting Sign, Evaluation Weights & FP32 Inline Adam Probe | Lock $w_{\rm eval}=1/c_{\rm out}^2$ ($F$-space uniform) + low/mid/high sub-risks; track both $w_{\rm train}$-matched $L_{\rm val}$ (true finite-sample $\tau_{\rm over}$, $\langle\nabla L_{\rm val}^{(w_{\rm train})}, \overline{\Delta\theta}\rangle > 0$) and $w_{\rm eval}$-weighted $R_*$. Run inline Exp 2 probes in **FP32 eager mode** (`model._orig_mod`) with frozen Adam preconditioner $P_\tau=(\sqrt{\hat v_{\tau-1}}+\epsilon)^{-1}$, $\Delta\theta_a^{\rm precond}=-\eta P_\tau g_a$, **10 JVPs**, and inline pre-registered $(q^{(1)},w^{(1)})$ forecasts | Eliminates 90% stale-momentum contamination, Adam scale-invariance blow-up, BF16 catastrophic cancellation, weight-mismatch false $\tau_{\rm over}$, and offline Adam state unavailability. |
| `D-005` | Raw Weights, Optimizer Locks & Offline Eval | Evaluate dynamics strictly on **raw $\theta(\tau)$** (no EMA); constant LR, zero WD/clipping in Core; fixed synthetic **$B=64$** across all $N$; disable CIFAR-10 hflip; run Heun ODE + KID/Coverage/Affinity/$d_1/d_2$ **offline** from saved `.pt` ckpts | Matches gradient flow, preserves minibatch $x_0$-variance at $N=256$, keeps pixel-$L_2$ copying unconfounded, and decouples multi-hour training from eval crashes. |
| `D-006` | Zero-Leakage Splits, Per-$N$ Copy Calibration & Multi-Scale MMD | Strictly disjoint `train / val_probe / val_target / val_cal / test` (`val_cal` $\ge 20\text{k}$ synthetic / $5\text{k}$ CIFAR-10; `test` locked until **Day 7 / Dec. 12**); calibrate $\tau_{\rm copy}$ **per `(dist, N, seed)`**; require excess $\ge\delta_{\rm mem}$ + **one-sided two-sample test** ($p<10^{-3}$) + underfitting gate for 3 ckpts; multi-scale RBF-MMD ($\text{bw}^2\in\{4,16,64,128,512\}$); equal reference pool $M_{\rm ref}=\min(N,|\text{val\_cal}|,|\text{test}|)$ | Eliminates split overlap, probe-to-target leakage, $N$-shift FPR jump ($1\%\to 3.4\%$), $3.5\times$ calibration variance inflation, underfitting false positives, and median-MMD blindness. |
| `D-007` | 10-Day SLAI Schedule, Benchmark-Gated Tiers & Disjoint Seeds | **10-day schedule (`Dec. 6–15`; `Dec. 16` = submission & presentation)** with handoffs merged into 3-day shifts (`A: Dec 6–8`, `B: Dec 9–11`, `C: Dec 12–14`, `Finale: Dec 15`). Day 1 `--benchmark` gates Tier `B1` (6 runs), `B2` (12 runs), `B3` (18+ runs scaling `M5a × EDM` across $N\in\{1\text{k},40\text{k}\}$). Disjoint seeds: Pilot=`0`, **Synthetic Confirmation=`101–105` (5 paired seeds, fresh splits)**, CIFAR-10 Confirmation=`101–103` (3 paired seeds). Dual-GPU jobs inside `tmux` | Meets SLAI Dec. 16 hard deadline, prevents Pilot-into-Confirmation leakage, improves synthetic statistical power, and prevents SSH-drop losses. |
| `D-008` | Task 1a/1b Split, A-Priori Log-Exp Predictor & Baselines 1/2/3/3b | Lock **log-exp predictor a priori** with floor $\varepsilon=10^{-4}Q_{v,b}(0)$ ($E_{v,b}$ synthetic, observable $L_{v,b}$ CIFAR-10); split Task 1 into **Task 1a (within-run)** and **Task 1b (3–5 forked $H$-step runs)**; lock exact formulas & signs for **Baselines 1, 2, 3, and 3b (diagonal $qw$-rescaled)**; restrict Task 2 AUROC to finite-$N$ overfitting regimes | Eliminates linear-to-log `NaN`s, CIFAR-10 unknown-$m^*$ mismatch, unseen-intervention target ambiguity, and post-hoc sign flipping. |

---

## 2. Day 1 Target-GPU Empirical Benchmark Record (Fill on Dec. 6 / Day 1)

Run `python scripts/check_env_5090.py --benchmark` on the actual `2 × RTX 5090` server and record measured numbers before locking CIFAR-10 scope, step counts $T$, and checkpoint grids:

| Measured Item | Target GPU (`e.g., RTX 5090`) | Measured Throughput / Wall-Clock | Peak VRAM | Implied Budget Decision |
| :--- | :---: | :---: | :---: | :--- |
| 64D **`M3`** (`W=256`, $B=64$, EDM + LayerNorm) | `TBD` | `TBD steps/s` | `TBD GB` | |
| 64D 10-bin inline **FP32** Exp 2 probe (+ 10 JVPs) | `TBD` | `TBD s / ckpt` | `TBD GB` | |
| 64D 5,000-sample 30-step Heun ODE ($\sigma_{\max}=80$) | `TBD` | `TBD s / ckpt` | `TBD GB` | |
| CIFAR-10 **`M5a`** UNet (~2.5M+, FiLM+Attn, BF16, $B=128$) | `TBD` | `TBD steps/s` | `TBD GB` | |
| CIFAR-10 **`M5b`** Patch-MLP/ViT-lite (~2.5M+, ±15% FLOPs) | `TBD` | `TBD steps/s` | `TBD GB` | Verify FLOPs match |
| CIFAR-10 10-bin inline **FP32** Exp 2 probe (+ 10 JVPs) | `TBD` | `TBD s / ckpt` | `TBD GB` | |
| CIFAR-10 Heun-35 ODE (`--gen-bs`) + InceptionV3 KID + $d_1/d_2$ | `TBD` | `TBD s / ckpt` | `TBD GB` | Lock `M` & offline eval |
| **Locked Step Count $T$** (64D Synthetic / CIFAR-10) | — | **`TBD` (e.g., 30k / 50k)** | — | Aligned to 500-step logs |
| **Locked Probe Checkpoint Grid** (`#ckpts`, log-early + linear-late) | — | **`TBD` (15–20 ckpts, mult. of 500)** | — | Shared across Exp 1–4 |
| **Selected CIFAR-10 Tier** | — | **`Tier B1 (6) / B2 (12) / B3 (18+)`** | — | Confirmed by measured wall-clock |

---

## 3. Pilot-Frozen & A-Priori Confirmation Parameters (Lock by Day 6 / Dec. 11 Evening)

> **Rule**: Parameters marked **`[A Priori Locked]`** are fixed on Day 0 (especially CIFAR-10 rules, since Shift B only smoke-tests CIFAR-10 without a full CIFAR-10 Pilot). Member B fills the remaining **`TBD (Pilot)`** cells on **Day 6 (Dec. 11) evening** *before* launching overnight Confirmation (`101–105` synthetic; `101–103` CIFAR-10). Member C evaluates every Confirmation seed individually against these frozen choices, unlocking `test` once on **Day 7 (Dec. 12)**.

| Frozen Parameter | Synthetic (64D) Value | CIFAR-10 Value | Lock Status / Justification |
| :--- | :---: | :---: | :--- |
| **Disjoint Seed Registry** | Pilot: `0` · Confirm: **`101–105`** (5 seeds, fresh splits) | Confirm: **`101–103`** (3 paired seeds) | `[A Priori Locked]` Zero Pilot reuse |
| **Batch Size $B$ & Optimizer** | **$B = 64$**, constant LR, WD=`0`, clip=`none` | **$B = 128$**, constant LR, WD=`0`, clip=`none` | `[A Priori Locked]` Preserves $N=256$ variance |
| **Prospective Predictor Form** | **Log-Exp** with $\varepsilon = 10^{-4} E_{v,b}(0)$ | **Log-Exp** with $\varepsilon = 10^{-4} L_{v,b}(0)$ | `[A Priori Locked]` Avoids linear-to-log `NaN`s |
| **Primary Metric (Task 1a & 1b)** | `RMSE of log((E(t+H)+eps)/(E(t)+eps))` | `RMSE of log((L(t+H)+eps)/(L(t)+eps))` | `[A Priori Locked]` Observable $L_{v,b}$ on CIFAR-10 |
| **Primary Metric (Task 2)** | `AUROC of I[Delta R* > 0]` (finite-$N$ only) | `AUROC of I[Delta L_val > 0]` (finite-$N$ only) | `[A Priori Locked]` Fixed sign; avoids single-class |
| **Forecast Horizon $H = \Delta\tau$** | `TBD (Pilot, mult. of 500; e.g., 2,000)` | **`0.1 * T`** (rounded to mult. of 500) | Pilot (64D) / `[A Priori Locked]` (CIFAR-10) |
| **Task 1b Forked Checkpoints** | `TBD (3–5 baseline ckpts)` | `TBD (3 baseline ckpts)` | Frozen on Dec. 11 before Confirmation |
| **Local Trend Window $m$ (B1/B3/B3b)** | **3 consecutive dense 500-step `val_probe` logs** | **3 consecutive dense 500-step `val_probe` logs** | `[A Priori Locked]` Unambiguous window |
| **Exp 1 Acquisition Thresholds $\rho$** | `TBD (Pilot; e.g., 0.50, 0.20)` | **Relative drop `0.50, 0.20`** on 2D radial Fourier rings | 3 consecutive checkpoints |
| **Exp 4 $\tau_{\rm gen}$ Threshold** | `TBD (Pilot F-weighted R*)` | **Relative held-out $L_{\rm val}$ drop** (frozen from Day 6 smoke) | 3 consecutive checkpoints |
| **Exp 4 $\tau_{\rm mem}$ Criterion** | **$\delta_{\rm mem}=+0.02$ ($\ge 3\%$)** + two-sample $p<10^{-3}$ + underfit gate | **$\delta_{\rm mem}=+0.02$ ($\ge 3\%$)** + two-sample $p<10^{-3}$ + underfit gate | `[A Priori Locked]` Per-`(dist, N, seed)` `val_cal` |
| **Generation Budget $M$ & $M_{\rm ref}$** | $M = 5{,}000$; $M_{\rm ref} = \min(N, 10{,}000)$ | `TBD (2,048 or 5,000)`; $M_{\rm ref} = \min(N, 5{,}000)$ | Equal reference pool sizes |

---

## 4. Shift-Level AI Tools Disclosure Log (`ProjectGuidelines.pdf` §8)

> **Rule**: Each shift lead appends a concise, factual row during their shift so the mandatory **Use of AI Tools** disclosure in `paper/main.tex` is accurate and verified on Day 10 (Dec. 15).

| Shift / Dates | Lead | AI Tools & Models Used | Scope of Assistance (Code / Math / Writing / Debugging) | Human Verification Performed |
| :--- | :---: | :--- | :--- | :--- |
| **Day 0 Audit (Dec. 6)** | Team | `TBD (record exact tools/models)` | Pre-execution spec/code/plan audit & documentation hardening | Team reviewed and approved all Rev. 3 fixes |
| **Shift A (Dec. 6–8)** | `TBD (A)` | `TBD` | `TBD` | `pytest tests/test_core.py` (7 tests) + `smoke_test.py` |
| **Shift B (Dec. 9–11)** | `TBD (B)` | `TBD` | `TBD` | Pilot freeze check + Confirmation launch audit |
| **Shift C (Dec. 12–14)** | `TBD (C)` | `TBD` | `TBD` | Independent metric/figure & LaTeX verification |
| **Finale (Dec. 15)** | A + B + C | `TBD` | `TBD` | Full-team cross-audit & Q&A rehearsal |
