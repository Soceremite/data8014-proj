# Project Decision Log (Rev. 4 — Unified Framing, Conditions & Master Settings Locked)

This document records all **locked methodological decisions**, **Day 1 empirical GPU benchmarks**, **frozen Confirmation parameters**, and **shift-level AI tool usage** (`ProjectGuidelines.pdf` §8) for the confirmed **10-day SLAI schedule (`Dec. 6 – Dec. 15`; `Dec. 16` = Final Report Submission & Presentation)**. All specifications mirror the Single-Source-of-Truth Master Settings Matrix in [`docs/EXPERIMENTAL_SPEC.md`](EXPERIMENTAL_SPEC.md) §6.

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
| `D-008` | Task 1a/1b Split, A-Priori Log-Exp Predictor & Baselines 1/2/3/3b | Lock **log-exp predictor a priori** with floor $\varepsilon=10^{-4}Q_{v,b}(0)$ ($E_{v,b}$ synthetic, observable $L_{v,b}$ CIFAR-10); split Task 1 into **Task 1a (within-run)** and **Task 1b (4 synthetic / 3 CIFAR-10 forked $H$-step runs)**; lock exact formulas & signs for **Baselines 1, 2, 3, and 3b (diagonal $qw$-rescaled)** strictly on the canonical 500-step subgrid (`is_canonical_grid=1`); restrict Task 2 AUROC to finite-$N$ overfitting regimes | Eliminates linear-to-log `NaN`s, CIFAR-10 unknown-$m^*$ mismatch, unseen-intervention target ambiguity, early-grid baseline drift, and post-hoc sign flipping. |
| `D-009` | Rev. 4 Framing, Conditions `C1–C5`, Dual-Res Logging, Matched-Opt Exp 1 & Step-0 Adam Fix | Focus problem on 1 falsifiable central question (RQ1–RQ3) + 5 explicit conditions (`C1` curvature SNR, `C2` kernel drift, `C3` optimizer/EDM scale, `C4` $F$-norm & weight separation, `C5` $\tau$-vs-$t$ sampler boundary). Separate Exp 1 into **1A (Full-GD exact ODE)**, **1B (Matched-Adam `lr=1e-3, B=64` across `M1–M4`)**, and **1C (SGD vs. Adam bridge)**. Add dual-res early logging (`0..200 @ 10`, `250..2000 @ 50`, `2500..30000 @ 500`), step-0 steady-state Adam `v0_est` consistency, exact code-verified params (`M3 W=256: 381,248`; `M4: 1,143,744`), and unambiguous CIFAR-10 `N_max = 40,000` (2D Fourier rings only in Core). | Eliminates Exp 1 optimizer-vs-representation confounding, fixes step-500 $\tau_{0.5}$ saturation, fixes step-0 Adam baseline/intervention scale mismatch, removes all doc conflicts (`35k` vs `40k`, hand-estimated param counts), and makes predictive limits mathematically explicit. |

---

### Shift B execution decisions

| Item | Choice |
| --- | --- |
| M1 fixed-span control | Apply a 0.5 adjacent-basis shear and normalize each basis function in the same $L^2(q)$ space. Use the same data, optimizer and update budget as the identity-basis control. |
| Forks | Persist the parent Adam moments and data/noise RNG at each fork point. Resume in an independent output directory with the intervention applied after the branch point. |
| Exp 4 calibration | Fit the 1% copy threshold on one half of `val_cal` and use the second half for the one-sided Fisher exact test. Require planted-copy recall and coverage of at least half the possible NN identities among flags. |
| Pilot Freeze | Choose the primary velocity on seed 0 by the mean of the Task 1a and Task 1b RMSEs at $H=2{,}000$ after all paired Exp 3 runs. Record the observed scores and 12 phase cells in `pilot_freeze.json`. |
| CIFAR-10 scale-up | Preserve the three named additional sample sizes for each backbone in Block 2. This yields 42 full runs and 18 forks across seeds 101–103. |

## 2. Day 1 Target-GPU Empirical Benchmark Record (Fill on Dec. 6 / Day 1)

Run `python scripts/check_env_5090.py --benchmark` on the actual `2 × RTX 5090` server and record measured numbers before locking CIFAR-10 scope, step counts $T$, and checkpoint grids:

| Measured Item | Target GPU (`2 × RTX 5090 sm_120`) | Measured Throughput / Wall-Clock | Peak VRAM | Implied Budget Decision |
| :--- | :---: | :---: | :---: | :--- |
| 64D **`M3`** (`W=256`, $B=64$, EDM + LayerNorm, FP32) | `RTX 5090` | **`471.0 steps/s`** (30k ≈ `63.7 s`) | `0.02 GB` | 30k steps trivial (~1.3 min/run) |
| 64D 10-bin inline **FP32** Exp 2 probe (+ 10 JVPs, $B_{\rm probe}=512$) | `RTX 5090` | **`0.834 s / ckpt`** (native 10-JVP) | `0.03 GB` | 17 ckpts ≈ `14.2 s` overhead |
| 64D 5,000-sample 30-step Heun ODE ($\sigma_{\max}=80$) + 5k NN | `RTX 5090` | **`0.023 s`** Heun + **`0.001 s`** NN / ckpt | `0.04 GB` | Full $M=5{,}000$ offline eval |
| CIFAR-10 **`M5a`** Standard UNet (`ch=96`, **11.61M**, **1,510.2M MACs/img**, BF16, $B=128$) | `RTX 5090` | **`59.0 steps/s`** (`20.8 min`/run total) | `1.76 GB` | Dual-GPU: `91.8 steps/s` (`77.8%` eff.; compact `ch=48` prev. `109.8 steps/s`) |
| CIFAR-10 **`M5b`** Canonical `DiT-S/4` (`dim=384, d=12, h=6`, **25.04M**, **1,402.7M MACs/img**, BF16, $B=128$) | `RTX 5090` | **`47.6 steps/s`** (`29.1 min`/run total) | `2.37 GB` | **PASS FLOPs match (`-7.1% ≤ ±15%`)** |
| CIFAR-10 10-bin inline **FP32** Exp 2 probe (+ 10 JVPs, $B_{\rm probe}=256$) | `RTX 5090` | **`9.81 s` (`M5a`) / `19.75 s` (`M5b`) / ckpt** | `2.28 / 3.69 GB` | Native 10-JVP verified on both paper-grade backbones |
| CIFAR-10 Heun-35 ODE (`gen_bs=256`, 5k) + InceptionV3 KID + $d_1/d_2$ NN | `RTX 5090` | **`15.7s`/`25.8s` Heun + `1.0s` KID + `0.01–0.04s` NN** | `0.90 / 1.27 / 1.22 GB` | Lock **`M = 5,000`** offline eval |
| **Locked Step Count $T$** (64D Synthetic / CIFAR-10) | — | **`30,000` (64D) / `50,000` (CIFAR-10)** | — | Aligned to 500-step canonical subgrid |
| **Locked Probe Checkpoint Grid** (`#ckpts`, log-early + linear-late) | — | **17 ckpts (64D)** `[0,500,1k,1.5k,2k,3k,4k,6k,8k,10k,12k,15k,18k,21k,24k,27k,30k]`<br>**15 ckpts (CIFAR-10)** `[0,500,1k,2k,4k,6k,10k,15k,20k,25k,30k,35k,40k,45k,50k]` | — | Shared across Exp 1–4; mult. of 500 |
| **Selected CIFAR-10 Tier** | — | **`Tier B3+ Paper-Grade (36 full runs + 18 forks)`** — Single-GPU sufficient (`peak 3.69 GB` VRAM): **`14.56 h` on 1× RTX 5090** (`7.28 h` with optional 2-GPU scaling; `B1=2.08h/1.04h`, `B2=4.98h/2.49h`, `B3=7.06h/3.53h`) | — | Hardware-flexible (`≥ 6 GB` single GPU works); optional multi-GPU speedup |

*(Measured on `Dec. 7, 2026` in conda env `diffdyn`, Python 3.11.18, PyTorch `2.8.0+cu128`, CUDA `12.8`, 2× RTX 5090 31.4 GB VRAM, 57,515.5 GB free disk across workspace / `$DIFF_SHARED_DIR=/lyd/code/data8014/shared_diffdyn` / cache; `OMP_NUM_THREADS=4` locked in all scripts to prevent 128-core OpenMP CPU contention.)*

---

## 3. Locked Confirmation Parameters (Rev. 4 Master Settings — Zero TBDs)

> **Rule**: All hyperparameters, horizons, forked checkpoints, grids, and thresholds below are **locked prior to Confirmation** (synthetic values verified on Pilot `seed 0`; CIFAR-10 values locked a priori). Member B only verifies `v_hat_val_jvp` vs. `v_hat_val_emp` on Pilot `seed 0` (`prospective_eval.py`, Dec. 11 afternoon) to lock the single primary Task 1a/1b velocity variant before launching remaining Confirmation runs. Locked `test` remains 100% untouched until **Day 7 (Dec. 12)**.

| Frozen Parameter | Synthetic (64D) Value | CIFAR-10 Value | Lock Status / Justification |
| :--- | :---: | :---: | :--- |
| **Disjoint Seed Registry** | Pilot: `0` · Confirm: **`101–105`** (5 seeds, fresh splits) | Confirm: **`101–103`** (3 paired seeds, `N_max = 40,000`) | `[A Priori Locked]` Zero Pilot reuse |
| **Batch Size $B$ & Optimizer** | **$B = 64$**; Axis 1A `Full-GD lr=0.25`, Axis 1B `Adam lr=1e-3` (`M1–M4`), Axis 1C `SGD lr=0.05`; WD=`0`, clip=`none`, const LR | **$B = 128$**; **`Adam lr=2e-4`** (`M5a` & `M5b`), WD=`0`, clip=`none`, const LR, BF16 train / FP32 probe | `[Rev. 4 Locked]` Unconfounded matched-optimizer axes (`C3`) |
| **Dual-Res Logging Grid** | `0..200 @ 10`, `250..2000 @ 50`, `2500..30000 @ 500` (`113` pts; `is_canonical_grid=1` on mult. of 500) | `0..2000 @ 100`, `2500..50000 @ 500` (`117` pts; `is_canonical_grid=1` on mult. of 500) | `[Rev. 4 Locked]` Resolves early $\tau_i(\rho)$ + preserves 500-step subgrid |
| **Prospective Predictor Form** | **Log-Exp** with $\varepsilon = 10^{-4} E_{v,b}(0)$ (JVP vs. 1-step audited on Pilot `s0` per `C1`) | **Log-Exp** with $\varepsilon = 10^{-4} L_{v,b}(0)$ | `[A Priori Locked]` Avoids linear-to-log `NaN`s |
| **Primary Metric (Task 1a & 1b)** | `RMSE of log((E(t+H)+eps)/(E(t)+eps))` | `RMSE of log((L(t+H)+eps)/(L(t)+eps))` | `[A Priori Locked]` Observable $L_{v,b}$ on CIFAR-10 |
| **Primary Metric (Task 2)** | `AUROC of I[Delta R* > 0]` (finite-$N$ only; plus $w_{\rm train}$-matched check) | `AUROC of I[Delta L_val > 0]` (finite-$N$ only) | `[A Priori Locked]` Fixed sign; avoids single-class |
| **Eval Start $\tau_{\rm start}$ & Horizon $H$** | **$\tau \ge 1{,}000$**, **$H = 2{,}000$** (sensitivity: $H\in\{1\text{k},4\text{k}\}$) | **$\tau \ge 1{,}000$**, **$H = 5{,}000$** (`0.1 * T`) | `[Rev. 4 Locked]` Satisfies `C3` Adam warm-up + $m=3$ history |
| **Task 1b Forked Checkpoints** | **4 forks**: `tau_fork in {1000, 2000, 4000, 8000}` (4k-step forks scoring **$H\in\{1\text{k},2\text{k},4\text{k}\}$** across 3 dists) | **3 forks**: `tau_fork in {2000, 10000, 20000}` (`H=5,000` steps on both `M5a` & `M5b` `EDM->MinSNR`) | `[Rev. 4+ Locked]` Maps Condition `C2` horizon decay |
| **Local Trend Window $m$ (B1/B3/B3b)** | **3 consecutive canonical 500-step `val_probe` logs** (`is_canonical_grid=1`: `tau-1000, tau-500, tau`) | **3 consecutive canonical 500-step `val_probe` logs** (`is_canonical_grid=1`: `tau-1000, tau-500, tau`) | `[Rev. 4 Locked]` Unambiguous spacing on dual-res logs |
| **Exp 1 Acquisition Thresholds $\rho$** | **Relative drop `0.50, 0.20`** sustained for **3 consecutive logged steps** (dual-res grid; identical rule on ODE) | **Relative drop `0.50, 0.20`** on 4 2D radial Fourier rings (3 consecutive logged steps) | `[Rev. 4 Locked]` Verified on fine-early grid |
| **Exp 4 $\tau_{\rm gen}$ Threshold** | **Relative $R_*(\tau)/R_*(0) \le 0.15$** (`85%` excess-risk drop; 3 consecutive canonical ckpts) | **Relative $L_{\rm val}^{(w_{\rm eval})}(\tau)/L_{\rm val}^{(w_{\rm eval})}(0) \le 0.25$** (3 consecutive canonical ckpts) | `[Rev. 4 Locked]` Pilot-verified reachable across all 4 dists (`ratio_end <= 0.093`) |
| **Exp 4 $\tau_{\rm mem}$ Criterion** | **$\delta_{\rm mem}=+0.02$ ($\ge 3\%$)** + two-sample $p<10^{-3}$ + underfit gate | **$\delta_{\rm mem}=+0.02$ ($\ge 3\%$)** + two-sample $p<10^{-3}$ + underfit gate | `[A Priori Locked]` Per-`(dist, N, seed)` `val_cal` |
| **Generation Budget $M$ & $M_{\rm ref}$** | $M = 5{,}000$; $M_{\rm ref} = \min(N, 10{,}000)$ | **`M = 5,000`** (`gen_bs=256`, Day 1 locked); $M_{\rm ref} = \min(N, 5{,}000)$ | Equal reference pool sizes |

---

### Shift B Pilot Freeze on Dec. 9

The completed seed-0 audit covered all 54 Exp 3 runs and all 30 Exp 4 phase cells. Confirmation uses **JVP** as the primary velocity. The $H=2{,}000$ pilot errors were computed per run and averaged within each task.

| Velocity | Task 1a mean RMSE | Task 1b mean RMSE | Equal-weight mean |
| --- | ---: | ---: | ---: |
| JVP | 360.85 | 347.23 | 354.04 |
| Empirical single step | 507.28 | 273.91 | 390.60 |

The authoritative record with the 12 selected phase cells is `/data/260010097/data8014-shift-b/artifacts/pilot_freeze.json`, SHA-256 `371026d4421c8acf849ac63319b93d87e8e24c8b7b407aea5cbf8c103eb32a20`. The repository copy is byte-identical. The selections were made with seed 0 and the test set remains sealed for Shift C. [PILOT_FREEZE.json](PILOT_FREEZE.json)

## 4. Shift-Level AI Tools Disclosure Log (`ProjectGuidelines.pdf` §8)

> **Rule**: Each shift lead appends a concise, factual row during their shift so the mandatory **Use of AI Tools** disclosure in `paper/main.tex` is accurate and verified on Day 10 (Dec. 15).

| Shift / Dates | Lead | AI Tools & Models Used | Scope of Assistance (Code / Math / Writing / Debugging) | Human Verification Performed |
| :--- | :---: | :--- | :--- | :--- |
| **Day 0 Audit (Dec. 6)** | Team | `TBD (record exact tools/models)` | Pre-execution spec/code/plan audit & documentation hardening | Team reviewed and approved all Rev. 3 fixes |
| **Shift A (Dec. 6–8)** | **Yadong Liu (A)** | Antigravity AI Assistant (Gemini) | Env setup (`diffdyn` cu128), Rev. 4+ framing/C1–C5/zero-TBD Master Settings & paper scaffold, paper-grade `M5a` (11.61M UNet) / `M5b` (25.04M `DiT-S/4`, `-7.1%` FLOPs) GPU benchmark & `Tier B3+` lock, dual-res early logging (`trainer.py`, `exp1_analysis.py`), step-0 Adam probe consistency (`exp2_influence.py`), Test 4/7 & OLS residual fixes, 26-run Rev. 4 Pilot + 60-run 5-seed Confirmation (`test` locked), 3-seed Appendix stress tests `A+1`–`A+4` (`ext_a.py`), diagnostic PDFs, and `HANDOFF_1.md` | Verified 7/7 `pytest tests/test_core.py`, GPU `smoke_test.py --device cuda:0`, `M5a/M5b` `-7.1%` FLOPs & `3.69 GB` single-GPU peak VRAM, exact 400k dual-res ODE match (`<4e-4`), `M4` `0.0` cross-tower leakage (10/10 Confirm runs), `A+4` C1 phase transition (`+0.996 → -0.579`), `< 5 MB` (`4.79 MB`) tracked footprint, and `split_manifest.json` SHA-256 integrity |
| **Shift B (Dec. 9–11)** | Wenzhe Wang | Codex (as recorded in HANDOFF_2) | Implemented interventions, training forks, the image pipeline and freeze audit. Launched the four cohorts. | Automated checks passed. Joint scientific review is pending. |
| **Shift C (Dec. 14)** | Wenzhe Wang, draft | Codex | Audited artifacts, ran test evaluation, prepared tables, figures, manuscript and slides. | Regression and build checks are automated. Team review and contributor sign-off remain open. |
| **Finale (Dec. 15)** | A + B + C | `TBD` | `TBD` | Full-team cross-audit & Q&A rehearsal |

## 5. Confirmation release and audit on Dec. 14

The four B jobs completed all 390 planned identities once the size sweep was counted correctly. The B delivery is commit `d1955ec` on `codex/shift-b`. We checked the manifest and prior release state, then recorded the [scoring decisions](SHIFT_C_PROTOCOL.md) before using the test targets. Job `pt-hofjmnzq` created the exclusive [release record](../results/confirmation/test/test_release.json) at 15:05:38 UTC. This was two days later than scheduled. The test release applies only to that manifest, freeze and scoring plan.

- Use saved weights at both forecast endpoints. Require bitwise endpoint agreement for reconstructed synthetic branches. Keep validation timing curves and test scores separate. See [results](RESULTS_SUMMARY.md#4-confirmation-results).
- Only final Exp. 4 and image weights receive test sample metrics. Use the existing validation trajectories for event times. The ODE and stochastic comparison covers both EDM image anchors at 5,000 training examples.
- The first inventory attempt failed during file staging. The corrected audit passed before release. Four queued spot image jobs were suspended and replaced with four completed reserved jobs.
- The draft identifies the confirmed A and B responsibilities. The group still needs to verify individual contributions, scientific claims and AI disclosures. No automated check substitutes for that review.
