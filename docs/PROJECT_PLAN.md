# DATA 8014 — 10-Day Three-Person Relay Execution Plan (Rev. 4 — SLAI Dec. 16)

> **Execution update, 14 December 2026.** This document preserves the original schedule and estimates. See [the confirmation protocol](SHIFT_C_PROTOCOL.md) for the actual test release on Dec. 14, the 42 complete image trajectories plus 18 forks, and the use of four radial DCT rings. See [the results](RESULTS_SUMMARY.md#4-confirmation-results) for the measured outcomes.

> **Project**: *What Governs the Training Dynamics of Diffusion Models?*  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Confirmed Institute & Deadline**: **SLAI** — Proposal submitted Nov. 8, 2026 (`proposal/README.txt`); **Final Report & Presentation = Dec. 16, 2026** (`Dec. 6 – Dec. 15` execution window, `3 + 3 + 3 + 1` relay with handoffs merged into shift evenings).  
> **Hardware Requirement**: **Single CUDA GPU (≥ 6 GB VRAM) fully sufficient** (verified peak VRAM `0.03 GB` 64D / `2.28 GB` `M5a` 11.61M UNet / `3.69 GB` `M5b` 25.04M `DiT-S/4`; zero DDP). Optional multi-GPU job-level parallelism (`--gpus`) accelerates multi-seed batches linearly when available.  
> **Single Source of Truth**: Formal central question (RQ1–RQ3), explicit validity conditions (`C1–C5`), and all exact models/hyperparameters/grids/run counts are locked in [`docs/EXPERIMENTAL_SPEC.md`](EXPERIMENTAL_SPEC.md) §0, §1, and §6 (Rev. 4).

---

## 1. Timeline, Shift Assignment & Hard Compliance Constraints

### 1.1 Confirmed 10-Day Calendar (`Dec. 6 – Dec. 15`, `Dec. 16 = Submission & Presentation`)
Intermediate handoffs are merged into the final evening of Shifts A and B (`3 + 3 + 3 + 1`) so every day is date-anchored with zero calendar overflow past **Dec. 16**:

| Shift | Days & Dates (2026) | Lead | Handoff / Milestone |
| :--- | :--- | :---: | :--- |
| **Shift A** | **Days 1–3 (`Dec. 6 – Dec. 8`)** | Member A | Staged unit tests (7/7), `smoke_test.py`, **`HANDOFF_1.md` + 20-min sync on Dec. 8 evening** |
| **Shift B** | **Days 4–6 (`Dec. 9 – Dec. 11`)** | Member B | Minimal `prospective_eval.py` (Dec. 11 afternoon), Pilot freeze, launch overnight Confirmation in `tmux`, **`HANDOFF_2.md` + 20-min sync on Dec. 11 evening** |
| **Shift C** | **Days 7–9 (`Dec. 12 – Dec. 14`)** | Member C | One-time `test` unlock (Dec. 12), Task 1a/1b & Task 2 evaluation, `paper/main.tex` build (`≤ 9.0p`), repo cleanup & Slides draft |
| **Finale** | **Day 10 (`Dec. 15`)** | **A + B + C** | Full-team cross-audit, Member Contributions & AI Tools Disclosure, 45–60 min Q&A rehearsal |
| **Submit** | **Dec. 16** | **A + B + C** | **Final Report PDF + Clean Git Repo Submission & Presentation** |

### 1.2 Author-to-Shift Assignment Registry (Lock on Day 1 Morning, Dec. 6)
Record the confirmed mapping below and mirror it in `docs/DECISION_LOG.md` before launching Day 1 tasks:

| Shift | Dates | Assigned Author (`Confirm on Dec. 6`) | Primary Ownership |
| :--- | :--- | :--- | :--- |
| **Member A** | Dec. 6–8 | **Yadong Liu** (Confirmed) | Infra/benchmark, synthetic $m^*$, exact ODE, `M1–M4`, Heun sampler, Exp 1, inline FP32 Exp 2 probe |
| **Member B** | Dec. 9–11 | Wenzhe Wang | Exp 2 full runs, Exp 3 interventions + forked Task 1b runs, Exp 4 Pilot, CIFAR-10 pipeline, minimal `prospective_eval.py`, Confirmation launch |
| **Member C** | Dec. 12–14 | Wenzhe Wang prepared the draft. Team attribution pending | Confirmation aggregation, one-time `test` unlock, full Task 1a/1b & Task 2 eval, figures, `paper/main.tex` (≤ 9p), repo cleanup & Slides |

### 1.3 Hard Deliverables, Page Budget & Repo Governance (`ProjectGuidelines.pdf` §2, §6, §7, §8)
- **Final Report (`paper/main.tex`)**: Official **ICLR 2027 LaTeX template** (`paper/iclr2027_conference.sty`, pre-scaffolded in `paper/`; leave `proposal/` untouched as historical archive).
  - **Strict Main-Text Cap (≤ 9.0 pages excluding references)**: `~0.45p` Title/Authors/Abstract + `≤ 8.50p` body (4 compact vector figures + concise `Member Contributions (§7)` and `Use of AI Tools (§8)` totaling `~0.35p` placed **before** `\clearpage\bibliography{references}`) = **`≤ 8.95p ≤ 9.0p`**.
  - **Unlimited Appendix**: Proofs, extended tables, and **all optional `A+/B+/C+` modules go strictly in the Appendix** (never plugged into main body).
- **Code Repository & Shared Server Storage**:
  - Default branch **`main`** (private during development), pinned `requirements.txt` (stable `cu128`, no `--pre`), LF `.gitattributes`, zero hardcoded local paths.
  - Exclude `ProjectGuidelines.pdf` (contains faculty/TA emails), archive `.zip`, `results/**/raw/` large tensors, checkpoints (`*.pt`), datasets (`data/`), and internal audit notes via `.gitignore`. Commit only code, configs, and `< 5 MB` Parquet/CSV summaries.
  - **Cross-Shift Artifact Transfer**: Store all git-ignored `data/`, `results/**/ckpts/`, and `results/**/samples/` in a shared directory on the 2× RTX 5090 Linux server (**`$DIFF_SHARED_DIR`**, group-writable `umask 002`) with deterministic split checksums documented in `HANDOFF_{1,2}.md`.
- **Mandatory Disclosures & Scientific Standard**:
  - Track **AI Tools Used This Shift** in every `HANDOFF_{1,2}.md` and `DECISION_LOG.md` so final report §8 is complete and accurate.
  - All 3 members must understand the main ideas, methods, and results for the Dec. 16 Q&A (`ProjectGuidelines.pdf` §7).
  - Honest negative conclusions (e.g., regimes where cross-noise predictors do not beat strong local-trend baselines) are fully valid when rigorously supported (`ProjectGuidelines.pdf` §6).

---

## 2. Two-Tier Priority Architecture (Conclusive Core First, Zero Confounding)

1. **Tier A — Minimum Conclusive Synthetic Core (100% Guaranteed, Full Proposal Fidelity)**:
   - **Data & Noise Range**: 4 exact 64D synthetic distributions (`Gauss-Spec`, `NonGauss-4thPair`, `Gauss-LowRank`, `GMM-Cross`) with $\sigma_{\rm data}=1$, $\sigma \in [10^{-2}, 80]$ ($\sigma_{\max} \ge 80$ prevents PF-ODE variance collapse), 10 equal-width log-bins, and strictly disjoint zero-leakage splits: `train`, `val_probe`, `val_target`, `val_cal` ($\ge 20{,}000$), and locked `test` ($10{,}000$).
   - **Complete Model Family (Exact Code-Verified Params & Matched-Optimizer Axes)**: EDM-residual `M1` Linear (`41,600`), `M2a` Standardized Fixed-Hermite (`51,840`, 810 features), `M2b` Frozen-MLP (`16,384` trainable / `314,880` total), `M3` Trainable EDM-MLP (`33,920 / 381,248 / 1,417,792` for $W\in\{64,256,512\}$), AND **`M4` Decoupled-MLP (`1,143,744` total / `381,248` active/sample, 3 bin-aligned towers at $\sigma\in\{0.1482, 5.3971\}$)**. Exp 1 separates **Axis 1A (Full-GD `lr=0.25` exact ODE)**, **Axis 1B (Matched `Adam lr=1e-3, B=64` across `M1–M4`)**, and **Axis 1C (`SGD lr=0.05` vs. `Adam` bridge)** with dual-resolution early logging (`0..200 @ 10`, `250..2000 @ 50`, `2500..30000 @ 500`).
   - **Complete Mechanistic Chain**:
     - Exact $\beta(\tau)$ ODE/GD trajectory scoring ($\frac{1}{2d}$ loss convention);
     - Inline **FP32** mode-resolved Exp 2 probe using frozen live Adam preconditioner $\Delta\theta_a^{\rm precond} = -\eta P_\tau g_a$ + 10-JVP directional derivatives + inline logging of pre-registered $(q^{(1)}, w^{(1)})$ reweighted forecasts;
     - Unified $x_0$-space weighting definitions normalized in **$F$-space** ($\mathbb{E}_q[w_F] = \mathbb{E}_q[c_{\rm out}^2 w_{x_0}] = 1$, cancellation-free FP32 $F_{\rm target}$) across EDM canonical ($w_F \equiv 1$) vs. Min-SNR-5, bounded $q_{\rm low}$ ($q_0/q_{\rm low} \le 4$), $qw$-invariant control, and **`M3 vs. M4 × {EDM, Min-SNR-5}` 2×2**;
     - Zero-leakage per-$(dist, N, seed)$ `val_cal`-calibrated Exp 4 $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ with one-sided two-sample proportion/Fisher test, absolute $d_1$/unique-NN underfitting guard, multi-scale RBF-MMD, both $w_{\rm train}$-weighted $L_{\rm val}$ and $w_{\rm eval}=1/c_{\rm out}^2$-weighted $R_*$, synthetic $B=64$, constant LR, reported in both updates $\tau$ and epochs $kB/N$;
     - **5 independent paired Confirmation seeds (`101–105`, fresh synthetic splits per seed, disjoint from Pilot seed `0`)** evaluated individually on **Task 1a (Within-Run)**, **Task 1b (3–5 forked $H$-step Unseen Cross-Intervention runs + architecture gap)**, and **Task 2 (Overfitting AUROC)** using the a priori **log-exp** predictor against explicit **Baselines 1, 2, 3, and 3b (diagonal $qw$-rescaled slope)**.
2. **Tier B — Clean Factorial CIFAR-10 Transfer (`Tier B3+` Paper-Grade Locked: 36 Full Runs + 18 Short Forks + Offline ODE vs. SDE; `~14.6 h` on 1× RTX 5090 / `~7.3 h` on 2× RTX 5090; peak `3.69 GB` VRAM)**:
   - Uses $\sigma \in [0.004, 160]$ at $\sigma_{\rm data}=1$, **strictly data-independent 2D radial Fourier/DCT rings** (zero PCA fitting in Core so $N_{\max}=40{,}000$ unambiguously across all docs), observable $L_{v,b}$ for Task 1a/1b & Exp 1, augmentation OFF, `Adam lr=2e-4, B=128, T=50,000`, dual-res logging (`0..2000 @ 100`, `2500..50000 @ 500`), offline Heun-35 ($M=5{,}000$) / InceptionV3 KID / Coverage / Affinity / $d_1/d_2$ + **NFE-matched offline Heun PF-ODE vs. EDM Stochastic SDE decoupling (`C5`)**, across **3 paired Confirmation seeds (`101–103`)**:
     - **Block 1 (18 runs)**: `{M5a Standard UNet (base_ch=96, 11.61M, 1,510M MACs), M5b Canonical DiT-S/4 (dim=384, d=12, 25.04M, 1,403M MACs, -7.1% FLOPs match)} × {EDM, Min-SNR-5, bounded q_low} × 3 seeds` at $N = 5{,}000$.
     - **Block 2 (+12 runs)**: **Both `M5a` & `M5b`** × `EDM × N ∈ {1,000, 10,000, 40,000} × 3 seeds` (full 4-point ConvNet vs. DiT-S scaling curve across `1k / 5k / 10k / 40k`).
     - **Block 3 (+6 runs)**: `M5a qw`-invariant variance control (`3` seeds) + `M5a` capacity scaling (`base_ch=128`, `3` seeds) at $N=5{,}000$.
     - **Block 4 (+18 short 5k-step forks)**: Both `M5a` and `M5b` (`N=5k`) forked from $\tau_{\rm fork}\in\{2\text{k}, 10\text{k}, 20\text{k}\}$ for $H=5{,}000$ steps under `Min-SNR-5`.
3. **Optional Deep-Dive Plug-Ins (`A+ / B+ / C+` — Strictly Appendix)**:
   - **Unlock Rule**: Strictly unlocked *only after* the member's Core DoD passes `smoke_test.py`.
   - **Zero-Breakage & Page-Budget Rule**: Isolated in `src/extensions/ext_{a,b,c}.py` and `results/ext_{A,B,C}/`; reported **strictly in the Appendix** under the §4 evaluation-fairness rules.

---

## 3. Date-Anchored 10-Day Execution Plan (`Dec. 6 – Dec. 15`; `Dec. 16 = Submission & Presentation`)

### Shift A (Member A): Infrastructure, GPU Benchmark, Theory, Models `M1–M4`, Exp 1 & Inline FP32 Exp 2 Probe (`Days 1–3: Dec. 6 – Dec. 8`)

- **Day 1 (`Dec. 6`) — Repo Init, Target-GPU Benchmark, Synthetic $m^*$, Disjoint Splits & Exact ODE**
  - Confirm SLAI Dec. 16 deadline and lock author-to-shift mapping in `docs/PROJECT_PLAN.md` §1.2 & `docs/DECISION_LOG.md`.
  - Initialize `git init -b main` + private remote (confirm `.gitignore` excludes `ProjectGuidelines.pdf`, `.zip`, `results/**/raw/`, internal audit notes; `.gitattributes` enforces LF); install pinned `requirements.txt` (stable `cu128`, no `--pre`); pre-cache CIFAR-10 & InceptionV3 weights; configure shared server workspace `$DIFF_SHARED_DIR` (`umask 002`).
  - Run upgraded `python scripts/check_env_5090.py --benchmark` on the target 2× RTX 5090 server (timing real `M3`, `M5a`, `M5b`, 64D & CIFAR-10 FP32 inline probes + 10 JVPs, Heun ODE, InceptionV3 KID, `torch.cdist` NN, peak VRAM, and disk on `$RESULTS_DIR`/`~/.cache`); record measured numbers in `docs/DECISION_LOG.md` §2 and lock the CIFAR-10 tier (`B1 / B2 / B3`), step counts $T$, and log-early + linear-late checkpoint grid.
  - Build repo skeleton (`configs/`, `src/{data,models,theory,engine,probes,analysis,extensions}/`, `tests/`, `scripts/`).
  - Implement 4 synthetic 64D distributions ($\sigma \in [10^{-2}, 80]$) with exact closed-form $m^*(x_\sigma,\sigma)$ and zero-leakage disjoint splits (`train`, `val_probe`, `val_target`, `val_cal >= 20,000`, locked `test`).
  - Implement `theory/ode_solver.py`: $\frac{1}{2d}$ loss convention, EDM-residual `M1` moments $H_D, b_D, H_*, b_*$, exact trajectory $\beta(\tau)$ (ODE & discrete GD) evaluated with the identical squared-risk functional $E_v^{\rm theory}(\tau)$ and exact $\frac{dR_*}{d\tau}$.
  - **Day 1 Staged Test Gate**: Pass **Tests 1 & 6** in `tests/test_core.py` (`test_posterior_exactness` via FP64 Tweedie's identity `rtol < 1e-10` + 1D Gauss-Hermite + 2D IS; `test_split_disjointness`).

- **Day 2 (`Dec. 7`) — Full Model Family (`M1–M4`), $F$-Normalized Trainer, Fixed Heun Sampler & Exp 1**
  - Implement EDM-residual `M1` Linear (10-basis $L^2(q)$ unit-norm RBF), `M2a` Standardized Fixed-Hermite (810 features: 64 linear + univariate $h_2, h_3$ on top 8 standardized PCA modes × 10 RBFs), `M2b` Frozen-MLP, `M3` Trainable EDM-MLP ($W \in \{64, 256, 512\}$), AND **`M4` Decoupled-MLP (3 full-width disjoint towers, ~690K total params, matched per-sample FLOPs & per-bin capacity)**.
  - Implement unified `scripts/run_exp.py` trainer with $x_0$-space weighting normalized in **$F$-space** ($\mathbb{E}_q[w_F] = 1$, $\frac{1}{2d}$ factor, cancellation-free FP32 $F_{\rm target}$), supporting constant-LR Full-batch GD / SGD / Adam (zero WD/clipping in Core, synthetic $B=64$), dense scalar & grouped-mode $E_{v,b}$ logging every 500 steps, and raw model-weight saving at 15–20 log-early + linear-late checkpoints (crash-isolated: **no** inline Heun/KID/NN inside training!).
  - Implement **fixed deterministic Heun ODE sampler** (built on Day 2 so Exp 1 generated 4th-cumulant error runs without circular dependency!) plus stochastic SDE hook for `B+2`.
  - **Day 2 Staged Test Gate**: Pass **Tests 2, 3, 4 & 5** in `tests/test_core.py` (`test_ode_matches_gd` on deterministic quadrature/dataset moments, `test_x0_vs_F_space_equivalence` in FP64, `test_weight_normalization_and_qw` under $\mathbb{E}_q[w_F]=1$ & bounded $q_{\rm low}$, `test_fixed_span_invariance` under $L^2(q)$ unit-norm non-orthogonal transform).
  - Run **Exp 1** across `Gauss-Spec` vs. `NonGauss-4thPair` (plus `Gauss-LowRank` & `GMM-Cross`): grouped target modes $V$, discrete bin-center $\sigma_b$ analytical nonlinear residual, standardized excess-kurtosis 4th-cumulant error (using the Day 2 Heun ODE sampler), and 3-consecutive-checkpoint $\tau_i$ vs. exact $E_v^{\rm theory}(\tau)$.

- **Day 3 (`Dec. 8`) — Inline FP32 Exp 2 Probe Engine, Full Smoke Test & Handoff #1 (`A → B`, Evening)**
  - Implement **inline** `probes/exp2_influence.py` (run in eager mode on `model._orig_mod`, strict **FP32** eval — no BF16 autocast!): at each of the 15–20 preset checkpoints, snapshot raw $\theta_\tau$ and live Adam $(m_\tau, v_\tau)$ in RAM, compute pure marginal bin-$a$ influence via **frozen live preconditioner** $\Delta\theta_a^{\rm precond} = -\eta P_\tau g_a$ (plus diagnostic actual 1-step live Adam alignment including $\beta_1 m_{\tau-1}$), evaluate $\Delta L_{b\leftarrow a}$ and mode-resolved $\Delta E_{v, b\leftarrow a}$ on `val_probe` and independent-$(\sigma,\epsilon)$ `train` draws (never renormalizing weights per batch!), compute first-order $\langle\nabla E_{v,b}, \Delta\theta_a\rangle$ via **10 JVPs** (`torch.func.jvp`), and log **inline** pre-registered $(q^{(1)}, w^{(1)})$ reweighted forecasts.
  - **Day 3 Staged Test Gate**: Pass **Test 7** (`test_overfitting_sign_and_adam_probe`), verify all **7/7 tests** in `pytest tests/test_core.py`, and pass cross-OS `python scripts/smoke_test.py` (`< 5 min`, wrapped by LF `scripts/smoke_test.sh`).
  - Smoke-test inline FP32 Exp 2 probe on Exp 1 baselines. *If Core finishes early*: unlock **A+1** or **A+2** (§4, archived in `results/ext_A/`).
  - **Dec. 8 Evening — Handoff #1 (`A → B`)**: Push code/configs/summaries to `main`, verify `$DIFF_SHARED_DIR` artifact paths, complete `docs/HANDOFF_1.md` (including `AI Tools Used This Shift`), hold 20-min walkthrough sync with Member B, and launch Exp 1 multi-seed synthetic jobs inside **`tmux`** on both GPUs.

---

### Shift B (Member B): Exp 2 Deep Dive, Exp 3 Tier A Interventions + Forked Runs, Exp 4 Pilot, CIFAR-10 Pipeline & Confirmation Launch (`Days 4–6: Dec. 9 – Dec. 11`)

- **Day 4 (`Dec. 9`) — Exp 2 Full Trajectory & Exp 3 Core Interventions (Tier A)**
  - Pull `main`, verify `pytest tests/test_core.py` (7/7) and `python scripts/smoke_test.py`.
  - Run full-trajectory inline FP32 Exp 2 probes on `M1`, `M2a/b`, `M3`, `M4`:
    - Measure `train` vs. `val_probe` divergence of $I_{v, b\leftarrow a}(\tau)$ over training;
    - Run the **$L^2(q)$ unit-norm fixed-span noise-embedding control** on `M1` and verify direct shift in Exp 1 rates;
    - Verify SGD vs. frozen-preconditioner & live-Adam probe alignment.
  - Run **Exp 3 Tier A Training-Design Interventions** across **3 distributions (`Gauss-Spec`, `NonGauss-4thPair`, `GMM-Cross`)** under $\mathbb{E}_q[w_F]=1$, synthetic $B=64$, constant LR, matched compute (`12` Pilot / `60` Confirm runs):
    1. Noise sampling $q_0$ vs. bounded $q_{\rm low}$ ($q_0/q_{\rm low} \le 4$);
    2. Unified weighting: **EDM canonical ($w_F \equiv 1$)** vs. **Min-SNR-5**;
    3. **$qw$-invariant variance control** ($q_{\rm low} w'_F \equiv q_0 w_F$);
    4. **Architecture & 2×2 interaction**: `M3` (shared MLP) vs. `M4` (3-tower decoupled MLP) × `{EDM, Min-SNR-5}`.
  - Run cheap **4,000-step multi-horizon forked intervention runs** (scoring **$H\in\{1\text{k}, 2\text{k}, 4\text{k}\}$** simultaneously!) branching from $\tau_{\rm fork}\in\{1{,}000, 2{,}000, 4{,}000, 8{,}000\}$ across all 3 distributions under `{Min-SNR-5, q_low+EDM, qw-control}` (`36` Pilot / `180` Confirm forks; see `EXPERIMENTAL_SPEC.md` §6.3 Table 3).

- **Day 5 (`Dec. 10`) — Exp 4 Pilot (Per-$N$ Calibration) & Benchmark-Gated CIFAR-10 Pipeline**
  - Implement **offline** Exp 4 evaluation scripts (strictly decoupled from training loops so eval crashes never kill runs):
    - Per-$(dist, N, seed)$ `val_cal` ($\ge 20\text{k}$ synthetic) 1% FPR calibration $\tau_{\rm copy}(D_N)$ + planted-copy recall verification ($\delta \in \{0, 0.1\tilde d_1, 0.25\tilde d_1\}$, pass gate $\ge 95\%$ at $\delta=0$, $\ge 80\%$ at $0.25\tilde d_1$);
    - One-sided **two-sample proportion / Fisher's exact test** (generated vs. `val_cal`) + absolute $d_1$/unique-NN underfitting guard + **multi-scale RBF-MMD**;
    - Track both $w_{\rm train}$-weighted $L_{\rm val}$ (defines finite-sample $\tau_{\rm over}$, cross-checked against $\langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$) and $w_{\rm eval}=1/c_{\rm out}^2$-weighted $R_*$ (plus low/mid/high-$\sigma$ splits), reporting $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ in **both updates $\tau$ and epochs $kB/N$**.
  - Run synthetic **Exp 4 Pilot** (Pilot seed `0`, strictly disjoint from Confirmation seeds `101–105`) across the dense **`6 × 4` 2D phase diagram** $N \in \{128, 256, 512, 1{,}024, 5{,}000, \infty\} \times W \in \{64, 128, 256, 512\}$ on `NonGauss-4thPair` + 6-point $N$ slice on `Gauss-Spec` (`W=256`), followed by `12` core phase-boundary cells × 5 Confirmation seeds (`60` runs).
  - Implement and smoke-test the locked **`Tier B3+` CIFAR-10 pipeline** (`36 full runs + 18 forks + offline ODE vs. SDE` across `M5a` UNet & `M5b` ViT-lite, $\sigma \in [0.004, 160]$, data-independent 2D radial Fourier rings, hflip OFF, offline Heun-35 + InceptionV3 KID + equal-pool Affinity/Coverage + pixel-$L_2$/feature $d_1/d_2$).

- **Day 6 (`Dec. 11`) — Minimal `prospective_eval.py`, Pilot Freeze, Overnight Confirmation Launch & Handoff #2 (`B → C`, Evening)**
  - **Morning / Afternoon**: Implement minimal `src/analysis/prospective_eval.py` covering **Task 1a (Within-Run)**, **Task 1b (Forked Unseen Cross-Intervention + Architecture)**, and **Task 2 (Overfitting AUROC)** evaluated strictly for **$\tau \ge \tau_{\rm start} = 1{,}000$** with explicit **Baselines 1, 2, 3, and 3b** fitted strictly on the **canonical 500-step subgrid (`is_canonical_grid == 1`)**; audit both `v_hat_val_jvp` (curvature-free 10-JVP) and `v_hat_val_emp` (finite 1-step) on Pilot `seed 0` per Condition `C1` before locking the primary variant for Confirmation.
  - *If Core finishes early*: unlock **B+2** (causal cross-noise decoupling + NFE-matched ODE vs. SDE separation, archived into `results/ext_B/`).
  - **Late Afternoon (15-min Full-Team Freeze Alignment)**:
    1. Lock the single primary Task 1a/1b velocity variant (`jvp` vs. `emp`) from Pilot `seed 0` in `docs/DECISION_LOG.md` §3 (all horizons $H=2{,}000/5{,}000$, fork grids, thresholds $\rho\in\{0.50,0.20\}$, $\tau_{\rm gen}$ relative `0.15/0.25`, and Master Settings Matrix are already locked in Rev. 4).
    2. Launch independent **5-seed Synthetic Confirmation (`seeds 101–105`, Exp 3/4 + Task 1b forks per `EXPERIMENTAL_SPEC.md` §6.3 Table 3)** + locked **Tier B3 CIFAR-10 (`18 full runs + 9 forks`, `seeds 101–103`)** on both GPUs (`CUDA_VISIBLE_DEVICES=0/1`, checkpoint-resume enabled).
  - **Dec. 11 Evening — Handoff #2 (`B → C`)**: Push code, configs, and `< 5 MB` Pilot summaries to `main`; verify `$DIFF_SHARED_DIR` paths and active `tmux` sessions; complete `docs/HANDOFF_2.md` (including `AI Tools Used This Shift`); hold 20-min walkthrough sync with Member C.

---

### Shift C (Member C): Confirmation Aggregation, One-Time `test` Unlock, Prospective Evaluation, ICLR 2027 Paper & Slides (`Days 7–9: Dec. 12 – Dec. 14`)

- **Day 7 (`Dec. 12`) — Confirmation Aggregation, One-Time `test` Unlock, Prospective Evaluation & Figures**
  - Inspect overnight `tmux` Confirmation runs (retry any straggler early!) and run offline Heun ODE / InceptionV3 KID / Coverage / equal-pool Affinity / $d_1/d_2$ scripts on the 15–20 saved `.pt` checkpoints in `$DIFF_SHARED_DIR`.
  - **Unlock locked `test` set ONCE** (synthetic 10k `test`/population and official 10k CIFAR-10 `test`) for final independent evaluation: Exp 1–4 tables, realized copy-detector FPR on `test`, and final prospective targets.
  - Run full `src/analysis/prospective_eval.py` against all frozen Confirmation rules:
    - **Task 1a (Within-Run)** & **Task 1b (Forked Unseen Cross-Intervention + Architecture)**: primary `RMSE of log((E(t+H)+ε)/(E(t)+ε))` (synthetic) / `RMSE of log((L_vb(t+H)+ε)/(L_vb(t)+ε))` (CIFAR-10) vs. **Baselines 1, 2, 3 (log-space local slope), and 3b (diagonal $qw$-rescaled slope)**;
    - **Task 2 (Overfitting Risk)**: primary `AUROC of I[ΔR* > 0]` (synthetic finite-$N$ overfitting regimes) / `AUROC of I[ΔL_val > 0]` (CIFAR-10) with frozen sign conventions;
    - Report **all individual paired seeds** (5 synthetic `101–105`, 3 CIFAR-10 `101–103`) + paired differences $\Delta_s$ + mean ± std (**zero pooled-checkpoint pseudoreplication $p$-values**).
  - Generate final vector PDF figures (`results/figs/*.pdf` synced to `paper/figs/`): **4 compact main-text figures** + unlimited Appendix figures.

- **Day 8 (`Dec. 13`) — ICLR 2027 Final Report Draft (`paper/main.tex`, Strict ≤ 9.0p Main + Appendix) (+ Optional C+)**
  - Populate pre-scaffolded `paper/main.tex` (already configured with `paper/iclr2027_conference.sty`, merged `paper/references.bib` including `wang2026lowdim` and all 6 previously uncited keys, `DATA 8014` metadata/header overridden after `\maketitle`, `graphicx`/`booktabs`, zero proposal relics) under a **strict ≤ 9.0-page main-text budget**:
    - Title/Authors/Abstract (`~0.45p`) · **§1 Intro & RQ (`~0.90p`)** · **§2 Related Work (`~0.75p`)** · **§3 Mechanism & Exact Trajectory Baseline (`~1.10p`)** · **§4 Setup & Zero-Leakage Protocol (`~0.75p`)** · **§5 Results: Exp 1–4 & CIFAR-10 (`~3.10p`, 4 compact figures)** · **§6 Prospective Evaluation vs. Baselines 1/2/3/3b & Predictive Limits (`~1.15p`)** · **§7 Conclusion (`~0.40p`)** · **Member Contributions & Use of AI Tools (`~0.35p` before `\clearpage\bibliography{references}`)** = **`~8.95p ≤ 9.0p`**.
    - Place proofs, full per-seed tables, and **all completed `A+/B+/C+` plug-ins strictly in the unlimited Appendix**.
  - Run full LaTeX build test (`pdflatex -> bibtex -> pdflatex × 2`) on Linux server / Overleaf **on Day 8** so any layout/BibTeX errors are caught 2 days early.
  - *If Core draft finishes early*: unlock **C+2** (offline $\hat\tau_{\rm stop}$ evaluated strictly on `test`/population at matched check cadence + `(N × W)` 2D phase diagram for Appendix) and/or **C+1** (64D synthetic online adaptive scheduler under $\mathbb{E}_q[w_F]=1$, evaluated on `test` with matched-FLOPs & train-only ablation).

- **Day 9 (`Dec. 14`) — Paper Polish, Full LaTeX Verification, Repo Cleanup & Slides Draft**
  - Run final LaTeX build (`pdflatex -> bibtex -> pdflatex × 2`); verify **zero `??`**, **zero undefined citations**, **zero overfull boxes**, main text **≤ 9.0 pages** before `\bibliography{references}`.
  - Clean repository: verify zero hardcoded paths, verify `pytest tests/test_core.py` (7/7) & `python scripts/smoke_test.py` reproduction instructions in `README.md`, and audit `git status` / `git ls-files` to confirm `ProjectGuidelines.pdf`, `.zip`, `results/**/raw/`, and internal audit notes are never tracked.
  - Build 10–12 slide **Presentation** (including honest predictive-limit findings and Q&A backup slides).

---

### Full-Team Finale (`Day 10: Dec. 15`) → Submission & Presentation (`Dec. 16`)

- **Day 10 Morning (`Dec. 15`)**: All 3 members (`A + B + C`) cross-audit all equations, signs ($\langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$), numbers, per-seed tables, `Member Contributions (§7)`, and `Use of AI Tools (§8)` (compiled from `HANDOFF_1.md`, `HANDOFF_2.md`, and `DECISION_LOG.md`).
- **Day 10 Afternoon (`Dec. 15`, 45–60 min)**: Full-team presentation rehearsal & adversarial Q&A drill verifying every member can explain all core ideas, mathematical derivations, and empirical outcomes (`ProjectGuidelines.pdf` §7).
- **Dec. 15 Evening / Dec. 16**: Final PDF & Git tag freeze; submit Final Report + clean code repository and deliver final presentation on **Dec. 16, 2026**.

---

## 4. Optional Deep-Dive Modules (`A+ / B+ / C+` — Appendix-Only Plug-In Catalog)

All modules below are unlocked **only** after the owner's Core DoD passes `smoke_test.py`, live in `src/extensions/ext_{a,b,c}.py` & `results/ext_{A,B,C}/`, go **strictly into the Appendix**, and must follow the mandatory **Evaluation Fairness Rules** below:

| Module | Owner | Research Question, Method & Mandatory Fairness Rule | Literature Anchor | Est. Time |
| :--- | :---: | :--- | :--- | :--- |
| **A+1**: Lazy-to-Rich & Mode-Projected NTK Drift | A | Sweep MLP init scale $\alpha$ / width $W \in \{64,256,1024\}$; track mode-projected Jacobian drift and alignment with signal/4th-cumulant modes to quantify where fixed-feature theory breaks down. *Fairness/Math Rule*: Avoid odd-symmetry cancellation in $\nabla_\theta\mathbb{E}_b[v^\top D_\theta]$ by using odd-weighted $\nabla_\theta\mathbb{E}_b[(v^\top \tilde x_\sigma)(v^\top D_\theta)]$ or per-sample $J_v J_v^\top$. | `latourelle2026lazy`, `wang2026lowdim` | 0.5–1d |
| **A+2**: Optimizer Geometry Spectrum Reshaping | A | Compare Full-batch GD, SGD, Adam, and EDM2 unit-norm weight normalization on acquisition-time spectrum to test if Adam compresses $H_D$'s spectral spread. *Fairness Rule*: Do not compare raw step counts at arbitrary LRs; compare **relative spectral spread $\tau_{\rm tail}/\tau_{\rm top}$** (or tune LR to match $\tau_1$). | `karras2024training` | 0.5d |
| **B+1**: CIFAR-10 Expansion (Tier B1 → B2 → B3) | B | If Day 1 benchmark confirms comfortable throughput, expand from clean 6-run Tier B1 to 12-run Tier B2 (`M5a` vs. FLOPs-matched `M5b`) and 18-run Tier B3 (`+6` runs for $N \in \{1\text{k}, 35\text{k}/40\text{k}\}$ on `(M5a, EDM)`). | `kadkhodaie2024generalization`, `karras2022elucidating` | Day 1 gated |
| **B+2**: Causal Cross-Noise Decoupling & Sampler Separation | B | (1) Counterfactually remove negative cross-noise entries via noise-interval decoupled heads (`ma2025deme`) or gradient-conflict projection (`go2023ant`) and test causal speedups. (2) Fix a single overfitted checkpoint ($\tau>\tau_{\rm over}$) and vary ODE vs. SDE churn & step counts to separate denoiser overfitting from reverse-sampling copying. *Fairness Rule*: Report **matched-FLOPs alongside matched-updates** for conflict projection ($10\times$ bwd overhead); use an **NFE-matched 2×2 `{ODE, SDE} × {NFE_1, NFE_2}`** grid plotted jointly against MMD/KID. | `go2023ant`, `ma2025deme`, `biroli2024dynamical`, `buchanan2025edge` | 0.5–1d |
| **C+1**: Mechanism-Guided Online Noise Scheduler (64D Synthetic) | C | Periodically reallocate $q(\sigma)/w_{x_0}(\sigma)$ toward bins with highest net positive cross-noise influence; benchmark vs. EDM canonical, Min-SNR-5, and loss-magnitude adaptive sampling on 64D synthetic. *Fairness Rule*: Normalize **$\mathbb{E}_q[w_F]=1$** (no LR confound), evaluate strictly on **untouched `test`/population** (never `val_probe`/`val_target`), report **matched-FLOPs alongside matched-updates** (counting inline probe overhead), and include a **train-only ablation** (no held-out data steering). | `kim2025adaptive`, `hang2023minsnr` | 0.5d |
| **C+2**: Principled Early-Stopping $\hat\tau_{\rm stop}$ & 2D Phase Diagram | C | Offline evaluate $\hat\tau_{\rm stop}$ (using $\langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$ / $\frac{dR_*}{d\tau}>0$) vs. validation patience & Oracle $\tau^*_{\rm gen}$ (testing stop before $\tau_{\rm mem}$); plot `(N × W)` 2D phase diagram (Appendix Hero Figure). *Fairness Rule*: Evaluate stopping quality strictly on **locked `test`/population risk** at **identical check cadences and 3-checkpoint persistence** across all stopping rules. | `han2024score`, `urfin2026spectral`, `bonnaire2025regularization` | 0.5d (zero retraining) |
