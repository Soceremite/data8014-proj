# DATA 8014 — 12-Day Three-Person Relay Execution Plan (Rev. 2)

> **Project**: *What Governs the Training Dynamics of Diffusion Models?*  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Target Compute**: 2 × NVIDIA RTX 5090 (benchmark-verified on Day 1; graceful fallback to Minimum Conclusive Synthetic Core on any 8 GB GPU)  
> **Scope Architecture**: **Minimum Conclusive Synthetic Core (Guaranteed)** + **Benchmark-Gated Clean Factorial CIFAR-10 (6 / 12 / 18 runs)** + **Plug-In Optional Deep-Dives (`A+ / B+ / C+`)**

---

## 1. Timeline & Hard Compliance Constraints

- **Deadlines (`ProjectGuidelines.pdf` §1)**:
  - `proposal/README.txt` dates the proposal **Nov. 8, 2026** (matching **SLAI**; Final report & presentation = **Dec. 16, 2026**).
  - **12-Day Standard Mode (`Day 1–12`)**: `3 + 1 + 3 + 1 + 3 + 1` structure — each member leads **3 core days**, separated by two 1-day handoff & GPU-queue buffers, ending in a 1-day full-team finalization & rehearsal.
  - **10-Day Fast Compression Mode (for Dec. 16 hard deadline from Dec. 6)**: Compress `Day 4` and `Day 8` into half-day overlaps (`A→B` on Day 3 evening / Day 4 morning; `B→C` on Day 6 evening / Day 7 morning) without dropping the Minimum Conclusive Core.
- **Deliverables (`ProjectGuidelines.pdf` §2, §6, §7, §8)**:
  - **Final Report**: Official **ICLR 2027 LaTeX template** (`proposal/iclr2027_conference.sty`), **≤ 9 pages main text** (excluding references), **unlimited appendix**.
  - **Code Repository**: Clean, reproducible, zero hardcoded local paths.
  - **Presentation**: All 3 members must understand the main ideas, methods, and results.
  - **Mandatory Disclosures**: State **Member Contributions (§7)** and **Use of AI Tools (§8)** in the final report.
  - **Scientific Standard (§6)**: Honest negative conclusions (e.g., if cross-noise predictors do not beat strong local-trend baselines in rich neural regimes) are fully valid when rigorously supported.

---

## 2. Two-Tier Priority Architecture (Conclusive Core First, Zero Confounding)

1. **Tier A — Minimum Conclusive Core (100% Guaranteed Deliverable)**:
   - Exact 64D synthetic distributions (especially the covariance-matched `Gauss-Spec` vs. `NonGauss-4thPair` pair + `Gauss-LowRank` / `GMM-Cross`), `M1` Linear, `M2` Fixed-Feature, and `M3` Trainable EDM-MLP.
   - Complete chain: **exact $\beta(\tau)$ trajectory scoring $\to$ inline mode-resolved Exp 2 probe (exact for SGD & Adam) $\to$ unified $x_0$-space EDM vs. Min-SNR-5 & $qw$-invariant interventions $\to$ zero-leakage `val_cal`-calibrated Exp 4 $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$ $\to$ 3-seed independent prospective prediction evaluated individually against 3 baselines (including same-mode validation slope extrapolation)**.
2. **Tier B — Benchmark-Gated Clean Factorial CIFAR-10 Transfer (Zero Confounding)**:
   - Locked *only after* running `python scripts/check_env_5090.py --benchmark` on Day 1 on the target GPU server:
     - **Tier B1 (6 runs)**: `1 arch (Compact UNet) × 2 weightings (EDM canonical vs. x0-Min-SNR-5) × 3 paired seeds` at $N = 5{,}000$.
     - **Tier B2 (12 runs)**: `2 archs (Compact UNet vs. Patch-MLP/ViT-lite) × 2 weightings × 3 paired seeds` at $N = 5{,}000$.
     - **Tier B3 (18+ runs)**: Add $N \in \{1{,}000, 40{,}000\}$ memorization scaling (`+6` runs for 3 seeds each).
3. **Optional Deep-Dive Plug-Ins (`A+ / B+ / C+`)**:
   - **Unlock Rule**: Strictly unlocked *only after* the member's Core DoD passes `smoke_test`.
   - **Zero-Breakage Rule**: Isolated in `src/extensions/ext_{a,b,c}.py` and `results/ext_{A,B,C}/`.

---

## 3. Daily Execution Plan (`Day 1 – Day 12`)

### Shift 1 (Member A): Infrastructure, GPU Benchmark, Theory Baseline, Exp 1 & Inline Exp 2 Probe (`Day 1–3` Core + `Day 4` Handoff)

- **Day 1 — Target-GPU Benchmark, Repo Skeleton, Synthetic $m^*$ & Exact ODE Trajectory**
  - Run `python scripts/check_env_5090.py --benchmark` on the target 2× RTX 5090 server; record measured step/probe/Heun timings in `docs/DECISION_LOG.md` §2 and lock the CIFAR-10 tier (`B1 / B2 / B3`).
  - Build repo skeleton (`configs/`, `src/{data,models,theory,engine,probes,analysis,extensions}/`, `tests/`, `scripts/`).
  - Implement 4 synthetic 64D distributions with exact closed-form $m^*(x_\sigma,\sigma)$ and zero-leakage `train / val_monitor / val_cal / test` splits.
  - Implement `theory/ode_solver.py`: block-diagonal $H_D, b_D, H_*, b_*$, exact trajectory $\beta(\tau)$ (ODE & discrete GD) evaluated with the **identical squared-risk functional $E_v(\tau)$** as experiments, and exact $\frac{dR_*}{d\tau}$.
  - Pass all 7 unit tests in `tests/test_core.py` (including `test_x0_vs_F_space_equivalence` and `test_overfitting_sign_and_adam_probe`).
- **Day 2 — Model Family, Unified $x_0$-Space Trainer & Exp 1 (Mode Acquisition)**
  - Implement `M1` Linear (10-basis tensor-product), `M2a` Fixed-Hermite ($P\le 256$), `M2b` Frozen-MLP ($P=256$), `M3` Trainable EDM-MLP ($W \in \{64, 256, 512\}$).
  - Implement unified trainer with unified $x_0$-space weighting ($w_{x_0}^{\rm EDM}$ vs. $w_{x_0}^{\rm MinSNR}$ vs. $qw$-compensated), supporting Full-batch GD / SGD / Adam, scalar logging every 500 steps, and raw model-weight saving at 15–20 preset checkpoints.
  - Run **Exp 1** across `Gauss-Spec` vs. `NonGauss-4thPair` (plus `Gauss-LowRank` & `GMM-Cross`): measure mode excess risk $E_v(\tau)$, nonlinear residual, generated 4th cumulants, and 3-consecutive-checkpoint $\tau_i$ compared against exact trajectory $E_v^{\rm theory}(\tau)$.
- **Day 3 — Inline Exp 2 Mode-Resolved Probe Engine & Fixed Sampler (+ Optional A+)**
  - Implement **inline** `probes/exp2_influence.py`: at each of the 15–20 preset checkpoints during training, snapshot $\theta_\tau$ and live Adam $(m_\tau, v_\tau)$ in RAM, run 1-step update on noise bin $a \in \{1..10\}$, measure total $\Delta L_{b\leftarrow a}$ and **mode-resolved $\Delta E_{v, b\leftarrow a}$** on independent paired `train` & `val_monitor` draws, and compare against $\langle\nabla E_{v,b}, \Delta\theta_a\rangle$ (exact live Adam step for Adam!).
  - Implement fixed deterministic Heun ODE sampler (plus stochastic SDE hook for B+2).
  - Smoke-test inline Exp 2 probe on Exp 1 baseline runs.
  - *If Core finishes early*: unlock **A+1** or **A+2** (§4).
- **Day 4 — Handoff & Buffer #1 (`A → B`)**
  - **A (Morning)**: Ensure `pytest tests/test_core.py` & `scripts/smoke_test.sh` pass end-to-end (<5 min), push code, write `docs/HANDOFF_1.md`, archive A+ into `results/ext_A/`, launch Exp 1 multi-seed runs on both GPUs.
  - **Sync (20 min)**: A walks B through $m^*$, unified $x_0$-space weights, and inline Exp 2 probe API.
  - **B (Afternoon)**: Pull, run `smoke_test.sh`, prepare Exp 2–4 & benchmark-locked CIFAR-10 YAML configs.

---

### Shift 2 (Member B): Exp 2 Deep Dive, Exp 3 Interventions, Exp 4 Pilot & Benchmark-Gated CIFAR-10 (`Day 5–7` Core + `Day 8` Freeze & Confirmation)

- **Day 5 — Exp 2 Deep Experiments (Train/Val Divergence & Sharing-Geometry Control)**
  - Run full-trajectory inline Exp 2 probes on `M1`, `M2a/b`, and `M3`:
    - Measure train vs. `val_monitor` divergence of $I_{v, b\leftarrow a}(\tau)$ over training;
    - Run the **fixed-span noise-embedding sharing control** on `M1` (invertible transform of $e(\sigma)$ at identical function span) and verify direct shift in Exp 1 rates;
    - Verify SGD vs. live-Adam probe alignment.
- **Day 6 — Exp 3 Training-Design Interventions**
  - Under strict $\mathbb{E}_q[w_{x_0}] = 1$ and matched compute, run one-factor-at-a-time interventions and re-measure Exp 1, inline Exp 2, and mode-projected Jacobian drift:
    1. Noise sampling $q_0$ vs. $q_{\rm low}$;
    2. Unified $x_0$-space weighting: **EDM canonical** vs. **Min-SNR-5**;
    3. **$qw$-invariant variance control** ($q_{\rm low} w'_{x_0} \equiv q_0 w_{x_0}$);
    4. Architecture & 2×2 interaction: `M3` (shared MLP) vs. `M4` (decoupled MLP) × {EDM, Min-SNR-5}.
- **Day 7 — Exp 4 Pilot (Zero-Leakage Calibrated Copying) + Scoped CIFAR-10 Pipeline**
  - Run synthetic **Exp 4 Pilot** across $N \in \{256, 1024, 5000, \infty\}$ × $W \in \{64, 256, 512\}$:
    - Track train loss, `val_monitor` excess risk $R_*$, $\frac{dR_*}{d\tau}$ & **$\langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$** overfitting trigger, **zero-leakage `val_cal`-calibrated $d_1/d_2$ copy rate** (requiring $\hat p_{\rm copy} - p_0 \ge \delta_{\rm mem}$ and binomial $p < 10^{-3}$ for 3 checkpoints), and ODE sample quality (covariance/4th-cumulant error, RBF-MMD).
  - Implement and smoke-test benchmark-locked CIFAR-10 pipeline (`M5a` Compact UNet, plus `M5b` Patch-MLP if Tier B2/B3 selected, with `val_cal` copy calibration and PCA/2D-Fourier proxies).
  - *If Core finishes early*: unlock **B+2** (causal cross-noise decoupling + same-checkpoint ODE vs. SDE sampler separation).
- **Day 8 — Handoff & Buffer #2 (`B → C`) + Pilot Freeze & Overnight 3-Seed Confirmation**
  - **15-min Team Alignment (Morning)**:
    1. Freeze forecast horizon $H$, explicit predictor form (log-exp vs. linear), 1 primary metric per task, $\delta_{\rm mem}$, and thresholds in `docs/DECISION_LOG.md` §3 **before** Confirmation.
    2. Launch independent **3-seed Synthetic Confirmation** + benchmark-locked **Clean Factorial CIFAR-10** (`Tier B1: 6 runs` or `Tier B2: 12 runs`, parallelized across both GPUs).
  - **B**: Finalize `docs/HANDOFF_2.md`, archive all Pilot & B+ outputs.
  - **C (Afternoon)**: Pull, verify data schemas, implement `src/analysis/prospective_eval.py` (including **Baseline 3: same validation-mode local slope extrapolation**) and plotting pipeline.

---

### Shift 3 (Member C): Prospective Evaluation, ICLR 2027 Paper, Repo Polish & Slides (`Day 9–11` Core + `Day 12` Full-Team Finale)

- **Day 9 — 3-Seed Confirmation Aggregation & Fair Prospective Prediction Evaluation**
  - Collect 3-seed Synthetic Confirmation & CIFAR-10 results; unlock `test` set once for final independent evaluation (including realized FPR of the `val_cal`-calibrated copy detector!).
  - Run `prospective_eval.py` using the exact frozen predictor equations and report **all 3 paired seeds individually + mean ± std** against all 3 baselines:
    1. Training-loss slope;
    2. Naive scalar training gradient similarity;
    3. **Same validation-mode local slope extrapolation** (last 3 validation checkpoints).
  - Produce final vector PDF figures (`results/figs/*.pdf`).
- **Day 10 — ICLR 2027 Final Report Draft (≤ 9 Pages Main + Unlimited Appendix) (+ Optional C+)**
  - Expand `proposal/main.tex` into `paper/main.tex` (fix `DATA9014` → `DATA 8014`; update running header):
    - **§1 Intro & RQ (~1.0 p)** · **§2 Related Work (~0.8 p, all bib + `additional_references.bib`)** · **§3 Mechanism & Exact Trajectory Baseline (~1.2 p)** · **§4 Setup & Zero-Leakage Protocol (~0.8 p)** · **§5 Results: Exp 1–4 & CIFAR-10 (~3.2 p)** · **§6 Prospective Evaluation vs. 3 Baselines & Predictive Limits (~1.2 p)** · **§7 Conclusion, Member Contributions & Use of AI Tools (~0.8 p)** · **Appendix (unlimited)**.
  - *If Core draft finishes early*: unlock **C+2** (offline early-stopping $\hat\tau_{\rm stop}$ using $\langle\nabla L_{\rm val},\Delta\theta\rangle > 0$ + `(N × W)` 2D phase diagram) and/or **C+1** (64D synthetic online scheduler).
- **Day 11 — Paper Polish, Compilation, Repo Cleanup & Slides Draft**
  - Run full LaTeX build (`pdflatex` → `bibtex` → `pdflatex` × 2); verify zero `??`, zero overfull boxes, main text **8.5–9.0 pages**.
  - Clean repo & verify reproduction commands in `README.md`; build 10–12 slide **Presentation**.
- **Day 12 — Full-Team Finalization & Rehearsal (`A + B + C`)**
  - Morning: Cross-audit all equations, signs, tables, `Member Contributions`, and `Use of AI Tools`.
  - Afternoon (45–60 min): Full-team presentation rehearsal & adversarial Q&A drill (Guidelines §7).
  - Evening: Final submission.

---

## 4. Optional Deep-Dive Modules (`A+ / B+ / C+` — Plug-in Catalog)

| Module | Owner | Research Question & Method | Literature Anchor | Est. Time |
| :--- | :---: | :--- | :--- | :--- |
| **A+1**: Lazy-to-Rich & Mode-Projected NTK Drift | A | Sweep MLP init scale $\alpha$ / width $W \in \{64,256,1024\}$; track mode-projected Jacobian drift and alignment with signal/4th-cumulant modes to quantify where fixed-feature theory breaks down. | `latourelle2026lazy`, `wang2026lowdim` | 0.5–1d |
| **A+2**: Optimizer Geometry Spectrum Reshaping | A | Compare Full-batch GD, SGD, Adam, and EDM2 unit-norm weight normalization on acquisition-time spectrum to test if Adam compresses $H_D$'s spectral spread. | `karras2024training` | 0.5d |
| **B+1**: CIFAR-10 Expansion (Tier B2 → B3) | B | If Day 1 benchmark confirms fast throughput, expand from clean 6-run Tier B1 to 12-run Tier B2 (Conv vs. Patch-MLP) and 18-run Tier B3 (+ $N=1\text{k}/40\text{k}$ scaling). | `kadkhodaie2024generalization`, `karras2022elucidating` | Benchmarked on Day 1 |
| **B+2**: Causal Cross-Noise Decoupling & Sampler Separation | B | (1) Counterfactually remove negative cross-noise entries via noise-interval decoupled heads (`ma2025deme`) or gradient-conflict projection (`go2023ant`) and test causal speedups. (2) Fix a single overfitted checkpoint ($\tau>\tau_{\rm over}$) and vary ODE vs. SDE churn & step counts to separate denoiser overfitting from copying. | `go2023ant`, `ma2025deme`, `buchanan2025edge` | 0.5–1d |
| **C+1**: Mechanism-Guided Online Noise Scheduler (64D Synthetic) | C | Periodically reallocate $q(\sigma)/w_{x_0}(\sigma)$ toward bins with highest net positive held-out cross-noise influence ($\mathbb{E}_q w_{x_0}=1$); benchmark vs. EDM canonical, Min-SNR-5, and loss-magnitude adaptive sampling on 64D synthetic. | `kim2025adaptive`, `hang2023minsnr` | 0.5d |
| **C+2**: Principled Early-Stopping $\hat\tau_{\rm stop}$ & 2D Phase Diagram | C | Offline evaluate $\hat\tau_{\rm stop}$ (using $\langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$ / $\frac{dR_*}{d\tau}>0$) vs. validation patience & Oracle $\tau^*_{\rm gen}$ (testing stop before $\tau_{\rm mem}$); plot `(N × W)` 2D phase diagram (Hero Figure). | `han2024score`, `urfin2026spectral`, `bonnaire2025regularization` | 0.5d (zero retraining) |
