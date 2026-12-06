# DATA 8014 — 12-Day Three-Person Relay Execution Plan

> **Project**: *What Governs the Training Dynamics of Diffusion Models?*  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Compute**: 2 × NVIDIA RTX 5090 (64 GB VRAM total, job-level parallelism)  
> **Scope Architecture**: **Dual-Pillar Core (64D Synthetic + CIFAR-10 Transfer)** + **Plug-in Optional Deep-Dives (`A+ / B+ / C+`)**

---

## 1. Timeline & Hard Compliance Constraints

- **Deadlines (`ProjectGuidelines.pdf` §1)**:
  - `proposal/README.txt` dates the proposal **Nov. 8, 2026** (matching **SLAI**; Final report & presentation = **Dec. 16, 2026**).
  - **12-Day Standard Mode (`Day 1–12`)**: `3 + 1 + 3 + 1 + 3 + 1` structure — each member leads **3 core days**, separated by two 1-day handoff & GPU-queue buffers, ending in a 1-day full-team finalization & rehearsal.
  - **10-Day Fast Compression Mode (for Dec. 16 hard deadline from Dec. 6)**: Compress `Day 4` and `Day 8` into half-day overlaps (`A→B` on Day 3 evening / Day 4 morning; `B→C` on Day 6 evening / Day 7 morning) without dropping any Core experiment.
- **Deliverables (`ProjectGuidelines.pdf` §2, §6, §7, §8)**:
  - **Final Report**: Official **ICLR 2027 LaTeX template** (`proposal/iclr2027_conference.sty`), **≤ 9 pages main text** (excluding references), **unlimited appendix**.
  - **Code Repository**: Clean, reproducible, zero hardcoded local paths.
  - **Presentation**: All 3 members must understand the main ideas, methods, and results.
  - **Mandatory Disclosures**: State **Member Contributions (§7)** and **Use of AI Tools (§8)** in the final report.
  - **Scientific Standard (§6)**: Honest negative results and clearly characterized failure boundaries are fully valid and high-value.

---

## 2. Strategic Positioning (Upgraded for 2 × RTX 5090)

With **2 × RTX 5090**, GPU compute is no longer the bottleneck (~10–20s per synthetic MLP run; ~7–15 min per 50k–100k CIFAR-10 compact UNet/Patch-MLP run with BF16 + `torch.compile`; 2 independent jobs in parallel = 5–8 full CIFAR-10 runs/hour).

1. **Core Track (Must-Have — Dual Pillar)**:
   - **Pillar 1 — Exact 64D Synthetic Mechanism**: Closed-form posterior mean $m^*(x_\sigma,\sigma)$, exact ODE/GD rates, Linear / Fixed-Feature / Trainable MLP denoisers, Exp 1–4 (including all 3 sharp controls: 4th-cumulant covariance-matched pair, fixed-span noise-embedding sharing geometry, and $qw$-invariant variance control) + 3-seed Confirmation + Joint Prospective Prediction vs. two baselines.
   - **Pillar 2 — Natural Image Transfer (CIFAR-10)**: Scoped nested subsets ($1\text{k} \subset 5\text{k} \subset 20\text{k}/40\text{k}$), disjoint 10k validation pool, locked official test set, compute-matched Compact UNet vs. Patch-MLP/ViT-lite, fixed PCA/2D-Fourier mode proxies, Exp 2 cross-noise influence, Min-SNR vs. uniform weighting, and equal-reference-pool KID / Coverage / Train-Val Affinity / calibrated near-copy proxy.
2. **Optional Deep-Dive Plug-Ins (`A+ / B+ / C+`)**:
   - **Unlock Rule**: Strictly unlocked *only after* the member's Core DoD passes `smoke_test`.
   - **Zero-Breakage Rule**: Isolated in `src/extensions/ext_{a,b,c}.py` and `results/ext_{A,B,C}/`. Skipping any plug-in causes zero disruption to downstream shifts.

---

## 3. Daily Execution Plan (`Day 1 – Day 12`)

### Shift 1 (Member A): Infrastructure, Theory Baseline, Exp 1 & Exp 2 Probe Engine (`Day 1–3` Core + `Day 4` Handoff)

- **Day 1 — Environment, Repo Skeleton, Synthetic $m^*$ & Analytical ODE**
  - Verify dual RTX 5090 (`sm_120`, CUDA 12.8 `cu128`, `bf16`, `torch.compile`) using `python scripts/check_env_5090.py`.
  - Build repo skeleton (`configs/`, `src/{data,models,theory,engine,probes,analysis,extensions}/`, `tests/`, `scripts/`).
  - Implement 4 synthetic 64D distributions with exact closed-form $m^*(x_\sigma,\sigma)$ (`Gauss-Spec`, `Gauss-LowRank`, `NonGauss-4thPair`, `GMM-Cross`) and disjoint train/val/test/Exp2-eval split generator.
  - Implement `theory/ode_solver.py`: block-diagonal $H_D, b_D, H_*, b_*$, eigenvalues $\lambda_i$, $\tau_i(\rho) = \log(1/\rho)/\lambda_i$, discrete GD $(1-\eta\lambda_i)^k$, and $\frac{dR_*}{d\tau}$.
  - Pass `tests/test_core.py` (exactness of $m^*$, ODE vs. small-step full-batch GD $< 10^{-4}$, split disjointness, $\mathbb{E}_q w = 1$).
- **Day 2 — Model Family, Unified Trainer & Exp 1 (Mode Acquisition)**
  - Implement `M1` Linear (10-basis tensor-product $e(\sigma) \otimes \tilde{x}_\sigma$), `M2a` Fixed-Hermite ($P\le 256$), `M2b` Frozen-MLP ($P=256$), `M3` Trainable EDM-preconditioned MLP ($W \in \{64, 256, 512\}$).
  - Implement unified trainer supporting Full-batch GD / SGD (logging gradient variance) / Adam, scalar logging every 500 steps, and model-only checkpoint saving at 18 preset log+linear checkpoints.
  - Run **Exp 1** across all 4 distributions and model families: measure mode errors $\mathbb{E}[(v^\top(D-m^*))^2]$, nonlinear residual after removing best linear fit, generated 4th cumulants, and 3-consecutive-checkpoint acquisition times $\tau_i$.
- **Day 3 — Exp 2 Mode-Resolved Probe Engine & Fixed Sampler (+ Optional A+)**
  - Implement `probes/exp2_influence.py`: at saved checkpoint $\tau$, clone raw $\theta_\tau$, run 1-step (or short) update on noise bin $a \in \{1..10\}$, evaluate both total loss change $\Delta L_{b \leftarrow a}$ and **mode-resolved error change $\Delta E_{v, b\leftarrow a}$** on independent paired train & val draws, compare against first-order prediction $-\eta\langle \nabla L_b, \nabla L_a\rangle$ (and actual Adam update inner product).
  - Implement fixed deterministic **30/35-step Heun ODE sampler** (plus stochastic SDE hook for B+2).
  - Smoke-test Exp 2 probe on Exp 1 baseline checkpoints.
  - *If Core finishes early*: unlock **A+1** or **A+2** (see §4).
- **Day 4 — Handoff & Buffer #1 (`A → B`)**
  - **A (Morning)**: Ensure `scripts/smoke_test.sh` passes end-to-end (<5 min), push code, write `docs/HANDOFF_1.md`, finish any A+ outputs to `results/ext_A/`, launch Exp 1 multi-seed & full checkpoint jobs on both 5090s.
  - **Sync (20 min)**: A walks B through $m^*$, checkpoint layout, and Exp 2 probe API.
  - **B (Afternoon)**: Pull, run `smoke_test.sh`, prepare Exp 2–4 & CIFAR-10 YAML configs.

---

### Shift 2 (Member B): Exp 2 Deep Dive, Exp 3 Interventions, Exp 4 & CIFAR-10 Transfer (`Day 5–7` Core + `Day 8` Handoff & Gate)

- **Day 5 — Exp 2 Deep Experiments (Train/Val Divergence & Sharing-Geometry Control)**
  - Run Exp 2 probes across full training trajectories of M1, M2a/b, and M3:
    - Track divergence between **train** and **held-out validation** mode-resolved cross-noise influence matrices as training enters sample-specific fitting;
    - Run the **fixed-span noise-embedding sharing control** on M1/M2 (invertible transform of unit-norm full-rank $e(\sigma)$ preserving exact function span while altering $\langle e(\sigma_a), e(\sigma_b)\rangle$) and verify direct shift in Exp 1 acquisition rates;
    - Compare SGD vs. Adam alignment between empirical influence and theoretical first-order/actual-step predictions.
- **Day 6 — Exp 3 Training-Design Interventions & Diagnostics**
  - Under normalized $\mathbb{E}_q w = 1$ and matched compute (log params & wall-clock/FLOPs), run one-factor-at-a-time interventions and re-measure Exp 1 curves, Exp 2 matrices, and mode-projected Jacobian/NTK drift:
    1. Noise sampling $q(\sigma)$: log-uniform vs. low-noise-focused;
    2. Loss weighting $w(\sigma)$: uniform (EDM-scaled baseline) vs. prediction-consistent Min-SNR ($\gamma=5$);
    3. **$qw$-invariant variance control**: change $q$ while setting $w'(\sigma) = \frac{q_0(\sigma)}{q_{\rm new}(\sigma)} w_0(\sigma)$ to isolate gradient variance from expected objective shifts;
    4. Architecture & 2×2 interaction: `M3` (shared MLP) vs. `M4` (noise-interval decoupled MLP) crossed with uniform vs. Min-SNR weighting.
- **Day 7 — Exp 4 Pilot (Generalization, Overfitting, Calibrated Copying, Quality) + CIFAR-10 Pipeline**
  - Run synthetic **Exp 4 Pilot**: cross sample size $N \in \{256, 1024, 5000, \infty\}$ with widths $W \in \{64, 256, 512\}$.
  - Track separately on the same $\tau$-axis: train loss vs. population risk $R_*$, $\frac{dR_*}{d\tau}$ & neural held-out gradient compatibility $\langle\nabla L_{\rm val}, \Delta\theta\rangle$, **calibrated $d_1/d_2$ copy detector** (full-train-set search, 1% FPR threshold calibrated on $N_{\rm test}$ + recall verified on 5% planted exact/perturbed copies), and ODE-generated distribution metrics (covariance/4th-cumulant error, RBF-MMD).
  - Verify Exp 3 interventions shift Exp 4 transition times $(\tau_{\rm gen}, \tau_{\rm over}, \tau_{\rm mem})$.
  - Implement and smoke-test **CIFAR-10** models (`M5a` Compact UNet vs. `M5b` Patch-MLP/ViT-lite) + PCA/2D-Fourier mode proxies + KID/Coverage/Train-Val Affinity/near-copy pipeline.
  - *If Core finishes early*: unlock **B+2** (causal cross-noise decoupling + same-checkpoint ODE vs. SDE sampler separation).
- **Day 8 — Handoff & Buffer #2 (`B → C`) + Pilot Freeze & Overnight Dual-5090 Confirmation**
  - **15-min Team Alignment (Morning)**:
    1. Freeze all Pilot thresholds and forecast horizons in `docs/DECISION_LOG.md` **before** confirmation runs.
    2. Launch full **3-seed Synthetic Confirmation** + **Scoped CIFAR-10 Matrix** (6–10 core runs up to 30–40 full matrix runs, ~2–7h wall-clock on 2× 5090 in parallel!).
  - **B**: Finalize `docs/HANDOFF_2.md`, archive all Pilot & B+ outputs in `results/`.
  - **C (Afternoon)**: Pull, verify data schemas, implement `src/analysis/prospective_eval.py` and unified figure templates.

---

### Shift 3 (Member C): Joint Prospective Analysis, ICLR 2027 Paper, Repo Cleanup & Slides (`Day 9–11` Core + `Day 12` Full-Team Finale)

- **Day 9 — 3-Seed Confirmation Aggregation & Joint Prospective Prediction Evaluation**
  - Collect all 3-seed synthetic Confirmation runs and CIFAR-10 runs; compute paired-seed mean ± std/CI.
  - Execute `prospective_eval.py` (core hypothesis verdict):
    - Evaluate prospective prediction of future mode-error drops ($\tau \to \tau + \Delta\tau$) and Exp 3 intervention rankings using mode-resolved held-out cross-noise influence & $H_D$/Jacobian geometry;
    - Evaluate prospective prediction of $\Delta R_*$ sign and $\tau_{\rm over}$ onset using $\frac{dR_*}{d\tau}$ / held-out gradient compatibility;
    - Benchmark quantitatively against **(1) Training-Loss slope baseline** and **(2) Naive Gradient-Similarity baseline**;
    - Synthesize **Explanatory Scope & Predictive Limits** (quantify exactly where feature evolution, Adam, or reverse-sampler error breaks linear/first-order predictions).
  - Generate final vector PDF figures (`results/figs/*.pdf`) with unified typography and colorblind-safe palette.
- **Day 10 — ICLR 2027 Final Report Draft (≤ 9 Pages Main + Unlimited Appendix) (+ Optional C+)**
  - Expand from `proposal/main.tex` into `paper/main.tex` (fix `DATA9014` → `DATA 8014` in `pdfauthor`; update `\fancyhead[L]`):
    - **§1 Intro & Research Question (~1.0 p)**
    - **§2 Related Work (~0.8 p)** — cite all 17 `proposal/references.bib` entries (including `wang2026lowdim`, `urfin2026spectral`, `latourelle2026lazy`, `buchanan2025edge`, `kim2025adaptive`, `ma2025deme`) + `docs/additional_references.bib`.
    - **§3 Mechanistic Framework & Theoretical Baseline (~1.2 p)**
    - **§4 Experimental Setup & Protocol (~0.8 p)**
    - **§5 Results: Exp 1–4 + CIFAR-10 Transfer (~3.2 p)**
    - **§6 Joint Prospective Evaluation & Predictive Limits (~1.2 p)**
    - **§7 Conclusion, Member Contributions & Use of AI Tools (~0.8 p)**
    - **Appendix (unlimited)**: Closed-form $m^*$ & ODE derivations, full hyperparam/compute tables, copy-detector calibration curves, extra seeds/ablations, and plug-in `sections/ext_*.tex`.
  - *If Core draft finishes early*: unlock **C+2** (offline early-stopping $\hat\tau_{\rm stop}$ + `(N × W)` 2D phase diagram Hero Figure) and/or **C+1** (mechanism-guided online scheduler on 64D synthetic + optional CIFAR-10 5k).
- **Day 11 — Paper Polish, Full Compilation, Repo Polish & Slides Draft**
  - Compile cleanly (`pdflatex -no-shell-escape main.tex` → `bibtex main` → `pdflatex` × 2); verify zero `??` citations, zero overfull boxes, and main text strictly **8.5–9.0 pages**.
  - Clean repository, ensure top-level `README.md` contains exact reproduction commands for every figure/table.
  - Draft **Presentation Slides** (10–12 slides: RQ → Mechanism → Synthetic & CIFAR-10 Setup → Exp 1–4 Findings → Prospective Forecast Benchmark & Failure Boundaries → Takeaways).
- **Day 12 — Full-Team Finalization & Rehearsal (`A + B + C`)**
  - **Morning**: Cross-audit paper (A audits theory/Exp 1; B audits Exp 2–4/CIFAR-10 numbers; C finalizes edits & `Member Contributions` / `Use of AI Tools`).
  - **Afternoon (45–60 min)**: Full-team presentation rehearsal & adversarial Q&A drill (each member presents their shift and answers cross-questions on the other shifts so all 3 members master the entire study per Guidelines §7).
  - **Evening**: Final check & submission of PDF, code repository, and slides.

---

## 4. Optional Deep-Dive Modules (`A+ / B+ / C+` — Plug-in Catalog)

| Module | Owner | Research Question & Method | Literature Anchor | Est. Time |
| :--- | :---: | :--- | :--- | :--- |
| **A+1**: Lazy-to-Rich & Mode-Projected NTK Drift | A | Sweep MLP init scale $\alpha$ / width $W \in \{64,256,1024\}$; track mode-projected Jacobian/NTK drift and alignment with signal/4th-cumulant modes to pinpoint where fixed-feature theory breaks down and feature evolution accelerates higher-order learning. | `latourelle2026lazy`, `wang2026lowdim` | 0.5–1d |
| **A+2**: Optimizer Geometry Spectrum Reshaping | A | Compare Full-batch GD, SGD, Adam, and EDM2 unit-norm weight normalization on $\log\tau_i$ vs. $\log(1/\lambda_i)$ slope to test if Adam compresses $H_D$'s spectral spread. | `karras2024training` | 0.5d |
| **B+1**: Full-Matrix CIFAR-10 Transfer *(promoted to Core Pillar 2 on 2×5090)* | B | Expand from 6–10 targeted runs to full 30–40 run matrix across $N \in \{1\text{k},5\text{k},40\text{k}\}$, 2 widths, Conv vs. Patch-MLP, $q/w/qw$ interventions, and 3 paired seeds (~5–7h overnight on 2×5090). | `kadkhodaie2024generalization`, `karras2022elucidating` | 0.5d code + overnight GPU |
| **B+2**: Causal Cross-Noise Decoupling & Sampler Separation | B | (1) Counterfactually remove negative cross-noise entries via noise-interval decoupled heads (`ma2025deme`) or gradient-conflict projection (`go2023ant`) and test causal speedups on target modes. (2) Fix a single overfitted checkpoint ($\tau>\tau_{\rm over}$) and vary ODE vs. SDE churn & step counts to separate denoiser overfitting from generated copying. | `go2023ant`, `ma2025deme`, `buchanan2025edge` | 0.5–1d |
| **C+1**: Mechanism-Guided Online Noise Scheduler | C | Periodically reallocate $q(\sigma)/w(\sigma)$ toward noise bins with highest net positive held-out cross-noise influence $\sum_b \Delta L^{\rm val}_{b\leftarrow a}$ ($\mathbb{E}_q w=1$); benchmark vs. static uniform, Min-SNR, and loss-magnitude adaptive sampling (run on 64D synthetic + optional CIFAR-10 5k). | `kim2025adaptive`, `hang2023minsnr` | 0.5–1d |
| **C+2**: Principled Early-Stopping $\hat\tau_{\rm stop}$ & 2D Phase Diagram | C | Offline evaluate $\hat\tau_{\rm stop}$ (from $\frac{dR_*}{d\tau}$ / held-out gradient compatibility sign flip) vs. patience early stopping & Oracle $\tau^*_{\rm gen}$ (testing stop before $\tau_{\rm mem}$); plot `(N × W)` 2D phase diagram mapping acquisition / generalization window / memorization regimes. | `han2024score`, `urfin2026spectral`, `bonnaire2025regularization` | 0.5d (zero retraining) |
