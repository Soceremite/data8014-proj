# What Governs the Training Dynamics of Diffusion Models?

> 🌐 **Language / 语言切换**: **English** | [简体中文 (`README.zh-CN.md`)](README.zh-CN.md)  
> **Course Project**: DATA 8014 (Fall 2026, SLAI · Prof. Yi Ma's *Deep Representation Learning*) — **Shift D Complete (Representation Geometry, 11 Falsification-First Solutions, 9.0-Page Final Report & Visual-First Dual-Format Slides)**  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Latest Release (`shift-d`)** — Shifts A, B, C (**390 SHA-256 locked confirmation runs**) and **Shift D** (**199 fresh extension parent fits + 120 forecast forks** on disjoint seed IDs `201–205` / `201–203`, plus Siyi Qian's complementary 64D controls on `codex/siyi`) are complete and verified (`29/29 pytest` passing; zero modifications to all 4 SHA-256 locked release files).
>
> 📄 **[Final 9-Page Report PDF](paper/main.pdf)** · 🖥️ **[17-Slide Vector PDF](paper/slides.pdf)** · 📊 **[Editable English PPTX](docs/DATA8014_Final_Presentation.pptx)** · 📈 **[Results Summary](docs/RESULTS_SUMMARY.md#5-fresh-seed-data-8014-representation-geometry--causal-solutions-shift-d-seeds-201205--201203)** · 🗣️ **[Presentation Notes](docs/PRESENTATION.md)**
> **Hardware Policy**: **Single CUDA GPU (`≥ 6 GB` VRAM) fully sufficient** (verified peak VRAM: `0.03 GB` 64D / `2.28 GB` `M5a` UNet / `3.69 GB` `M5b` `DiT-S/4`; zero DDP; optional 2× RTX 5090 job-level parallelism)

---

## 📚 Documentation Hub (Start Here)

To keep the repository easy to navigate across shifts, detailed specifications, verified results, and role playbooks are organized into modular Markdown documents:

| Document | Language | What It Covers | Primary Reader | Status |
| :--- | :---: | :--- | :---: | :---: |
| **[`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md)** | [EN](docs/RESULTS_SUMMARY.md) \| [中文](docs/RESULTS_SUMMARY.zh-CN.md) | **Living Scoreboard**: Shift A (`F1–F4`), Shift C (390 locked runs), & **Shift D (199 fresh-seed parent fits + 120 forecast forks: DATA 8014 geometry & targeted fixes)** | Everyone / Reviewers | `Shift D Verified` |
| **[`docs/SHIFT_GUIDES.md`](docs/SHIFT_GUIDES.md)** | [EN](docs/SHIFT_GUIDES.md) \| [中文](docs/SHIFT_GUIDES.zh-CN.md) | **Role-by-Role Playbook**: exact ownership (`Member A/B/C/Finale`), **5-step Member B takeover**, Day 4–6 execution order & Member C guide | Member B & Member C | `Active` |
| **[`docs/HANDOFF_1.md`](docs/HANDOFF_1.md)** | [EN](docs/HANDOFF_1.md) \| [中文](docs/HANDOFF_1.zh-CN.md) | **Shift A → Shift B Handoff**: exact `$DIFF_SHARED_DIR` paths, split SHA-256 checksums, verified metrics & Member B checklist | Member B / Reviewers | `Complete` |
| **[`docs/HANDOFF_2.md`](docs/HANDOFF_2.md)** & **[`PILOT_FREEZE.json`](docs/PILOT_FREEZE.json)** | [EN](docs/HANDOFF_2.md) \| [JSON](docs/PILOT_FREEZE.json) | **Shift B Handoff & Pilot Freeze** *(branch `codex/shift-b`, included in `shift-d`)*: Seed-0 freeze (JVP + 12 Exp 4 cells), Exp 2 audit (`cos=0.072`) & 390-run confirmation training | Member C / Reviewers | `Complete` |
| **[`docs/HANDOFF_3.zh-CN.md`](docs/HANDOFF_3.zh-CN.md)** & **[`SHIFT_C_PROTOCOL.md`](docs/SHIFT_C_PROTOCOL.md)** | [中文](docs/HANDOFF_3.zh-CN.md) \| [EN](docs/SHIFT_C_PROTOCOL.md) | **Shift C Handoff & Locked Test Release** *(branch `codex/shift-c`, included in `shift-d`)*: Dec. 14 one-time test release (4 SHA-256 locked files), paired JVP/local-trend scores & CIFAR-10 diagnostics | Everyone / Reviewers | `Complete (Locked)` |
| **[`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md)** | [EN](docs/EXPERIMENTAL_SPEC.md) \| [中文](docs/EXPERIMENTAL_SPEC.zh-CN.md) | **Single Source of Truth (Rev. 4+)**: falsifiable `RQ1–RQ3`, explicit conditions `C1–C5`, audited math/probe fixes & **Zero-TBD Master Settings Matrix (§6)** | Everyone | `Locked (Rev. 4+)` |
| **[`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)** | [EN](docs/PROJECT_PLAN.md) | Date-anchored 10-day SLAI relay schedule (`Dec. 6 – Dec. 15`), Tier A / `Tier B3+` milestones & Appendix plug-ins | Everyone | `Locked (Rev. 4+)` |
| **[`docs/DECISION_LOG.md`](docs/DECISION_LOG.md)** | [EN](docs/DECISION_LOG.md) | Locked commitments (`D-001`–`D-009`), Day 1 empirical GPU benchmark, Pilot-freeze registry (§3) & shift-level AI tools log | Everyone | `Living Log` |
| **[`docs/LITERATURE_MAP.md`](docs/LITERATURE_MAP.md)** | [EN](docs/LITERATURE_MAP.md) | 2021–2026 top-venue literature alignment, published BibTeX metadata & Related Work differentiation | Member C (Writing) | `Complete` |
| **[`docs/HANDOFF_TEMPLATE.md`](docs/HANDOFF_TEMPLATE.md)** | [EN](docs/HANDOFF_TEMPLATE.md) | Standardized baton-pass template for creating `docs/HANDOFF_2.md` on Dec. 11 evening | Member B (Day 6) | `Template` |
| **[`docs/SIYI_CONTRIBUTIONS_SUMMARY.md`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md)** | [EN](docs/SIYI_CONTRIBUTIONS_SUMMARY.md) | **Siyi Qian Independent 64D Controls** *(distilled from `codex/siyi`)*: skip-reference/zero-init audit (`86/20 → 108/326`), 99.2% scale matching, Fourier power-vs-frequency flip, identical-multiset order reversal & GMM layer-divergent readout | Everyone / Reviewers | `Integrated (Scheme A)` |
| **[`paper/main.pdf`](paper/main.pdf)** ([`paper/main.tex`](paper/main.tex)) | [PDF](paper/main.pdf) \| [LaTeX](paper/main.tex) | **Final DATA 8014 Report** (exact **9.0p main text** + 20p References/Appendix, 29p total, incl. bold/underlined comparison tables, 14-intervention ledger, Siyi Qian's 64D Table 13 & 8-figure Visual Gallery App.~G; zero overfull/undefined refs) | Reviewers + All | `Shift D Final` |
| **[`paper/slides.pdf`](paper/slides.pdf)** & **[`DATA8014_Final_Presentation.pptx`](docs/DATA8014_Final_Presentation.pptx)** | [Vector PDF](paper/slides.pdf) \| [PPTX](docs/DATA8014_Final_Presentation.pptx) | **10-Min Pure-English Visual-First Presentation** (17 slides: 13 main + 2 Q&A backup + 14-experiment master ledger + full-circle closing synthesis answering the title; timed English speaker notes) | Presentation + All | `Shift D Final` |
| **[`docs/DATA8014_Project_Guide_zh.pdf`](docs/DATA8014_Project_Guide_zh.pdf)** | [中文 PDF](docs/DATA8014_Project_Guide_zh.pdf) \| [LaTeX](docs/DATA8014_Project_Guide_zh.tex) | **Zero-Background Chinese Walkthrough & Defense Playbook**: codename-free diffusion tutorial, full research roadmap, slide-by-slide script for all 17 slides & 10 Prof. Yi Ma Q&A drills | Onboarding / Defense | `Shift D Final` |

---

## 1. Overall Research Roadmap

### Central Falsifiable Question
> *Along the optimization-time axis $\tau$ of a shared-parameter continuous-time EDM denoiser $D_{\theta(\tau)}(x_\sigma,\sigma)$ ($\sigma\in[10^{-2}, 80]$ on 64D synthetic; $\sigma\in[0.004, 160]$ at $\sigma_{\rm data}=1$ on CIFAR-10), to what extent does the **mode-resolved, held-out cross-noise coupling operator** $I^{\rm val}_{v,b\leftarrow a}(\tau)$ explain and prospectively predict (i) statistical mode acquisition order, (ii) mode-wise responses to training-design interventions $(q, w, \text{architecture})$, and (iii) finite-sample population-risk deterioration $\tau_{\rm over}$—and what exact dynamical conditions (`C1–C5`) define its validity regime versus its failure boundaries?*

### End-to-End 10-Day Research & Relay Flow

```mermaid
flowchart TD
    Q["Central Question: RQ1-RQ3 under Explicit Conditions C1-C5"] --> A["Shift A (Days 1-3, DONE): Exact Theory, M1-M4, Exp 1 (26 Pilot + 60 Confirm), A+1..4, Tier B3+ Benchmark"]
    A --> B["Shift B — Pilot freeze and training of 390 trajectories and forks"]
    B --> C["Shift C — Dec. 14 test release, paired scores, figures and report"]
    C --> D["Shift D (DONE, branch shift-d): DATA 8014 Representation Geometry (R1/R2), 11 Falsification-First Solutions on Fresh Seeds 201-205/201-203, 9p Report & Visual-First 17-Slide Deck"]
    D --> E["Finale: Confirm Siyi Qian Contributions & Live Course Presentation"]
```

### Three Operational Research Questions & Five Validity Conditions (`C1–C5`)
Full mathematical definitions and zero-TBD hyperparameters live in [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) §0–§6:

1. **RQ1 — Acquisition & Intervention Mechanism (Exp 1–3)**: Under unconfounded optimizer axes (**Axis 1A** `Full-GD` exact ODE theory, **Axis 1B** matched `Adam lr=1e-3, B=64` across `M1–M4`, **Axis 1C** `SGD vs. Adam` bridge) and normalized $F$-space effective step scale ($\mathbb{E}_q[w_F]=1$), how do data covariance spectra, covariance-matched fourth-order cumulants, and cross-noise parameter sharing ($I_{v,b\leftarrow a}$, probed inline in FP32 eager mode with 10 JVPs) govern mode acquisition $\tau_i(\rho)$ (on a dual-resolution early grid) and intervention shifts across `EDM`, `Min-SNR-5`, `q_low`, `qw-control`, and decoupled `M4` / `M5a` UNet vs. `M5b` `DiT-S/4`?
2. **RQ2 — Prospective Prediction & Failure Boundaries (Task 1a / 1b / 2)**: Starting at $\tau \ge \tau_{\rm start}=1{,}000$ with the locked log-exp predictor ($H=2{,}000$ synthetic / $H=5{,}000$ CIFAR-10; `val_probe` input → locked `test`/population target across 5 paired synthetic seeds `101–105` and 3 paired CIFAR-10 seeds `101–103`), when does $I^{\rm val}_{v,b\leftarrow a}$ beat **Baselines 1, 2, 3, and 3b (diagonal $qw$-rescaled)** (evaluated strictly on `is_canonical_grid == 1`), and where do curvature noise floors (**C1**), rich-regime NTK drift (**C2**), and optimizer preconditioning (**C3**) bound its accuracy?
3. **RQ3 — Denoiser Overfitting vs. Reverse-Sampling Memorization (Exp 4 & CIFAR-10)**: Across nested $(N, W)$, does training-time denoiser overfitting ($\tau_{\rm over}$ on $w_{\rm train}$-matched $L_{\rm val}$, cross-checked with $\langle\nabla L_{\rm val}^{(w_{\rm train})}, \overline{\Delta\theta}\rangle > 0$) coincide with per-`(dist, N, seed)` `val_cal`-calibrated generated-sample copying ($\tau_{\rm mem}$ via two-sample test + underfitting gate) and offline Heun-ODE sample quality (multi-scale RBF-MMD / KID / Coverage / equal-pool Affinity), or does reverse-sampling geometry decouple them (**C5**)?

**Scope Hierarchy (Strictly Targeting a ≤ 9.0-Page Main Text + Unlimited Appendix)**:
- **Primary Synthetic Core**: Covariance-matched `Gauss-Spec` ($\alpha=1.5$) vs. `NonGauss-4thPair` ($\kappa_4=-1.3122$).
- **Secondary Synthetic Controls**: `Gauss-Spec` ($\alpha=0.5$), `Gauss-LowRank` ($r\in\{8,16\}$), and `GMM-Cross` ($K=8$).
- **Natural-Image Core (Locked Paper-Grade `Tier B3+`)**: **42 full CIFAR-10 runs + 18 short Task 1b forks** (`M5a` UNet `11.61M` vs. `M5b` `DiT-S/4` `25.04M`, **`-7.1% ≤ ±15%` FLOPs match**, peak VRAM `3.69 GB`; $N\in\{1\text{k}, 5\text{k}, 10\text{k}, 40\text{k}\}$, hflip OFF, four radial DCT rings, offline NFE-matched Heun-35 PF-ODE vs. EDM SDE).
- **Appendix-Only Stress Tests (`A+/B+/C+`)**: `A+1..4` (completed), `B+1..2` (extended CIFAR-10 scaling & ODE/SDE decoupling), `C+1..2` (mechanism-guided scheduler & offline early-stopping analysis).

---

## 2. Who Does What — 10-Day Team Relay Ownership

Full day-by-day checklists and handoff gates live in [`docs/SHIFT_GUIDES.md`](docs/SHIFT_GUIDES.md) and [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md):

| Shift & Dates | Owner | Core Scientific & Engineering Ownership | Status | Exit Gate / Deliverable |
| :--- | :---: | :--- | :---: | :--- |
| **Shift A**<br>`Days 1–3` (`Dec. 6–8`) | **Member A**<br>*(Yadong Liu)* | Rev. 4+ framing (`RQ1–RQ3`, `C1–C5`, Master Settings), env & caches, paper-grade `M5a`/`M5b` GPU benchmark, 4 exact synthetic $m^*$ + disjoint splits, 400k dual-res ODE, `M1–M4`, dual-res trainer + offline Heun ODE/SDE, inline FP32 Exp 2 probe (10-JVP + step-0 fix), **26 Pilot + 60 Confirm Exp 1**, **four 3-seed `A+1..4` stress tests** | **`[x] DONE`** | `7/7 pytest`, GPU `smoke_test.py`, `HANDOFF_1.md` & `RESULTS_SUMMARY.md` pushed to `origin/master` |
| **Shift B** | Wenzhe Wang | Experiments 2–4, image pipeline, pilot freeze and confirmation training | Complete | [Handoff](docs/HANDOFF_2.md) |
| **Shift C** | Wenzhe Wang | Test release, paired comparisons, figures, initial report & presentation draft | **`[x] DONE`** | [Protocol](docs/SHIFT_C_PROTOCOL.md) |
| **Shift D**<br>*(branch `shift-d`)* | **Yadong Liu** | **DATA 8014 Deep Representation Learning synthesis (Ch. 2–6 / HW1–HW4)**: Modules `R1`/`R2` (`GMM-Cross` 3D MCR², `Gauss-LowRank` 4× rank cutoff, `R2` coding-rate rebound & local Jacobian flattening), `S-W`/`S-M`/`S-P` (170 fresh synthetic parent fits + 120 forks, `201–205`), `M2` CIFAR-10 skip-bottleneck ladder & 384D geometry (11 runs), `W-CIFAR` 3-seed cross-arch weighting (18 runs), 9.0p final paper + visual-first dual-format slides | **`[x] DONE`** | `29/29 pytest`, 4 SHA-256 locks intact, [`paper/main.pdf`](paper/main.pdf), [`paper/slides.pdf`](paper/slides.pdf), [`DATA8014_Final_Presentation.pptx`](docs/DATA8014_Final_Presentation.pptx) |
| **64D Controls**<br>*(branch `codex/siyi`)* | **Siyi Qian** | **Independent 1%-loss-certified 64D direct-$x_0$ studies** (seeds `301–613`): skip-reference/zero-init audit (`86/20 → 108/326`), matched data–noise scaling (`99.2%`), Fourier power-vs-frequency & CNN locality decoupling, identical-multiset order reversal, GMM layer-divergent readout vs. memorization | **`[x] DONE`** | Distilled via Scheme A into [`SIYI_CONTRIBUTIONS_SUMMARY.md`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md), Paper App. Table 13 & unified slides |
| **Finale** | **All (`A + B + C`)** | Unified paper, 17-slide pure-English deck & live 10-min presentation rehearsal | **`[x] Ready`** | **Final Course Submission & Presentation** |

*(Member B and Member C: confirm the exact `Siyi Qian / Wenzhe Wang` assignment in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2 and [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §4 before starting Day 4.)*

---

## 3. End-to-End Verified Results (`Shift A → Shift B → Shift C → Shift D`)

> **Branch Lineage Note**: Branch `shift-d` is built directly on top of `codex/shift-c` (which itself merges `codex/shift-b` and `master`). Every Shift A, B, C, and D script, handoff doc, SHA-256 locked archive (`results/confirmation/`), and fresh-seed artifact (`results/ext_solutions/`, `results/ext_cifar/`) is preserved intact in `shift-d`.

### 3.1 Shift A Highlights — Mode Acquisition, Sharing & `C1/C2` Foundations (`60` Confirm + `A+1..4`)

Four core mechanistic conclusions are already established across **26 Pilot runs (`seed 0`)**, **60 Multi-Seed Confirmation runs (`12 conditions × 5 paired seeds 101–105`, evaluated strictly on `val_target` & `val_cal`; `test` 100% locked)**, and **four 3-seed Appendix stress tests (`A+1..4`)**. Full tables, per-condition metrics, and remaining open questions are tracked in **[`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md)** ([简体中文](docs/RESULTS_SUMMARY.zh-CN.md)):

| # | Verified Finding (Answering *"What Governs Training Dynamics?"*) | Key Quantitative Evidence | Artifacts |
| :-: | :--- | :--- | :--- |
| **F1** | **Variance-ordered acquisition depends on reference baseline & representation**: linear denoisers obey strict covariance-ordered rates; shared EDM+LayerNorm `M3` appears inverted under step-0 half-times (`86 vs. 20`) due to random-output tail inflation (`2.55×` skip floor), flipping back to `108 vs. 326` (skip ref.) and `122 vs. 428` (zero-init; [`codex/siyi`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md)) | `M1-GD` (`1A`): `tau50(1–4 / 33–64) = 10.0 / 70.0` (**7.0×**, 5/5 seeds; ODE diff `<4e-4`) · `M1-Adam`: `10.0 / 52.0` (**5.2×**) · `M3-Adam`: `86.0 / 20.0` (step-0 ref.) → **`108 / 326`** (fixed skip ref.) / **`122 / 428`** (zero-init); `Adam` cuts `R*` **3.7×** | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`SIYI_CONTRIBUTIONS_SUMMARY.md`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md)<br>[`fig_exp1_modes.pdf`](results/figs_shift_a/fig_shift_a_exp1_modes.pdf) |
| **F2** | **Cross-noise parameter sharing (negative transfer) directly throttles top modes**: isolating noise intervals (`M4`, 3 towers, matched active FLOPs) eliminates cross-tower leakage and speeds top-band learning **2.5–2.9×** | `M4` max cross-tower influence = **`0.000000`** on **10/10** Confirmation runs (vs. `M3` `32.8%–34.3%` harmful off-diagonal pairs) · `tau50_band_1_4`: `86.0 → 30.0` (**2.87×**, 5/5 wins on `Gauss`); `60.0 → 24.0` (**2.50×**, 4 wins / 1 tie on `NonGauss`) · lowest `NonGauss` $E_{\rm nl} = 0.00218 \pm 0.00016$ | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`fig_exp2_audit.pdf`](results/figs_shift_a/fig_shift_a_exp2_audit.pdf) |
| **F3** | **4th-cumulant recovery is jointly gated by Rich feature evolution (`C2`) and spectral variance concentration**: linear/lazy models Gaussianize, NTK drift drives a **7.7×** risk gap, and higher $d$ sharpens top-4 recovery **4.15×** | `M1-GD` `R*` jumps **27.8×** (`0.00046 → 0.01279`, `Kurt=1.309`) · `GMM-Cross` neural `M3/M4` cut $E_{\rm nl}$ **5.0–5.3×** vs. `M1/M2a` · `A+1` ($\alpha: 4\to 0.25$): NTK drift `0.61→32.0` cuts 4th-cumulant risk **7.7×** (`0.0247→0.0032`) · `A+3` ($d: 32\to 128$): `M3` `top-4` kurtosis RMSE improves **4.15×** (`0.624→0.150`) | [`a1_summary.csv`](results/ext_A/a1_lazy_rich/a1_summary.csv)<br>[`a3_summary.csv`](results/ext_A/a3_dim_scaling/a3_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |
| **F4** | **First-order cross-noise tangent theory has a sharp Curvature-SNR phase boundary at $\kappa_{\rm rms} \approx 1$ (`C1`)**: 1-step probes align with 10-JVP early (`+0.996`), then invert at the constant-LR noise floor (`-0.579`) | `A+4` (360 probes across 3 seeds × 5 models × 5 ckpts): Linear ($\kappa<0.3$, `n=94`) `corr = +0.996`, sign **`95.5%`** · Transition ($0.3\le\kappa<1.0$, `n=75`) `corr = +0.932`, sign **`86.1%`** · Noise floor ($\kappa\ge 1.0$, `n=131`) `corr = -0.579`, sign **`58.0%`**; `81–86%` curvature residuals positive | [`a4_summary.csv`](results/ext_A/a4_c1_curvature_snr/a4_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |

- **Paper-Grade CIFAR-10 Hardware Benchmark (Verified & Locked as `Tier B3+`)**: `M5a` UNet (`base_ch=96`, **11.61M**, `1,510M MACs/img`, `59.0 steps/s`, FP32 10-JVP `9.81 s`, peak **`2.28 GB`**) vs. canonical `M5b` `DiT-S/4` (`dim=384, d=12, h=6`, **25.04M**, `1,403M MACs/img`, **`-7.1% ≤ ±15%` FLOPs match**, `47.6 steps/s`, FP32 10-JVP `19.75 s`, peak **`3.69 GB`**) → full 36-run `Tier B3+` fits `~14.6 h` on 1× RTX 5090 (or `~7.3 h` across 2 GPUs).

### 3.2 Shift B Highlights — Pilot Freeze, Exp 2 Audit & 390-Run Confirmation Training *(from `codex/shift-b`)*

Full details in [`docs/HANDOFF_2.md`](docs/HANDOFF_2.md) and [`docs/PILOT_FREEZE.json`](docs/PILOT_FREEZE.json) (`test` split stayed 100% sealed throughout Shift B):

| Shift B Milestone | Scope & Executed Runs | Key Verified Findings | Artifacts |
| :--- | :--- | :--- | :--- |
| **Seed-0 Pilot & Freeze** | `4` Exp 2 + `54` Exp 3 (`18` full + `36` forks) + `30` Exp 4 cells + `2` full CIFAR-10 (`+6` forks) | Frozen selector chose JVP velocity (mean `354.04` vs `390.60` 1-step) & `12` phase-boundary Exp 4 cells before unlocking confirmation. | [`PILOT_FREEZE.json`](docs/PILOT_FREEZE.json)<br>[`pilot_forecasts.csv`](results/confirmation/pilot/pilot_forecasts.csv) |
| **Exp 2 Probe & Shear Basis Audit** | `26` Shift A trajectories + paired identity vs. shear `L²(q)` M1 bases (`seed 0`) | Median empirical/JVP correlation `0.962` (SGD), `0.768` (Adam), `0.473` (GD); **Adam live vs. frozen-preconditioner cosine = `0.072`** (`C3`); shear basis shifts tail $\tau_{50}$ `70 → 60`. | [`HANDOFF_2.md`](docs/HANDOFF_2.md)<br>[`exp2_probe_run_summary.csv`](results/confirmation/pilot/exp2_probe_run_summary.csv) |
| **390-Run Confirmation Training** | **330 synthetic** (`90` Exp 3 + `180` forks + `60` Exp 4, seeds `101–105`) + **60 CIFAR-10** (`42` full + `18` forks, seeds `101–103`) | Bit-exact checkpoint & optimizer-moment/RNG restore verified on all `180` synthetic + `18` CIFAR forks; validated offline Heun-35 ODE vs. 69-NFE SDE pipeline. | [`HANDOFF_2.md`](docs/HANDOFF_2.md)<br>[`results/confirmation/val_target/`](results/confirmation/val_target/overall.csv) |

### 3.3 Shift C Highlights — Locked Dec. 14 Test Release & Four Anomalies *(from `codex/shift-c`)*

One-time test release on Dec. 14 (`results/confirmation/test/`, **4 files SHA-256 locked**; full breakdown in [`docs/HANDOFF_3.zh-CN.md`](docs/HANDOFF_3.zh-CN.md) & [`docs/SHIFT_C_PROTOCOL.md`](docs/SHIFT_C_PROTOCOL.md)):

| Shift C Discovery | Quantitative Evidence on Locked Test Release (`101–105` / `101–103`) | Artifacts |
| :--- | :--- | :--- |
| **JVP Magnitude Collapse vs. Directional Ranking** | Uncalibrated 1-step JVP loses badly on primary **RMSE** across all `5/5` cohorts (`287.8–711.6` vs. Local Trend `0.29–2.98`, due to `54–94%` curvature cancellation `C1`), yet wins secondary **Spearman ordering** on `4/5` cohorts (`+0.28..+0.550`, CIFAR fork `+0.550 vs +0.283`) and Task 2 risk **AUROC** on Exp 3 (`0.876 vs 0.552`) & CIFAR (`0.892 vs 0.806`). | [`overall.csv`](results/confirmation/test/overall.csv)<br>[`per_seed.csv`](results/confirmation/test/per_seed.csv)<br>[`per_run.csv`](results/confirmation/test/per_run.csv) |
| **Strict Phase Timing (`τ_gen < τ_cand < τ_mem`) & Probe Misses** | Across `60` Exp 4 runs, loss-based overfitting (`τ_cand`) occurs in `50/60`, covering **30/30** sustained-copying runs with **100% strict lead** (median **`8,750` updates**). Adding the 1-step probe gate (`τ_over`) misses `41/50` overfitters (`9/60` pass; `0/42` on CIFAR). At `N=256`, widening `64→512` raises copying `0.96% → 48.00%`. | [`outcomes.csv`](results/confirmation/test/outcomes.csv)<br>[`samples.csv`](results/confirmation/test/samples.csv) |
| **CIFAR-10 `N=5k`: Min-SNR Sign Flip & ODE→SDE Split** | `Min-SNR-5` degrades **U-Net** `3/3` (`KID 0.0372 → 0.0546`, Cov `-9.8 pp`) yet improves **DiT-S/4** `3/3` (`KID 0.0451 → 0.0332`, Cov `+8.4 pp`) while scalar $R_{\rm test}$ worsens on both. At fixed weights (69 NFE), switching Heun ODE → Stochastic SDE improves U-Net `3/3` (`0.0372 → 0.0320`) yet slightly worsens DiT (`0.0451 → 0.0478`). | [`samples.csv`](results/confirmation/test/samples.csv)<br>[`HANDOFF_3.zh-CN.md`](docs/HANDOFF_3.zh-CN.md) |
| **CIFAR-10 `N=1k`: 14× Architectural Copying Split** | At 50k updates, smaller **U-Net** (`11.61M`) copies **`17.10%`** of samples (`277–373` distinct prototypes/seed, Fisher $p < 10^{-112}$, Affinity `0.601`, `unique_fraction=0.37–0.40 < 0.50` gate), whereas FLOPs-matched **DiT-S/4** (`25.04M`) stays at **`1.17%`** with better KID (`0.0600 vs 0.0773`). | [`samples.csv`](results/confirmation/test/samples.csv)<br>[`manifest.json`](results/confirmation/test/manifest.json) |

### 3.4 Shift D Highlights — DATA 8014 Representation Geometry & 11 Falsification-First Solutions (Fresh Seeds `201–205` / `201–203`)

All Shift D diagnostics and interventions ran strictly on **fresh disjoint seeds** (zero leakage into locked Shift C seeds `101–105` / `101–103`; all 4 SHA-256 locked files untouched; full breakdown in [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) §5):

| DATA 8014 Pillar | Mechanism / Intervention | Fresh-Seed Result (Verified Wins & Honest Failure Boundaries) | Key Figure |
| :--- | :--- | :--- | :---: |
| **Ch. 4 / HW3 · MCR²** | Spontaneous mid-$\sigma$ MCR² (`GMM-Cross`, $K=8$) | Trained `M3`/`M4` form an inverted-U mid-$\sigma$ peak (**$\Delta R_{0.5}=68.8\text{–}70.4$ bits**, 8×8 block-diagonal Gram matrix) vs. `40.4` frozen `M2b` & `14.1` raw input (`6×` lower $R_*$). | [`pres_02`](results/figs/pres_v2/pres_02_mcr2_manifold_gram.png) |
| **Ch. 2 / HW1 · Subspaces** (`wang2026lowdim`) | Low-rank filtering (`r=8`) + `M3SplitHead` (`+8.6%`) | `M3`/`M4` compress high-$\sigma$ rank **4×** (`78.3 → 19.8–21.1`, **97%** Bayes signal energy vs. `46%` `M2b`, `14×` lower $R_*$). `M3SplitHead` recovers `90–100%` of `M4`'s speedup (`70→30`, `58→22`) — caveat: hard switching hurts NonGauss kurtosis (`0.113→0.353`). | [`pres_03`](results/figs/pres_v2/pres_03_lowrank_cka_heatmaps.png) |
| **Noise Weighting** (`S-W` + `W-CIFAR`) | `Min-SNR-5` (✗) → `Floored MSNR` (△) → **`Annealed MSNR` (✓)** | Static `Min-SNR-5` cuts bin-0/bin-9 mean residual weights `461×/945×` vs. EDM. `Floored MSNR` (`c=0.25`) halves tail lag (`148→76`). **`Annealed MSNR`** attains lowest 64D $R_{\rm test}$ (6 arms) AND lowest 3-schedule mean Heun-35 KID on **both** U-Net (`0.0381`; 3/3 vs. Min-SNR, 2/3 vs. EDM) and DiT (`0.0327`; 3/3 vs. EDM, 2/3 vs. Min-SNR; mean **`0.0354`**, Cov **`40.0%`**) — boundary: scalar $R_{\rm test}$ trails EDM (`0/3`). | [`pres_05`](results/figs/pres_v2/pres_05_noise_strip_weighting.png) |
| **§3.3 / HW2 · Edge of Memorization** (`buchanan2025edge`) | Coding-rate rebound + local flattening + **Offline Rollback (`S-M`)** | On `N=256`, low-$\sigma$ $R_{0.5}$ drops to `78.6 bits` (0.5k), rebounds to `126.8` by $\tau_{\rm cand}=1\text{k}$, peaks at `287.1` (16k; max $\Delta_{\rm tv}R=+34.7$ at 8k), and finishes at `284.5` (gap `+22.6`, Jacobian `0.99→0.52`). Offline rollback clears **31/31** detector-positive final runs (`47.9%→1.2%` at $\tau_{\rm cand}$ / `0.5%` at `val-min`, risk cut up to `34.6×`); only $\tau_{\rm cand}$ leaves `N=5k` at 30k. | [`pres_04`](results/figs/pres_v2/pres_04_mem_rank_voronoi.png) |
| **Ch. 5 / HW4 · Skip Bottlenecks** (`M2`) | `no_skip32` (✗) → `skip32_drop05` (✗/△) → **`no_skip32_16` (✓)** | **Paired s201 gates** (vanilla `18.74%`, KID `0.0770`): cutting only `h1` (`19.66%`) or `Dropout2d(0.5)` (`22.54%` at 50k; `+rollback` `0.32%`, KID `0.0721`) fails to cut 50k flags. **3-seed ablation**: zeroing **both `h1+h2`** (nominal `11.61M`) lowers U-Net 384D rank **3.67×** (`117.9→32.1 ≈ DiT 28.0`), cuts pixel flags **61%** (`16.9%→6.6%`), $R_{\rm test}$ **-41%**, Cov **+4.0 pp**. Offline $\tau_{\rm cand}$ rollback (mean 7.5k, detected 8.5k; 83% nominal savings) cuts U-Net flags **26×** (`0.66%`) yet **hurts** DiT (`KID 0.055→0.095`). | [`pres_07b`](results/figs/pres_v2/pres_07b_cifar_copy_and_384d.png) |
| **Replay Forecasting** (`S-P`) | `JVP` (✗) → `Cal. JVP` (✗) → `Pow/Raw Shadow` (△) → **`Cal. K=50 Replay` (✓)** | Raw JVP (`394–615`), cal. JVP (`0.69–0.81`), and power-law `K=50` (`13.6–19.8`) lose to `zero_pred` (`0.59–0.74`); raw `K=20` edges zero on Exp 4 (`0.602 vs 0.604`). **Only `shadow_K50_cal`** beats `zero_pred` in mean RMSE across all 3 cohorts (`0.547`/`0.692`/`0.586`, zero-relative skill `+0.056..+0.135`), while uncalibrated raw `K=50` lifts $[\tau_{\rm cand},\tau_{\rm cand}+1\text{k}]$ overfit corroboration **2.8×** (`5/25→14/25`) — limit: privileged RNG replay; trails 1k-step trend on 10/30 eligible Exp 4 Task 2 AUROC (`0.60 vs 0.94`). | [`pres_06`](results/figs/pres_v2/pres_06_jvp_heatmap_curvature.png) |

### 3.5 Complementary 64D Controlled Studies (`codex/siyi`, Siyi Qian — Scheme A Integration)

Siyi Qian's supplementary EDM validation reproductions (`101–105`) and 1%-loss-certified direct-$x_0$ controlled studies (branch `origin/codex/siyi`, 21 commits from `bcf09bb` exclusive through `ad35bee` inclusive, `189.74 MiB`, seeds `301–305`, `401–409`, `501–503`, `611–613`) are integrated cleanly via [`docs/SIYI_CONTRIBUTIONS_SUMMARY.md`](docs/SIYI_CONTRIBUTIONS_SUMMARY.md) and Paper Appendix Table 13 without importing raw binary archives:

- **EDM skip-reference & zero-init reproductions**: 20 CPU EDM validation runs (`101–105`) corroborated by `301–305` diagnostics show apparent step-0 inversion (`86 vs. 20`) stems from random-output tail inflation (`2.55×` skip floor); fixed EDM skip reference (`108 vs. 326`) and zero-init output (`122 vs. 428`, 5/5) restore head-before-tail ordering.
- **Matched data–noise scaling**: Scaling data and $\sigma$ identically shrinks 10k normalized MSE spread **99.2%** (`99.3%` Bayes floor); six static VE schedules rank weak-mode error with exact **Spearman $\rho=-1.0$** (3/3), yet exposure ratio (`1.69×`) underpredicts actual speed ratio (`66×`).
- **Fourier power-vs-frequency & CNN locality**: Swapping low/high power (`1.8/0.2 ↔ 0.2/1.8`) flips MLP onset (`100/2,000 → 2,000/100`) and local CNN onset (`100/200 → 200/75`), while permuting CNN spatial positions inflates residual error **17×** (`0.0079 → 0.1357`).
- **Identical-multiset order reversal**: Reversing high/low bias across steps `0–400` and `400–800` with an identical sorted multiset of 51,200 $\sigma$ draws splits step-800 spectral error (`0.814 vs. 2.259` on `401–403`; `0.814 vs. 2.089` on `401–406`; 6/6 low-first rebound); virtual 1-step sign match is **57.6%** (`140/243`).
- **GMM layer-divergent readout vs. memorization**: Widening `128→384` speeds 50% strong-hit onset **5.33×** (`16k→3k`, `501–503`); across 2k–30k (`12.0%→99.4%` hits), Block-2 class readout still gains **+1.22 pp** while pre-output readout drops **−1.93 pp**; mid-noise halving only delays onset (`4.5k→6.5k`, ~99% at 30k), and single-gap $G$ fails out-of-distribution (MAE `5.48 → 34.6 pp`).

---

## 4. Reproduce Confirmation Analysis & Shift D Extensions

1. [Shift B](docs/HANDOFF_2.md) and the [pilot lock](docs/PILOT_FREEZE.json) record the training and selection decisions.
2. Read the [Shift C protocol](docs/SHIFT_C_PROTOCOL.md). The test set was released once on Dec. 14 (`results/confirmation/test` vs `val_target`). All 4 locked files are verified by SHA-256.
3. **Verify everything (no GPU needed for tests/tables/slides)**:
   ```bash
   # Full 29-test suite (18 Shift A/B/C + SHA-256 locks + 7 Phase-1 + 4 Phase-2 tests)
   OMP_NUM_THREADS=1 pytest -q tests/

   # Rebuild Shift D tables, paper figures, visual-first PPT figures & editable PPTX
   OMP_NUM_THREADS=1 python scripts/extension_tables.py
   OMP_NUM_THREADS=1 python scripts/extension_figures.py
   OMP_NUM_THREADS=1 python scripts/slide_schematics.py
   OMP_NUM_THREADS=1 python scripts/generate_presentation_visuals.py --only 1 2 3 4 5 6 8
   OMP_NUM_THREADS=1 python scripts/build_pptx.py

   # Recompile 9-page paper & 17-slide vector PDF offline via Tectonic
   tectonic -X compile paper/main.tex --only-cached
   tectonic -X compile paper/slides.tex --only-cached
   ```
4. **Re-run Shift D fresh-seed GPU experiments** (`seeds 201–205` synthetic; `201–203` CIFAR-10):
   - Synthetic geometry & fixes: `src/extensions/ext_rep_geometry.py` (`R1`) and `src/extensions/ext_solutions.py` (`sw`, `sm`+`R2`, `sp`, GPU-batched via `src/extensions/batched_mlp.py`).
   - CIFAR-10 bottleneck & weighting: `src/extensions/ext_cifar_solutions.py` (`M2` & `W-CIFAR`, with runtime guard refusing locked seeds `{0, 101, 102, 103}`).
   - Real CIFAR-10 visual assets for Slide 5 & Slide 10: `scripts/capture_cifar_visuals.py` → `scripts/generate_presentation_visuals.py --only 7`.

## 5. Environment Setup & Execution Policy

```bash
conda create -n diffdyn python=3.11 -y
conda activate diffdyn
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 1. Verify CUDA / BF16 / empirical M3/M5a/M5b throughput & VRAM
python scripts/check_env_5090.py --benchmark

# 2. Full 2-minute single-GPU verification (7/7 pytest + GPU E2E)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU python scripts/smoke_test.py --device cuda:0
```

- **Single-GPU-First + Optional Multi-GPU Scaling (Zero DDP)**: Every model and FP32 10-JVP probe peaks at `< 4 GB` VRAM (`cuda:0` default). When multiple GPUs are available, fan out independent seeds/conditions with `CUDA_VISIBLE_DEVICES=0` / `1` or `--gpus 0,1` with `--resume` enabled (use `nohup ... > run.log 2>&1 &` on containers without `tmux`).
- **Inline vs. Offline Evaluation Isolation**: Run **only** scalar logging and inline FP32 Exp 2 probes (requiring live Adam state in RAM; eager mode on `model._orig_mod`) inside training. Run Heun ODE/SDE sampling, InceptionV3 KID, Coverage/Affinity, and $d_1/d_2$ copy detection **offline** via `scripts/eval_offline.py`.

---

## 6. Repository Structure

```text
.
├── README.md / README.zh-CN.md      # Project control center, roadmap, hub table & onboarding (EN / ZH)
├── requirements.txt                 # Pinned Python dependencies (PyTorch 2.8.0+cu128 + torch-fidelity)
├── .gitignore / .gitattributes      # Excludes raw artifacts/ckpts/data; enforces LF line endings
├── docs/
│   ├── README.md                    # Documentation index
│   ├── RESULTS_SUMMARY.md / .zh-CN.md    # Verified conclusions (Shifts A-D), tables & open questions
│   ├── SHIFT_GUIDES.md / .zh-CN.md       # Role-by-role ownership & 5-step takeover playbooks
│   ├── HANDOFF_1.md / .zh-CN.md          # Shift A -> Shift B handoff & shared paths
│   ├── HANDOFF_2.md / PILOT_FREEZE.json  # Shift B handoff, Seed-0 Pilot Freeze & 390-run training log
│   ├── HANDOFF_3.zh-CN.md / SHIFT_C_PROTOCOL.md # Shift C Dec. 14 locked test release & scoring protocol
│   ├── EXPERIMENTAL_SPEC.md / .zh-CN.md  # Rev. 4+ Single Source of Truth: RQ1-RQ3, C1-C5 & Master Settings
│   ├── PROJECT_PLAN.md / DECISION_LOG.md # 10-day relay schedule, locked decisions & AI tools log
│   ├── LITERATURE_MAP.md / PRESENTATION.md # 2021-2026 literature alignment & talk notes
│   ├── SIYI_CONTRIBUTIONS_SUMMARY.md     # Siyi Qian's verified 64D controlled studies distilled from codex/siyi
│   ├── DATA8014_Final_Presentation.pptx  # Pure-English 17-slide editable PowerPoint + speaker notes
│   └── DATA8014_Project_Guide_zh.pdf     # 23-page zero-background Chinese walkthrough, script & Q&A PDF
├── paper/                           # Final 9.0p DATA 8014 Report (main.pdf) + 17-slide Vector Deck (slides.pdf)
├── proposal/                        # Untouched historical Nov. 8 submitted research proposal archive
├── configs/                         # 26 Rev. 4 Exp 1 Pilot YAML configs + smoke_test.yaml
├── scripts/                         # Exp runners, confirmation/extension tables & figs, capture_cifar_visuals.py, generate_presentation_visuals.py, build_pptx.py
├── src/                             # Core modules (data, models, theory, engine, probes, analysis) + extensions/ (R1/R2, S-W/S-M/S-P, M2/W-CIFAR)
├── tests/                           # 29 automated tests (18 Shift A/B/C + SHA-256 locks + 7 Phase-1 + 4 Phase-2; 29/29 passing)
└── results/                         # Compact CSV/Parquet/JSON summaries (confirmation/, ext_solutions/, ext_cifar/) & figs/pres_v2/
```

---

## 7. DATA 8014 Final Submission Compliance Checklist

- [x] **Format (`paper/main.tex`)**: Official ICLR 2027 LaTeX template (`paper/iclr2027_conference.sty`), `DATA 8014` metadata, running header overridden after `\maketitle`, zero proposal draft relics.
- [x] **Page Limit**: Main text strictly **9.0 pages** (including **Member Contributions** & **Use of AI Tools** before `\clearpage\bibliography{references}`); all extensions, 14-intervention ledger, Siyi Qian's Table 13, and 8-figure Visual Gallery strictly in the Appendix (28 pages total, zero overfull boxes).
- [x] **Citations & Zero-Leakage Locks**: All 24 bibliography entries resolved; 4 Shift C SHA-256 locked files untouched; all Shift D experiments strictly on fresh disjoint seeds `201–205` / `201–203` (`29/29 pytest` passing).
- [x] **Repository Hygiene**: Clean `shift-d` branch with zero hardcoded credentials, raw checkpoints, `data` symlink, or large binary dumps.
- [x] **Visual-First Pure-English Dual-Format Presentation**: 17-slide `paper/slides.pdf` & `docs/DATA8014_Final_Presentation.pptx` (100% English slides + timed English speaker notes; 3D manifolds, Gram/CKA/JVP heatmaps, real CIFAR-10 denoising/copy galleries, DATA 8014 Ch. 2–6 / HW1–HW4 mapping, 14-experiment master ledger & full-circle closing synthesis).
- [x] **Team Attribution & Sign-Off**: All three members' verified contributions (`Yadong Liu`, `Wenzhe Wang`, and `Siyi Qian`'s `codex/siyi` studies) recorded in `paper/main.tex`, Appendix Table 13, and `docs/SIYI_CONTRIBUTIONS_SUMMARY.md`; ready for live 10-min rehearsal.
