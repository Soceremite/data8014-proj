# What Governs the Training Dynamics of Diffusion Models?

> 🌐 **Language / 语言切换**: **English** | [简体中文 (`README.zh-CN.md`)](README.zh-CN.md)  
> **Course Project**: DATA 8014 (Fall 2026, SLAI) — **Rev. 4+ (Unified Problem, Explicit Conditions `C1–C5` & Zero-TBD Master Settings)**  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Schedule**: **10-Day 3-Person Relay (`Dec. 6 – Dec. 15`, `Dec. 16 = Final Report & Presentation`)** (`3 + 3 + 3 + 1` structure)  
> **December 14 update** — A and B are complete. C scored 390 trajectories and forks. The report and presentation are ready for joint review of claims and contributions.
>
> [Report PDF](paper/main.pdf) · [Results](docs/RESULTS_SUMMARY.md#4-confirmation-results) · [Chinese handoff](docs/HANDOFF_3.zh-CN.md) · [Presentation notes](docs/PRESENTATION.md)
> **Hardware Policy**: **Single CUDA GPU (`≥ 6 GB` VRAM) fully sufficient** (verified peak VRAM: `0.03 GB` 64D / `2.28 GB` `M5a` UNet / `3.69 GB` `M5b` `DiT-S/4`; zero DDP; optional `--gpus 0,1` job-level parallelism)

---

## 📚 Documentation Hub (Start Here)

To keep the repository easy to navigate across shifts, detailed specifications, verified results, and role playbooks are organized into modular Markdown documents:

| Document | Language | What It Covers | Primary Reader | Status |
| :--- | :---: | :--- | :---: | :---: |
| **[`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md)** | [EN](docs/RESULTS_SUMMARY.md) \| [中文](docs/RESULTS_SUMMARY.zh-CN.md) | **Living Scoreboard**: verified conclusions (`F1–F4`), 60-run Exp 1 Confirmation table, `Tier B3+` GPU benchmark & open questions | Everyone / Reviewers | `Shift A Verified` |
| **[`docs/SHIFT_GUIDES.md`](docs/SHIFT_GUIDES.md)** | [EN](docs/SHIFT_GUIDES.md) \| [中文](docs/SHIFT_GUIDES.zh-CN.md) | **Role-by-Role Playbook**: exact ownership (`Member A/B/C/Finale`), **5-step Member B takeover**, Day 4–6 execution order & Member C guide | Member B & Member C | `Active` |
| **[`docs/HANDOFF_1.md`](docs/HANDOFF_1.md)** | [EN](docs/HANDOFF_1.md) \| [中文](docs/HANDOFF_1.zh-CN.md) | **Shift A → Shift B Handoff**: exact `$DIFF_SHARED_DIR` paths, split SHA-256 checksums, verified metrics & Member B checklist | Member B (Read First) | `Complete` |
| **[`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md)** | [EN](docs/EXPERIMENTAL_SPEC.md) \| [中文](docs/EXPERIMENTAL_SPEC.zh-CN.md) | **Single Source of Truth (Rev. 4+)**: falsifiable `RQ1–RQ3`, explicit conditions `C1–C5`, audited math/probe fixes & **Zero-TBD Master Settings Matrix (§6)** | Everyone | `Locked (Rev. 4+)` |
| **[`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)** | [EN](docs/PROJECT_PLAN.md) | Date-anchored 10-day SLAI relay schedule (`Dec. 6 – Dec. 15`), Tier A / `Tier B3+` milestones & Appendix plug-ins | Everyone | `Locked (Rev. 4+)` |
| **[`docs/DECISION_LOG.md`](docs/DECISION_LOG.md)** | [EN](docs/DECISION_LOG.md) | Locked commitments (`D-001`–`D-009`), Day 1 empirical GPU benchmark, Pilot-freeze registry (§3) & shift-level AI tools log | Everyone | `Living Log` |
| **[`docs/LITERATURE_MAP.md`](docs/LITERATURE_MAP.md)** | [EN](docs/LITERATURE_MAP.md) | 2021–2026 top-venue literature alignment, published BibTeX metadata & Related Work differentiation | Member C (Writing) | `Complete` |
| **[`docs/HANDOFF_TEMPLATE.md`](docs/HANDOFF_TEMPLATE.md)** | [EN](docs/HANDOFF_TEMPLATE.md) | Standardized baton-pass template for creating `docs/HANDOFF_2.md` on Dec. 11 evening | Member B (Day 6) | `Template` |
| **[`paper/main.tex`](paper/main.tex)** ([`paper/README.md`](paper/README.md)) | [LaTeX](paper/main.tex) | Active ICLR 2027 Final Report workspace (**strictly ≤ 9.0p main text** + unlimited Appendix, zero proposal relics) | Member C + All | `Draft compiled` |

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
    C --> D["Finale (Day 10 -> Dec. 16): Team Cross-Audit, Sec 7-8 Contributions & AI Log, Q&A Rehearsal & SLAI Submission"]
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
| **Shift C** | Wenzhe Wang prepared the draft. Team attribution pending | Test release, paired comparisons, figures, paper and presentation | Draft ready | [Protocol](docs/SHIFT_C_PROTOCOL.md) |
| **Finale**<br>`Day 10` (`Dec. 15`) → `Dec. 16` | **All (`A + B + C`)** | Full-team cross-audit of equations, signs, tables, and claims; finalize **Member Contributions (§7)** & **Use of AI Tools (§8)** from shift logs; 45–60 min Q&A rehearsal | **`[ ] Pending`** | **Dec. 16 SLAI Final Report, Clean Repo & Live Presentation** |

*(Member B and Member C: confirm the exact `Siyi Qian / Wenzhe Wang` assignment in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2 and [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §4 before starting Day 4.)*

---

## 3. Verified Results Achieved So Far (Shift A Highlights)

Four core mechanistic conclusions are already established across **26 Pilot runs (`seed 0`)**, **60 Multi-Seed Confirmation runs (`12 conditions × 5 paired seeds 101–105`, evaluated strictly on `val_target` & `val_cal`; `test` 100% locked)**, and **four 3-seed Appendix stress tests (`A+1..4`)**. Full tables, per-condition metrics, and remaining open questions are tracked in **[`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md)** ([简体中文](docs/RESULTS_SUMMARY.zh-CN.md)):

| # | Verified Finding (Answering *"What Governs Training Dynamics?"*) | Key Quantitative Evidence | Artifacts |
| :-: | :--- | :--- | :--- |
| **F1** | **No single universal variance-ordered spectral bias**: linear denoisers obey strict covariance-ordered rates, whereas EDM+LayerNorm neural denoisers (`M3`) show **early spectral inversion** across all optimizers | `M1-GD` (`1A`): `tau50(band_1_4 / band_33_64) = 10.0 / 70.0` (**7.0×** forward bias, 5/5 seeds; ODE diff `<4e-4`) · `M1-Adam`: `10.0 / 52.0` (**5.2×**) · `M3-SGD` (`1C`): `1850 / 450` (**4.1× inverted**) · `M3-Adam`: `86.0 / 20.0` (`Gauss`), `60.0 / 20.0` (`NonGauss`); `Adam` cuts `R*` **3.7×** | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`a2_summary.csv`](results/ext_A/a2_optimizer_spectrum/a2_summary.csv)<br>[`fig_exp1_modes.pdf`](results/figs_shift_a/fig_shift_a_exp1_modes.pdf) |
| **F2** | **Cross-noise parameter sharing (negative transfer) directly throttles top modes**: isolating noise intervals (`M4`, 3 towers, matched active FLOPs) eliminates cross-tower leakage and speeds top-band learning **2.5–2.9×** | `M4` max cross-tower influence = **`0.000000`** on **10/10** Confirmation runs (vs. `M3` `32.8%–34.3%` harmful off-diagonal pairs) · `tau50_band_1_4`: `86.0 → 30.0` (**2.87×**, 5/5 wins on `Gauss`); `60.0 → 24.0` (**2.50×**, 4 wins / 1 tie on `NonGauss`) · lowest `NonGauss` $E_{\rm nl} = 0.00218 \pm 0.00016$ | [`confirm_val_summary.csv`](results/shift_a_exp1_confirm_val_summary.csv)<br>[`fig_exp2_audit.pdf`](results/figs_shift_a/fig_shift_a_exp2_audit.pdf) |
| **F3** | **4th-cumulant recovery is jointly gated by Rich feature evolution (`C2`) and spectral variance concentration**: linear/lazy models Gaussianize, NTK drift drives a **7.7×** risk gap, and higher $d$ sharpens top-4 recovery **4.15×** | `M1-GD` `R*` jumps **27.8×** (`0.00046 → 0.01279`, `Kurt=1.309`) · `GMM-Cross` neural `M3/M4` cut $E_{\rm nl}$ **5.0–5.3×** vs. `M1/M2a` · `A+1` ($\alpha: 4\to 0.25$): NTK drift `0.61→32.0` cuts 4th-cumulant risk **7.7×** (`0.0247→0.0032`) · `A+3` ($d: 32\to 128$): `M3` `top-4` kurtosis RMSE improves **4.15×** (`0.624→0.150`) | [`a1_summary.csv`](results/ext_A/a1_lazy_rich/a1_summary.csv)<br>[`a3_summary.csv`](results/ext_A/a3_dim_scaling/a3_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |
| **F4** | **First-order cross-noise tangent theory has a sharp Curvature-SNR phase boundary at $\kappa_{\rm rms} \approx 1$ (`C1`)**: 1-step probes align with 10-JVP early (`+0.996`), then invert at the constant-LR noise floor (`-0.579`) | `A+4` (360 probes across 3 seeds × 5 models × 5 ckpts): Linear ($\kappa<0.3$, `n=94`) `corr = +0.996`, sign **`95.5%`** · Transition ($0.3\le\kappa<1.0$, `n=75`) `corr = +0.932`, sign **`86.1%`** · Noise floor ($\kappa\ge 1.0$, `n=131`) `corr = -0.579`, sign **`58.0%`**; `81–86%` curvature residuals positive | [`a4_summary.csv`](results/ext_A/a4_c1_curvature_snr/a4_summary.csv)<br>[`fig_extensions.pdf`](results/figs_shift_a/fig_shift_a_extensions.pdf) |

- **Paper-Grade CIFAR-10 Hardware Benchmark (Verified & Locked as `Tier B3+`)**: `M5a` UNet (`base_ch=96`, **11.61M**, `1,510M MACs/img`, `59.0 steps/s`, FP32 10-JVP `9.81 s`, peak **`2.28 GB`**) vs. canonical `M5b` `DiT-S/4` (`dim=384, d=12, h=6`, **25.04M**, `1,403M MACs/img`, **`-7.1% ≤ ±15%` FLOPs match**, `47.6 steps/s`, FP32 10-JVP `19.75 s`, peak **`3.69 GB`**) → full 36-run `Tier B3+` fits `~14.6 h` on 1× RTX 5090 (or `~7.3 h` across 2 GPUs).

---

## 4. Reproduce the confirmation analysis

1. [Shift B](docs/HANDOFF_2.md) and the [pilot lock](docs/PILOT_FREEZE.json) record the training and selection decisions.
2. Read the [Shift C protocol](docs/SHIFT_C_PROTOCOL.md). The test set was released once on Dec. 14. Use the [test](results/confirmation/test) and [validation](results/confirmation/val_target) tables separately. No further release is needed.
3. Run `python -m pytest -q` in the environment below and [rebuild the paper](paper/README.md) from compact tables. Checking these results needs no GPU or raw datasets.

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
│   ├── RESULTS_SUMMARY.md / .zh-CN.md    # Verified conclusions (F1-F4), tables & open questions
│   ├── SHIFT_GUIDES.md / .zh-CN.md       # Role-by-role ownership & 5-step takeover playbooks
│   ├── HANDOFF_1.md / .zh-CN.md          # Completed Shift A -> Shift B handoff & shared paths
│   ├── EXPERIMENTAL_SPEC.md / .zh-CN.md  # Rev. 4+ Single Source of Truth: RQ1-RQ3, C1-C5 & Master Settings
│   ├── PROJECT_PLAN.md              # Date-anchored 10-day SLAI relay plan (Rev. 4+)
│   ├── DECISION_LOG.md              # Locked decisions (D-001~D-009), GPU benchmarks & AI tools log
│   ├── LITERATURE_MAP.md            # 2021-2026 literature alignment & Related Work differentiation
│   └── HANDOFF_TEMPLATE.md          # Standardized template for HANDOFF_2.md (Dec. 11 eve)
├── paper/                           # Active ICLR 2027 Final Report workspace (main.tex <= 9.0p + Appendix)
├── proposal/                        # Untouched historical Nov. 8 submitted research proposal archive
├── configs/                         # 26 Rev. 4 Exp 1 Pilot YAML configs + smoke_test.yaml
├── scripts/                         # check_env_5090.py, run_exp.py, eval_offline.py, run_shift_a_suite.py, smoke_test.py
├── src/                             # Core modules (data, models, theory, engine, probes, analysis) + extensions/
├── tests/                           # 7 staged math & engineering unit tests (pytest 7/7 passing)
└── results/                         # Tracked Parquet/CSV/JSON summaries & vector PDFs (< 5 MB; raw artifacts git-ignored)
```

---

## 7. DATA 8014 Final Submission Compliance Checklist

- [x] **Format (`paper/main.tex`)**: Official ICLR 2027 LaTeX template (`paper/iclr2027_conference.sty`), `DATA 8014` metadata, running header overridden after `\maketitle`, zero proposal draft relics.
- [x] **Page Limit**: Main text strictly **≤ 9.0 pages** (including concise **Member Contributions (§7)** & **Use of AI Tools (§8)** before `\clearpage\bibliography{references}`); all `A+/B+/C+` extensions strictly in the unlimited Appendix.
- [x] All 24 bibliography entries appear in the paper. The build has no unresolved citations.
- [x] The test release was recorded on Dec. 14. The appendix and result files show seed-level paired differences.
- [ ] **Repository Hygiene**: Private `main`/`master` repo clean, zero hardcoded credentials or raw binary dumps, `ProjectGuidelines.pdf`, `.zip`, checkpoints, and scratch notes excluded from Git history.
- [ ] **Presentation & Team Alignment (Dec. 16)**: All 3 members rehearse on Dec. 15 and can explain every core idea, equation, and result.
