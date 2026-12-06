# What Governs the Training Dynamics of Diffusion Models?

> **DATA 8014 (Fall 2026) — Course Research Project**  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Faculty Contact (Topic 4.3)**: Peng Wang (`pengw@um.edu.mo`)  
> **Target Compute**: 2 × NVIDIA RTX 5090 (64 GB total VRAM, job-level parallelism)

---

## 1. Overall Project Goal

This project investigates **what governs the training dynamics of diffusion denoisers** $D_{\theta(\tau)}(x_\sigma, \sigma)$ across optimization time $\tau$ and continuous noise levels $\sigma \in [10^{-2}, 10]$, using **from-scratch continuous-time / EDM-style score-based diffusion models** on both **64D analytically tractable synthetic distributions** and **CIFAR-10 natural images**.

We organize our study around **three coupled phenomena** and **one falsifiable core criterion**:

1. **Statistical Feature / Mode Acquisition (Exp 1)**: Which statistical modes (e.g., high-variance covariance directions vs. low-variance or fourth-cumulant non-Gaussian structures) are learned first, at what rates, and how linear, fixed-feature, and trainable neural models diverge.
2. **Mode-Resolved Cross-Noise Influence & Training Design (Exp 2 & Exp 3)**: How parameter sharing transmits gradient updates from noise bin $a$ to noise bin $b$ via the shared-parameter kernel $K_\theta(z, z') = J_\theta(z)J_\theta(z')^\top$, and how noise sampling $q(\sigma)$, loss weighting $w(\sigma)$ (Min-SNR vs. uniform, plus a $qw$-invariant variance control), and architecture modulate this geometry.
3. **Generalization, Overfitting, Memorization, and Sample Quality (Exp 4)**: Separately tracking population/held-out risk ($\tau_{\rm gen}$), empirical-vs-population overfitting ($\tau_{\rm over}$), calibrated generated-sample copying ($\tau_{\rm mem}$), and reverse-ODE/SDE distributional sample quality without assuming a universal ordering.

**Core Falsifiable Criterion (Joint Prospective Evaluation)**:  
Rather than post-hoc curve fitting, we test whether **mode-resolved, held-out cross-noise influence** and effective design/Jacobian geometry **prospectively predict** future feature-learning rates, intervention responses, and population-risk turning points on independent 3-seed confirmation runs — outperforming naive **training-loss** and **gradient-similarity** baselines — while explicitly documenting **where the mechanism breaks down** (feature evolution / NTK drift, Adam adaptive preconditioning, sampler-induced decoupling).

---

## 2. Quick Start for Incoming Relay Members (接力快速上手)

Our team executes this project as a **12-day 3-person relay** (`3 + 1 + 3 + 1 + 3 + 1` structure: each member leads **3 core days**, separated by 1-day handoff/GPU-queue buffers, ending with a 1-day full-team finalization & rehearsal).  
*(Note: If the hard deadline is SLAI Dec. 16 = 10 days from Dec. 6, compress Day 4 & Day 8 into half-day overlaps — see [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).)*

### Before Writing Any Code
1. Read [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) for your shift's daily deliverables, DoD acceptance gates, and optional deep-dive modules (`A+ / B+ / C+`).
2. Read [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) for exact datasets, closed-form $m^*(x_\sigma, \sigma)$ formulas, model architectures, the 7 audited pitfalls, and 3-tier testing protocols.
3. If you are **Shift 2 (B)** or **Shift 3 (C)**, read `docs/HANDOFF_1.md` or `docs/HANDOFF_2.md` and [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) first, and run the previous shift's `smoke_test` script before modifying anything.

### RTX 5090 (`sm_120` Blackwell) Environment Setup
> **Important**: RTX 5090 requires **PyTorch ≥ 2.7 / 2.8 with CUDA 12.8 (`cu128`)** for native Blackwell `sm_120` kernels.

```bash
# 1. Create environment (Python 3.11+ recommended)
conda create -n diffdyn python=3.11 -y
conda activate diffdyn

# 2. Install PyTorch with CUDA 12.8 for RTX 5090
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/cu128
# (or stable cu128 wheel once available for your platform)

# 3. Common scientific & logging stack
pip install numpy scipy pandas pyarrow matplotlib seaborn pyyaml pytest tqdm

# 4. Run 5-second dual-5090 & BF16/compile sanity check
python scripts/check_env_5090.py
```

### Dual-5090 Usage Rule (No DDP Needed!)
All 64D MLP and 32×32 CIFAR-10 compact models use `< 6 GB` VRAM per run on a 32 GB RTX 5090. **Do NOT use DistributedDataParallel (DDP)** — instead run **2 independent jobs/seeds in parallel** for 2× throughput and exact determinism:
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_exp.py --config configs/exp1_seed0.yaml &
CUDA_VISIBLE_DEVICES=1 python scripts/run_exp.py --config configs/exp1_seed1.yaml &
wait
```

---

## 3. 12-Day Relay Dashboard

| Days | Lead | Core Track (Must-Have — Dual Pillar) | Optional Deep-Dive Plug-In (Unlocked after Core DoD) | Handoff / Gate |
| :--- | :---: | :--- | :--- | :--- |
| **Day 1–3** | **Member A** | Repo skeleton, exact closed-form $m^*$ (4 synthetic distributions), analytical ODE/GD baseline, **Exp 1** (Linear / Fixed-Feature / Trainable MLP), **Exp 2** mode-resolved probe engine & fixed ODE sampler | **A+1**: Lazy-to-Rich phase transition & mode-projected NTK/Jacobian drift<br>**A+2**: GD vs. SGD vs. Adam + EDM2 unit-norm weight spectral compression | `tests/test_core.py` + `smoke_test.sh` pass |
| **Day 4** | **A → B** | **Handoff & Buffer #1**: verify `smoke_test`, 20-min sync, launch Exp 1 multi-seed & full checkpoints | Finish A+ outputs into `results/ext_A/` | `docs/HANDOFF_1.md` |
| **Day 5–7** | **Member B** | **Exp 2** full trajectory (train vs. val divergence + fixed-span noise-embedding sharing control), **Exp 3** interventions ($q$, Min-SNR $w$, $qw$-invariant variance control, arch & 2×2 interaction), **Exp 4** Pilot (generalization, overfitting, calibrated $d_1/d_2$ copying, sample quality) + **CIFAR-10** transfer pipeline | **B+1**: Full scoped CIFAR-10 nested transfer (1k/5k/20k–40k, Conv vs. Patch-MLP, PCA/Fourier proxies, KID/coverage/affinity/near-copy)<br>**B+2**: Counterfactual cross-noise decoupling (split heads / conflict projection) + same-checkpoint ODE vs. SDE sampler separation | Pilot thresholds & forecast horizon ready |
| **Day 8** | **B → C** | **Handoff & Buffer #2**: freeze Pilot thresholds in `docs/DECISION_LOG.md`, 15-min alignment, run overnight **3-seed Confirmation** + **CIFAR-10** matrix on 2×5090 | Finish B+ outputs into `results/ext_B/` | `docs/HANDOFF_2.md` |
| **Day 9–11** | **Member C** | Aggregate 3-seed confirmation results, **Joint Prospective Evaluation** (vs. training-loss & naive gradient-similarity baselines), publication-ready vector figures, **ICLR 2027 Final Report (≤ 9 pages main + unlimited appendix)**, repo cleanup, Presentation draft | **C+1**: Mechanism-guided online adaptive noise scheduler (using held-out cross-noise net influence)<br>**C+2**: Principled early-stopping rule $\hat\tau_{\rm stop}$ + `(N × W)` 2D phase diagram (Hero Figure) | Clean compiled PDF + reproducible repo |
| **Day 12** | **A + B + C** | **Full-Team Finalization**: cross-check all numbers/equations, finalize **Member Contributions** & **Use of AI Tools**, finalize Slides, **45–60 min team Q&A rehearsal**, final submission | Integrate completed `sections/ext_*.tex` into main text or Appendix | Final submission |

---

## 4. Repository Structure

```text
.
├── README.md                        # Project homepage & relay onboarding guide (this file)
├── .gitignore                       # Ignores checkpoints, raw large caches, LaTeX build junk
├── docs/
│   ├── PROJECT_PLAN.md              # Full 12-day (and 10-day) relay schedule, DoD gates, A+/B+/C+ specs
│   ├── EXPERIMENTAL_SPEC.md         # Math specs, 7 audited bug fixes, 2x5090 budget, datasets/models/tests
│   ├── LITERATURE_MAP.md            # 2021–2026 top-venue support map & Related Work positioning
│   ├── additional_references.bib    # 4 newly verified BibTeX entries (EDM 2022, Yoon/Gu 2023, Kadkhodaie 2024, Biroli 2024)
│   ├── HANDOFF_TEMPLATE.md          # Standardized template for HANDOFF_1.md and HANDOFF_2.md
│   └── DECISION_LOG.md              # Baseline commitments & Pilot-frozen threshold/horizon registry
├── proposal/                        # Unpacked ICLR 2027 research proposal & style files
│   ├── main.tex
│   ├── references.bib
│   ├── README.txt
│   ├── iclr2027_conference.sty
│   └── iclr2027_conference.bst
├── scripts/
│   └── check_env_5090.py            # Dual RTX 5090 (sm_120) + BF16 + torch.compile sanity check
├── configs/                         # (Day 1+) YAML experiment configs
├── src/                             # (Day 1+) Core codebase (data, models, theory, engine, probes, analysis, extensions)
├── tests/                           # (Day 1+) Unit tests (closed-form m*, ODE vs GD, qw invariance, split disjointness)
└── results/                         # (Ignored in Git for ckpts) Parquet/CSV summaries & vector PDFs
```

---

## 5. Relay Engineering Rules (Zero-Breakage Contract)

1. **No Breaking Changes to Core**: Optional extensions (`A+`, `B+`, `C+`) must live exclusively in `src/extensions/ext_{a,b,c}.py` and write to `results/ext_{A,B,C}/`. Skipping any extension must leave Core 100% functional.
2. **Decouple Data from Plotting**: All plotting scripts read strictly from `results/` CSV/Parquet files — never hardcode numbers in notebooks or LaTeX tables.
3. **Checkpoint Disk Discipline**: Log scalar metrics every 500 steps; save **model weights only** (no optimizer state) at 18–20 preset log+linear checkpoints (keeps full 2×5090 run suite within ~15–30 GB).
4. **Raw $\theta(\tau)$ for Dynamics**: Evaluate Exp 1–4 dynamics on raw training weights $\theta(\tau)$ (not EMA), keeping EMA only as an explicit secondary ablation if needed on CIFAR-10.
5. **Mandatory Handoff Artifact**: Every shift ends by committing `docs/HANDOFF_{1,2}.md` using [`docs/HANDOFF_TEMPLATE.md`](docs/HANDOFF_TEMPLATE.md) and confirming `smoke_test` passes cleanly.

---

## 6. DATA 8014 Final Submission Compliance Checklist

- [ ] **Format**: Official ICLR 2027 LaTeX template (`proposal/iclr2027_conference.sty`), fix `pdfauthor` typo (`DATA9014` → `DATA 8014`) and update running header.
- [ ] **Page Limit**: Main text strictly **≤ 9 pages** (excluding references); Appendix unlimited.
- [ ] **References**: Integrate all prepared references in `proposal/references.bib` (including `wang2026lowdim`, `urfin2026spectral`, `latourelle2026lazy`, `buchanan2025edge`, `kim2025adaptive`, `ma2025deme`) plus `docs/additional_references.bib`.
- [ ] **Required Sections**: Include **Member Contributions** (Guidelines §7) and **Use of AI Tools** (Guidelines §8).
- [ ] **Scientific Rigor**: Clearly state explanatory scope and predictive limits; report honest negative/boundary results where mechanisms deviate (Guidelines §6).
- [ ] **Code Repository**: Clean `README.md`, deterministic configs, and reproducible commands for all main figures/tables.
- [ ] **Presentation & Team Alignment**: All 3 members rehearse and can independently explain every core idea, method, and experimental finding.
