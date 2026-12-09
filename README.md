# What Governs the Training Dynamics of Diffusion Models?

> 🌐 **Language / 语言切换**: **English** | [简体中文 (README.zh-CN.md)](README.zh-CN.md)  
> **DATA 8014 (Fall 2026, SLAI) — Course Research Project (Rev. 4+ — Unified Framing, Conditions & Master Settings)**  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Confirmed Schedule**: **10-Day Relay (`Dec. 6 – Dec. 15`, `Dec. 16 = Final Report & Presentation`)** (`3 + 3 + 3 + 1` structure; handoffs merged into shift evenings)  
> **Hardware Requirement**: **Single CUDA GPU (≥ 6 GB VRAM) fully sufficient** (verified peak VRAM `0.03 GB` 64D / `2.28 GB` `M5a` UNet / `3.69 GB` `M5b` `DiT-S/4`; zero DDP; optional `--gpus` job-level scaling across any number of GPUs)

---

## 0. Current Relay Status & Shift A → Shift B Handoff (当前接力状态与交接入口)

> **Shift A (`Member A`: Yadong Liu) — COMPLETED & VERIFIED (`master`)** → **Ready for Shift B (`Member B`: confirm Siyi Qian / Wenzhe Wang in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) §1.2)**

- **Full Handoff Document**: Read [`docs/HANDOFF_1.md`](docs/HANDOFF_1.md) first, together with the Single-Source-of-Truth Rev. 4+ specification in [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) (§0 Problem Definition, §1 Explicit Conditions **C1–C5**, §6 Zero-TBD Master Settings Matrix) and [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md).
- **What Shift A Completed & Verified**:
  - **Rev. 4+ Specification & Paper Scaffold**: Tightened problem around 1 falsifiable central question (RQ1–RQ3), explicit validity conditions **C1–C5**, single-GPU-first hardware policy, and synced `paper/main.tex` (§1, §3, §4 Table 1, §6).
  - **Paper-Grade CIFAR-10 GPU Benchmark (`Tier B3+` Locked)**: Verified `M5a` UNet (`base_ch=96`, **11.61M**, `1,510M MACs/img`, `59.0 steps/s`, peak `2.28 GB`) vs. canonical `M5b` `DiT-S/4` (`dim=384, d=12, h=6`, **25.04M**, `1,403M MACs/img`, **`-7.1% ≤ ±15%` FLOPs match**, `47.6 steps/s`, peak `3.69 GB`).
  - **Core Fixes & 26-Run Exp 1 Pilot + 60-Run Exp 1 Confirmation (`12 conds × 5 seeds 101–105`, `test` 100% LOCKED)**: Dual-resolution early logging (`0..200@10`, `250..2000@50`, `2500..30000@500` + `is_canonical_grid=1`), step-0 Adam probe scaling fix, exact 400k dual-res ODE baselines (`<4e-4`), unconfounded Axis 1A/1B/1C results (`M1-GD` 7.0× spectral bias; `M4` exact `0.0` cross-tower leakage across 10/10 Confirmation runs and **2.50–2.87×** `band_1_4` speedup vs. `M3`).
  - **Four 3-Seed Appendix Stress Tests (`A+1..4`) & Vector Figures**: `A+1` NTK drift (33 runs, **7.7×** 4th-cumulant risk shift), `A+2` optimizer reshaping (30 runs), `A+3` cross-dimension `d∈{32,64,128}` (36 runs, **4.15×** `top-4` kurtosis recovery gain), and `A+4` **C1** curvature-SNR phase transition (360 probes: `corr +0.996` for $\kappa<0.3$ → `-0.579` for $\kappa\ge 1$), archived in `results/ext_A/` and `results/figs_shift_a/`.
- **2-Minute Verification for Incoming Member B (Single GPU `cuda:0`)**:
  ```bash
  export DIFF_SHARED_DIR=/path/to/shared_diffdyn   # exact lab path in docs/HANDOFF_1.md
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
  conda activate diffdyn
  python scripts/smoke_test.py --device cuda:0     # 7/7 pytest + full GPU E2E (~2 min)
  ```
- **Shift B Priority Tasks (Details in [`docs/HANDOFF_1.md`](docs/HANDOFF_1.md) §4 & [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) §6.3)**:
  1. **Exp 2**: Run $L^2(q)$ unit-norm fixed-span noise-embedding control on `M1`.
  2. **Exp 3 Tier A + Multi-$H$ Task 1b Forks**: Run 3-dist (`Gauss-Spec`, `NonGauss-4thPair`, `GMM-Cross`) interventions (`12` Pilot / `60` Confirm) + 4k-step multi-horizon forks ($H\in\{1\text{k},2\text{k},4\text{k}\}$, `36` Pilot / `180` Confirm).
  3. **Exp 4 Dense `6×4` 2D Phase Diagram**: Offline per-`(dist, N, seed)` `val_cal` copy detector + two-sample test + underfitting gate across $N\in\{128..\infty\}\times W\in\{64..512\}$ (`60` Confirm runs).
  4. **CIFAR-10 `Tier B3+` Paper-Grade Pipeline** (`36 full runs + 18 forks` + offline NFE-matched Heun-35 ODE vs. EDM SDE decoupling; fits any single `≥ 6 GB` GPU) & minimal `src/analysis/prospective_eval.py` (filtering Baselines 1/3/3b to `is_canonical_grid == 1`, $\tau \ge 1{,}000$; auditing `v_hat_val_jvp` vs. `v_hat_val_emp` on Pilot `seed 0`).
  5. **Hard Rule**: Keep `test` split **100% locked** until Day 7 (`Dec. 12`) one-time unlock (`results/split_manifest.json` SHA-256 `70c126ae...`).

---

## 1. Formal Problem Definition, Explicit Conditions & Scope Hierarchy

### Central Falsifiable Question
> *Along the optimization-time axis $\tau$ of a shared-parameter continuous-time EDM denoiser $D_{\theta(\tau)}(x_\sigma,\sigma)$ ($\sigma\in[10^{-2}, 80]$ on 64D synthetic; $\sigma\in[0.004, 160]$ at $\sigma_{\rm data}=1$ on CIFAR-10), to what extent does the **mode-resolved, held-out cross-noise coupling operator** $I^{\rm val}_{v,b\leftarrow a}(\tau)$ explain and prospectively predict (i) statistical mode acquisition order, (ii) mode-wise responses to training-design interventions $(q, w, \text{architecture})$, and (iii) finite-sample population-risk deterioration $\tau_{\rm over}$—and what exact dynamical conditions define its validity regime versus its failure boundaries?*

We break this into **three operational sub-questions** under **five explicit validity conditions (`C1–C5`)** (formalized in [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) §0–§1):

1. **RQ1 — Acquisition & Intervention Mechanism (Exp 1–3)**: Under matched optimizer geometry (**Axis 1A** `Full-GD` exact ODE theory vs. **Axis 1B** matched `Adam lr=1e-3, B=64` across `M1–M4` vs. **Axis 1C** `SGD vs. Adam` bridge) and matched $F$-space effective step scale ($\mathbb{E}_q[w_F]=1$), how do data covariance spectra, covariance-matched fourth-order cumulants, and cross-noise parameter sharing ($I_{v,b\leftarrow a}$, probed inline in FP32 eager mode with 10 JVPs) govern mode acquisition $\tau_i(\rho)$ (resolved on a dual-resolution early logging grid) and intervention shifts across `EDM` vs. `Min-SNR-5`, bounded `q_low`, `qw`-invariant control, and shared `M3` vs. 3-tower decoupled `M4` (plus FLOPs-matched `M5a` UNet vs. `M5b` ViT-lite)?
2. **RQ2 — Prospective Prediction & Failure Boundaries (Task 1a / 1b / 2)**: Starting at $\tau \ge \tau_{\rm start}=1{,}000$ with locked log-exp predictor ($H=2{,}000$ synthetic / $H=5{,}000$ CIFAR-10; `val_probe` input → locked `test`/population target across 5 paired synthetic seeds `101–105` and 3 paired CIFAR-10 seeds `101–103`), when does $I^{\rm val}_{v,b\leftarrow a}$ outperform **Baselines 1, 2, 3, and 3b (diagonal $qw$-rescaled)** (evaluated strictly on the canonical 500-step subgrid), and where do curvature noise floors (`C1`), rich-regime NTK drift (`C2`), and optimizer preconditioning (`C3`) bound its accuracy?
3. **RQ3 — Denoiser Overfitting vs. Reverse-Sampling Memorization (Exp 4 & CIFAR-10)**: Across nested $(N, W)$, does training-time denoiser overfitting ($\tau_{\rm over}$ on $w_{\rm train}$-matched $L_{\rm val}$, cross-checked with $\langle\nabla L_{\rm val}^{(w_{\rm train})}, \overline{\Delta\theta}\rangle > 0$) coincide with per-`(dist, N, seed)` `val_cal`-calibrated generated-sample copying ($\tau_{\rm mem}$ via two-sample test + underfitting gate) and offline Heun-ODE sample quality (multi-scale RBF-MMD / KID / Coverage / equal-pool Affinity), or does reverse-sampling geometry decouple them (`C5`)?

**Primary vs. Secondary Hierarchy (9-Page Main-Text Focus)**:
- **Primary Synthetic Core**: Covariance-matched `Gauss-Spec` ($\alpha=1.5$) vs. `NonGauss-4thPair` ($\kappa_4=-1.3122$).
- **Secondary Synthetic Controls**: `Gauss-Spec` ($\alpha=0.5$), `Gauss-LowRank` ($r\in\{8,16\}$), and `GMM-Cross` ($K=8$).
- **Natural-Image Transfer Core (Locked `Tier B3+`, Standard Paper-Grade Scale)**: **36 full CIFAR-10 runs + 18 short Task 1b forks** (`~14.6 h` on 1× RTX 5090, or `~7.3 h` with optional 2-GPU job parallelism; peak VRAM `3.69 GB` fits any ≥ 6 GB GPU) — full `{M5a UNet (base_ch=96, 11.61M, 1.51G MACs), M5b DiT-S/4 (dim=384, d=12, 25.04M, 1.40G MACs, -7.1% FLOPs match)} × {EDM, Min-SNR-5, q_low}` at $N=5\text{k}$, dual-architecture 4-point scaling $N\in\{1\text{k}, 5\text{k}, 10\text{k}, 40\text{k}\}$, `qw`/capacity (`base_ch=128`) controls, hflip OFF, 2D radial Fourier rings, and offline NFE-matched Heun PF-ODE vs. EDM SDE decoupling.
- **Scale-Up Synthetic & Appendix Depth**: 60-run Exp 1 Confirmation (`12 conds × 5 seeds`), 3-dist Exp 3 (`60` Confirm runs) + 180 multi-$H$ (`1k/2k/4k`) Task 1b forks, dense `6×4` Exp 4 $(N\times W)$ phase diagram (`60` Confirm runs), plus multi-seed Appendix stress tests (`A+1` 3-seed NTK drift, `A+2` 3-seed optimizer reshaping, `A+3` $d\in\{32,64,128\}$ scaling, `A+4` `C1` curvature-SNR phase transition).
- **Single Source of Truth for All Settings**: See the zero-TBD Master Experimental Settings Matrix in [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) §6 and [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) §3.

---

## 2. Quick Start for Incoming Relay Members (接力快速上手)

Our team executes this project as a **10-day 3-person SLAI relay (`Dec. 6 – Dec. 15`, `Dec. 16 = Submission & Presentation`)** using a **`3 + 3 + 3 + 1`** structure (handoffs merged into the final evening of Shifts A and B — see [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)).

### Before Writing Any Code
1. Read [`docs/HANDOFF_1.md`](docs/HANDOFF_1.md) (Shift A deliverables, shared artifact paths, verified findings & Shift B checklist).
2. Read [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) (Rev. 4+ Single Source of Truth: RQ1–RQ3, explicit Conditions **C1–C5**, and zero-TBD Master Settings Matrix §6).
3. Read [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) (Rev. 4+ date-anchored relay plan) and [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md), then run `python scripts/smoke_test.py --device cuda:0`.

### Day 1 Environment & Empirical Throughput Benchmark (`RTX 5090 sm_120` / Any CUDA GPU)
> **Important**: RTX 5090 (Blackwell `sm_120`) requires **stable PyTorch ≥ 2.7 / 2.8 built with CUDA 12.8 (`cu128`)** (no `--pre` flag!). Always run `--benchmark` on the actual target GPUs on Day 1 (`Dec. 6`) to measure real `M3`/`M5a`/`M5b` step, FP32 inline-probe + 10-JVP, Heun-ODE, InceptionV3 KID, and NN-search speeds + peak VRAM before locking CIFAR-10 scope.

```bash
conda create -n diffdyn python=3.11 -y
conda activate diffdyn
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 1. Basic GPU / BF16 / torch.compile / disk sanity check
python scripts/check_env_5090.py

# 2. Full Day 1 empirical throughput benchmark -> record results in docs/DECISION_LOG.md §2
python scripts/check_env_5090.py --benchmark
```

### Single-GPU-First Execution & Optional Multi-GPU Job Scaling (No DDP Needed!)
1. **Flexible Hardware Policy**: Every model and probe in this repository fits cleanly on **a single CUDA GPU (`≥ 6 GB` VRAM; peak `3.69 GB` for `M5b` FP32 10-JVP)**. Run sequentially on `cuda:0` by default, or optionally fan out independent seeds/conditions across extra GPUs (`CUDA_VISIBLE_DEVICES=0, 1, ...`) with `--resume` enabled:
   ```bash
   tmux new -s diffdyn_run
   CUDA_VISIBLE_DEVICES=0 python scripts/run_exp.py --config configs/exp1_seed101.yaml --resume &
   CUDA_VISIBLE_DEVICES=1 python scripts/run_exp.py --config configs/exp1_seed102.yaml --resume &
   wait
   # Detach safely with Ctrl-b d
   ```
2. **Cross-Shift Shared Storage (`$DIFF_SHARED_DIR`)**: Large git-ignored artifacts (`data/`, `results/**/ckpts/`, `results/**/samples/`, `results/**/raw/`) live in a shared group-writable directory on the 2× RTX 5090 server (`export DIFF_SHARED_DIR=/path/to/shared/diffdyn`, `umask 002`) with deterministic split checksums logged in `docs/HANDOFF_{1,2}.md`. Commit **only** code, YAML configs, and `< 5 MB` Parquet/CSV summary tables to `main`.
3. **Inline vs. Offline Evaluation Isolation**: Run **only** scalar logging and inline FP32 Exp 2 probes (which need live Adam state in RAM; run in eager mode on `model._orig_mod`) inside training. Run Heun ODE sampling, InceptionV3 KID, Coverage/Affinity, and $d_1/d_2$ copy detection **offline** from saved `.pt` checkpoints.

---

## 3. 10-Day Relay Dashboard (`Dec. 6 – Dec. 15`; `Dec. 16 = Submission & Presentation`)

| Days & Dates | Lead | Core Track (Tier A Full Proposal Fidelity + Benchmark-Gated Clean CIFAR-10) | Optional Plug-In (Appendix-Only, After Core DoD) | Gate / Handoff |
| :--- | :---: | :--- | :--- | :--- |
| **Days 1–3** (`Dec. 6–8`) | **Member A**<br>*(Yadong Liu — **Done**)* | Rev. 4+ framing/C1–C5/Master Settings, paper-grade `M5a`/`M5b` GPU benchmark, 4 synthetic $m^*$ + disjoint splits, exact 400k dual-res ODE, **`M1–M4`**, dual-res trainer, Heun ODE/SDE, **26 Pilot + 60 Confirm Exp 1 runs**, inline FP32 Exp 2 probe | **A+1..4** (3-seed): NTK drift (**C2**), optimizer reshaping (**C3**), cross-dim `d∈{32,64,128}`, **C1** curvature-SNR phase transition | **[x] 7/7 tests + `smoke_test.py` + `HANDOFF_1.md` Done** |
| **Days 4–6** (`Dec. 9–11`) | **Member B** | **Exp 2** (`train` vs. `val_probe`, $L^2(q)$ fixed-span `M1`), **Exp 3 Tier A** (EDM vs. Min-SNR-5, bounded $q_{\rm low}$, $qw$-control, **`M3 vs. M4 × {EDM, Min-SNR-5}`** + 3–5 forked Task 1b runs), **Exp 4 Pilot** (seed `0`, per-$N$ `val_cal`, two-sample test, multi-scale MMD), clean CIFAR-10 pipeline (offline Heun/KID/$d_1/d_2$), minimal `prospective_eval.py` (Dec. 11 afternoon) → Pilot Freeze & launch 5-seed synthetic + 6/12-run CIFAR-10 in `tmux` | **B+1**: Scale CIFAR-10 Tier B1 → B2 / B3 (Day 1 gated)<br>**B+2**: Causal decoupling (matched FLOPs) + NFE-matched ODE vs. SDE | Pilot freeze in `DECISION_LOG.md` + `HANDOFF_2.md` (**Dec. 11 eve**) |
| **Days 7–9** (`Dec. 12–14`) | **Member C** | Aggregate 5-seed synthetic (`101–105`) + 3-seed CIFAR-10 (`101–103`), **unlock `test` once (Dec. 12)**, **Joint Prospective Eval** (Task 1a/1b & Task 2 vs. Baselines 1/2/3/3b; all seeds individually), 4 compact main-text PDFs + Appendix figs, **ICLR 2027 `paper/main.tex` (strict ≤ 9.0p + Appendix)** compiled on Day 8–9, repo cleanup & Slides | **C+1**: Online adaptive scheduler ($\mathbb{E}_q[w_F]=1$, `test` eval, matched FLOPs)<br>**C+2**: Offline $\hat\tau_{\rm stop}$ on `test` + `(N × W)` 2D phase diagram | Clean `paper/main.pdf` (≤ 9p) + reproducible `main` |
| **Day 10** (`Dec. 15`) → **Dec. 16** | **A + B + C** | **Full-Team Finalization**: cross-audit equations/signs/tables, compile **Member Contributions (§7)** & **Use of AI Tools (§8)** from shift logs, **45–60 min Q&A rehearsal** (Dec. 15) → **Submit & Present on Dec. 16** | Plug completed `ext_*.tex` strictly into **Appendix** | **SLAI Dec. 16 Submission & Presentation** |

*(Confirm the exact `Yadong Liu / Siyi Qian / Wenzhe Wang` → `Member A / B / C` mapping in `docs/PROJECT_PLAN.md` §1.2 on Dec. 6 morning.)*

---

## 4. Repository Structure

```text
.
├── README.md                        # Project homepage & 10-day relay onboarding guide
├── requirements.txt                 # Pinned Python dependencies (stable PyTorch cu128 + KID/NN libs)
├── .gitignore                       # Excludes checkpoints, data/, raw tensors, ProjectGuidelines.pdf, audit notes
├── .gitattributes                   # Enforces LF line endings across *.sh, *.py, *.md, *.tex, *.bib, *.yaml
├── docs/
│   ├── README.md                    # Documentation index
│   ├── PROJECT_PLAN.md              # Rev. 4+ date-anchored 10-day SLAI plan, Tier A/B3+ & Appendix plug-ins
│   ├── EXPERIMENTAL_SPEC.md         # Rev. 4+ Single Source of Truth: RQ1-RQ3, C1-C5 & Master Settings Matrix
│   ├── HANDOFF_1.md                 # Completed Shift A -> Shift B handoff (all paths, findings & checklist)
│   ├── LITERATURE_MAP.md            # 2021–2026 literature alignment & Related Work differentiation
│   ├── additional_references.bib    # 5 verified complementary BibTeX entries (merged into paper/)
│   ├── HANDOFF_TEMPLATE.md          # Standardized Dec. 8 / Dec. 11 handoff template (incl. AI Tools log)
│   └── DECISION_LOG.md              # Locked Rev. 3 specs, Day 1 GPU benchmark & Day 6 Pilot-freeze registry
├── paper/                           # Active ICLR 2027 Final Report workspace (pre-scaffolded on Day 0)
│   ├── main.tex                     # Clean ≤ 9.0p main-text + unlimited Appendix ICLR 2027 template
│   ├── references.bib               # Merged & metadata-verified BibTeX (proposal + additional_references)
│   ├── iclr2027_conference.sty      # Official ICLR 2027 style file
│   ├── iclr2027_conference.bst      # Official ICLR 2027 BibTeX style
│   └── README.md                    # Exact pdflatex -> bibtex -> pdflatex x2 build instructions
├── proposal/                        # Untouched historical Nov. 8 submitted research proposal archive
├── scripts/
│   ├── README.md                    # Scripts index (run_exp.py, smoke_test.py, check_env_5090.py)
│   ├── check_env_5090.py            # Real M3/M5a/M5b + FP32 probe/JVP + Heun/KID/NN benchmark & VRAM check
│   ├── run_exp.py                   # (Day 2+) Unified config-driven experiment launcher
│   └── smoke_test.py                # (Day 3+) Cross-OS <5 min end-to-end smoke test (+ LF smoke_test.sh)
├── configs/                         # (Day 1+) YAML experiment configs
├── src/                             # (Day 1+) Core codebase & isolated `extensions/`
├── tests/                           # (Day 1+) 7 staged math & engineering unit tests
└── results/                         # Summary Parquet/CSV & vector PDFs (<5 MB); ckpts/samples/raw git-ignored
```

---

## 5. DATA 8014 Final Submission Compliance Checklist

- [ ] **Format (`paper/main.tex`)**: Official ICLR 2027 LaTeX template (`paper/iclr2027_conference.sty`), `DATA 8014` metadata, running header overridden after `\maketitle`, zero proposal draft relics.
- [ ] **Page Limit**: Main text strictly **≤ 9.0 pages** (`~0.45p` title/abstract + `≤ 8.5p` body including concise **Member Contributions (§7)** & **Use of AI Tools (§8)** before `\clearpage\bibliography{references}`); all `A+/B+/C+` extensions strictly in the unlimited Appendix.
- [ ] **References (`paper/references.bib`)**: All 6 previously uncited keys (including `wang2026lowdim` JMLR 27(179)) and verified published metadata (`gu2023memorization` TMLR 2025, `ho2022video` NeurIPS 2022) cleanly cited with zero `??`.
- [ ] **Zero-Leakage & Statistical Honesty**: Keep `test` locked until **Day 7 (Dec. 12)**; report all 5 synthetic (`101–105`) and 3 CIFAR-10 (`101–103`) confirmation seeds individually + paired differences (zero pooled-checkpoint pseudoreplication $p$-values); document predictive limits honestly (`ProjectGuidelines.pdf` §6).
- [ ] **Repository Hygiene**: Private `main` repo clean, zero hardcoded paths, `ProjectGuidelines.pdf`, `.zip`, raw tensors, and internal review scratch notes excluded from Git history.
- [ ] **Presentation & Team Alignment (Dec. 16)**: All 3 members rehearse on Dec. 15 and can explain every core idea, equation, and result (`ProjectGuidelines.pdf` §7).
