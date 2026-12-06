# What Governs the Training Dynamics of Diffusion Models?

> **DATA 8014 (Fall 2026, SLAI) — Course Research Project (Rev. 3 — Pre-Execution Audited)**  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Confirmed Schedule**: **10-Day Relay (`Dec. 6 – Dec. 15`, `Dec. 16 = Final Report & Presentation`)** (`3 + 3 + 3 + 1` structure; handoffs merged into shift evenings)  
> **Target Compute**: 2 × NVIDIA RTX 5090 (64 GB total VRAM, job-level parallelism in `tmux`; empirically benchmark-verified on Day 1)

---

## 1. Overall Project Goal

This project investigates **what governs the training dynamics of diffusion denoisers** $D_{\theta(\tau)}(x_\sigma, \sigma)$ across optimization time $\tau$ and continuous noise levels ($\sigma \in [10^{-2}, 80]$ on 64D synthetic; $\sigma \in [0.004, 160]$ at $\sigma_{\rm data}=1$, exact $2\times$ rescale of EDM $[0.002, 80]$ at $\sigma_{\rm data}=0.5$, on CIFAR-10), using **from-scratch continuous-time / EDM-style score-based diffusion models** on **64D analytically tractable synthetic distributions** and **benchmark-gated clean-factorial CIFAR-10 natural image experiments**.

We organize our study around **three coupled phenomena** and **one falsifiable core criterion**:

1. **Statistical Feature / Mode Acquisition (Exp 1)**: Which statistical modes (high-variance covariance bands vs. low-variance or covariance-matched fourth-cumulant non-Gaussian structures) are learned first, compared against **exact ODE/GD trajectory-matched risk curves** $E_v^{\rm theory}(\tau)$ ($\frac{1}{2d}$ convention, EDM-residual `M1`).
2. **Inline FP32 Mode-Resolved Cross-Noise Influence & Training Design (Exp 2 & Exp 3)**: How parameter sharing transmits updates from noise bin $a$ to bin $b$ via the shared-parameter kernel $K_\theta(z, z') = J_\theta(z)J_\theta(z')^\top$ — probed **inline in FP32 during training** with a **frozen live Adam preconditioner** ($\Delta\theta_a^{\rm precond} = -\eta P_\tau g_a$) and **10-JVP** directional derivatives — and how noise sampling ($q_0$ vs. bounded $q_{\rm low}$, $q_0/q_{\rm low}\le 4$), unified $x_0$-space weighting normalized in **$F$-space** ($\mathbb{E}_q[w_F] = \mathbb{E}_q[c_{\rm out}^2 w_{x_0}] = 1$ across EDM canonical $w_F\equiv 1$, Min-SNR-5, and $qw$-invariant control), and architecture (**`M3` shared MLP vs. `M4` 3-tower decoupled MLP × `{EDM, Min-SNR-5}` inside Tier A**, plus FLOPs-matched `M5a` UNet vs. `M5b` Patch-MLP/ViT-lite in Tier B2) modulate this geometry.
3. **Generalization, Overfitting, Zero-Leakage Calibrated Memorization & Sample Quality (Exp 4)**: Separately tracking population/held-out risk ($\tau_{\rm gen}$, with $w_{\rm eval}=1/c_{\rm out}^2$), finite-sample overfitting ($\tau_{\rm over}$ on $w_{\rm train}$-weighted $L_{\rm val}$, cross-checked with $\Delta L_{\rm val} \approx \langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$), **zero-leakage per-$(dist, N, seed)$ `val_cal`-calibrated generated-sample copying** ($\tau_{\rm mem}$ via excess-over-background + one-sided two-sample proportion/Fisher test + underfitting guard), and offline Heun-ODE distributional quality (multi-scale RBF-MMD on synthetic; InceptionV3 KID, Coverage, and equal-pool-size Affinity on CIFAR-10).

**Core Falsifiable Criterion (Joint Prospective Evaluation)**:  
Using an a priori **log-exp** forecast formula (evaluated on exact excess risk $E_{v,b}$ on synthetic and observable held-out mode MSE $L_{v,b}$ on CIFAR-10) and **one primary metric per task**, we test on **5 independent paired synthetic Confirmation seeds (`101–105`, fresh splits per seed)** and **3 paired CIFAR-10 seeds (`101–103`)** (strictly disjoint from Pilot seed `0`) whether **mode-resolved, held-out cross-noise influence** (`val_probe` input → independent `test`/population target) prospectively predicts:
- **Task 1a (Within-Run Mode-Error Drops)** and **Task 1b (Forked Unseen Cross-Intervention Responses + Architecture Gaps)**, and
- **Task 2 (Overfitting Risk Deterioration AUROC)**  
— outperforming explicit **(1) training-loss slope**, **(2) training-only scalar influence**, **(3) same validation-mode log-space local slope**, and **(3b) diagonal $qw$-rescaled local slope** — while honestly reporting all individual seeds and documenting **explanatory scope and predictive limits**.

---

## 2. Quick Start for Incoming Relay Members (接力快速上手)

Our team executes this project as a **10-day 3-person SLAI relay (`Dec. 6 – Dec. 15`, `Dec. 16 = Submission & Presentation`)** using a **`3 + 3 + 3 + 1`** structure (handoffs merged into the final evening of Shifts A and B — see [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)).

### Before Writing Any Code
1. Read [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) (Rev. 3) for your date-anchored shift tasks, Tier A (incl. `M4`) vs. benchmark-gated Tier B1/B2/B3 CIFAR-10, and Appendix-only plug-ins (`A+ / B+ / C+`).
2. Read [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) (Rev. 3) for exact mathematical specs ($\sigma_{\max}\ge 80/160$, $\mathbb{E}_q[w_F]=1$, FP32 frozen-preconditioner Exp 2 probe, disjoint `train / val_probe / val_target / val_cal / test` splits, Task 1a/1b + Baselines 1/2/3/3b, and 7 staged unit tests).
3. Check [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) and the previous shift's `docs/HANDOFF_{1,2}.md`, then run `pytest tests/test_core.py` and `python scripts/smoke_test.py`.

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

### Dual-5090 Execution & Shared Server Storage Protocol (No DDP Needed!)
1. **Persistent `tmux` Job-Level Parallelism**: Always launch multi-hour/overnight runs inside **`tmux`** (never bare `& ... wait` over SSH, which dies on `SIGHUP`!) with checkpoint-resume enabled via standardized `scripts/run_exp.py`:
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
| **Days 1–3** (`Dec. 6–8`) | **Member A** | `git init -b main` + `$DIFF_SHARED_DIR`, Day 1 GPU `--benchmark`, 4 synthetic $m^*$ ($\sigma_{\max}\ge 80$) + disjoint `val_probe/val_target/val_cal/test`, exact $\beta(\tau)$ ODE ($\frac{1}{2d}$), **`M1–M4`** (`M4` 3-tower decoupled), $F$-normalized trainer ($\mathbb{E}_q[w_F]=1$), Day 2 Heun ODE sampler, **Exp 1**, **inline FP32 Exp 2 probe** (frozen Adam preconditioner + 10 JVPs) | **A+1**: Lazy-to-Rich & mode-projected NTK drift<br>**A+2**: GD/SGD/Adam + EDM2 relative spectral spread | Staged 7/7 tests + `smoke_test.py` + `HANDOFF_1.md` (**Dec. 8 eve**) |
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
│   ├── PROJECT_PLAN.md              # Rev. 3 date-anchored 10-day SLAI plan, Tier A/B & Appendix plug-ins
│   ├── EXPERIMENTAL_SPEC.md         # Rev. 3 pre-execution-audited math, splits, probes, baselines & 7 tests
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
