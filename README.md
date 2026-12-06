# What Governs the Training Dynamics of Diffusion Models?

> **DATA 8014 (Fall 2026) — Course Research Project**  
> **Team**: Yadong Liu · Siyi Qian · Wenzhe Wang  
> **Target Compute**: 2 × NVIDIA RTX 5090 (64 GB total VRAM, job-level parallelism; benchmark-verified on Day 1)

---

## 1. Overall Project Goal

This project investigates **what governs the training dynamics of diffusion denoisers** $D_{\theta(\tau)}(x_\sigma, \sigma)$ across optimization time $\tau$ and continuous noise levels $\sigma \in [10^{-2}, 10]$, using **from-scratch continuous-time / EDM-style score-based diffusion models** on **64D analytically tractable synthetic distributions** and **benchmark-gated clean-factorial CIFAR-10 natural image experiments**.

We organize our study around **three coupled phenomena** and **one falsifiable core criterion**:

1. **Statistical Feature / Mode Acquisition (Exp 1)**: Which statistical modes (high-variance covariance directions vs. low-variance or covariance-matched fourth-cumulant non-Gaussian structures) are learned first, compared against **exact ODE/GD trajectory-matched risk curves** $E_v^{\rm theory}(\tau)$.
2. **Inline Mode-Resolved Cross-Noise Influence & Training Design (Exp 2 & Exp 3)**: How parameter sharing transmits updates from noise bin $a$ to bin $b$ via the shared-parameter kernel $K_\theta(z, z') = J_\theta(z)J_\theta(z')^\top$ (probed **inline during training** with live optimizer states for exact SGD/Adam steps), and how noise sampling $q(\sigma)$, unified $x_0$-space weighting (EDM canonical vs. $x_0$-Min-SNR-5 + $qw$-invariant variance control), and architecture modulate this geometry.
3. **Generalization, Overfitting, Calibrated Memorization & Sample Quality (Exp 4)**: Separately tracking population/held-out risk ($\tau_{\rm gen}$), empirical-vs-population overfitting ($\tau_{\rm over}$, cross-checked with $\Delta L_{\rm val} \approx \langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$), **zero-leakage `val_cal`-calibrated generated-sample copying** ($\tau_{\rm mem}$ with excess-over-background + binomial significance criterion), and reverse-ODE/SDE distributional quality.

**Core Falsifiable Criterion (Joint Prospective Evaluation)**:  
Using explicit Pilot-frozen forecast formulas and **one primary metric per task**, we test on **3 independent paired seeds** whether **mode-resolved, held-out cross-noise influence** prospectively predicts future mode-error drops, intervention responses, and population-risk deterioration — outperforming **(1) training-loss slope**, **(2) naive scalar training gradient similarity**, and **(3) same validation-mode local slope extrapolation** — while honestly documenting **explanatory scope and predictive limits**.

---

## 2. Quick Start for Incoming Relay Members (接力快速上手)

Our team executes this project as a **12-day 3-person relay** (`3 + 1 + 3 + 1 + 3 + 1` structure; compressible to **10 days** for SLAI Dec. 16 by overlapping Day 4 & Day 8 — see [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)).

### Before Writing Any Code
1. Read [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) for your shift's daily tasks, Minimum Conclusive Core vs. benchmark-gated CIFAR-10 tiers, and optional plug-ins (`A+ / B+ / C+`).
2. Read [`docs/EXPERIMENTAL_SPEC.md`](docs/EXPERIMENTAL_SPEC.md) (Rev. 2) for exact mathematical definitions, unified $x_0$-space weighting, zero-leakage `train / val_monitor / val_cal / test` splits, and 3-tier tests.
3. Check [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) and the previous shift's `docs/HANDOFF_{1,2}.md`, then run `pytest tests/test_core.py` and `smoke_test.sh`.

### Day 1 Environment & Empirical Throughput Benchmark (`RTX 5090 sm_120` / Any CUDA GPU)
> **Important**: RTX 5090 (Blackwell `sm_120`) requires **PyTorch ≥ 2.7 / 2.8 with CUDA 12.8 (`cu128`)**. Always run `--benchmark` on the actual target GPUs on Day 1 to measure real step, inline-probe, and Heun-ODE speeds before locking CIFAR-10 scope.

```bash
conda create -n diffdyn python=3.11 -y
conda activate diffdyn
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy scipy pandas pyarrow matplotlib seaborn pyyaml pytest tqdm

# 1. Basic GPU / BF16 / torch.compile / disk sanity check
python scripts/check_env_5090.py

# 2. Empirical throughput benchmark -> record results in docs/DECISION_LOG.md §2
python scripts/check_env_5090.py --benchmark
```

### Dual-5090 Usage Rule (No DDP Needed!)
Run **2 independent seeds/conditions concurrently** via `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1` for 2× throughput and exact seed determinism:
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_exp.py --config configs/exp1_seed0.yaml &
CUDA_VISIBLE_DEVICES=1 python scripts/run_exp.py --config configs/exp1_seed1.yaml &
wait
```

---

## 3. 12-Day Relay Dashboard

| Days | Lead | Core Track (Conclusive Synthetic Core + Benchmark-Gated Clean CIFAR-10) | Optional Plug-In (Unlocked after Core DoD) | Gate / Handoff |
| :--- | :---: | :--- | :--- | :--- |
| **Day 1–3** | **Member A** | Day 1 GPU `--benchmark`, repo skeleton, 4 synthetic exact $m^*$ + zero-leakage splits, exact $\beta(\tau)$ trajectory ODE, **Exp 1**, **inline Exp 2 probe** (exact live SGD/Adam), fixed Heun ODE sampler | **A+1**: Lazy-to-Rich & mode-projected NTK drift<br>**A+2**: GD/SGD/Adam + EDM2 weight norm spectrum | 7 unit tests + `smoke_test.sh` pass |
| **Day 4** | **A → B** | **Handoff #1**: verify `smoke_test`, 20-min sync, run Exp 1 multi-seed | Archive `results/ext_A/` | `docs/HANDOFF_1.md` |
| **Day 5–7** | **Member B** | **Exp 2** (train vs. `val_monitor` divergence + fixed-span $e(\sigma)$ control), **Exp 3** (EDM vs. $x_0$-Min-SNR-5, $q_{\rm low}$, $qw$-invariant control, `M3` vs. `M4` 2×2), **Exp 4 Pilot** (`val_cal`-calibrated $d_1/d_2$ copying & $\langle\nabla L_{\rm val}, \Delta\theta\rangle > 0$), clean CIFAR-10 pipeline | **B+1**: Scale CIFAR-10 from clean 6-run Tier B1 to 12-run Tier B2 / 18-run Tier B3 (benchmark-gated)<br>**B+2**: Causal cross-noise decoupling + same-ckpt ODE vs. SDE separation | Freeze Pilot parameters in `DECISION_LOG.md` |
| **Day 8** | **B → C** | **Handoff #2**: freeze predictor form, horizon $H$, primary metrics & $\delta_{\rm mem}$; launch 3-seed Synthetic Confirmation + clean 6/12-run CIFAR-10 | Archive `results/ext_B/` | `docs/HANDOFF_2.md` |
| **Day 9–11** | **Member C** | Aggregate 3-seed runs, unlock `test` once for final metrics, **Joint Prospective Evaluation** (all 3 seeds vs. 3 baselines incl. val-mode local slope), vector PDF figures, **ICLR 2027 Report (≤ 9 p + appendix)**, repo polish & Slides | **C+1**: Online adaptive scheduler (64D synthetic)<br>**C+2**: Offline $\hat\tau_{\rm stop}$ + `(N × W)` 2D phase diagram | Clean PDF + reproducible repo |
| **Day 12** | **A + B + C** | **Full-Team Finalization**: cross-audit equations/signs/numbers, finalize **Member Contributions** & **Use of AI Tools**, **45–60 min Q&A rehearsal**, final submission | Plug in completed `sections/ext_*.tex` | Final submission |

---

## 4. Repository Structure

```text
.
├── README.md                        # Project homepage & relay onboarding guide
├── .gitignore                       # Ignores checkpoints, datasets, LaTeX build artifacts
├── docs/
│   ├── README.md                    # Documentation index
│   ├── PROJECT_PLAN.md              # 12-day (and 10-day) plan, clean CIFAR-10 tiers, A+/B+/C+ catalog
│   ├── EXPERIMENTAL_SPEC.md         # Rev. 2 peer-review-hardened math, models, splits & 3-tier tests
│   ├── LITERATURE_MAP.md            # 2021–2026 top-venue literature alignment & positioning
│   ├── additional_references.bib    # 5 verified complementary BibTeX entries
│   ├── HANDOFF_TEMPLATE.md          # Standardized template for HANDOFF_1.md & HANDOFF_2.md
│   └── DECISION_LOG.md              # Locked specs, Day 1 GPU benchmark table & Pilot-frozen registry
├── proposal/                        # Original ICLR 2027 research proposal & style files
├── scripts/
│   ├── README.md                    # Scripts index
│   └── check_env_5090.py            # GPU check + `--benchmark` empirical throughput profiler
├── configs/                         # (Day 1+) YAML experiment configs
├── src/                             # (Day 1+) Core codebase & isolated `extensions/`
├── tests/                           # (Day 1+) 7 mandatory math/engineering unit tests
└── results/                         # (Checkpoints git-ignored) Parquet/CSV summaries & vector PDFs
```

---

## 5. DATA 8014 Final Submission Compliance Checklist

- [ ] **Format**: Official ICLR 2027 LaTeX template (`proposal/iclr2027_conference.sty`), fix `pdfauthor` (`DATA9014` → `DATA 8014`) and update running header.
- [ ] **Page Limit**: Main text strictly **≤ 9 pages** (excluding references); Appendix unlimited.
- [ ] **References**: Merge `proposal/references.bib` (including all 6 previously uncited papers) + `docs/additional_references.bib`.
- [ ] **Required Sections**: Include **Member Contributions (§7)** and **Use of AI Tools (§8)**.
- [ ] **Zero-Leakage & Honesty**: Keep `test` locked until Day 9; report all 3 confirmation seeds individually and document predictive failure boundaries honestly (§6).
- [ ] **Presentation & Team Alignment**: All 3 members rehearse and can explain every core idea, method, and result.
