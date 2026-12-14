# Shift Handoff #1 (`HANDOFF_1.md`: Member A → Member B — Rev. 4+ Scale-Up Complete)

> 🌐 **Language / 语言切换**: **English** | [简体中文 (`HANDOFF_1.zh-CN.md`)](HANDOFF_1.zh-CN.md)  
> **Shift A Completed (`Days 1–3`, Dec. 6–8, 2026)** — Full Rev. 4+ project optimization and scale-up verified: unified falsifiable problem definition (RQ1–RQ3), explicit validity conditions (**C1–C5**), zero-TBD Master Experimental Settings Matrix, single-GPU-first hardware policy (`≥ 6 GB` VRAM sufficient), empirical benchmark of **standard paper-grade CIFAR-10 backbones** (`M5a` 11.61M UNet vs. `M5b` 25.04M `DiT-S/4`, `-7.1% ≤ ±15%` FLOPs match, `Tier B3+` 36 runs locked), **26-run Rev. 4 Exp 1 Pilot** (dual-resolution early logging + unconfounded Axes 1A/1B/1C + exact 400k dual-res ODE), **60-run Exp 1 Multi-Seed Confirmation (`12 conds × 5 seeds 101–105`, `test` strictly LOCKED)**, **four 3-seed Appendix stress tests (`A+1`, `A+2`, `A+3`, `A+4`)**, 3 updated vector PDFs, 7/7 unit tests, and full GPU E2E smoke test.

---

## Metadata
- **From**: Yadong Liu (Member A / Shift A)
- **To**: Member B (`TBD — Siyi Qian / Wenzhe Wang`, confirm in `docs/PROJECT_PLAN.md` §1.2)
- **Date / Time**: `2026-12-08 16:30 UTC`
- **Git Branch & Code Commit**: `master` (docs `32c281d` · code/configs `fc75de1` · Shift A summaries & handoff committed on top; remote `origin = https://github.com/Soceremite/data8014-proj.git`)
- **Conda Environment**: `diffdyn` (`/lyd/miniconda/envs/diffdyn`, Python `3.11.18`, PyTorch `2.8.0+cu128`, torchvision `0.23.0+cu128`, `torch-fidelity 0.3.0`, all `requirements.txt` pinned)
- **Hardware Requirement**: **Single CUDA GPU (≥ 6 GB VRAM) fully sufficient** (verified peak VRAM `0.03 GB` 64D / `2.28 GB` `M5a` UNet / `3.69 GB` `M5b` `DiT-S/4`; `--gpus 0` default, optional multi-GPU job scaling)
- **Shared Server Artifact Root (`$DIFF_SHARED_DIR`)**: `/afs2/202612/260010204/data8014-proj` (team-accessible AFS2 shared root; mirrors `data/cifar10`, `torch_cache/hub/checkpoints` InceptionV3 weights, and Shift A `results/{pilot_exp1,confirm_exp1}` with `a+rX` read access + writable `results/` & `ckpts/`)
- **Offline Torch / Inception Cache (`$TORCH_HOME`)**: `/afs2/202612/260010204/data8014-proj/torch_cache` (contains `inception_v3_google-0cc3c7bd.pth` & `weights-inception-2015-12-05-6726825d.pth`; verified 100% offline load)
- **Locked Test Set Integrity**: `[x] Verified` — **Zero evaluation on locked `test` split** across all 26 Pilot, 60 Confirmation, and 100+ extension runs (`test` remains 100% untouched for Day 7 / Dec. 12 one-time unlock).
- **Sync Meeting Held?**: `[ ] Pending (ready for 20-min A → B walkthrough sync)`

---

## 1. Completed Deliverables & Result Paths (Rev. 4+ Scale-Up)

| Item | Status | Seed IDs | Config / Script Path | Summary Path (`results/...`, Git-tracked `4.79 MB < 5 MB`) | Shared Artifact Path (`$DIFF_SHARED_DIR/...`, git-ignored) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| Rev. 4+ Framing, Conditions (`C1–C5`) & Master Settings | `[x] Done` | — | `docs/EXPERIMENTAL_SPEC.md`, `docs/DECISION_LOG.md`, `paper/main.tex` | Zero TBDs; exact code-verified params & controlled-variable matrices | — |
| Conda `diffdyn` (`cu128`) & Offline Caches | `[x] Done` | — | `requirements.txt` | — | `$DIFF_SHARED_DIR/data/cifar10` (symlink at `data/cifar10`) + `TORCH_HOME=$DIFF_SHARED_DIR/torch_cache` (torchvision & `torch-fidelity` InceptionV3 weights) |
| Paper-Grade CIFAR-10 GPU Benchmark & `Tier B3+` Lock | `[x] Done` | — | `scripts/check_env_5090.py --benchmark --gen-bs 256 --dual-gpu` | `docs/DECISION_LOG.md` §2 (`M5a` 11.61M UNet `59.0 steps/s` vs `M5b` 25.04M `DiT-S/4` `47.6 steps/s`, **`-7.1%` FLOPs**, `peak 3.69 GB`) | — |
| Unit Tests (`tests/test_core.py`) | `[x] 7/7 Pass` | — | `tests/test_core.py`, `pytest.ini` | Incl. Rev. 4 step-0 Adam identity-intervention check (`<1e-6`, `19.7s`, 0 warnings) | — |
| End-to-End GPU Smoke Test | `[x] Pass` | `0` | `scripts/smoke_test.py`, `configs/smoke_test.yaml` | `M3` CLI + `--resume` + `M1` GD + `M4` + Heun ODE/SDE on `cuda:0` | — |
| Exp 1 Pilot Suite (26 runs: Axes 1A/1B/1C, dual-res grid) | `[x] Done` | `0` | `configs/pilot_exp1_*.yaml` (26 YAML), `scripts/run_shift_a_suite.py` | `results/shift_a_exp1_pilot_summary.{csv,parquet}`, `results/pilot_exp1_*/{metrics,probe_summary,offline_eval}.{csv,parquet}`, `results/figs_shift_a/fig_shift_a_{exp1_modes,exp2_audit}.pdf` | `$DIFF_SHARED_DIR/results/pilot_exp1/pilot_exp1_*/{ckpts,probes,mode_curves.npz}` (`600 MB`) |
| Exact 1/(2d) ODE & Discrete GD Baselines (400k, dual-res) | `[x] Done` | `0` | `src/analysis/exp1_analysis.py` | `results/exp1_exact_ode_baselines.json` (`gd_vs_ode = 1.44e-4..3.82e-4` across 7 `M1`/`M2a` models) | — |
| **Exp 1 Multi-Seed Confirmation (60 runs = 12 conds × 5 seeds, `test` LOCKED)** | `[x] Done` | `101–105` | `scripts/run_shift_a_suite.py --stage confirm_exp1` | `results/shift_a_exp1_confirm_val_summary.{csv,parquet}` (`val_target` & `val_cal` ONLY; 60/60 `all_finite=True`) | `$DIFF_SHARED_DIR/results/confirm_exp1/exp1_*_seed10{1..5}/` (`1.7 GB`) |
| **Ext `A+1`** (3-Seed Lazy-to-Rich NTK Drift — **C2**, 33 runs) | `[x] Done` | `0, 101, 102` | `src/extensions/ext_a.py --module a1` | `results/ext_A/a1_lazy_rich/a1_{summary,summary_per_seed,ntk_trajectory}.csv` | — |
| **Ext `A+2`** (3-Seed Optimizer Reshaping — **C3**, 30 runs) | `[x] Done` | `0, 101, 102` | `src/extensions/ext_a.py --module a2` | `results/ext_A/a2_optimizer_spectrum/a2_{summary,summary_per_seed,curves}.csv` | — |
| **Ext `A+3`** (3-Seed Cross-Dimension `d∈{32,64,128}`, 36 runs) | `[x] Done` | `0, 101, 102` | `src/extensions/ext_a.py --module a3` | `results/ext_A/a3_dim_scaling/a3_{summary,summary_per_seed}.csv` | — |
| **Ext `A+4`** (3-Seed **C1** Curvature-SNR Phase Transition, 360 probes) | `[x] Done` | `0, 101, 102` | `src/extensions/ext_a.py --module a4` | `results/ext_A/a4_c1_curvature_snr/a4_{summary,c1_sweep_per_seed}.csv`, 4-panel `results/figs_shift_a/fig_shift_a_extensions.pdf` | — |

- **Split Checksums Verified** (`results/split_manifest.json`, SHA-256 `70c126aea381b0ddf05c09799a4e6375dcffcd6cf90dee851f311824f427b5e4`, 100% unchanged and deterministic across Pilot & Confirmation).

---

## 2. One-Command Verification for Member B (Single GPU `cuda:0`)

```bash
export DIFF_SHARED_DIR=/afs2/202612/260010204/data8014-proj
export TORCH_HOME=$DIFF_SHARED_DIR/torch_cache
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
ln -sfn "$DIFF_SHARED_DIR/data" data
conda activate diffdyn
python scripts/smoke_test.py --device cuda:0
```
- **Expected Runtime**: `~2 minutes` on any single CUDA GPU (`≥ 6 GB` VRAM).
- **Expected Output**: `7 passed` (zero warnings, incl. Rev. 4 step-0 Adam identity-intervention consistency `< 1e-6`), followed by `[smoke_test] ALL CHECKS PASSED`.

---

## 3. Key Scientific Findings (Verified Across 60 Confirmation Runs & 4 Multi-Seed Stress Tests)

### Major Mechanistic Discoveries (Connecting Exp 1–3 Directly to Conditions `C1–C5`)
1. **Unconfounded Spectral Bias vs. EDM×LayerNorm Inversion vs. `M4` Decoupling Speedup (Dual-Res Grid, 5-Seed Confirmed)**:
   - **Axis 1A (`M1` Full-GD exact ODE)**: Exact **7.0× canonical spectral bias** (`tau50`: `band_1_4 = 10.0 ± 0.0` vs. `band_33_64 = 70.0 ± 0.0` across 5/5 seeds; `Gauss R* = 0.00046 ± 0.00001` vs. `NonGauss R* = 0.01279 ± 0.00023` — **27.8×** gap).
   - **Axis 1B (Matched `Adam lr=1e-3, B=64` across `M1, M2a, M2b, M3, M4`)**:
     - `M1-Adam` (`10.0 / 52.0`, **5.2×**) and `M2a-Adam` (`10.0 / 60.0`, **6.0×**, kurtosis RMSE drops `1.311 → 1.227 ± 0.011` on 5/5 seeds) preserve forward spectral bias, while suffering a higher constant-LR minibatch noise floor (`R* = 0.0183 / 0.0302`) than `M3` (`0.0049 / 0.0151`).
     - Shared neural **`M3`** cuts `NonGauss` nonlinear risk by **1.69×** vs. `M1` (`0.00386 → 0.00228 ± 0.00014`) and `GMM-Cross` nonlinear risk by **5.0×** (`0.0338 → 0.00671 ± 0.00026`), **but** EDM $c_{\rm skip}$ ($\lambda_1=27.08 \gg 1$) × LayerNorm + cross-noise negative transfer slows `band_1_4` relative to `band_33_64` (`86.0 / 20.0` on `Gauss`; `60.0 / 20.0` on `NonGauss`; `1850 / 450` under `SGD lr=0.05`).
     - Decoupled 3-tower **`M4`** enforces **exact `0.0` cross-tower leakage across 10/10 Confirmation runs** and **accelerates `band_1_4` $\tau_{0.5}$ by 2.87× on `Gauss` (`86.0 → 30.0`, 5/5 paired wins) and 2.50× on `NonGauss` (`60.0 → 24.0`, 4/5 wins, 1 tie)** while achieving the lowest `NonGauss` nonlinear risk (`0.00218 ± 0.00016`)!
2. **Condition `C1` Curvature-SNR Phase Transition (`A+4`, 360 probes across 3 seeds × 5 models)**:
   - Sharp empirical phase transition at $\kappa_{\rm rms} = \|\Delta L_{\rm emp} - \Delta L_{\rm JVP}\|_F / \|\Delta L_{\rm JVP}\|_F \approx 1$:
     - **Linear regime ($\kappa_{\rm rms} < 0.3$, `n=94`)**: `corr(dL_emp, dL_jvp) =` **`+0.996`**, sign agreement **`95.5%`**;
     - **Transition ($0.3 \le \kappa_{\rm rms} < 1.0$, `n=75`)**: `corr =` **`+0.932`**, sign agreement **`86.1%`**;
     - **Curvature noise floor ($\kappa_{\rm rms} \ge 1.0$, `n=131`)**: `corr =` **`-0.579`**, sign agreement **`58.0%`**;
   - Across all regimes, `81–86%` of curvature residuals are strictly positive ($\frac{1}{2}\Delta\theta^\top H\Delta\theta > 0$), and 8× larger `B_probe` (`128 → 1024`) only modestly shifts $\kappa$ (`1.48 → 1.31`), confirming step-size × Hessian curvature near the constant-LR floor as the dominant mechanism.
   - **Actionable implication for Member B**: In `prospective_eval.py`, always audit **both** curvature-free `v_hat_val_jvp` and `v_hat_val_emp` on Pilot `seed 0` before locking the primary Confirmation predictor!
3. **Condition `C2` Lazy-to-Rich NTK Drift (`A+1`, 33 runs across 3 seeds)**:
   - Sweeping $\alpha \in \{0.10, 0.25, 0.50, 1.00, 2.00, 4.00\}$ yields monotonic Mode-1 NTK drift (`186.3 → 32.0 → 9.5 → 2.15 → 0.77 → 0.61`) and a **7.7×** change in 4th-cumulant nonlinear risk (`0.0032 → 0.0247`); width sweep $W \in \{64, 128, 256, 512, 1024\}$ confirms $O(1/\sqrt{W})$ lazy decay (`5.72 → 4.02 → 2.15 → 0.97 → 0.89`).
4. **Condition `C3` Optimizer Geometry Reshaping (`A+2`, 30 runs across 3 seeds)**:
   - On `M1`, `Full-GD`/`SGD` give `spread50 = 7.0–7.3`, compressed by `SGD+mom0.9` (`5.0`) and `Adam` (`5.67`). On `M3`, fine 10-step logging reveals EDM×LayerNorm early inversion (`spread50 = 0.12–0.39`) across *all* optimizers, while `Adam` cuts `R*` by **3.7×** (`0.0211 → 0.0058`) and speeds `band_1_4` by **~16×**.
5. **Cross-Dimension Scaling Law (`A+3`, `d ∈ {32, 64, 128}`, 36 runs across 3 seeds)**:
   - `M1-GD` spectral spread scales cleanly with $d$ (`tau50(top4/tail)`: `10/30` at $d=32$ → `10/67` at $d=64$ → `20/133` at $d=128$).
   - On `NonGauss-4thPair`, `M3` top-4 bimodal kurtosis RMSE improves monotonically by **4.15×** with dimension (`0.624 ± 0.019` at $d=32$ → `0.357 ± 0.074` at $d=64$ → **`0.150 ± 0.033`** at $d=128$, driven by higher top-mode variance concentration at fixed $\frac{1}{d}\mathrm{tr}(\Sigma)=1$), while the tail half remains strictly Gaussianized (`1.32–1.42`).

---

## 4. Next-Shift Checklist for Member B (Rev. 4+ Master Settings Matrix)

Follow [`docs/EXPERIMENTAL_SPEC.md`](EXPERIMENTAL_SPEC.md) §6 (Zero-TBD Single Source of Truth) and [`docs/DECISION_LOG.md`](DECISION_LOG.md) §3:
- [ ] **Confirm Author-to-Shift Mapping** for Member B & C in `docs/PROJECT_PLAN.md` §1.2 & `docs/DECISION_LOG.md` §4.
- [ ] **Exp 2 Fixed-Span Control**: Run $L^2(q)$ unit-norm non-orthogonal basis control on `M1` (`Gauss-Spec`, `NonGauss-4thPair`; already supported via `NoiseRBFBasis.transform_basis(M)`).
- [ ] **Exp 3 Tier A (3 dists: `Gauss-Spec`, `NonGauss-4thPair`, `GMM-Cross`) + Multi-$H$ Task 1b Forks**: Run `{EDM, Min-SNR-5, q_low, qw-control}` & `{M3, M4} × {EDM, Min-SNR-5}` (`12` Pilot / `60` Confirm runs), plus **4,000-step multi-horizon forks** (scoring $H\in\{1\text{k}, 2\text{k}, 4\text{k}\}$ simultaneously) from $\tau_{\rm fork}\in\{1\text{k}, 2\text{k}, 4\text{k}, 8\text{k}\}$ (`36` Pilot / `180` Confirm forks).
- [ ] **Exp 4 Dense `6×4` 2D Phase Diagram**: Implement offline per-`(dist, N, seed)` `val_cal` copy detector + one-sided two-sample test ($p<10^{-3}$) + planted-copy recall gate + underfitting gate; run `NonGauss-4thPair` $N\in\{128, 256, 512, 1\text{k}, 5\text{k}, \infty\} \times W\in\{64, 128, 256, 512\}$ (`24` Pilot cells + `6`-pt `Gauss` slice; `12` core phase-boundary cells × 5 Confirm seeds = `60` runs).
- [ ] **CIFAR-10 `Tier B3+` Paper-Grade Pipeline (`36 full runs + 18 forks`, `~14.6 h` on 1× GPU / `~7.3 h` on 2× GPU, peak `3.69 GB` VRAM)**: Implement `M5a` UNet (`base_ch=96, 11.61M`) & `M5b` `DiT-S/4` (`dim=384, d=12, h=6, 25.04M`, both verified in `scripts/check_env_5090.py`), data-independent 2D radial Fourier rings ($N_{\max}=40\text{k}$), hflip OFF, offline Heun-35 + NFE-matched EDM SDE decoupling (`C5`) + InceptionV3 KID/Coverage/Affinity + $d_1/d_2$ copy detector.
- [ ] **Minimal `src/analysis/prospective_eval.py`**: Filter Baselines 1/3/3b strictly to `is_canonical_grid == 1` (`step % 500 == 0`), evaluate strictly for $\tau \ge 1{,}000$, audit `v_hat_val_jvp` vs `v_hat_val_emp` on Pilot `seed 0`, lock primary variant in `DECISION_LOG.md` §3, and launch remaining Confirmation runs (note: `tmux` is not installed on this container; use `nohup ... > run.log 2>&1 &`).

---

## 5. Active GPU Jobs & Storage Status

- **GPUs**: Both GPUs idle (`0%` util; single-GPU `cuda:0` sufficient for all downstream jobs).
- **Git-Tracked Summary Footprint (`results/`)**: **`4.79 MB < 5.0 MB`** (raw `ckpts/`, `probes/`, and binary `mode_curves.npz` git-ignored and mirrored cleanly in `$DIFF_SHARED_DIR`).
- **Disk Usage (`$DIFF_SHARED_DIR = /afs2/202612/260010204/data8014-proj`)**: `2.8 GB` used (`data/cifar10` `341 MB`, `torch_cache` `196 MB`, `results/pilot_exp1` `600 MB`, `results/confirm_exp1` `1.7 GB`) / `1.7 TB` free on `/afs2`.

---

## 6. AI Tools Used This Shift (Mandatory for Guidelines §8 Final Disclosure)

| Task / Module | AI Tool & Model | How Used | Human Verification Performed |
| :--- | :--- | :--- | :--- |
| Rev. 4+ Problem Framing, Conditions `C1–C5`, Master Settings Matrix & Paper Scaffold | Antigravity AI Assistant (Gemini) | Diagnosed framing, condition, and hyperparameter ambiguities; authored zero-TBD Master Settings Matrix (`EXPERIMENTAL_SPEC.md`, `DECISION_LOG.md`, `PROJECT_PLAN.md`, `README.md`, `paper/main.tex`) and single-GPU-first hardware policy | User reviewed, directed scope tightening, approved Rev. 4+ scale-up & paper-grade CIFAR-10 backbone selection, and confirmed single-GPU flexibility |
| Environment, Paper-Grade GPU Benchmark & Core Code Fixes | Antigravity AI Assistant (Gemini) | Built `diffdyn` (`cu128`), benchmarked paper-grade `M5a` (11.61M UNet) vs `M5b` (25.04M `DiT-S/4`, `-7.1%` FLOPs), added dual-resolution early logging (`trainer.py`, `exp1_analysis.py`), fixed step-0 Adam probe scaling (`exp2_influence.py`) and Test 7 assertion | Verified 7/7 `pytest tests/test_core.py`, full GPU `smoke_test.py --device cuda:0`, zero hardcoded paths, `< 5 MB` tracked footprint, and exact hardware throughput/VRAM logs |
| Rev. 4+ Exp 1 Suite (26 Pilot + 60 Confirm) & 4 Multi-Seed Stress Tests (`A+1..4`) | Antigravity AI Assistant (Gemini) | Implemented & executed 26-run matched-optimizer Pilot, 60-run 5-seed Confirmation (`test` locked), 400k dual-res ODE baselines, 3-seed `A+1`/`A+2`/`A+3`/`A+4`, and diagnostic vector PDFs | Verified 60/60 `all_finite`, `M4` `0.0` cross-tower leakage on 10/10 runs, exact ODE `<4e-4` match, `A+4` `+0.996 → -0.579` C1 phase transition, and `split_manifest.json` SHA-256 integrity |

---

## 7. Pre-Handoff Checklist
- [x] All Shift A Rev. 4+ code, 26 Pilot YAML configs, `< 5 MB` (`4.79 MB`) tracked summary tables, and 3 diagnostic vector PDFs generated and verified.
- [x] Zero hardcoded absolute paths in `src/`, `scripts/`, `configs/`, or `tests/`.
- [x] Large checkpoints (`*.pt`), raw Exp 2 probes (`results/**/probes/`), binary `mode_curves.npz`, `data/`, and `ProjectGuidelines.pdf`/`.zip` are git-ignored and mirrored cleanly in `$DIFF_SHARED_DIR`.
- [x] `docs/DECISION_LOG.md` updated with paper-grade `M5a`/`M5b` benchmark numbers, zero-TBD Confirmation lock, and Shift A AI tool disclosure.
- [x] Locked `test` split remained **100% untouched** across all 26 Pilot, 60 Confirmation, and 100+ extension runs.
