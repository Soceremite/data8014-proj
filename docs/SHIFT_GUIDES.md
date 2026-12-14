# Role-by-Role Relay Playbook & Takeover Guide (`SHIFT_GUIDES.md`)

> 🌐 **Language / 语言切换**: **English** | [简体中文 (`SHIFT_GUIDES.zh-CN.md`)](SHIFT_GUIDES.zh-CN.md)  
> Concrete operational guide explaining **exactly who owns what** across the 10-day relay (`Dec. 6 – Dec. 15`, `Dec. 16 = Submission & Presentation`) and **how each incoming member takes over cleanly**. All hyperparameters and run budgets reference the Single Source of Truth in [`EXPERIMENTAL_SPEC.md`](EXPERIMENTAL_SPEC.md) §6.

---

## 1. Relay Ownership Matrix (`Member A` / `Member B` / `Member C` / `Finale`)

| Shift & Dates | Owner | Primary Scientific & Code Ownership | Status | Exit Gate / Handoff Artifact |
| :--- | :---: | :--- | :---: | :--- |
| **Shift A**<br>`Days 1–3` (`Dec. 6–8`) | **Member A**<br>*(Yadong Liu)* | Rev. 4+ framing (`RQ1–RQ3`, `C1–C5`, Master Settings), env & caches, paper-grade `M5a`/`M5b` GPU benchmark, 4 exact synthetic $m^*$ + disjoint splits, 400k dual-res ODE, `M1–M4`, dual-res trainer + offline Heun ODE/SDE, inline FP32 Exp 2 probe (10-JVP + step-0 fix), **26 Pilot + 60 Confirm Exp 1**, **3-seed `A+1..4`** | **`[x] DONE`** | `7/7 pytest`, GPU `smoke_test.py`, `HANDOFF_1.md` + `RESULTS_SUMMARY.md` pushed to `origin/master` |
| **Shift B**<br>`Days 4–6` (`Dec. 9–11`) | **Member B**<br>*(Confirm Siyi Qian / Wenzhe Wang)* | **Exp 2** (`M1` fixed-span control), **Exp 3 Tier A** (3 dists × interventions + 36 Pilot / 180 Confirm multi-$H$ Task 1b forks), **Exp 4** (offline per-`(dist,N,seed)` `val_cal` copy detector + `6×4` phase diagram), **CIFAR-10 `Tier B3+`** (`M5a` UNet & `M5b` `DiT-S/4` pipeline: 36 runs + 18 forks + offline ODE vs. SDE), minimal `prospective_eval.py` (Pilot `seed 0` JVP vs. 1-step audit & lock) | **`[ ] NEXT`** | `DECISION_LOG.md` §3 primary velocity lock, Confirmation jobs launched, `HANDOFF_2.md` (Dec. 11 eve) |
| **Shift C**<br>`Days 7–9` (`Dec. 12–14`) | **Member C**<br>*(Confirm Siyi Qian / Wenzhe Wang)* | Aggregate all Confirmation runs, **unlock `test` ONCE (Dec. 12)**, full **Task 1a/1b & Task 2** evaluation vs. Baselines 1/2/3/3b (every seed reported individually), 4 compact main-text vector PDFs + Appendix figs, write & compile **`paper/main.tex` (strictly ≤ 9.0p main text + unlimited Appendix)**, repo cleanup & presentation slides | **`[ ] Pending`** | Clean `paper/main.pdf` (≤ 9.0p, zero `??`), updated `RESULTS_SUMMARY.md`, Slides draft |
| **Finale**<br>`Day 10` (`Dec. 15`) → `Dec. 16` | **All (`A + B + C`)** | Full-team cross-audit of equations, signs, tables, and claims; finalize **Member Contributions (§7)** & **Use of AI Tools (§8)** from shift logs; 45–60 min Q&A rehearsal | **`[ ] Pending`** | **Dec. 16 SLAI Final Report, Clean Repo & Live Presentation** |

---

## 2. How Member B Takes Over RIGHT NOW (5-Step Onboarding)

### Step 1 — Pull & Lock Ownership (5 min)
```bash
git pull origin master
```
Update `Member B` / `Member C` names in [`docs/PROJECT_PLAN.md`](PROJECT_PLAN.md) §1.2 and [`docs/DECISION_LOG.md`](DECISION_LOG.md) §4.

### Step 2 — Activate Environment, Shared Weights & Data (2 min)
The team-accessible shared root `$DIFF_SHARED_DIR` (holding cached CIFAR-10 `341 MB`, both torchvision & `torch-fidelity` InceptionV3 weights `196 MB`, 26 Pilot ckpts/probes `600 MB`, and 60 Exp 1 Confirm runs `1.7 GB`) is mirrored at `/afs2/202612/260010204/data8014-proj` (see [`docs/HANDOFF_1.md`](HANDOFF_1.md) §Metadata):
```bash
export DIFF_SHARED_DIR=/afs2/202612/260010204/data8014-proj
export TORCH_HOME=$DIFF_SHARED_DIR/torch_cache
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
ln -sfn "$DIFF_SHARED_DIR/data" data
conda activate diffdyn
```

### Step 3 — Run 2-Minute Single-GPU Verification (`cuda:0` Sufficient)
```bash
python scripts/smoke_test.py --device cuda:0
```
Confirm `7 passed` (0 warnings) + `[smoke_test] ALL CHECKS PASSED`. *(Hardware policy: every single model — including paper-grade `M5a` UNet `2.28 GB` and `M5b` `DiT-S/4` `3.69 GB` — runs on a single `≥ 6 GB` CUDA GPU; pass `--gpus 0,1` only if you opt into multi-GPU speedup.)*

### Step 4 — Execute Shift B Modules in Exact Dependency Order (Days 4–6)
1. **Day 4 (`Dec. 9`) — Exp 2 Fixed-Span Control + Exp 3 Tier A + Multi-$H$ Task 1b Forks**:
   - Use `NoiseRBFBasis.transform_basis(M)` in `src/models/linear_fixed.py` for the `M1` $L^2(q)$ unit-norm sharing control (`Gauss-Spec`, `NonGauss-4thPair`).
   - Run Exp 3 interventions across **3 distributions (`Gauss-Spec`, `NonGauss-4thPair`, `GMM-Cross`)** under `Adam lr=1e-3, B=64, E_q[w_F]=1`: `Min-SNR-5`, `q_low`, `qw-control`, and `M4 × Min-SNR-5` (`12` Pilot / `60` Confirm; reuse `M3`/`M4` EDM baselines already run in Shift A!).
   - Launch **4,000-step multi-horizon forks** from $\tau_{\rm fork}\in\{1\text{k}, 2\text{k}, 4\text{k}, 8\text{k}\}$ (scoring $H\in\{1\text{k}, 2\text{k}, 4\text{k}\}$ simultaneously from one fork!) across all 3 dists × 3 interventions (`36` Pilot / `180` Confirm).
2. **Day 5 (`Dec. 10`) — Exp 4 Dense `6×4` Phase Diagram + CIFAR-10 `Tier B3+` Pipeline**:
   - Build offline copy detector in `src/probes/exp4_memorization.py` (per-`(dist, N, seed)` `val_cal` 1% FPR threshold $\tau_{\rm copy}$, planted-copy recall check $\ge 95\%$ at $\delta=0$ / $\ge 80\%$ at $0.25\tilde d_1$, one-sided two-sample test $p<10^{-3}$, underfitting gate).
   - Run `NonGauss-4thPair` $N\in\{128, 256, 512, 1\text{k}, 5\text{k}, \infty\}\times W\in\{64, 128, 256, 512\}$ (`24` Pilot cells + 6-pt `Gauss-Spec` slice; `12` core boundary cells × 5 Confirm seeds = `60` runs).
   - Move benchmark-verified `M5a` (`base_ch=96, 11.61M`) & `M5b` (`DiT-S/4, dim=384, d=12, h=6, 25.04M`) from `scripts/check_env_5090.py` into `src/models/image_edm.py`; implement data-independent 2D radial Fourier rings ($N_{\max}=40\text{k}$), hflip OFF, and offline Heun-35 + NFE-matched EDM SDE (`S_churn=40`) + InceptionV3 KID/Coverage/Affinity + pixel/feature $d_1/d_2$.
3. **Day 6 (`Dec. 11`) — Minimal `prospective_eval.py`, Velocity Lock & Confirmation Launch**:
   - Implement `src/analysis/prospective_eval.py`: evaluate strictly for **$\tau \ge 1{,}000$**, fit Baselines 1/3/3b strictly on **`is_canonical_grid == 1`** (`step % 500 == 0`), and compare `v_hat_val_jvp` vs. `v_hat_val_emp` on Pilot `seed 0` (per Condition `C1`) to lock the primary velocity in [`DECISION_LOG.md`](DECISION_LOG.md) §3.
   - Launch remaining Exp 3/4 + `Tier B3+` CIFAR-10 Confirmation (`36 full runs + 18 forks`; use `nohup ... > run.log 2>&1 &` since `tmux` is absent on this container), update `RESULTS_SUMMARY.md`, and write `docs/HANDOFF_2.md`.

### Step 5 — Non-Negotiable Guardrails
- **NEVER evaluate on `test`** during Shift B (`test` stays 100% locked until Day 7 / Dec. 12).
- **NEVER commit** `*.pt`, `probes/`, `mode_curves.npz`, `samples/`, `data/`, or `ProjectGuidelines.pdf` (keep tracked `results/` `< 5 MB`; archive raw runs in `$DIFF_SHARED_DIR`).

---

## 3. How Member C Takes Over on Day 7 (`Dec. 12–14`)

1. **Pull `main`/`master` & Read `docs/HANDOFF_2.md`**: Verify all Confirmation jobs finished cleanly and run offline `eval_offline.py` (`--allow-test-unlock`) **once** on **Day 7 (Dec. 12)** against locked `test`.
2. **Run Full Prospective Evaluation (`src/analysis/prospective_eval.py`)**: Produce complete per-seed paired tables (5 synthetic seeds `101–105`, 3 CIFAR-10 seeds `101–103`, paired differences $\Delta_s$, mean $\pm$ std; **zero pooled-checkpoint $p$-values**).
3. **Produce 4 Main-Text Vector PDFs + Compile `paper/main.tex` (≤ 9.0 Pages)**:
   - Follow the page budget in `paper/main.tex` (`~8.90p ≤ 9.00p` including `Member Contributions` & `Use of AI Tools` before `\clearpage\bibliography{references}`); put all `A+1..4`, `B+1..2`, `C+1..2`, and full per-seed tables strictly in `\appendix`.
   - Build via `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` (verify zero `??` and page count).
4. **Update `docs/RESULTS_SUMMARY.md` & Draft Slides** ready for the **Dec. 15 Full-Team Audit & Rehearsal**.
