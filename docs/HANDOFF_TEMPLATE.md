# Shift Handoff Document (`HANDOFF_X.md` Template)

> Copy this file to **`docs/HANDOFF_1.md`** (end of **Day 3 / Dec. 8 evening**, Member A → B) or **`docs/HANDOFF_2.md`** (end of **Day 6 / Dec. 11 evening**, Member B → C).  
> Complete all 7 sections and verify `pytest tests/test_core.py` (7/7) & `python scripts/smoke_test.py` pass before passing the baton.

---

## Metadata
- **From**: `<Member Name / Shift A or B>`
- **To**: `<Member Name / Shift B or C>`
- **Date / Time**: `<YYYY-MM-DD HH:MM>`
- **Git Branch & Commit Hash**: `main @ <short-sha>`
- **Shared Server Artifact Root (`$DIFF_SHARED_DIR`)**: `<e.g., /data/shared/diffdyn>` (`umask 002` verified: `[ ] Yes`)
- **Sync Meeting Held?**: `[ ] Yes (20-min walkthrough completed)`

---

## 1. Completed Core Deliverables & Result Paths
List every completed experiment/module, seed IDs, and exact paths (Git-tracked summaries in `results/...` plus git-ignored checkpoints/samples under `$DIFF_SHARED_DIR`):

| Item | Status | Seed IDs | Config Path | Summary Path (`results/...`) | Shared Artifact Path (`$DIFF_SHARED_DIR/...`) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| Unit Tests (`tests/test_core.py`) | `[ ] 7/7 Pass` | — | — | — | — |
| Exp X Pilot | `[ ] Done` | `0` | `configs/...` | `results/...` | `$DIFF_SHARED_DIR/...` |
| Exp X Confirmation (5 syn / 3 CIFAR) | `[ ] Done / Running` | `101–105` / `101–103` | `configs/...` | `results/...` | `$DIFF_SHARED_DIR/...` |
| Optional Extension (`A+ / B+`, Appendix) | `[ ] Done / Skipped` | — | `configs/...` | `results/ext_...` | `$DIFF_SHARED_DIR/ext_...` |

- **Split Checksums Verified** (`train`, `val_probe`, `val_target`, `val_cal`, locked `test`): `<sha256 / path to split_manifest.json>`

---

## 2. One-Command Smoke Test (5-Minute Verification for Next Member)
Provide the exact cross-OS command(s) the next member should run immediately after pulling `main`:

```bash
conda activate diffdyn
pytest tests/test_core.py
python scripts/smoke_test.py
# (On Linux server, optional thin LF wrapper: bash scripts/smoke_test.sh)
```
- **Expected Runtime**: `<e.g., 2 minutes on 1x RTX 5090>`
- **Expected Output**: `<e.g., all 7 unit tests green (FP64 Tweedie rtol < 1e-10, ODE matches GD < 1e-4, x0 vs F-space FP64 < 1e-6, E_q[w_F]=1 & bounded qw, L2(q) fixed-span M1, split disjointness, overfitting sign & frozen-preconditioner FP32 Adam probe), Exp 2 tensor saved>`

---

## 3. Key Scientific Findings & Surprises
Summarize concrete quantitative observations (with exact numbers/figure paths) — including negative or counter-intuitive results:
- **Supported hypotheses**:
  - ...
- **Deviations / unexpected behaviors**:
  - ...
- **Implications for next shift**:
  - ...

---

## 4. Known Issues, Edge Cases, and Open TODOs
Be completely transparent about anything unfinished or fragile:
- [ ] `<Issue / TODO 1 + file & line pointer>`
- [ ] `<Issue / TODO 2>`

---

## 5. Active Background GPU Jobs (`tmux`) & Storage Status (2× RTX 5090)
All multi-hour/overnight jobs must run inside persistent **`tmux`** sessions (never bare `& ... wait` over SSH):
- **GPU 0 (`tmux` session `<name>`)**: `<Idle / Running scripts/run_exp.py ... (ETA: ...)>`
- **GPU 1 (`tmux` session `<name>`)**: `<Idle / Running scripts/run_exp.py ... (ETA: ...)>`
- **Disk Usage (`.`)**: `<e.g., 0.8 GB used / 120 GB free>`
- **Disk Usage (`$DIFF_SHARED_DIR` / `$RESULTS_DIR`)**: `<e.g., 11.2 GB used / 400 GB free>`
- **Disk Usage (`~/.cache`, CIFAR-10 & InceptionV3 weights)**: `<e.g., 1.1 GB used / 80 GB free>`

---

## 6. AI Tools Used This Shift (Mandatory for Guidelines §8 Final Disclosure)
Record every AI tool used during this shift so Member C and the full team can accurately compile `Use of AI Tools` in `paper/main.tex` on Day 10 (Dec. 15):

| Task / Module | AI Tool & Model | How Used (e.g., boilerplate, debugging, test drafting, prose polish) | Human Verification Performed |
| :--- | :--- | :--- | :--- |
| `<e.g., probes/exp2_influence.py>` | `<Tool / Model>` | `<Exact scope of assistance>` | `<Unit tests, numerical checks, manual code review>` |
| `<Add rows as needed>` | | | |

---

## 7. Pre-Handoff Checklist
- [ ] All code, YAML configs, and `< 5 MB` summary tables committed and pushed to `main`.
- [ ] No hardcoded absolute paths (`C:\...` or `/home/...`) remain in `src/` or `scripts/`.
- [ ] Large checkpoints (`*.pt`), generated samples, `data/`, and raw Exp 2 tensors (`results/**/raw/`) are git-ignored and stored cleanly under `$DIFF_SHARED_DIR` (`umask 002`).
- [ ] `ProjectGuidelines.pdf`, archive `.zip`, and internal audit scratch notes remain untracked/git-ignored (`git ls-files` verified).
- [ ] `docs/DECISION_LOG.md` updated with all benchmark, tier, threshold, seed, and AI-tool records.
- [ ] `AI Tools Used This Shift` (§6 above) completed honestly and thoroughly.
