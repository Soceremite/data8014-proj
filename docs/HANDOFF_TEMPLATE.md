# Shift Handoff Document (`HANDOFF_X.md` Template)

> Copy this file to `docs/HANDOFF_1.md` (end of Day 4, Member A → B) or `docs/HANDOFF_2.md` (end of Day 8, Member B → C).  
> Complete all 6 sections and verify `smoke_test` passes before passing the baton.

---

## Metadata
- **From**: `<Member Name / Shift A or B>`
- **To**: `<Member Name / Shift B or C>`
- **Date / Time**: `<YYYY-MM-DD HH:MM>`
- **Git Branch & Commit Hash**: `<branch> @ <short-sha>`
- **Sync Meeting Held?**: `[ ] Yes (15–30 min walkthrough completed)`

---

## 1. Completed Core Deliverables & Result Paths
List every completed experiment/module and the exact relative path to its logs/metrics/figures:

| Item | Status | Config Path | Output Directory (`results/...`) | Notes |
| :--- | :---: | :--- | :--- | :--- |
| Unit Tests (`tests/test_core.py`) | `[ ] Pass` | — | — | |
| Exp X Pilot | `[ ] Done` | `configs/...` | `results/...` | |
| Exp X Confirmation (3 seeds) | `[ ] Done / Running` | `configs/...` | `results/...` | |
| Optional Extension (`A+ / B+`) | `[ ] Done / Skipped` | `configs/...` | `results/ext_...` | |

---

## 2. One-Command Smoke Test (5-Minute Verification for Next Member)
Provide the exact command(s) the next member should run immediately after pulling:

```bash
conda activate diffdyn
pytest tests/test_core.py
bash scripts/smoke_test.sh
```
- **Expected Runtime**: `<e.g., 2 minutes on 1x RTX 5090>`
- **Expected Output**: `<e.g., all 4 unit tests green, Exp 1 linear ODE matches GD within 1e-4, Exp 2 matrix saved>`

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

## 5. Active Background GPU Jobs & Storage Status (2× RTX 5090)
- **GPU 0**: `<Idle / Running command ... (ETA: ...)>`
- **GPU 1**: `<Idle / Running command ... (ETA: ...)>`
- **Disk Usage (`results/`)**: `<e.g., 8.4 GB used / 120 GB free>`

---

## 6. Pre-Handoff Checklist
- [ ] All code, YAML configs, and small summary tables committed and pushed.
- [ ] No hardcoded absolute paths (`C:\...` or `/home/...`) remain in `src/` or `scripts/`.
- [ ] Large checkpoints (`*.pt`, `*.ckpt`) are excluded from Git (tracked only locally or via documented storage path).
- [ ] `docs/DECISION_LOG.md` updated with any hyperparameter or threshold decisions.
