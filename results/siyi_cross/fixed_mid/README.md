# Fixed mid-noise transfer

Run `python -m scripts.siyi_fixed_sigma --mid` from the repository root. Without the flag the script runs the separate low-noise control in fixed_sigma.

Starting from step 800 of A0 direct x0, N=5,000, seeds 401–403, compare a fixed training sigma sqrt(0.01 × 80) with mixed log-uniform draws. The model and Adam states match the archived long runs. Before the intervention and at mixed steps 1 and 20, evaluation on the original 128 validation draws agrees exactly with the archived results. The new test uses 2,048 held-out examples and common Gaussian perturbations per seed across 19 equally spaced log-sigma levels. Integer positions denote bin centers. Half positions denote boundaries.

The fixed and mixed branches share the same examples and noise vectors. Each uses 20 Adam updates, batch 64. Gain is the decrease in per-coordinate MSE against the posterior mean relative to step 800. The vs_mixed column subtracts the fixed branch error from the mixed branch error. The curves take the median across paired seeds at each level. Region summaries average the original centers 1–3, 4–7 or 8–10 before taking medians.

| Updates | Low | Training point | High |
|---|---:|---:|---:|
| 1 | −0.00290 | +0.00135 | −0.00059 |
| 5 | −0.03256 | +0.00191 | −0.00391 |
| 10 | −0.02843 | +0.00209 | −0.00894 |
| 20 | −0.03624 | +0.00579 | −0.01266 |

After 20 updates the maximum median gain is +0.00905 at sigma 1.402. The fixed branch improved at the training point and worsened at both ends in all three seeds, including against continued mixed training. The high-noise change relative to step 800 is nearly zero in seed 401. The middle region as a whole worsened despite improvement at the training point. These results describe one local intervention and do not establish a universal direction of interference.
