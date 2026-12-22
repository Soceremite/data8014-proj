# Part I · Optimization and distribution recovery

[中文报告](../../docs/SIYI_RECOVERY_RESULTS.md) · [项目方案](../../docs/SIYI_RECOVERY_PLAN.md) · [各组结果与曲线](tables.md) · [论文](../../docs/SIYI_RECOVERY_LITERATURE.md)

Run from repository root with the local virtual environment and PYTHONPATH=. Training and inference are separate. No code feeds an optimizer or historical weight into new training. The existing checkpoint trees and large per-update arrays in siyi_scale and siyi_strict are local inputs. Model checkpoints stay local. To recreate new training use an empty fresh output directory. Training refuses to overwrite any existing run. The 26 arms may be split across independent invocations using names after the worker count.

1. scripts/siyi_recovery_old.py evaluates 78 existing trajectories. scripts/siyi_recovery.py 8 runs the new arms.
2. scripts/siyi_recovery_infer.py 3 joins them and evaluates late snapshots. scripts/siyi_recovery_controls.py uses separate draws. These scripts can wait on pending inputs and skip completed output files. For changed experiments use a new output directory.
3. scripts/siyi_recovery_higher.py, scripts/siyi_recovery_long.py, scripts/siyi_recovery_gap.py, scripts/siyi_recovery_modes.py and scripts/siyi_recovery_bins.py produce the auxiliary measurements.
4. scripts/siyi_recovery_report.py, scripts/siyi_recovery_followup.py, scripts/siyi_recovery_plots.py, scripts/siyi_recovery_compare.py, scripts/siyi_recovery_figures.py and scripts/siyi_recovery_table.py regenerate summaries and plots in order.

Common observations are at 0, 100, 400, 800, 1000, 2000, 4000, 6000, 8000, 10000 updates. Later observations in curves.csv vary in length. For the four earlier 20k replacements only the matching archived prefix is used in the shared analysis. The extended columns stop at last_inference. Empty times indicate insufficient evidence. eligible in by_seed.csv gates all claims. The plots/full_* sheets show every new run through its terminal step. Groups labeled with an asterisk failed the loss criterion.
