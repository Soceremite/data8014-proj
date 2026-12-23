# Part IV prediction targets and internal decoding

Frozen A0, A0E, Eps and V models use paired seeds401–403 and steps0,100,800,10000. Every source training passed the native loss criterion. The same2048 fresh Gaussian samples and injected perturbations are reused within a seed. Each bin fits a separate ridge decoder on1024 samples and evaluates1024 independent samples. Features are standardized using only fitting samples, ridge penalty .01, intercept is fitting-target mean. Readout uses the final backbone activation immediately before output projection. Both actual clean x₀ and injected ε are targets. The raw noisy input is a control with the same decoder. R² uses total target variance relative to the fitting mean, so strong-variance directions dominate x₀ decoding. Reported averages use ten equal log-noise bins.

![Decoding](../results/siyi_decode45/decode.png)

| Model | Initial x₀ R² | 10k x₀ R² | Initial ε R² | 10k ε R² |
|---|---:|---:|---:|---:|
| Direct x₀ | .4539 | .5667 | .3309 | .4737 |
| EDM | .4539 | .5568 | .3309 | .4919 |
| ε | .4539 | .5266 | .3309 | .5102 |
| v | .4539 | .5561 | .3309 | .4916 |

Raw input R² is .5817 for x₀ and .5451 for ε. All mean hidden scores remain below raw input. Training improves both signals' linear accessibility over initialization. The objective changes their balance, with direct x₀ preserving better clean-signal readout and ε training giving better noise readout. EDM and v are nearly identical. This observation uses one Gaussian spectrum and fixed probe regularization. It does not establish an information increase or claim higher classification ability. No inverse prediction-target switch is identified, and strong raw-input controls show why low-noise clean and high-noise ε readability alone cannot demonstrate learned semantics.

Rows and per-seed gains are in decode.csv and gains.csv. No optimizer was created or checkpoint updated. Scripts assert all source gates, finite outputs, expected1920 rows, and exactly identical input baselines across prediction arms and stages. Full plot visually inspected. Reproduce with PYTHONPATH=. OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/siyi_decode45.py, followed by scripts/siyi_decode45_report.py.
