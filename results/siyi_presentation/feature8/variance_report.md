# Variance recovery during training

The six plots on slide 8 show generated variance divided by population variance. We measure every ten steps with 2,048 draws per seed and a fixed Heun-30 sampler. Lines use the median over three runs and then a centered five-point mean, shrinking symmetrically at the endpoints. Dashed lines mark 1. For timing we use the unsmoothed runs. The final plotted values are in build/meta.json.

## MLP experiments

Seeds 401–403, 64 dimensions, 5,000 examples, direct x₀, width 256, batch 64, Adam at 0.001. Left plots track directions 12, 16, 24 for flat and steep spectra with exponential noise. In the flat case the basis is arbitrary. Directional variance can overshoot the target. At step 990 the median for direction 12 in the steep experiment reaches 1.82 times its target and falls to 1.11 at step 1000.

The middle plots use the steep spectrum. We average the ratios of the top four or last 32 directions within each seed before taking medians. Uniform time u maps to σ by 0.01 × 8000ᵘ, 0.01 + 79.99u or 0.01 + 79.99(1 − cos πu)/2. The same data, initial weights, time samples, perturbations and sampler are used. We verified fresh runs against archived checkpoints. At 1000 steps the smoothed ratios for exponential, linear and cosine are 1.21, 0.46 and 1.14 in the high group and 0.21, 0.04 and 0.06 in the low group. Closeness to one matters. A greater value is not necessarily better. The early plots do not establish which training recipe gives the most accurate final samples.

## Fourier branch width intervention

The right panels use a separate dataset from scripts/siyi_fourier.py, natural spectrum, with 28 real Fourier directions per band. The lower frequencies have variance 1.8 and the higher frequencies 0.2. Seeds 611–613. The signal is projected onto this known basis. Each band has its own scalar multiplier predicted by a one-hidden-layer SiLU network on log σ divided by four with a sigmoid output. The two widths are 128 and 8. A third fixed width-32 branch covers the eight remaining coordinates. The models start with identical gains and use the same total parameter count. We swap which band uses each width, with no change to direct x₀ MSE, exponential noise, Adam, batches or data. This is a deliberately structured spectral model. Frequency and variance are coupled in this data.

fullbranch.py runs each model from scratch. The linear action of each gain allows evaluating Heun on unit inputs and scaling the empirical variance of fixed projected noise. Full sampling was checked at steps 0, 500, 2000 and 10000. All six runs passed the project loss check at 10000 steps. Measurements every ten steps through 6000 and every 100 thereafter. The first observed step within ±20% of one that stays within tolerance at all later checks through 10000, with at least three observations including the crossing, has these medians.

| Wider branch | High variance | Low variance |
|---|---:|---:|
| High | 720 | 4390 |
| Low | 2370 | 1390 |

Both orderings hold for all three paired seeds at ±20%, ±25% and ±30%. At ±10% the order is inconsistent and some runs do not qualify. The tolerance analysis is exploratory. The experiment demonstrates early recovery under explicitly assigned branch capacity. It does not establish a general preference for lower variance in ordinary MLPs or CNNs. See branch_recovery.csv for every seed and tolerance.
