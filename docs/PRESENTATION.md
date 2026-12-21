# DATA 8014 presentation notes

Yadong Liu, Siyi Qian and Wenzhe Wang · 16 December 2026

The editable deck is a separate draft. These notes reproduce the speaking points and evidence for slides 1–10 and two backup slides. The [report](../paper/main.pdf) contains the four main figures and all primary paired comparisons.

## 1. What governs the training dynamics of diffusion models?

Introduce the team and the goal. We look at denoising updates during training, then check what they tell us about finished samples.

DATA 8014 report, abstract.

## 2. What can one training update tell us?

A mode is a direction or subspace in the data. On synthetic data, we can compute the ideal denoiser and ask how fast the learned model approaches it. Keep optimizer updates separate from the reverse steps used to generate a sample.

DATA 8014 experimental design, synthetic controls and CIFAR-10 transfer Project report, sections 1 to 4. Experimental specification, sections 1 and 3.

## 3. The network changes which features it learns first

| Cohort | Leading modes 1–4 | Tail modes 33–64 |
| --- | ---: | ---: |
| Linear model | 10 | 52 |
| Shared network | 86 | 20 |
| Separate networks | 30 | 20 |

The linear model reaches the leading threshold first. Both neural networks learn the tail first. The separate model has three times as many total parameters. It activates one tower per example, so total capacity remains a possible explanation.

Experiment 1, validation targets. Each model uses Adam. Lower values mean faster learning. results/shift_a_exp1_confirm_val_summary.csv, Gaussian M1 Adam, M3 and M4, seeds 101 to 105.

## 4. Min-SNR changes learning order in the shared model

| Network | Weighting | Leading modes | Tail modes |
| --- | --- | --- | --- |
| Shared | EDM | 60 | 20 |
| Shared | Min-SNR-5 | 10 | 134 |
| Separate | EDM | 24 | 20 |
| Separate | Min-SNR-5 | 54 | 30 |

Each row changes the loss weighting while retaining the same training split and optimizer within an architecture. The non-Gaussian shared network also has higher final test risk under Min-SNR, despite learning the leading modes earlier.

Experiment 3, validation targets. EDM is the reference loss weighting. Each condition uses 5,000 training examples. results/confirmation/val_target/outcomes.csv, non-Gaussian M3 and M4 paired comparisons.

## 5. We forecast from a single training checkpoint

We freeze Adam’s previous second moment and omit the accumulated first moment. The measurement isolates a marginal update. For a fork we restore model weights, optimizer state, step and random draws before changing the objective. The outcome stays hidden when making the prediction.

The pilot fixed the forecast rule. Only scoring uses held-out test outcomes. paper/main.tex, sections 3 and 6. docs/SHIFT_C_PROTOCOL.md. src/analysis/prospective_eval.py.

## 6. Magnitude blows up, but relative ordering survives in 4 of 5 cohorts

| Test cohort | Runs | JVP RMSE ↓ | Local RMSE ↓ | JVP Spearman ρ ↑ | Local Spearman ρ ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic paths (Exp. 3) | 90 | 382.57 | 2.20 | +0.319 | −0.052 |
| Synthetic forks (Exp. 3) | 180 | 287.83 | 1.90 | +0.275 | −0.001 |
| Finite data (Exp. 4) | 60 | 432.80 | 2.30 | +0.303 | +0.048 |
| Image paths (CIFAR-10) | 42 | 711.58 | 2.98 | +0.310 | +0.401 |
| Image forks (CIFAR-10) | 18 | 624.77 | 0.29 | +0.550 | +0.283 |

On the pre-registered primary RMSE metric, JVP loses in every cohort by two orders of magnitude because positive constant-LR curvature cancels 54–94% of each linear step and extrapolating by 2k–5k steps inflates amplitude 100–1000× (ground-truth target SD is only 0.50–0.64 synthetic / 0.085 CIFAR-10, so even Baseline 3 has negative R²). Separating ordering (secondary Spearman ρ in `per_run.csv`) shows JVP beats local trends on 4 of 5 cohorts (5/5 synthetic seeds and 3/3 CIFAR fork seeds, while 1-step `emp` inverts to −0.422 on CIFAR forks).

Experiments 3 and 4 use five seeds. CIFAR-10 uses three. Each comparison uses the same forecast origins. results/confirmation/test/overall.csv and per_run.csv, Tasks 1a and 1b at 2k and 5k.

## 7. Risk ranking improves in two of three settings

| Cohort | JVP | Local trend |
| --- | ---: | ---: |
| Interventions | 0.876 | 0.552 |
| Finite data | 0.677 | 0.878 |
| CIFAR-10 | 0.892 | 0.806 |

AUROC compares the ranking of origins with and without a future risk increase within each run. One-class runs have no valid comparison. CIFAR-10 has three seed differences of +0.114, +0.127 and +0.017. They share the official test images. Ranking is a different question from predicting the magnitude of a change.

We exclude runs where risk always rose or never rose. We average runs within seed, then average seeds. results/confirmation/test/overall.csv and per_seed.csv, Task 2 against baseline 3.

## 8. Loss overfit precedes all copying; the first-order probe gate misses 41/50

| Validation event (60 runs) | Loss overfit (τ_cand) | Probe-gated (τ_over) | Total |
| --- | ---: | ---: | ---: |
| Sustained copying (τ_mem) | 30 | 6 | 30 |
| No copying | 20 | 3 | 30 |
| Total | 50 | 9 | 60 |

Every single copying run (30/30) triggered sustained loss-based denoising overfit beforehand (τ_cand < τ_mem in 30/30 cases, median lead 8,750 updates; final R_test = 0.30–1.05), while 20/50 overfitting runs never crossed the copying threshold by 30k updates. Requiring first-order probe corroboration inside [τ_cand, τ_cand + 1,000] dropped detected overfit from 50 to 9 (5 fell in sparse probe gaps; 36 still had negative first-order inner product under constant-LR curvature/momentum). None of the 9 corroborated onsets had an earlier positive JVP warning on the 2k test-pair grid.

Experiment 4, validation histories for 12 conditions across five seeds. results/confirmation/test/outcomes.csv and warnings.csv, Experiment 4. paper/main.tex §5.4 and paper/appendix.tex.

## 9. Loss weighting and small-N copying both depend on architecture

| Model | Setting | N | KID ↓ | Coverage ↑ | Raw pixel copy % |
| --- | --- | ---: | ---: | ---: | ---: |
| U-Net | EDM | 5,000 | 0.0372 | 41.7% | 0.46% |
| U-Net | Min-SNR | 5,000 | 0.0546 | 31.9% | 0.97% |
| DiT | EDM | 5,000 | 0.0451 | 31.1% | 0.25% |
| DiT | Min-SNR | 5,000 | 0.0332 | 39.5% | 0.54% |
| U-Net | EDM | 1,000 | 0.0773 | 25.1% | 17.10% |
| DiT | EDM | 1,000 | 0.0600 | 28.8% | 1.17% |

At N=5,000, Min-SNR hurts U-Net (−9.8 pp coverage) and helps DiT (+8.4 pp) across all three seeds while raising test denoising risk for both. At N=1,000, U-Net reaches 17.10% raw pixel copying (277–373 distinct training images per seed, p < 10⁻¹¹², affinity 0.601; filtered only by the heuristic unique_fraction ≥ 0.5 collapse gate at 0.368–0.400), whereas FLOPs-matched DiT stays near the 1% calibration floor (1.17%, affinity 0.542).

Heun sampling with 69 network evaluations (5,000 generated vs. 5,000 test images). results/confirmation/test/samples.csv and outcomes.csv.

## 10. What governs diffusion training dynamics, and what did we test?

Four interacting mechanisms govern trajectories: (1) representation & feature evolution, (2) cross-noise sharing × loss weighting interacted with architecture, (3) gradient variance & optimizer geometry (even expectation-preserving qw slows M3 from 86 to 192 updates), and (4) data–capacity–sampler coupling. We tested four concrete interventions (split-tower M4, Min-SNR/q_low/qw, optimizer sweeps, and stochastic EDM sampling)—none is a universal fix. First-order JVP preserves directional ordering (Spearman ρ) but fails uncalibrated long-horizon magnitude prediction and probe-gated early stopping; next work should test calibrated or short multi-step rollouts on fresh seeds.

Project report, sections 5 to 7. results/confirmation/test/overall.csv, per_run.csv, samples.csv and outcomes.csv.

## 11. Q&A   How did we keep the test set separate?

| Data split | Synthetic | CIFAR-10 |
| --- | --- | --- |
| Validation probe | 2,000 | 2,500 |
| Validation target | 2,000 | 2,500 |
| Calibration | 20,000 | 5,000 |
| Test | 10,000 | 10,000 |

Validation targets track acquisition and support pilot decisions. The two halves of the calibration pool set a copy threshold and supply independent control counts. There are six primary test origins for synthetic trajectories and nine for images. We use no interpolation. The training-loss baseline loses the first origin. The 180 synthetic branches reproduced the saved four-thousand-step endpoint bit for bit. The release register covers all 390 trajectories and forks.

The table lists split sizes. Each risk evaluation assigns 1,000 test examples to each of ten noise bins. docs/SHIFT_C_PROTOCOL.md. results/confirmation/test/test_release.json. paper/appendix.tex.

## 12. Q&A   Does the sampler change the conclusion?

| Model | Heun | Stochastic | Change |
| --- | --- | --- | --- |
| U-Net | 0.0372 | 0.0320 | −0.0052 |
| DiT | 0.0451 | 0.0478 | +0.0028 |

Heun uses a deterministic reverse trajectory. The stochastic variant adds churn with fixed weights and matching initial noise. A difference at this setting establishes sampler sensitivity for the measured configurations. Generalization to other losses or sizes is untested.

Means over three seeds at 50,000 updates. We calculate differences before rounding the KID values. results/confirmation/test/samples.csv, m5a_n5000_edm and m5b_n5000_edm, Heun and edm_sde.
