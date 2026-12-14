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

## 6. The local trend predicts the size of changes better

| Test cohort | Runs | JVP | Local trend |
| --- | --- | --- | --- |
| Synthetic paths | 90 | 382.57 | 2.20 |
| Synthetic forks | 180 | 287.83 | 1.90 |
| Finite data | 60 | 432.80 | 2.30 |
| Image paths | 42 | 711.58 | 2.98 |
| Image forks | 18 | 624.77 | 0.29 |

A path keeps the training objective fixed. A fork changes it from a saved state. Local trend is baseline 3 on paths and 3b on forks. Extrapolation is a plausible contributor. The tests cannot isolate curvature, optimizer memory or feature drift as a unique cause. The synthetic and image errors have different targets. Read each comparison across the row.

Experiments 3 and 4 use five seeds. CIFAR-10 uses three. Each comparison uses the same forecast origins. results/confirmation/test/overall.csv, Tasks 1a and 1b at 2k and 5k.

## 7. Risk ranking improves in two of three settings

| Cohort | JVP | Local trend |
| --- | ---: | ---: |
| Interventions | 0.876 | 0.552 |
| Finite data | 0.677 | 0.878 |
| CIFAR-10 | 0.892 | 0.806 |

AUROC compares the ranking of origins with and without a future risk increase within each run. One-class runs have no valid comparison. CIFAR-10 has three seed differences of +0.114, +0.127 and +0.017. They share the official test images. Ranking is a different question from predicting the magnitude of a change.

We exclude runs where risk always rose or never rose. We average runs within seed, then average seeds. results/confirmation/test/overall.csv and per_seed.csv, Task 2 against baseline 3.

## 8. Most copying occurred without detected overfitting

| Validation event | Overfit | No overfit | Total |
| --- | --- | --- | --- |
| Copying | 6 | 24 | 30 |
| No copying | 3 | 27 | 30 |
| Total | 9 | 51 | 60 |

The copying detector compares generated nearest-neighbor ratios with an independent control and requires a persistent signal. Denoising overfit requires falling training error, rising validation error and a corroborating probe. It is a stricter condition than a single loss increase. None of the nine overfit events had an earlier positive JVP warning at the recorded two-thousand-step test origins. Three began at the first possible origin.

Experiment 4, validation histories for 12 conditions across five seeds. An absent event means none detected by 30,000 updates. results/confirmation/test/outcomes.csv and warnings.csv, Experiment 4. paper/appendix.tex, sample diagnostics.

## 9. The loss that gives better images depends on the model

| Model | Loss | KID ↓ | Coverage ↑ |
| --- | --- | --- | --- |
| U-Net | EDM | 0.0372 | 41.7% |
| U-Net | Min-SNR | 0.0546 | 31.9% |
| DiT | EDM | 0.0451 | 31.1% |
| DiT | Min-SNR | 0.0332 | 39.5% |

KID compares distributions in a pretrained Inception feature space. Lower values indicate closer agreement. Coverage counts real images with a sufficiently close generated neighbor. The U-Net loses 9.8 percentage points of coverage and DiT gains 8.4. Image denoising risk uses all 10,000 official test images.

Heun sampling with 69 network evaluations. Each run compares 5,000 generated images with 5,000 test images. results/confirmation/test/samples.csv, Heun, N=5,000. results/confirmation/test/outcomes.csv, R_test.

## 10. What can we infer from one update?

Parameter sharing changes total capacity, and learning order does not by itself determine final risk. The main negative result is quantitative. A large one-step sensitivity says little about the size of the change thousands of steps later. For a fresh test, fix the horizon before comparing multi-step rollouts and local trends.

In a future experiment we would compare short optimizer rollouts with the local trend on new training seeds. Project report, sections 5 to 7. results/confirmation/test/overall.csv, samples.csv and outcomes.csv.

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
