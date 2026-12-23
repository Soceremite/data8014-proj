# What Governs the Training Dynamics of Diffusion Models?

[Part VI evidence and literature](SIYI_SYNTHESIS_RESULTS.md) · [Quantitative results](../results/siyi_synthesis/snr/)

Working outline for a 15-minute talk with 21 slides, including five short experimental design slides. The current local deck is [Training Dynamics of Diffusion Models](file:///Users/siyi/Desktop/Presentations/Training_Dynamics_of_Diffusion_Models.pptx). Keep its cover and definition page. Leave slide 2 empty during planning. The four section headings below are proposed contents.

**Central question.** If weak features are harder to see through noise, can we predict when a model will learn them simply by counting how often they are visible?

**Opening.** “In one model, strong features reached the same error threshold in 50 updates. Weak features took 3,300. What accounts for that gap?”

## How to present each experiment

Each research area has a visible design slide before its result. Put the research question above one diagram. Use three small labels, **Vary**, **Hold fixed** and **Measure**. Carry the condition colors and axis labels into the next slide. Reserve about 25 seconds for each design. Keep the linked protocol details in presenter notes.

| Research area | Design → results | Main visual |
|---|---|---|
| Optimization and convergence | 6 → 7, 10 → 11 | Two scaling branches, then six noise distributions on the same evaluation grid |
| Feature learning and spectral bias | 8 → 9, 12 → 13 | Power reversal across two networks, then a matched-SNR test |
| Cross-noise interactions | 14 → 15 | Reversed timelines and a common checkpoint |
| Internal representation dynamics | 16 → 17 | Frozen network with probes attached to the input and two layers |
| Generalization and memorization | 18 → 19–20 | One baseline with three controlled changes and two paired measurements |

## 01 · Task Definition — 2 minutes

| Slide | On-screen title | Evidence and delivery |
|---|---|---|
| 1 | What Governs the Training Dynamics of Diffusion Models? | Keep the existing cover and authors. Ask the opening question aloud. |
| 2 | Contents | Keep the existing placeholder blank for now. |
| 3 | What are diffusion model training dynamics? | Retain the objective, update equation and five research areas. Explain the difference between measuring a trajectory and explaining it. |
| 4 | How do we measure learning? | Show the common design first. Clean 64-D samples → Gaussian noise → direct x₀ residual MLP → checkpoint evaluation. Default N = 5,000, width 256, batch 64, Adam 0.001. Use [one real trajectory](../results/siyi_features/spectrum.png) to mark 50 and 3,300 steps on the standard spectrum. Define sustained relative posterior error ≤0.10. Identify direct x₀, 64 dimensions, three paired seeds and the separate 1% train/validation loss gate. |

## 02 · Signal Availability — 3 minutes

| Slide | On-screen title | Evidence and delivery |
|---|---|---|
| 5 | How much signal survives the noise? | Show SNRᵢ = λᵢ/σ². Explain why equal noise affects two features differently. Use a single spectrum and one noise level. |
| 6 | What changes when data and noise scale together? | **Design · Optimization and convergence.** Draw three data scales (0.5×, 1×, 2×) feeding two branches. One keeps σ fixed. The other scales σ with the data in both training and evaluation. Hold the spectrum shape, model and optimizer fixed. Track MSE divided by scale squared and time to the loss plateau. [Protocol](SIYI_RECOVERY_RESULTS.md). |
| 7 | Matching SNR brings the loss curves together | Use the [two scale panels](../results/siyi_synthesis/snr/scale_distance.png). The range of normalized MSE across scales shrank by 99.2% at 10k. Point out the early gap. |
| 8 | Does frequency or power determine which features come first? | **Design · Feature learning and spectral bias.** Show three pairs of low/high power bars (1.8/0.2, 1/1, 0.2/1.8) crossed with MLP and circular CNN. Fix total power, sample count and noise draws. Compare the first sustained crossing of relative band error ≤0.10. The two architectures differ in size. Use the fixed-CNN spatial permutation to isolate locality. [Protocol](SIYI_FOURIER_RESULTS.md). |
| 9 | Reversing the power spectrum reverses the learning order | Use [paired Fourier curves](../results/siyi_fourier/controls.png). MLP low/high times change from 100/2,000 to 2,000/100. Equal power gives 150/150. Mention the CNN comparison aloud. |

**Transition.** “A feature can survive some noise levels and disappear at others. How often does training visit the levels where it survives?”

## 03 · Training Allocation — 3 minutes

| Slide | On-screen title | Evidence and delivery |
|---|---|---|
| 10 | A noise schedule changes which signals the model sees | Start with the sampling control. Fix data, network and evaluation bins. Change only the training noise distribution. Replay 640,000 draws per seed and policy. Show the [replayed noise distributions](../results/siyi_synthesis/snr/coverage.png). For weak PCs, the share with SNR ≥ 1 rises from 0.35% to 3.77% to 37.35% under linear, cosine and exponential VE schedules. Define exposure as an average over directions and training examples. |
| 11 | Exposure predicts the ranking of six sampling policies | Pair the [six learning curves and their averages](../results/siyi_synthesis/snr/ranking.png). ρ = −1 for each seed over 100–10k log steps. Lower average error reflects both speed and the plateau. The final errors swap two policies. |
| 12 | Can exposure alone explain a 66-fold gap? | Reveal 62.97% / 37.35% = 1.69× under a fixed-count hypothesis. Then show 3,300 / 50 = 66× from slide 4. The previous ranking compared policies for the same features. Here the comparison changes features within one policy. |

## 04 · Learning Efficiency — 7 minutes including synthesis

| Slide | On-screen title | Evidence and delivery |
|---|---|---|
| 13 | Weak features still lag at equal test SNR | For each PC choose σᵢ = √(λᵢ/c) at c = 0.1, 1, 10. Evaluate frozen weights at 100, 1k and 10k. Use [matched evaluations](../results/siyi_synthesis/snr/matched.png). At SNR = 1 the standard spectrum retains a 3.65× error gap at 10k. Training histories remain different. Add the [CNN locality control](../results/siyi_fourier/locality.png) in speaker notes. |
| 14 | Does the order of noise levels matter? | **Design · Cross-noise interactions.** Draw two 400 + 400 step timelines. One favors high noise (85%) and then low noise (85%). Reverse the order on the other. Use identical training triples by step 800 and a common stream afterward. Mark 400, 800 and 10k for weak-feature and generated spectrum errors. [Protocol](SIYI_CROSS_RESULTS.md). |
| 15 | The same noise samples lead to different trajectories | Show [reversed curricula](../results/siyi_synthesis/order.png). At 800 steps the same 51,200 noise values give spectrum errors of 0.814 and 2.259. The weak-feature gap narrows later. Show a small branch at step 800. Compare 20 updates from bin 2, 5, 9 or a mixture, then measure changes in all ten target bins. Keep the full gradient-distance panel in backup. |
| 16 | How do we measure class information inside the denoiser? | **Design · Internal representation dynamics.** Draw noisy input → frozen block 2 → final hidden layer, with an identical linear probe at each tap. Vary between-class variance (20%, 50%, 80%) in an eight-class mixture at fixed total variance. Test ten noise levels. Compare held-out accuracy with the noisy input at the same noise level. Labels enter only the probes. [Protocol](SIYI_45_RESULTS.md). |
| 17 | When does a hidden layer improve on the input? | Show the [probe gain curve](../results/siyi_synthesis/snr/memory.png). For 20% between-class variance the middle bin gives +8.46 percentage points at 10k, +7.09 on an independent probe. Label the vertical axis as gain over the noisy input. |
| 18 | How do we separate capacity, data size and sampling? | **Design · Generalization and memorization.** Center the diagram on N = 256, W = 256. Branch to W = 128 or 384, N = 5,000, or middle-noise probability 40% → 20% with or without importance correction. Use the same checkpoints for class probes and generated-neighbor tests. Keep the eight-class population and 20% between-class variance fixed. [Protocol](SIYI_JOINT_PROTOCOL.md). |
| 19 | Wider models memorize earlier at the same noise distribution | Show [width curves](../results/siyi_joint/width.png). At N = 256, widths 128, 256 and 384 reach 50% strong hits in 16k, 4.5k and 3k steps. Define the nearest/second-nearest distance ratio <1/3 and the three-checkpoint rule. |
| 20 | Class information can improve as memorization grows | Use [independent probes on the same models](../results/siyi_joint/replication.png). At W = 256, N = 256, strong hits rise from 12.01% to 99.41% over 2k–30k. Block 2 gains 1.22 points and the final representation loses 1.93. Contrast with N = 5,000. |
| 21 | What governs diffusion training dynamics? | Return to the cover question with three phrases. **Signal Availability** determines what survives. **Training Allocation** determines how often the model sees it. **Learning Efficiency** determines how much each update helps. Close with “The distribution of recoverable information shapes what a diffusion model can learn, while feature scale and optimization dynamics influence how quickly it is learned.” |

## Measurement details for the design slides

- **Slide 4.** Verify training and validation loss stability separately. For the time-to-threshold example, require at least three remaining observations and no later crossing above 0.10 through 10k. Show the median of three paired seeds. Mark unconfirmed events explicitly.
- **Slides 6 and 10.** Separate normalized denoising MSE from generated spectrum error. Compare the same ten log-noise centers across policies. Include a small label for the direct x₀ baseline and the separate ε, v and EDM comparisons. Keep the failed convergence checks in backup.
- **Slide 8.** Use length-64 periodic signals with frequencies 1–14 and 18–31. Within a network, pair the data, perturbations and initialization across power conditions. Report updates rather than compute cost.
- **Slide 14.** Separate the order experiment from the short transfer test. The latter starts from matched model and optimizer states within each branch comparison. It measures local responses only.
- **Slide 16.** Use 1,024 probe-fit, 512 selection and 1,024 held-out examples. Confirm the selected comparison with 4,096 new fit and 4,096 new test examples. Report gain in percentage points separately from absolute performance.
- **Slide 18.** At each checkpoint generate 2,048 samples with 30 Heun steps. Count nearest-to-second-nearest training distance ratios below 1/3 and check an equally sized independent reference set. Mark the first of three consecutive observations at or above the target rate. On the same models compare intermediate and final layer probes at 2k and 30k. Strong hits are a proxy for memorization.

## Four findings for the closing remarks

1. **SNR unifies data and noise effects.** Matching SNR nearly eliminated the final normalized error gap across data scales.
2. **Training allocation shapes learning order and speed.** Exposure ranked six policies by their average weak-feature error.
3. **Optimization dynamics extend beyond SNR.** Exposure counts underestimated the time gap, and changing task order changed the trajectory.
4. **Generalization and memorization evolve at different rates.** The model retained gains in intermediate class information even as it increasingly reproduced training examples.

## Backup slides and evidence

- **How reliable are the time estimates?** [Loss gate](SIYI_LOSS_PLAN.md), threshold sensitivity, censored runs, paired seeds and error definitions.
- **Which objective does sampling change?** [Direct x₀, EDM and importance weighting](SIYI_RECOVERY_RESULTS.md). Separate raw exposure from weighted objective mass.
- **What limits transfer across noise levels?** [Gradient distance and directional interventions](SIYI_CROSS_RESULTS.md).
- **Does less middle noise prevent memorization?** [Matched training and weighted counts](../results/siyi_synthesis/snr/memory.csv). The 50% event shifts from 4.5k to 6.5k. The difference narrows by 30k.
- **How far does the framework generalize?** [Higher-order structure, dimension, architecture and literature](SIYI_SYNTHESIS_RESULTS.md). Keep the conceptual integral here. Distinguish synthetic controls from image-model results.

Use a white background, one main chart per slide and a consistent color for each condition within a comparison. Redraw from local measurements with English labels. Cite the relevant paper on each evidence slide using the sources in Part VI.
