# What Governs the Training Dynamics of Diffusion Models?

[11-slide presentation](../results/siyi_presentation/Training_Dynamics_of_Diffusion_Models.pptx) · [Part VI](SIYI_SYNTHESIS_RESULTS.md) · [Previous 21-slide outline](../results/siyi_presentation/source/outline_21.md)

> The distribution of recoverable information shapes what a diffusion model can learn, while feature scale and optimization dynamics influence how quickly it is learned.

## 01 · Cover

- In one of our experiments, strong features reached a fixed accuracy threshold after 50 updates, while weak features took 3,300. We ask what explains that difference and how the same factors affect representations and memorization.
- Our experiments use controlled synthetic data to test which explanations survive changes in the data, noise distribution and network.

## 02 · Contents

- We will define five aspects of training dynamics and show how we tested each one. The results address two questions. Which signals survive the noise, and what determines how quickly the network learns them?

## 03 · Training dynamics and five dimensions

- Training dynamics describe how a model changes as its parameters receive updates. We examine five observable aspects, from optimization to the information inside the network and its tendency to reproduce training examples.
- The three mechanisms introduced later explain connections among these observations. Direct prediction of the clean sample is our default objective.

## 04 · Data, training recipe and architecture

- Our baseline predicts the clean sample directly. We use Adam at 0.001, batches of 64 and three paired seeds. Most experiments use a four-block residual MLP of width 256 and 5,000 samples.
- We vary one factor at a time where possible. The non-Gaussian supplement uses width 64. The MLP and CNN differ in parameter count, so we also permute spatial positions within the same CNN to test locality.

## 05 · Convergence, spectral bias and cross-noise transfer

- To separate scale and noise, we scale the data alone or scale the noise by the same factor. To separate frequency and power, we reverse the low and high bands while preserving total power.
- The threshold time is the first recorded step after which relative posterior error stays at or below 0.10 through 10k for at least three observations. Separately, we require both training and validation loss drift and fitted changes below 1% in the final windows.
- For the order test, we favor one noise half on 85% of draws, reverse after 400 steps, then share the same stream after step 800. Short 20-step interventions from a common checkpoint measure transfer to ten bins.

## 06 · Representation and memorization probes

- We use eight-class Gaussian mixtures with 20%, 50% or 80% between-class variance. Labels enter only the probes. We compare each layer with the noisy input and confirm the main comparison using 4,096 new training and 4,096 new test examples for the probe.
- For the joint study we fix the class fraction at 20%. We draw 2,048 samples with 30 Heun steps per checkpoint. The first of three consecutive measurements above a given hit rate defines the onset. A separate reference set checks false positives. Strong hits indicate proximity, not exact copying.

## 07 · Exposure across six sampling policies

- For a Gaussian feature, SNR of at least one means that the Bayes estimator can explain at least half its variance. We replay 640,000 draws for each policy and seed.
- Within each seed, exposure ranks the six policies perfectly by weak-feature error averaged over log steps from 100 to 10,000. The final ranking differs slightly.
- The strong and weak groups have exposures of 62.97% and 37.35%. A fixed count of informative examples predicts a time ratio of 1.69. The observed ratio is 66. A ranking across policies does not give a clock for individual features.

## 08 · Power reversal and training order

- With equal power the MLP takes 150 steps in both bands. The CNN also reverses its order, from 100 and 200 steps to 200 and 75.
- At step 800 the two curricula have seen identical training triples. Generated spectrum errors are 0.814 and 2.259. The weak-feature difference shrinks after further training.
- After 20 updates on bin 9, posterior error in bin 2 rises by 0.121. The reverse direction increases bin 9 error by 0.015. These local responses depend on the target and the training history.

## 09 · Width, probe accuracy and memorization

- At 10k, the 20% between-class condition gives an 8.46 percentage point gain over noisy input at bin 6. Independent probes confirm a 7.09-point gain. This measures improvement over the input, not peak absolute accuracy.
- In the joint experiment the three widths reach the 50% strong-hit threshold after 16,000, 4,500 and 3,000 steps. At width 256 and N = 256, hits rise from 12.01% to 99.41% between 2k and 30k. With N = 5,000 we see no strong hits during that window.
- The layer changes are medians of paired differences. These observations do not establish a causal link between class learning and memorization.

## 10 · Recoverable information across distributions

- The common measure is the fraction of training examples for which Bayes denoising explains at least half the directional variance. For Gaussian data that means SNR of at least one. The width-64 supplement compares the same principal coordinates across three mixture strengths.
- The Gaussian and strong mixture arms have similar exposure. From the weak to strong mixture, the additional normalized nonlinear gain rises about 60-fold on the leading coordinate. A single threshold misses this difference.
- In the separate width-256 experiment, scaling data and noise together shrank the 10k normalized MSE spread by 99.2%. Most of the fixed-noise difference comes from the Bayes error floor. This is a statement about prediction difficulty.

## 11 · Feature scale and learning efficiency

- The eigenvalue sets both relative signal strength and the absolute scale of squared error. Under fixed log-uniform sampling these roles are coupled. The experiments cannot assign separate causal percentages to them.
- The same number of noise draws can lead to different trajectories. A wider model can memorize sooner, even while its intermediate classifier continues to improve. These results describe controlled synthetic distributions.
- The distribution of recoverable information shapes what a diffusion model can learn, while feature scale and optimization dynamics influence how quickly it is learned.
