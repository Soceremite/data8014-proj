# Feature learning with 25,000 training examples

This rerun covers the six plots on slide 8 and the project side of the HW2 learning-rate diagnostic. HW2 and the historical results elsewhere in the deck retain their original sample sizes. The earlier hand-routed Fourier experiments are archived in excluded_branches and are excluded from all findings here.

## Design and acceptance

21 independent fresh runs, comprising seven conditions and three paired seeds (401–403). No checkpoint was used for training. Direct x₀, 64-dimensional Gaussian data, batch 64, Adam at 0.001 except the 0.0001 control, noise standard deviations from 0.01 to 80. Each run draws batches from 25,000 training examples. Data and initialization hashes are in the start files. Schedule and architecture comparisons hold the steep spectrum (α = 1.5) fixed. The MLPs share all initial weights. The plain model removes only four residual additions. The CNN uses a length-nine circular kernel, 16 channels, noise conditioning and a pointwise output. No training model sees the eigenbasis. The CNN has 1,297 parameters compared with 381,248 in each MLP, so differences also reflect capacity.

All 21 checks passed at 10,000–50,000 steps. checks.csv records the maximum of the last three window drifts and absolute fitted trend on training and validation loss, all below 1%. Training losses use the training schedule. Validation uses the same 10 log-noise bins across models on independent held-out samples. The loss level need not match between these measures. Stop times depend on the run. Compare early dynamics at matched steps and endpoint quality separately.

## Findings

The six slide charts use a 30-step Heun sampler, 2,048 generated examples every 10 updates, shared initial noise per seed and the ratio of generated to true variance on fixed true directions. Group means are taken after direction-wise division, then the median over seeds. The five-point mean uses symmetric shrinking windows at endpoints. CSV files include unsmoothed values. The first column tracks directions 12, 16 and 24. The other columns use the largest four and smallest 32 eigenvalues.

At 2,000 steps the high/low group ratios were 1.052/0.321 for exponential, 0.600/0.035 for linear and 1.427/0.048 for cosine. The schedule comparison changes the training distribution of σ, with the sampler fixed. Cosine here interpolates VE noise amplitude.

At 10,000 steps the corresponding ratios were 1.092/0.695 for the residual MLP, 1.175/0.020 for the plain MLP and 0.155/12.206 for the CNN. The CNN produced nearly equal raw variances across the two groups despite widely different true values. At 2,000 steps the median raw group variances were 1.068 and 1.000, compared with targets 11.313 and 0.086. A short passage through one followed by a large overshoot is inadequate evidence of low-variance-first recovery. Random rotation provides no guaranteed local ordering. This result is specific to the tested CNN and data. No robust reversal appeared.

Over steps 3,000–4,000, measure mean absolute change per 10 steps on the unsmoothed median curve across 64 directions. At LR 0.001 this was 0.1392 for 5,000 examples and 0.1589 for 25,000. At LR 0.0001 it was 0.0394 for both sizes after rounding. Increasing N did not reduce the observed fluctuations. The 25,000-example all-direction mean absolute error at LR 0.0001 was 0.590 versus 0.346 at LR 0.001. Lower fluctuation does not imply faster recovery. Three seeds do not establish a population effect.

## Files

train.py runs one arm and seed. measure.py constructs chart data. checks.py verifies loss histories. final_eval.py performs inference only at the saved stopping points. network.py and diagnostic.py plot the unsmoothed traces. slides.py generates the slide builder and checkall.mjs checks the exported chart values. The initial 5,000-example records remain in the parent directory.
