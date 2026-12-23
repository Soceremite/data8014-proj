# Direct x₀ loss curves at 100-step intervals

Run from the repository root with PYTHONPATH=. and the project Python environment.
For each seed in 401, 402 and 403, execute run.py SEED I D512 S A0 AN Half Scale2 N1 N20, then execute plot.py once. No checkpoint is read. Where original evaluations exist, run.py compares all overlapping validation observations against them. Historical checkpoints do not supply the intermediate points.

All models are 4-layer residual MLPs with hidden width 256. Adam uses a learning rate of 0.001 and batches of 64. Validation uses 1,024 held-out inputs, fixed Gaussian perturbations and 10 equally weighted log-noise bins. Training loss is averaged over non-overlapping blocks of 100 updates. Step zero has no training loss.

- I and D512 compare isotropic Gaussian data at dimensions 64 and 512. The latter has an input larger than the hidden width. Parameter count also changes.
- I and S compare spectral exponents 0 and 2 with mean eigenvalue one.
- Half and Scale2 multiply x by 0.5 and 2, giving mean variances 0.25 and 4 at fixed absolute noise levels.
- A0 and AN compare Gaussian and bimodal data with identical population covariance.
- N1 and N20 compare 1,000 and 20,000 training examples at equal update counts, hence different numbers of passes.

Each arm uses 5,000 training samples, dimension 64, Gaussian data and spectral exponent 1.5 unless otherwise specified above. All runs start from initialization. Check training and validation stability over the final 30% with scripts/siyi_loss.py. Each of three window means must differ by less than 1% from the earlier means and the fitted absolute trend must be below 1% for both losses. Check every 10k and require at least 20k steps.

For each certified seed, average the validation observations in the last 20% of the run to estimate its own plateau. Compute the first step when the trailing ten-observation mean stays below 101% of this value through the end, requiring at least 2,000 subsequent updates. t05 and t2 change the tolerance to 0.5% and 2%. This retrospective time is sensitive to the threshold and horizon. It measures approach to the observed plateau, without asserting optimality or equal model quality. Plot medians across seeds after per-seed transformations. Aggregate crossing times separately. Compare the raw loss and relative curves together.
