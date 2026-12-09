# Shift B handoff

Pilot execution is in progress. The predictor and phase cells will be frozen from the completed seed-0 audit. The test split remains sealed for Shift C.

## Scope and run matrix

| Module | Pilot | Confirmation |
| --- | --- | --- |
| Exp 2 | Identity and mixed, unit-`L²(q)` M1 bases on Gauss-Spec and NonGauss-4thPair | — |
| Exp 3 | 18 full runs across three distributions, including six EDM baselines, and 36 four-thousand-update forks | 60 interventions, 30 corresponding EDM baselines, 180 forks across seeds 101–105 |
| Exp 4 | 24 NonGauss-4thPair cells and six Gauss-Spec cells, with offline Heun and validation copy calibration | 12 frozen cells across five seeds |
| CIFAR-10 | EDM at `N=5,000` for M5a UNet and M5b DiT-S/4 | Tier B3+ across seeds 101–103 |

The runner preserves every named Tier B3+ condition in the master settings matrix. The three sizes `1,000/10,000/40,000` for both backbones yield six conditions per seed in Block 2. Together with Blocks 1 and 3, this makes 42 full runs and 18 forks. Both EDM baselines are regenerated for each synthetic distribution so the paired forks can restore the optimizer moments and training RNG at their exact starting update.

## Training and offline evaluation

Set `ROOT` to an output directory backed by the shared volume. CIFAR-10 accepts the directory containing the official `cifar-10-batches-py` training files. The AFS staging job extracts the training files after verifying the SHA-256 of the archive.

```bash
python scripts/smoke_test.py --device cuda:0
python scripts/run_shift_b.py exp2 --root "$ROOT"
python scripts/run_shift_b.py exp3 --root "$ROOT"
python scripts/run_shift_b.py exp4 --root "$ROOT" --offline
python scripts/run_shift_b.py cifar --root "$ROOT" --cifar-root "$DATA" --match m5a_n5000_edm --offline --compare-sde
python scripts/run_shift_b.py cifar --root "$ROOT" --cifar-root "$DATA" --match m5b_n5000_edm --offline --compare-sde
```

Use `--list` for the planned run names. Split GPU work by disjoint `--match` selections or by seed. Reruns restore the latest training state in the same output tree. The sampler comparison shares initial latents and uses 69 network evaluations for both Heun-35 and EDM SDE. The offline evaluator stores per-checkpoint KID, Coverage, equal-pool Train/Val Affinity and pixel and Inception copy statistics.

## Pilot audit and confirmation

```bash
python -m src.analysis.prospective_eval --root "$ROOT"
python -m src.analysis.prospective_eval --root "$ROOT" --freeze
python scripts/run_shift_b.py exp3 --root "$ROOT" --seeds 101 102 103 104 105
python scripts/run_shift_b.py exp4 --root "$ROOT" --seeds 101 102 103 104 105 --offline
python scripts/run_shift_b.py cifar --root "$ROOT" --cifar-root "$DATA" --seeds 101 102 103 --offline
```

The audit writes `pilot_forecasts.csv` and `pilot_phase.csv`. When all 24 primary phase cells are evaluated, it also writes `pilot_phase.png`. Use `--phase-file` to combine a phase summary from a separate host with the Exp 3 seed-0 audit. The freeze record contains the mean seed-0 RMSE by task and velocity variant, the chosen velocity, and the 12 phase cells. At the primary 2,000-update horizon, the rule gives equal weight to the mean RMSE of Tasks 1a and 1b across complete matching runs. The phase-cell rule prioritizes neighboring cells whose observed onset status changes between sample sizes or widths.

The predictor uses the canonical 500-update history at `τ ≥ 1,000`. The Exp 4 copy threshold uses half of `val_cal` and the one-sided Fisher exact test uses its independent second half. The pilot reports planted-copy recall and requires at least half of the possible nearest-neighbor identities among flagged samples to pass the collapse check. Exp 4 logs the onset of training-objective deterioration separately from the positive-inner-product cross-check.

## Storage and verification

- The working branch is `codex/shift-b` based on Shift A commit `db6aeb9`.
- The Windows pilot root is `data/shift-b`. The SenseCore pilot root is `/data/260010097/data8014-shift-b/artifacts` on the personal AFS mount used by ACP. Worker logs are in the sibling `logs` directory.
- Existing A tests and two new Shift B regression checks passed under PyTorch 2.8.0+cu128. The GPU architecture smoke exercised both 11.61M M5a and 25.04M M5b with BF16 training, FP32 probes and four radial DCT bands. A small M5a `val_cal` run exercised the Inception metrics, copy detection and the paired ODE/SDE samplers.
- The original synthetic split manifest SHA-256 remains `70c126aea381b0ddf05c09799a4e6375dcffcd6cf90dee851f311824f427b5e4`. The local Gauss-Spec seed-0 train and validation split checksums match A's manifest.

## Run status on Dec. 9

| Work | Location and status |
| --- | --- |
| Synthetic Exp 2 and Exp 3 | Windows pilot jobs under `data/shift-b` |
| Synthetic Exp 4 | SenseCore ACP `pt-hfj1gbm9` on one RTX 5090. The resumed job reused the first completed training checkpoint and produced validation summaries. |
| Image assets | SenseCore ACP CPU staging `pt-mru5mep0`. A's server path `/lyd/code/data8014/shared_diffdyn` is unavailable in the current ACP mount. A CPU validation job `pt-ktan3qgl` successfully mounted `afs-share-01g-02` at `/mnt/team-cache` alongside the experiment volume at `/data`. Reuse the teammate cache by pointing the run at the transferred directory after checking its training-batch hashes. The staging job verifies the archive against the official CIFAR-10 content before extraction. |
| CIFAR-10 full-length Pilot | The local GPU smoke passed for both architectures. Start the cloud runs after the training batches are verified on AFS. |

## AI tool disclosure

Codex (GPT-6.2) implemented the Shift B training, fork, offline validation and prospective-audit paths, ran regression and GPU checks, and prepared the SenseCore jobs. The project team will validate completed results and the Pilot Freeze before drawing conclusions.
