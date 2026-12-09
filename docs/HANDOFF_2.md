# Shift B handoff

The seed-0 Pilot Freeze selects JVP and 12 phase cells for confirmation. The test split remains sealed for Shift C.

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
python scripts/run_shift_b.py exp4-slice --root "$ROOT" --offline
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

The audit writes `pilot_forecasts.csv` and `pilot_phase.csv`. When all 24 primary phase cells are evaluated, it also writes `pilot_phase.png`. Use `--phase-file` to import the phase grid or `--forecast-file` to import paired Exp 3 seed-0 scores from a separate GPU host. Freeze validates the identities of all 54 source runs and all 30 phase cells before selecting a predictor. The freeze record contains the mean seed-0 RMSE by task and velocity variant, the chosen velocity, and the 12 phase cells. At the primary 2,000-update horizon, the rule gives equal weight to the mean RMSE of Tasks 1a and 1b across complete matching runs. The phase-cell rule prioritizes neighboring cells whose observed onset status changes between sample sizes or widths.

The predictor uses the canonical 500-update history at `τ ≥ 1,000`. The Exp 4 copy threshold uses half of `val_cal` and the one-sided Fisher exact test uses its independent second half. The pilot reports planted-copy recall and requires at least half of the possible nearest-neighbor identities among flagged samples to pass the collapse check. Exp 4 logs the onset of training-objective deterioration separately from the positive-inner-product cross-check.

## Storage and verification

- The working branch is `codex/shift-b` based on Shift A commit `db6aeb9`.
- The Windows pilot root is `data/shift-b`. The SenseCore pilot root is `/data/260010097/data8014-shift-b/artifacts` on the personal AFS mount used by ACP. Worker logs are in the sibling `logs` directory.
- Existing A tests and two new Shift B regression checks passed under PyTorch 2.8.0+cu128. The GPU architecture smoke exercised both 11.61M M5a and 25.04M M5b with BF16 training, FP32 probes and four radial DCT bands. A small M5a `val_cal` run exercised the Inception metrics, copy detection and the paired ODE/SDE samplers.
- The original synthetic split manifest SHA-256 remains `70c126aea381b0ddf05c09799a4e6375dcffcd6cf90dee851f311824f427b5e4`. The local Gauss-Spec seed-0 train and validation split checksums match A's manifest.

## Run status on Dec. 9

| Work | Location and status |
| --- | --- |
| Synthetic Exp 2 and Exp 3 | All 4 Exp 2 and 54 Exp 3 pilot runs completed. Matched intervention contrasts and forecast scores are in `data/shift-b/exp3_interventions.csv` and `data/shift-b/pilot_forecasts.csv`. |
| Synthetic Exp 4 | All 30 phase-grid cells and three pilot interventions completed validation. ACP jobs `pt-hfj1gbm9` and `pt-afus8f33` completed the main grid. The local outputs are `pilot_phase_remote.csv`, `pilot_phase.png`, and `exp4_intervention_slice.csv` under `data/shift-b`. |
| Image assets | Team handoff mounted from `afs-share-01g-02` at `/mnt/team-cache/202612/260010204/data8014-proj`. CPU validation `pt-zgu3kduh` verified the archive and torch-fidelity weight SHA-256 values and byte-matched all five training batches against the initial staging copy. |
| CIFAR-10 full-length Pilot | Both M5a and M5b completed 50,000 updates. M5a offline evaluation completed under `pt-1mcyf9ln`. M5b offline evaluation continues under `pt-rwf18tm1`. The three M5a and three M5b pilot forks completed under `pt-qsmqomwa` and `pt-85evoq3m` using the team cache. |

## Frozen confirmation

ACP job `pt-18ws0sqd` generated the freeze record. Both hosts selected the same JVP velocity and phase cells. See [the freeze decision](DECISION_LOG.md#shift-b-pilot-freeze-on-dec-9) for the four paired mean errors and the lock digest.

| Confirmation cohort | ACP job | Planned runs |
| --- | --- | --- |
| Synthetic Exp 3 | `pt-1kgumjaq` | 90 full runs and 180 forks |
| Synthetic Exp 4 | `pt-ggxp86y7` | 60 phase cells and offline validation |
| CIFAR-10 M5a | `pt-a4sbqnf6` | 24 full runs and 9 forks |
| CIFAR-10 M5b | Waiting for a reserved GPU slot | 18 full runs and 9 forks |

The first three cohorts were verified at positive updates on seed 101. All confirmation runs use the authoritative lock in the ACP artifact root. The CIFAR-10 workers read the verified team cache.

## Team cache in an ACP worker

Mount `afs-share-01g-02` at `/mnt/team-cache` alongside the artifact volume at `/data`. Use the transferred data in subsequent CIFAR-10 jobs.

```bash
TEAM=/mnt/team-cache/202612/260010204/data8014-proj
DATA="$TEAM/data/cifar10"
export TORCH_HOME="$TEAM/torch_cache"
INCEPTION="$TORCH_HOME/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth"
```

Pass `--cifar-root "$DATA" --inception-weights "$INCEPTION"` to the runner. The team handoff also contains A's `results/pilot_exp1` and `results/confirm_exp1` archives. Exact intervention forks use the B checkpoints with saved optimizer moments and RNG state.

## Exp 2 seed-0 validation

The Exp 2 trajectory audit covers all 26 A pilot runs using the archived probe summaries in the repository. The per-run and per-checkpoint CSVs are in `data/shift-b/exp2/audit`. A separate read-only spot check of the team AFS archive completed under ACP job `pt-gz8frfuo`.

The median of the per-run mean empirical/JVP influence correlation was 0.962 for SGD (2 runs), 0.768 for Adam (17 runs), and 0.473 for full GD (7 runs) at updates ≥ 1,000. For Adam, the median of the mean cosine between frozen-preconditioner and live Adam updates was 0.072. The median sign agreement of their training-weighted validation-loss diagnostics was 0.80.

In both distributions, the fixed-span shear changed the tail band's 50% acquisition time from 70 to 60 updates. The results are paired seed-0 measurements at 30,000 updates.

| Distribution | Basis | Val. excess risk | Band 33–64 τ₅₀ |
| --- | --- | --- | --- |
| Gauss-Spec | Identity | 0.000451 | 70 |
| Gauss-Spec | Shear | 0.000517 | 60 |
| NonGauss-4thPair | Identity | 0.012808 | 70 |
| NonGauss-4thPair | Shear | 0.012883 | 60 |

## AI tool disclosure

Codex (GPT-6.2) implemented the Shift B training, fork, offline validation and prospective-audit paths, ran regression and GPU checks, and prepared the SenseCore jobs. The project team will validate completed results and the Pilot Freeze before drawing conclusions.
