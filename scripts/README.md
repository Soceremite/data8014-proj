# Scripts (`scripts/`)

Canonical CLI entry points for the DATA 8014 diffusion training-dynamics project (cross-platform Python first, with thin LF-enforced shell wrappers for Linux GPU servers):

- [`check_env_5090.py`](check_env_5090.py) — Day 1 dual NVIDIA RTX 5090 (`sm_120` Blackwell / CUDA 12.8), BF16/FP16 fallback, `torch.compile`, multi-mount disk quota, and full empirical throughput profiler (`--benchmark`, `--gen-bs`, `--dual-gpu`) covering `M3` (64D), `M5a` (Compact UNet), `M5b` (ViT-lite), FP32 inline Exp 2 probes with 10-JVP, InceptionV3 KID, and $d_1/d_2$ NN search.
- [`smoke_test.py`](smoke_test.py) — Canonical cross-platform end-to-end smoke test (7/7 pytest + `M3` CLI & `--resume` + `M1` Full-GD + `M4` 3-tower decoupled + Heun ODE/SDE) + thin LF-enforced [`smoke_test.sh`](smoke_test.sh) wrapper.
- [`run_exp.py`](run_exp.py) — Single canonical YAML-driven experiment runner (`python scripts/run_exp.py --config configs/<exp>.yaml`), running training + inline FP32 Exp 2 probes and saving raw model-only checkpoints.
- [`eval_offline.py`](eval_offline.py) — Decoupled offline checkpoint evaluator (`python scripts/eval_offline.py --run-dir <path>`) for deterministic Heun-30 ODE generation, standardized excess kurtosis RMSE, covariance relative Frobenius error, multi-scale unbiased RBF-MMD (`bw^2 in {4,16,64,128,512}`), and discrete bin-center orthogonal nonlinear residual (enforces `test`-split lock guard unless `--allow-test-unlock` is passed on Day 7+).
- [`run_shift_a_suite.py`](run_shift_a_suite.py) — Shift A Exp 1 Pilot (18 runs), 400k-sample exact ODE/GD baseline, Exp 2 probe audit, diagnostic PDF plotting, and 5-seed (`101–105`) Exp 1 Confirmation dual-GPU orchestrator.
