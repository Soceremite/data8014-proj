# Scripts (`scripts/`)

Canonical CLI entry points for the DATA 8014 diffusion training-dynamics project (cross-platform Python first, with thin LF-enforced shell wrappers for Linux GPU servers):

- [`check_env_5090.py`](check_env_5090.py) — Day 1 dual NVIDIA RTX 5090 (`sm_120` Blackwell / CUDA 12.8), BF16/FP16 fallback, `torch.compile`, multi-mount disk quota, and full empirical throughput profiler (`--benchmark`, `--gen-bs`, `--dual-gpu`) covering `M3` (64D), `M5a` (Compact UNet), `M5b` (ViT-lite), FP32 inline Exp 2 probes with 10-JVP, InceptionV3 KID, and $d_1/d_2$ NN search.
- *(Day 1+)* `smoke_test.py` (canonical cross-platform end-to-end smoke test) + thin LF-enforced `smoke_test.sh` wrapper (`python scripts/smoke_test.py`).
- *(Day 1+)* `run_exp.py` — Single canonical YAML-driven experiment runner (`python scripts/run_exp.py --config configs/<exp>.yaml`), running training + inline FP32 Exp 2 probes and saving raw checkpoints.
- *(Day 2+)* `eval_offline.py` — Decoupled offline checkpoint evaluator (`python scripts/eval_offline.py --run-dir <path>`) for Heun ODE generation, multi-scale RBF-MMD / KID / Coverage / Affinity, and $d_1/d_2$ copy detection so long training runs are never crash-coupled to sampling/eval code.
