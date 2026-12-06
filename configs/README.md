# Experiment Configurations (`configs/`)

- `smoke_test.yaml` — Fast CPU/GPU end-to-end verification run (`M3`, 20 steps, inline FP32 Exp 2 probe, Heun ODE sampler).
- `pilot_exp1_gauss.yaml` — Rev. 3 Pilot baseline on `Gauss-Spec` (`seed: 0`, `N=5000`, `B=64`, 30k steps, 3 pre-registered interventions).
- `pilot_exp1_nongauss.yaml` — Covariance-matched `NonGauss-4thPair` Rev. 3 Pilot (`seed: 0`, paired with `pilot_exp1_gauss.yaml`).
