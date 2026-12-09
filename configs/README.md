# Experiment Configurations (`configs/`, Rev. 4 Master Settings)

All Pilot Exp 1 configs share the locked Rev. 4 dual-resolution early logging grid (`0..200 @ 10`, `250..2000 @ 50`, `2500..30000 @ 500`, `is_canonical_grid=1` on multiples of `500`), 17 inline FP32 Exp 2 probe checkpoints, and `seed: 0` (strictly disjoint from Confirmation seeds `101–105`).

- `smoke_test.yaml` — Fast CPU/GPU end-to-end verification run (`M3`, 20 steps, inline FP32 Exp 2 probe, Heun ODE sampler).
- **Axis 1A (Exact Fixed-Feature ODE Theory — `Full-GD lr=0.25`)**:
  - `pilot_exp1_{gauss,nongauss,gmm}_{m1_gd,m2a_gd}.yaml` and `pilot_exp1_lowrank_r8_m1_gd.yaml` (7 runs) — matched directly to 400k-moment exact 1/(2d) ODE/GD trajectories on the identical dual-resolution grid.
- **Axis 1B (Unconfounded Matched-Optimizer Representation Ladder — identical `Adam lr=1e-3, B=64`)**:
  - Primary covariance-matched pair (`Gauss-Spec` $\alpha=1.5$ vs. `NonGauss-4thPair` $\mu_0=0.9$): `pilot_exp1_{gauss,nongauss}.yaml` (`M3`) + `pilot_exp1_{gauss,nongauss}_{m1_adam,m2a_adam,m2b_adam,m4_edm}.yaml` (10 runs across `M1, M2a, M2b, M3, M4`).
  - Secondary structural controls: `pilot_exp1_gauss_a05_m3_edm.yaml`, `pilot_exp1_lowrank_{r8,r16}_m3_edm.yaml`, and `pilot_exp1_gmm_{m1_adam,m2a_adam,m3_edm,m4_edm}.yaml` (7 runs).
- **Axis 1C (Optimizer Geometry Bridge — `SGD lr=0.05, B=64`)**:
  - `pilot_exp1_{gauss,nongauss}_m3_sgd.yaml` (2 runs) — paired directly against `M3 Adam` to isolate Condition `C3` (EDM × LayerNorm spectral inversion and SGD vs. frozen-preconditioner Adam probe alignment).
