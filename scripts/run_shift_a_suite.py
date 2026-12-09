"""Shift A (Member A) Exp 1 Pilot, Exact ODE Baseline, Offline Heun Eval, Exp 2 Audit & Multi-Seed Runner.

Generates canonical YAML configs under `configs/`, produces `results/split_manifest.json`
with deterministic SHA-256 split checksums (keeping `test` strictly locked / un-evaluated),
executes dual-GPU job-level parallel runs across `cuda:0` and `cuda:1`, runs exact ODE/GD
trajectory matching (`M1`/`M2a`), offline Heun ODE kurtosis/covariance/MMD evaluation,
inline FP32 Exp 2 probe audits, and Shift A diagnostic figures.

Usage:
    # 1. Generate Exp 1 Pilot configs & split manifest
    python scripts/run_shift_a_suite.py --stage prepare

    # 2. Run full Exp 1 Pilot suite (seed=0) across 2 GPUs + ODE + offline eval + audit + figs
    python scripts/run_shift_a_suite.py --stage pilot --gpus 0,1

    # 3. Run Exp 1 multi-seed Confirmation synthetic jobs (seeds 101-105, test strictly locked!)
    python scripts/run_shift_a_suite.py --stage confirm_exp1 --gpus 0,1
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.exp1_analysis import audit_exp2_probes, compute_exact_ode_baseline
from src.data.synthetic import (
    build_synthetic_splits,
    compute_split_checksums,
    make_synthetic_distribution,
    partition_pool_indices,
)

LOCKED_PROBE_STEPS: list[int] = [
    0, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 15000, 18000, 21000, 24000, 27000, 30000
]

LOCKED_EARLY_LOG_PHASES: list[list[int]] = [[200, 10], [2000, 50]]

DEFAULT_PREREG_INTERVENTIONS: list[dict[str, Any]] = [
    {"name": "min_snr_5", "q_type": "log_uniform", "w_type": "min_snr_5", "qw_target_q": None},
    {"name": "q_low_edm", "q_type": "q_low", "w_type": "edm", "qw_target_q": None},
    {"name": "qw_control_edm", "q_type": "q_low", "w_type": "edm", "qw_target_q": "log_uniform"},
]


def _make_exp1_cfg(
    name: str,
    results_dir: str,
    dist: str,
    model_cfg: dict[str, Any],
    optim_cfg: dict[str, Any],
    seed: int = 0,
    data_extra: dict[str, Any] | None = None,
    probe_enabled: bool = True,
) -> dict[str, Any]:
    data_block: dict[str, Any] = {
        "domain": "synthetic",
        "dist": dist,
        "dim": 64,
        "dist_seed": 0,
        "n_train": 5000,
        "n_val_probe": 2000,
        "n_val_target": 2000,
        "n_val_cal": 20000,
        "n_test": 10000,
        "max_train_pool": 5000,
    }
    if data_extra:
        data_block.update(data_extra)

    return {
        "experiment": {"name": name, "seed": int(seed), "results_dir": results_dir},
        "data": data_block,
        "noise": {
            "sigma_min": 0.01,
            "sigma_max": 80.0,
            "sigma_data": 1.0,
            "num_bins": 10,
            "q_type": "log_uniform",
            "w_type": "edm",
            "qw_target_q": None,
        },
        "model": copy.deepcopy(model_cfg),
        "optim": copy.deepcopy(optim_cfg),
        "logging": {
            "log_every": 500,
            "early_log_phases": copy.deepcopy(LOCKED_EARLY_LOG_PHASES),
            "probe_steps": list(LOCKED_PROBE_STEPS),
            "save_checkpoints": True,
            "save_resume_state": True,
        },
        "probe": {
            "enabled": bool(probe_enabled),
            "probe_batch_size": 512,
            "probe_micro_bs": None,
            "eval_batch_size": 256,
            "preregistered_interventions": copy.deepcopy(DEFAULT_PREREG_INTERVENTIONS),
        },
        "eval": {
            "eval_batch_size": 1024,
            "acquisition_thresholds": [0.5, 0.2],
            "acquisition_consecutive": 3,
            "run_nonlinear_residual": True,
            "sample_after_train": False,
            "sample_n": 5000,
            "sample_steps": 30,
            "sample_batch_size": 2048,
        },
    }


def build_pilot_exp1_specs() -> list[tuple[Path, dict[str, Any] | None]]:
    """Return list of (config_path, cfg_dict_or_None_if_existing) for Shift A Exp 1 Pilot."""
    cfg_dir = REPO_ROOT / "configs"
    m1_model = {"id": "m1", "dim": 64, "n_basis": 10, "width_scale": 1.0, "init_std": 0.0, "sigma_data": 1.0}
    m2a_model = {"id": "m2a", "dim": 64, "rank": 8, "n_basis": 10, "width_scale": 1.0, "init_std": 0.0, "sigma_data": 1.0}
    m2b_model = {"id": "m2b", "dim": 64, "width": 256, "n_hidden_layers": 3, "time_dim": 64, "trunk_seed": 42, "init_std": 0.0, "sigma_data": 1.0}
    m3_model = {"id": "m3", "dim": 64, "width": 256, "depth": 4, "time_dim": 64, "sigma_data": 1.0}
    m4_model = {"id": "m4", "dim": 64, "width": 256, "depth": 4, "time_dim": 64, "sigma_data": 1.0}

    # Rev. 4 Unconfounded Exp 1 Axes (EXPERIMENTAL_SPEC.md §6.1 & §6.3):
    # - Axis 1A (Exact Theory): Full-GD lr=0.25 (H_D max_eig <= 1.22 => lr*lam_max <= 0.31)
    # - Axis 1B (Matched-Optimizer Representation Ladder): Identical Adam lr=1e-3, B=64 across M1..M4
    # - Axis 1C (Optimizer Bridge): SGD (momentum=0) lr=0.05, B=64 on M3
    gd_opt = {"type": "full_gd", "lr": 0.25, "weight_decay": 0.0, "batch_size": 64, "total_steps": 30000, "mixed_precision": "none"}
    adam_matched_opt = {"type": "adam", "lr": 1.0e-3, "betas": [0.9, 0.999], "eps": 1.0e-8, "weight_decay": 0.0, "batch_size": 64, "total_steps": 30000, "mixed_precision": "none"}
    sgd_bridge_opt = {"type": "sgd", "lr": 0.05, "momentum": 0.0, "weight_decay": 0.0, "batch_size": 64, "total_steps": 30000, "mixed_precision": "none"}

    specs: list[tuple[Path, dict[str, Any] | None]] = [
        # Existing canonical Pilot baselines (Axis 1B M3 Adam lr=1e-3; already have early_log_phases)
        (cfg_dir / "pilot_exp1_gauss.yaml", None),
        (cfg_dir / "pilot_exp1_nongauss.yaml", None),
        # --- Primary Pair: Gauss-Spec (alpha=1.5) ---
        # Axis 1A (Exact ODE Theory: Full-GD)
        (cfg_dir / "pilot_exp1_gauss_m1_gd.yaml", _make_exp1_cfg("pilot_exp1_gauss_m1_gd", "results/pilot_exp1_gauss_m1_gd", "Gauss-Spec", m1_model, gd_opt, data_extra={"alpha": 1.5})),
        (cfg_dir / "pilot_exp1_gauss_m2a_gd.yaml", _make_exp1_cfg("pilot_exp1_gauss_m2a_gd", "results/pilot_exp1_gauss_m2a_gd", "Gauss-Spec", m2a_model, gd_opt, data_extra={"alpha": 1.5})),
        # Axis 1B (Matched-Optimizer Representation Ladder: Adam lr=1e-3, B=64 across M1/M2a/M2b/M3/M4)
        (cfg_dir / "pilot_exp1_gauss_m1_adam.yaml", _make_exp1_cfg("pilot_exp1_gauss_m1_adam", "results/pilot_exp1_gauss_m1_adam", "Gauss-Spec", m1_model, adam_matched_opt, data_extra={"alpha": 1.5})),
        (cfg_dir / "pilot_exp1_gauss_m2a_adam.yaml", _make_exp1_cfg("pilot_exp1_gauss_m2a_adam", "results/pilot_exp1_gauss_m2a_adam", "Gauss-Spec", m2a_model, adam_matched_opt, data_extra={"alpha": 1.5})),
        (cfg_dir / "pilot_exp1_gauss_m2b_adam.yaml", _make_exp1_cfg("pilot_exp1_gauss_m2b_adam", "results/pilot_exp1_gauss_m2b_adam", "Gauss-Spec", m2b_model, adam_matched_opt, data_extra={"alpha": 1.5})),
        (cfg_dir / "pilot_exp1_gauss_m4_edm.yaml", _make_exp1_cfg("pilot_exp1_gauss_m4_edm", "results/pilot_exp1_gauss_m4_edm", "Gauss-Spec", m4_model, adam_matched_opt, data_extra={"alpha": 1.5})),
        # Axis 1C (Optimizer Bridge: M3 SGD lr=0.05)
        (cfg_dir / "pilot_exp1_gauss_m3_sgd.yaml", _make_exp1_cfg("pilot_exp1_gauss_m3_sgd", "results/pilot_exp1_gauss_m3_sgd", "Gauss-Spec", m3_model, sgd_bridge_opt, data_extra={"alpha": 1.5})),
        # --- Primary Pair: NonGauss-4thPair (alpha=1.5, mu0=0.9) ---
        # Axis 1A (Exact ODE Theory: Full-GD)
        (cfg_dir / "pilot_exp1_nongauss_m1_gd.yaml", _make_exp1_cfg("pilot_exp1_nongauss_m1_gd", "results/pilot_exp1_nongauss_m1_gd", "NonGauss-4thPair", m1_model, gd_opt, data_extra={"alpha": 1.5, "mu0": 0.9})),
        (cfg_dir / "pilot_exp1_nongauss_m2a_gd.yaml", _make_exp1_cfg("pilot_exp1_nongauss_m2a_gd", "results/pilot_exp1_nongauss_m2a_gd", "NonGauss-4thPair", m2a_model, gd_opt, data_extra={"alpha": 1.5, "mu0": 0.9})),
        # Axis 1B (Matched-Optimizer Representation Ladder: Adam lr=1e-3, B=64 across M1/M2a/M2b/M3/M4)
        (cfg_dir / "pilot_exp1_nongauss_m1_adam.yaml", _make_exp1_cfg("pilot_exp1_nongauss_m1_adam", "results/pilot_exp1_nongauss_m1_adam", "NonGauss-4thPair", m1_model, adam_matched_opt, data_extra={"alpha": 1.5, "mu0": 0.9})),
        (cfg_dir / "pilot_exp1_nongauss_m2a_adam.yaml", _make_exp1_cfg("pilot_exp1_nongauss_m2a_adam", "results/pilot_exp1_nongauss_m2a_adam", "NonGauss-4thPair", m2a_model, adam_matched_opt, data_extra={"alpha": 1.5, "mu0": 0.9})),
        (cfg_dir / "pilot_exp1_nongauss_m2b_adam.yaml", _make_exp1_cfg("pilot_exp1_nongauss_m2b_adam", "results/pilot_exp1_nongauss_m2b_adam", "NonGauss-4thPair", m2b_model, adam_matched_opt, data_extra={"alpha": 1.5, "mu0": 0.9})),
        (cfg_dir / "pilot_exp1_nongauss_m4_edm.yaml", _make_exp1_cfg("pilot_exp1_nongauss_m4_edm", "results/pilot_exp1_nongauss_m4_edm", "NonGauss-4thPair", m4_model, adam_matched_opt, data_extra={"alpha": 1.5, "mu0": 0.9})),
        # Axis 1C (Optimizer Bridge: M3 SGD lr=0.05)
        (cfg_dir / "pilot_exp1_nongauss_m3_sgd.yaml", _make_exp1_cfg("pilot_exp1_nongauss_m3_sgd", "results/pilot_exp1_nongauss_m3_sgd", "NonGauss-4thPair", m3_model, sgd_bridge_opt, data_extra={"alpha": 1.5, "mu0": 0.9})),
        # --- Secondary Structural Controls ---
        # Flatter spectrum Gauss-Spec (alpha=0.5)
        (cfg_dir / "pilot_exp1_gauss_a05_m3_edm.yaml", _make_exp1_cfg("pilot_exp1_gauss_a05_m3_edm", "results/pilot_exp1_gauss_a05_m3_edm", "Gauss-Spec", m3_model, adam_matched_opt, data_extra={"alpha": 0.5})),
        # Gauss-LowRank (rank=8 and rank=16)
        (cfg_dir / "pilot_exp1_lowrank_r8_m1_gd.yaml", _make_exp1_cfg("pilot_exp1_lowrank_r8_m1_gd", "results/pilot_exp1_lowrank_r8_m1_gd", "Gauss-LowRank", m1_model, gd_opt, data_extra={"rank": 8, "signal_frac": 0.95})),
        (cfg_dir / "pilot_exp1_lowrank_r8_m3_edm.yaml", _make_exp1_cfg("pilot_exp1_lowrank_r8_m3_edm", "results/pilot_exp1_lowrank_r8_m3_edm", "Gauss-LowRank", m3_model, adam_matched_opt, data_extra={"rank": 8, "signal_frac": 0.95})),
        (cfg_dir / "pilot_exp1_lowrank_r16_m3_edm.yaml", _make_exp1_cfg("pilot_exp1_lowrank_r16_m3_edm", "results/pilot_exp1_lowrank_r16_m3_edm", "Gauss-LowRank", m3_model, adam_matched_opt, data_extra={"rank": 16, "signal_frac": 0.95})),
        # GMM-Cross (K=8): Axis 1A (Full-GD) + Axis 1B (Matched Adam across M1/M2a/M3/M4)
        (cfg_dir / "pilot_exp1_gmm_m1_gd.yaml", _make_exp1_cfg("pilot_exp1_gmm_m1_gd", "results/pilot_exp1_gmm_m1_gd", "GMM-Cross", m1_model, gd_opt, data_extra={"num_components": 8, "alpha": 1.0, "between_frac": 0.5})),
        (cfg_dir / "pilot_exp1_gmm_m2a_gd.yaml", _make_exp1_cfg("pilot_exp1_gmm_m2a_gd", "results/pilot_exp1_gmm_m2a_gd", "GMM-Cross", m2a_model, gd_opt, data_extra={"num_components": 8, "alpha": 1.0, "between_frac": 0.5})),
        (cfg_dir / "pilot_exp1_gmm_m1_adam.yaml", _make_exp1_cfg("pilot_exp1_gmm_m1_adam", "results/pilot_exp1_gmm_m1_adam", "GMM-Cross", m1_model, adam_matched_opt, data_extra={"num_components": 8, "alpha": 1.0, "between_frac": 0.5})),
        (cfg_dir / "pilot_exp1_gmm_m2a_adam.yaml", _make_exp1_cfg("pilot_exp1_gmm_m2a_adam", "results/pilot_exp1_gmm_m2a_adam", "GMM-Cross", m2a_model, adam_matched_opt, data_extra={"num_components": 8, "alpha": 1.0, "between_frac": 0.5})),
        (cfg_dir / "pilot_exp1_gmm_m3_edm.yaml", _make_exp1_cfg("pilot_exp1_gmm_m3_edm", "results/pilot_exp1_gmm_m3_edm", "GMM-Cross", m3_model, adam_matched_opt, data_extra={"num_components": 8, "alpha": 1.0, "between_frac": 0.5})),
        (cfg_dir / "pilot_exp1_gmm_m4_edm.yaml", _make_exp1_cfg("pilot_exp1_gmm_m4_edm", "results/pilot_exp1_gmm_m4_edm", "GMM-Cross", m4_model, adam_matched_opt, data_extra={"num_components": 8, "alpha": 1.0, "between_frac": 0.5})),
    ]
    return specs


def write_pilot_configs() -> list[Path]:
    paths: list[Path] = []
    for cfg_path, cfg_dict in build_pilot_exp1_specs():
        if cfg_dict is not None:
            with cfg_path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg_dict, fh, sort_keys=False)
        paths.append(cfg_path)
    return paths


def generate_split_manifest(out_path: Path) -> dict[str, Any]:
    """Generate deterministic SHA-256 checksums for all synthetic & CIFAR-10 splits (zero test eval)."""
    manifest: dict[str, Any] = {"synthetic": {}, "cifar10_indices": {}}
    dist_defs = [
        ("Gauss-Spec_a1.5", "Gauss-Spec", {"dim": 64, "alpha": 1.5, "dist_seed": 0}),
        ("Gauss-Spec_a0.5", "Gauss-Spec", {"dim": 64, "alpha": 0.5, "dist_seed": 0}),
        ("NonGauss-4thPair_a1.5", "NonGauss-4thPair", {"dim": 64, "alpha": 1.5, "mu0": 0.9, "dist_seed": 0}),
        ("Gauss-LowRank_r8", "Gauss-LowRank", {"dim": 64, "rank": 8, "signal_frac": 0.95, "dist_seed": 0}),
        ("Gauss-LowRank_r16", "Gauss-LowRank", {"dim": 64, "rank": 16, "signal_frac": 0.95, "dist_seed": 0}),
        ("GMM-Cross_K8", "GMM-Cross", {"dim": 64, "num_components": 8, "alpha": 1.0, "between_frac": 0.5, "dist_seed": 0}),
    ]
    for label, dname, dk in dist_defs:
        dist = make_synthetic_distribution(dname, **dk)
        manifest["synthetic"][label] = {}
        for seed in (0, 101, 102, 103, 104, 105):
            sp = build_synthetic_splits(dist=dist, n_train=5000, seed=seed)
            manifest["synthetic"][label][f"seed_{seed}"] = sp["checksums"]

    for seed in (0, 101, 102, 103):
        parts = partition_pool_indices(total_size=50000, n_train=5000, seed=seed)
        manifest["cifar10_indices"][f"seed_{seed}"] = compute_split_checksums(parts)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def _run_subprocess_job(cmd: list[str], gpu_id: int, label: str, omp_threads: int = 4) -> tuple[str, int, float]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    env.setdefault("MKL_THREADING_LAYER", "GNU")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"[FAIL] {label} on GPU {gpu_id} ({dt:.1f}s):\n{proc.stderr[-1500:]}", file=sys.stderr, flush=True)
    else:
        print(f"[OK]   {label} on GPU {gpu_id} ({dt:.1f}s)", flush=True)
    return label, proc.returncode, dt


def run_jobs_parallel(jobs: list[tuple[str, list[str]]], gpus: list[int], workers_per_gpu: int = 1) -> None:
    """Execute independent jobs concurrently across `gpus` (`workers_per_gpu` active workers per GPU)."""
    from queue import Queue

    wpg = max(1, int(workers_per_gpu))
    omp_threads = 2 if wpg > 1 else 4
    gpu_q: Queue[int] = Queue()
    for _ in range(wpg):
        for g in gpus:
            gpu_q.put(g)

    def _worker(label: str, cmd: list[str]) -> tuple[str, int, float]:
        gid = gpu_q.get()
        try:
            return _run_subprocess_job(cmd, gpu_id=gid, label=label, omp_threads=omp_threads)
        finally:
            gpu_q.put(gid)

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=len(gpus) * wpg) as ex:
        futs = [ex.submit(_worker, lbl, cmd) for lbl, cmd in jobs]
        for fut in as_completed(futs):
            lbl, rc, _ = fut.result()
            if rc != 0:
                failures.append(lbl)
    if failures:
        raise RuntimeError(f"Failed jobs: {failures}")


def run_pilot_stage(
    gpus: list[int],
    skip_train: bool = False,
    skip_offline: bool = False,
    fresh: bool = False,
    workers_per_gpu: int = 1,
) -> None:
    cfg_paths = write_pilot_configs()
    manifest_path = REPO_ROOT / "results" / "split_manifest.json"
    generate_split_manifest(manifest_path)
    print(f"[suite] Wrote {len(cfg_paths)} pilot configs and {manifest_path}", flush=True)

    run_dirs: list[tuple[str, Path, str, str, float]] = []
    train_jobs: list[tuple[str, list[str]]] = []
    for cp in cfg_paths:
        with cp.open("r", encoding="utf-8") as fh:
            c = yaml.safe_load(fh)
        rdir = REPO_ROOT / str(c["experiment"]["results_dir"])
        mid = str(c["model"]["id"]).lower()
        opt_type = str(c["optim"]["type"]).lower()
        lr_val = float(c["optim"]["lr"])
        name = str(c["experiment"]["name"])
        run_dirs.append((name, rdir, mid, opt_type, lr_val))
        if not skip_train:
            cmd = [sys.executable, str(REPO_ROOT / "scripts" / "run_exp.py"), "--config", str(cp), "--device", "cuda:0"]
            if not fresh:
                cmd.append("--resume")
            train_jobs.append((f"train:{name}", cmd))

    if train_jobs:
        print(f"[suite] Launching {len(train_jobs)} Exp 1 Pilot training runs across GPUs {gpus} (workers/GPU={workers_per_gpu}, fresh={fresh})...", flush=True)
        run_jobs_parallel(train_jobs, gpus=gpus, workers_per_gpu=workers_per_gpu)

    if not skip_offline:
        eval_jobs = [
            (
                f"offline:{name}",
                [sys.executable, str(REPO_ROOT / "scripts" / "eval_offline.py"), "--run-dir", str(rdir), "--device", "cuda:0", "--n-samples", "5000", "--num-steps", "30"],
            )
            for name, rdir, _, _, _ in run_dirs
        ]
        print(f"[suite] Running offline Heun ODE + Kurtosis + MMD + NL residual on {len(eval_jobs)} runs...", flush=True)
        run_jobs_parallel(eval_jobs, gpus=gpus, workers_per_gpu=workers_per_gpu)

    # Exact ODE / GD theoretical baselines for M1 & M2a across all 4 distributions on identical dual-res grid
    print("[suite] Computing exact 1/(2d) ODE & discrete GD trajectory baselines (dual-res grid)...", flush=True)
    ode_specs = [
        ("Gauss-Spec_m1", "Gauss-Spec", "m1", {"alpha": 1.5}),
        ("Gauss-Spec_m2a", "Gauss-Spec", "m2a", {"alpha": 1.5}),
        ("NonGauss-4thPair_m1", "NonGauss-4thPair", "m1", {"alpha": 1.5, "mu0": 0.9}),
        ("NonGauss-4thPair_m2a", "NonGauss-4thPair", "m2a", {"alpha": 1.5, "mu0": 0.9}),
        ("Gauss-LowRank_r8_m1", "Gauss-LowRank", "m1", {"rank": 8, "signal_frac": 0.95}),
        ("GMM-Cross_m1", "GMM-Cross", "m1", {"num_components": 8, "alpha": 1.0, "between_frac": 0.5}),
        ("GMM-Cross_m2a", "GMM-Cross", "m2a", {"num_components": 8, "alpha": 1.0, "between_frac": 0.5}),
    ]
    ode_results: dict[str, Any] = {}
    for key, dname, mid, dk in ode_specs:
        ode_results[key] = compute_exact_ode_baseline(
            dist_name=dname,
            model_id=mid,
            seed=0,
            n_train=5000,
            lr=0.25,
            total_steps=30000,
            log_every=500,
            early_log_phases=LOCKED_EARLY_LOG_PHASES,
            device=f"cuda:{gpus[0]}",
            dist_kwargs=dk,
        )
        print(
            f"[ODE]  {key:24s} | max_eig={ode_results[key]['H_D_max_eig']:.4f} | "
            f"R*_final={ode_results[key]['R_star'][-1]:.4f} | gd_vs_ode={ode_results[key]['gd_vs_ode_max_beta_diff']:.2e}",
            flush=True,
        )
    ode_path = REPO_ROOT / "results" / "exp1_exact_ode_baselines.json"
    with ode_path.open("w", encoding="utf-8") as fh:
        json.dump(ode_results, fh, indent=2)

    # Audit inline FP32 Exp 2 probes & build compact master Pilot summary table
    summary_rows: list[dict[str, Any]] = []
    for name, rdir, mid, opt_type, lr_val in run_dirs:
        audit = audit_exp2_probes(rdir, m4_mode=(mid == "m4"))
        with (rdir / "run_summary.json").open("r", encoding="utf-8") as fh:
            rs = json.load(fh)
        off_sum = {}
        off_p = rdir / "offline_eval_summary.json"
        if off_p.exists():
            with off_p.open("r", encoding="utf-8") as fh:
                off_sum = json.load(fh).get("final_row", {})
        fm = rs.get("final_metrics", {})
        acq = rs.get("acquisition_times", {})
        axis_tag = "1A_theory_gd" if opt_type in ("full_gd", "gd") else ("1C_opt_bridge_sgd" if opt_type == "sgd" else "1B_matched_adam")
        row: dict[str, Any] = {
            "run": name,
            "axis": axis_tag,
            "model_id": mid,
            "opt_type": opt_type,
            "lr": lr_val,
            "final_R_star": fm.get("R_star"),
            "final_val_loss_wtrain": fm.get("val_loss_wtrain"),
            "final_R_star_low": fm.get("R_star_low"),
            "final_R_star_mid": fm.get("R_star_mid"),
            "final_R_star_high": fm.get("R_star_high"),
            "final_kurtosis_rmse": off_sum.get("kurtosis_rmse"),
            "final_cov_rel_frob_err": off_sum.get("cov_rel_frob_err"),
            "final_mmd2_mean": off_sum.get("mmd2_multiscale_mean"),
            "final_lin_excess_risk": off_sum.get("linear_excess_risk_mean"),
            "final_nl_excess_risk": off_sum.get("nl_excess_risk_mean"),
            "probe_all_finite": audit["all_finite"],
            "probe_emp_jvp_I_corr": audit["mean_emp_vs_jvp_I_corr"],
            "probe_emp_jvp_dL_corr": audit["mean_emp_vs_jvp_dL_corr"],
            "probe_early_tr_va_cos": audit["early_train_vs_val_I_cos"],
            "probe_final_tr_va_cos": audit["final_train_vs_val_I_cos"],
            "probe_offdiag_frac": audit["mean_offdiag_energy_frac"],
            "probe_harm_frac": audit["mean_offdiag_harm_frac"],
            "probe_max_cross_tower_I": audit["max_cross_tower_I"],
        }
        # Capture band_1_4 / band_33_64 or signal / between_cluster tau50 & tau20
        for mk in ("band_1_4", "band_5_16", "band_17_32", "band_33_64", "signal", "orthogonal", "between_cluster", "within_pca_top"):
            if mk in acq:
                row[f"tau50_{mk}"] = acq[mk].get("0.5", acq[mk].get(0.5))
                row[f"tau20_{mk}"] = acq[mk].get("0.2", acq[mk].get(0.2))
        summary_rows.append(row)

    import pandas as pd
    from src.analysis.plot_shift_a import plot_exp1_pair_and_secondary, plot_exp2_audit

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(REPO_ROOT / "results" / "shift_a_exp1_pilot_summary.csv", index=False)
    df_sum.to_parquet(REPO_ROOT / "results" / "shift_a_exp1_pilot_summary.parquet", index=False)
    print("\n=== Shift A Exp 1 Pilot Summary (Rev. 4) ===", flush=True)
    print(df_sum[["run", "axis", "final_R_star", "final_nl_excess_risk", "final_kurtosis_rmse", "tau50_band_1_4", "tau50_band_33_64"]].to_string(index=False), flush=True)

    # Diagnostic figures
    fig_dir = REPO_ROOT / "results" / "figs_shift_a"
    figs = plot_exp1_pair_and_secondary(REPO_ROOT / "results", ode_path, fig_dir)
    figs += plot_exp2_audit(REPO_ROOT / "results" / "pilot_exp1_nongauss", REPO_ROOT / "results" / "pilot_exp1_nongauss_m4_edm", fig_dir, ckpt_step=4000)
    print(f"[suite] Saved figures: {figs}", flush=True)


def run_confirm_exp1_stage(gpus: list[int], seeds: list[int], fresh: bool = False, workers_per_gpu: int = 1) -> None:
    """Run Exp 1 multi-seed synthetic Confirmation training (seeds 101-105; test stays 100% locked!)."""
    cfg_dir = REPO_ROOT / "configs"
    base_templates = [
        ("exp1_gauss_m1_gd", cfg_dir / "pilot_exp1_gauss_m1_gd.yaml"),
        ("exp1_nongauss_m1_gd", cfg_dir / "pilot_exp1_nongauss_m1_gd.yaml"),
        ("exp1_gauss_m1_adam", cfg_dir / "pilot_exp1_gauss_m1_adam.yaml"),
        ("exp1_nongauss_m1_adam", cfg_dir / "pilot_exp1_nongauss_m1_adam.yaml"),
        ("exp1_nongauss_m2a_adam", cfg_dir / "pilot_exp1_nongauss_m2a_adam.yaml"),
        ("exp1_nongauss_m2b_adam", cfg_dir / "pilot_exp1_nongauss_m2b_adam.yaml"),
        ("exp1_gauss_m3_edm", cfg_dir / "pilot_exp1_gauss.yaml"),
        ("exp1_nongauss_m3_edm", cfg_dir / "pilot_exp1_nongauss.yaml"),
        ("exp1_gauss_m4_edm", cfg_dir / "pilot_exp1_gauss_m4_edm.yaml"),
        ("exp1_nongauss_m4_edm", cfg_dir / "pilot_exp1_nongauss_m4_edm.yaml"),
        ("exp1_lowrank_r8_m3_edm", cfg_dir / "pilot_exp1_lowrank_r8_m3_edm.yaml"),
        ("exp1_gmm_m3_edm", cfg_dir / "pilot_exp1_gmm_m3_edm.yaml"),
    ]
    shared_env = os.environ.get("DIFF_SHARED_DIR")
    if shared_env:
        shared_root = Path(shared_env) / "results" / "confirm_exp1"
    else:
        shared_root = REPO_ROOT / "results" / "confirm_exp1"
    shared_root.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, list[str]]] = []
    run_dirs: list[tuple[str, str, int, Path]] = []

    for base_name, tpl_path in base_templates:
        for s in seeds:
            rdir = shared_root / f"{base_name}_seed{s}"
            run_dirs.append((f"{base_name}_seed{s}", base_name, int(s), rdir))
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_exp.py"),
                "--config",
                str(tpl_path),
                "--seed",
                str(s),
                "--results-dir",
                str(rdir),
                "--device",
                "cuda:0",
            ]
            if not fresh:
                cmd.append("--resume")
            jobs.append((f"confirm:{base_name}:s{s}", cmd))

    print(f"[suite] Launching {len(jobs)} Exp 1 Confirmation runs (seeds={seeds}, test LOCKED, workers/GPU={workers_per_gpu}, fresh={fresh}) across GPUs {gpus}...", flush=True)
    run_jobs_parallel(jobs, gpus=gpus, workers_per_gpu=workers_per_gpu)

    # Offline Heun ODE eval strictly against val_cal (test remains locked until Day 7!)
    eval_jobs = [
        (
            f"offline_confirm:{lbl}",
            [sys.executable, str(REPO_ROOT / "scripts" / "eval_offline.py"), "--run-dir", str(rdir), "--device", "cuda:0", "--ref-split", "val_cal"],
        )
        for lbl, _, _, rdir in run_dirs
    ]
    run_jobs_parallel(eval_jobs, gpus=gpus, workers_per_gpu=workers_per_gpu)

    # Aggregate compact per-seed summary (val_target / val_cal ONLY; test remains locked until Day 7!)
    rows: list[dict[str, Any]] = []
    for lbl, base_name, s, rdir in run_dirs:
        with (rdir / "run_summary.json").open("r", encoding="utf-8") as fh:
            rs = json.load(fh)
        off_row: dict[str, Any] = {}
        off_p = rdir / "offline_eval_summary.json"
        if off_p.exists():
            with off_p.open("r", encoding="utf-8") as fh:
                off_row = json.load(fh).get("final_row", {})
        audit = audit_exp2_probes(rdir, m4_mode=("_m4_" in base_name))
        fm = rs.get("final_metrics", {})
        acq = rs.get("acquisition_times", {})
        row: dict[str, Any] = {
            "condition": base_name,
            "seed": s,
            "opt_type": rs.get("opt_type"),
            "run_dir": str(rdir),
            "final_R_star_val_target": fm.get("R_star"),
            "final_val_loss_wtrain": fm.get("val_loss_wtrain"),
            "final_kurtosis_rmse": off_row.get("kurtosis_rmse"),
            "final_cov_rel_frob_err": off_row.get("cov_rel_frob_err"),
            "final_mmd2_mean_val_cal": off_row.get("mmd2_multiscale_mean"),
            "final_nl_excess_risk": off_row.get("nl_excess_risk_mean"),
            "probe_emp_jvp_I_corr": audit["mean_emp_vs_jvp_I_corr"],
            "probe_max_cross_tower_I": audit["max_cross_tower_I"],
            "probe_all_finite": audit["all_finite"],
        }
        for mk in ("band_1_4", "band_5_16", "band_17_32", "band_33_64", "signal", "orthogonal", "between_cluster", "within_pca_top"):
            if mk in acq:
                row[f"tau50_{mk}"] = acq[mk].get("0.5", acq[mk].get(0.5))
                row[f"tau20_{mk}"] = acq[mk].get("0.2", acq[mk].get(0.2))
        rows.append(row)

    import pandas as pd

    df_conf = pd.DataFrame(rows)
    df_conf.to_csv(REPO_ROOT / "results" / "shift_a_exp1_confirm_val_summary.csv", index=False)
    df_conf.to_parquet(REPO_ROOT / "results" / "shift_a_exp1_confirm_val_summary.parquet", index=False)
    print("\n=== Exp 1 Multi-Seed Confirmation Summary (Rev. 4, val_target / val_cal ONLY; test LOCKED) ===", flush=True)
    print(df_conf[["condition", "seed", "final_R_star_val_target", "final_nl_excess_risk", "final_kurtosis_rmse", "tau50_band_1_4", "tau50_band_33_64"]].to_string(index=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Shift A Exp 1 suite orchestrator.")
    p.add_argument("--stage", choices=["prepare", "pilot", "confirm_exp1", "plot_ext"], required=True)
    p.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (single GPU '0' is fully sufficient; pass '0,1' for optional multi-GPU scaling).")
    p.add_argument("--seeds", type=str, default="101,102,103,104,105")
    p.add_argument("--workers-per-gpu", type=int, default=1)
    p.add_argument("--fresh", action="store_true", help="Train from step 0 without --resume.")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-offline", action="store_true")
    args = p.parse_args(argv)

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if args.stage == "prepare":
        write_pilot_configs()
        generate_split_manifest(REPO_ROOT / "results" / "split_manifest.json")
    elif args.stage == "pilot":
        run_pilot_stage(gpus=gpus, skip_train=args.skip_train, skip_offline=args.skip_offline, fresh=args.fresh, workers_per_gpu=args.workers_per_gpu)
    elif args.stage == "confirm_exp1":
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        run_confirm_exp1_stage(gpus=gpus, seeds=seeds, fresh=args.fresh, workers_per_gpu=args.workers_per_gpu)
    elif args.stage == "plot_ext":
        from src.analysis.plot_shift_a import plot_extensions_a

        figs = plot_extensions_a(REPO_ROOT / "results" / "ext_A", REPO_ROOT / "results" / "figs_shift_a")
        print(f"[suite] Extension figures: {figs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
