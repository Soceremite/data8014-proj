"""Cross-OS end-to-end smoke test for DATA 8014 diffusion training dynamics.

Runs:
  1. All 7 mandatory unit tests in `tests/test_core.py` (or a staged marker subset);
  2. End-to-end `configs/smoke_test.yaml` CLI run via `scripts/run_exp.py` (`M3` + inline
     FP32 Exp 2 probe + pre-registered interventions + Heun ODE + kurtosis RMSE);
  3. Checkpoint `--resume` verification on `M3`;
  4. Tiny end-to-end runs for `M1` (EDM-residual linear + Full-batch GD) and `M4`
     (3-tower decoupled MLP + Adam), verifying inline Exp 2 probes, Heun ODE / SDE
     samplers, and finite persisted outputs on disk.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --device cuda:0
    python scripts/smoke_test.py --pytest-marker day1 --skip-e2e
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_exp import run_experiment_from_config
from src.engine.sampler import edm_sde_sample, heun_ode_sample
from src.models import build_model
from src.utils.noise import SYNTHETIC_SIGMA_MAX, SYNTHETIC_SIGMA_MIN
from src.utils.seed import make_torch_generator


def _resolve_device(device_arg: str) -> str:
    d = device_arg.strip().lower()
    if d == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device_arg


def _verify_run_outputs(run_dir: Path, label: str, expected_steps: list[int], expected_probes: int) -> None:
    """Verify all expected run artifacts exist, load cleanly, and contain only finite values."""
    summary_path = run_dir / "run_summary.json"
    metrics_csv = run_dir / "metrics.csv"
    probe_csv = run_dir / "probe_summary.csv"
    mode_npz = run_dir / "mode_curves.npz"

    for p in (summary_path, metrics_csv, probe_csv, mode_npz):
        if not p.exists():
            raise AssertionError(f"[{label}] Missing required artifact: {p}")

    with summary_path.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    if summary.get("kurtosis_rmse") is None or not np.isfinite(float(summary["kurtosis_rmse"])):
        raise AssertionError(f"[{label}] Invalid kurtosis_rmse: {summary.get('kurtosis_rmse')}")

    with metrics_csv.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    steps = [int(float(r["step"])) for r in rows]
    if steps != expected_steps:
        raise AssertionError(f"[{label}] Expected logged steps {expected_steps}, got {steps}")
    for r in rows:
        for k, v in r.items():
            if k in ("step", "epoch"):
                continue
            val = float(v)
            if k == "train_loss" and int(float(r["step"])) == 0:
                continue
            if not np.isfinite(val):
                raise AssertionError(f"[{label}] Non-finite metric {k}={v} at step {r['step']}")

    with probe_csv.open("r", newline="", encoding="utf-8") as fh:
        p_rows = list(csv.DictReader(fh))
    if len(p_rows) != expected_probes:
        raise AssertionError(f"[{label}] Expected {expected_probes} probe rows, got {len(p_rows)}")
    for r in p_rows:
        for k, v in r.items():
            if not np.isfinite(float(v)):
                raise AssertionError(f"[{label}] Non-finite probe summary {k}={v}")

    ckpt_files = summary.get("ckpt_files", [])
    if len(ckpt_files) != expected_probes:
        raise AssertionError(f"[{label}] Expected {expected_probes} checkpoints, got {len(ckpt_files)}")
    for ck in ckpt_files:
        ck_path = Path(ck)
        if not ck_path.exists():
            raise AssertionError(f"[{label}] Missing checkpoint: {ck_path}")
        payload = torch.load(ck_path, map_location="cpu", weights_only=False)
        if "model_state_dict" not in payload or "optimizer_state_dict" in payload:
            raise AssertionError(f"[{label}] Checkpoint {ck_path} must contain model weights only.")

    probe_files = summary.get("probe_files", [])
    if len(probe_files) != expected_probes:
        raise AssertionError(f"[{label}] Expected {expected_probes} probe .npz files, got {len(probe_files)}")
    for pf in probe_files:
        pf_path = Path(pf)
        if not pf_path.exists():
            raise AssertionError(f"[{label}] Missing probe file: {pf_path}")
        with np.load(pf_path, allow_pickle=False) as data:
            for arr_key in ("I_val_emp", "I_val_jvp", "I_train_emp", "I_train_jvp", "v_hat_val_emp", "v_hat_val_jvp"):
                if arr_key not in data:
                    raise AssertionError(f"[{label}] Missing key {arr_key} in {pf_path}")
                if not np.isfinite(data[arr_key]).all():
                    raise AssertionError(f"[{label}] Non-finite values in {pf_path}:{arr_key}")

    with np.load(mode_npz, allow_pickle=False) as mc:
        for arr_key in ("val_target_E_vb", "val_probe_E_vb", "val_target_R_star_per_bin"):
            if not np.isfinite(mc[arr_key]).all():
                raise AssertionError(f"[{label}] Non-finite values in {mode_npz}:{arr_key}")


def _verify_samplers(device: str) -> None:
    """Verify Heun ODE and EDM SDE samplers return finite outputs and match at S_churn=0."""
    model = build_model("m4", dim=64, width=32, depth=2, time_dim=16).to(device)
    g1 = make_torch_generator(77, "cpu")
    g2 = make_torch_generator(77, "cpu")
    s_ode = heun_ode_sample(
        model=model,
        n_samples=16,
        dim=64,
        sigma_min=SYNTHETIC_SIGMA_MIN,
        sigma_max=SYNTHETIC_SIGMA_MAX,
        num_steps=5,
        device=device,
        generator=g1,
        batch_size=16,
    )
    s_sde0 = edm_sde_sample(
        model=model,
        n_samples=16,
        dim=64,
        sigma_min=SYNTHETIC_SIGMA_MIN,
        sigma_max=SYNTHETIC_SIGMA_MAX,
        num_steps=5,
        S_churn=0.0,
        device=device,
        generator=g2,
        batch_size=16,
    )
    if not torch.isfinite(s_ode).all():
        raise AssertionError("Heun ODE sampler produced non-finite samples.")
    if not torch.allclose(s_ode, s_sde0, atol=1e-6):
        raise AssertionError("edm_sde_sample with S_churn=0 diverged from heun_ode_sample.")

    g3 = make_torch_generator(78, "cpu")
    s_sde = edm_sde_sample(
        model=model,
        n_samples=16,
        dim=64,
        sigma_min=SYNTHETIC_SIGMA_MIN,
        sigma_max=SYNTHETIC_SIGMA_MAX,
        num_steps=5,
        S_churn=5.0,
        S_tmin=0.05,
        S_tmax=50.0,
        device=device,
        generator=g3,
        batch_size=16,
    )
    if not torch.isfinite(s_sde).all():
        raise AssertionError("Stochastic EDM SDE sampler produced non-finite samples.")


def run_pytest_suite(marker: str | None = None) -> None:
    """Run pytest on tests/test_core.py."""
    cmd = [sys.executable, "-m", "pytest", "-v", str(REPO_ROOT / "tests" / "test_core.py")]
    if marker:
        cmd.extend(["-m", marker])
    print(f"[smoke_test] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def run_e2e_smoke(device: str, out_root: Path) -> None:
    """Run end-to-end training + inline FP32 Exp 2 probe + Heun sampling for M3, M1, and M4."""
    cfg_path = REPO_ROOT / "configs" / "smoke_test.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        base_cfg: dict[str, Any] = yaml.safe_load(fh)

    # 1. M3 via exact CLI subprocess invocation of scripts/run_exp.py
    m3_dir = out_root / "smoke_m3"
    cli_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_exp.py"),
        "--config",
        str(cfg_path),
        "--device",
        device,
        "--results-dir",
        str(m3_dir),
    ]
    print(f"[smoke_test] Running CLI M3: {' '.join(cli_cmd)}")
    proc = subprocess.run(cli_cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    _verify_run_outputs(m3_dir, label="M3-CLI", expected_steps=[0, 5, 10, 15, 20], expected_probes=3)

    # 2. Resume M3 from step 20 -> step 25
    m3_resume_cfg = copy.deepcopy(base_cfg)
    m3_resume_cfg["optim"]["total_steps"] = 25
    m3_resume_cfg["logging"]["probe_steps"] = [0, 10, 20, 25]
    print("[smoke_test] Running M3 --resume (20 -> 25 steps)...")
    run_experiment_from_config(m3_resume_cfg, device=device, resume=True, results_dir=m3_dir)
    _verify_run_outputs(m3_dir, label="M3-Resume", expected_steps=[0, 5, 10, 15, 20, 25], expected_probes=4)

    # 3. M1 EDM-residual Linear (Full-batch GD + inline Exp 2 + Heun ODE)
    m1_dir = out_root / "smoke_m1"
    m1_cfg = copy.deepcopy(base_cfg)
    m1_cfg["experiment"]["name"] = "smoke_test_m1"
    m1_cfg["model"] = {"id": "m1", "dim": 64, "n_basis": 10, "width_scale": 1.0, "init_std": 0.0}
    m1_cfg["optim"]["type"] = "full_gd"
    m1_cfg["optim"]["lr"] = 1.0e-2
    m1_cfg["logging"]["save_resume_state"] = False
    print("[smoke_test] Running M1 (EDM-residual linear + Full-batch GD + Exp 2 + Heun)...")
    run_experiment_from_config(m1_cfg, device=device, results_dir=m1_dir)
    _verify_run_outputs(m1_dir, label="M1", expected_steps=[0, 5, 10, 15, 20], expected_probes=3)

    # 4. M4 3-Tower Decoupled MLP (Adam + inline Exp 2 + Heun ODE)
    m4_dir = out_root / "smoke_m4"
    m4_cfg = copy.deepcopy(base_cfg)
    m4_cfg["experiment"]["name"] = "smoke_test_m4"
    m4_cfg["model"] = {"id": "m4", "dim": 64, "width": 32, "depth": 2, "time_dim": 16, "sigma_data": 1.0}
    m4_cfg["logging"]["save_resume_state"] = False
    print("[smoke_test] Running M4 (3-tower decoupled MLP + Adam + Exp 2 + Heun)...")
    run_experiment_from_config(m4_cfg, device=device, results_dir=m4_dir)
    _verify_run_outputs(m4_dir, label="M4", expected_steps=[0, 5, 10, 15, 20], expected_probes=3)

    # 5. Direct Heun ODE / EDM SDE equivalence check
    _verify_samplers(device=device)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DATA 8014 cross-OS end-to-end smoke test.")
    parser.add_argument("--device", type=str, default="auto", help="Target device ('auto', 'cpu', 'cuda:0').")
    parser.add_argument("--pytest-marker", type=str, default=None, help="Optional pytest marker (day1, day2, day3).")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip pytest unit tests.")
    parser.add_argument("--skip-e2e", action="store_true", help="Skip end-to-end M1/M3/M4 smoke runs.")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional output directory to persist smoke artifacts.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    device = _resolve_device(args.device)
    print(f"[smoke_test] Repo={REPO_ROOT} | Device={device}")

    if not args.skip_pytest:
        run_pytest_suite(marker=args.pytest_marker)

    if not args.skip_e2e:
        if args.out_dir is not None:
            out_root = Path(args.out_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            run_e2e_smoke(device=device, out_root=out_root)
        else:
            with tempfile.TemporaryDirectory(prefix="diffdyn_smoke_") as tmpdir:
                run_e2e_smoke(device=device, out_root=Path(tmpdir))

    elapsed = time.perf_counter() - t0
    print(f"[smoke_test] ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
