"""Decoupled offline checkpoint evaluator for DATA 8014 diffusion dynamics.

Evaluates saved raw model-weight checkpoints (`ckpts/ckpt_step_*.pt`) completely
offline from training loops so sampling/metric crashes never interrupt training:
  - Deterministic Karras EDM 2nd-order Heun PF-ODE generation (30 steps, sigma_max=80);
  - Standardized excess kurtosis RMSE across true eigenmodes (4th-cumulant recovery);
  - Covariance relative Frobenius error ||Cov(X_hat) - Sigma||_F / ||Sigma||_F;
  - Multi-scale unbiased RBF-MMD^2 (bw^2 in {4, 16, 64, 128, 512}) against an
    independent equal-size reference batch from `val_cal` (locked `test` is NEVER
    accessed unless `--allow-test-unlock` is explicitly passed on Day 7+);
  - Discrete bin-center analytical nonlinear residual across checkpoints.

Usage:
    python scripts/eval_offline.py --run-dir results/pilot_exp1_gauss --device cuda:0
    python scripts/eval_offline.py --run-dir results/pilot_exp1_nongauss --n-samples 5000 --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_exp import _instantiate_model_from_cfg, load_data
from src.analysis.image_eval import evaluate_checkpoints
from src.engine.sampler import heun_ode_sample
from src.probes.exp4_memorization import calibrate_copy_detector, evaluate_copy_detector, nearest_two, ratios, sustained_onset
from src.probes.exp1_modes import evaluate_kurtosis_rmse, evaluate_nonlinear_residual
from src.utils.noise import NUM_NOISE_BINS, SYNTHETIC_SIGMA_MAX, SYNTHETIC_SIGMA_MIN, get_noise_bins
from src.utils.seed import derive_seed, make_torch_generator

DEFAULT_MMD_BANDWIDTHS_SQ: tuple[float, ...] = (4.0, 16.0, 64.0, 128.0, 512.0)


@torch.no_grad()
def compute_multiscale_rbf_mmd2(
    x: torch.Tensor,
    y: torch.Tensor,
    bandwidths_sq: Sequence[float] = DEFAULT_MMD_BANDWIDTHS_SQ,
    chunk_size: int = 1024,
) -> dict[str, float]:
    """Compute exact unbiased multi-scale RBF-MMD^2 in FP64 with GPU-friendly chunking.

    For kernel k_s(u, v) = exp(-||u - v||^2 / (2 * bw^2)), computes:
        MMD_u^2(X, Y) = (1 / (m(m-1))) sum_{i!=j} k(x_i, x_j)
                      + (1 / (n(n-1))) sum_{i!=j} k(y_i, y_j)
                      - (2 / (m n))    sum_{i,j}  k(x_i, y_j).
    """
    x_f = x.detach().to(dtype=torch.float32)
    y_f = y.detach().to(device=x_f.device, dtype=torch.float32)
    m = int(x_f.shape[0])
    n = int(y_f.shape[0])
    if m < 2 or n < 2:
        raise ValueError(f"Need at least 2 samples per set for unbiased MMD; got m={m}, n={n}.")

    bws = [float(b) for b in bandwidths_sq]
    inv_2bw = [1.0 / (2.0 * b) for b in bws]
    k_count = len(bws)

    def _sum_kernel(a: torch.Tensor, b: torch.Tensor, exclude_diag: bool) -> np.ndarray:
        totals = np.zeros(k_count, dtype=np.float64)
        na = int(a.shape[0])
        nb = int(b.shape[0])
        a_norm2 = a.square().sum(dim=1, keepdim=True)
        b_norm2 = b.square().sum(dim=1, keepdim=True).T
        for i0 in range(0, na, chunk_size):
            i1 = min(i0 + chunk_size, na)
            ai = a[i0:i1]
            ai_n2 = a_norm2[i0:i1]
            for j0 in range(0, nb, chunk_size):
                j1 = min(j0 + chunk_size, nb)
                bj = b[j0:j1]
                sq_dist = (ai_n2 + b_norm2[:, j0:j1] - 2.0 * (ai @ bj.T)).clamp_min(0.0)
                for idx_k, coeff in enumerate(inv_2bw):
                    kmat = torch.exp(-sq_dist * coeff)
                    s_val = float(kmat.to(torch.float64).sum().item())
                    if exclude_diag and i0 == j0 and i1 == j1:
                        s_val -= float(i1 - i0)  # diagonal entries equal exp(0) == 1
                    totals[idx_k] += s_val
        return totals

    sum_xx = _sum_kernel(x_f, x_f, exclude_diag=True)
    sum_yy = _sum_kernel(y_f, y_f, exclude_diag=True)
    sum_xy = _sum_kernel(x_f, y_f, exclude_diag=False)

    mmd2_vals = sum_xx / float(m * (m - 1)) + sum_yy / float(n * (n - 1)) - 2.0 * sum_xy / float(m * n)
    out: dict[str, float] = {}
    for bw, val in zip(bws, mmd2_vals.tolist()):
        bw_label = str(int(bw)) if float(bw).is_integer() else str(bw).replace(".", "p")
        out[f"mmd2_bw{bw_label}"] = float(val)
    out["mmd2_multiscale_mean"] = float(np.mean(mmd2_vals))
    return out


@torch.no_grad()
def compute_covariance_errors(samples: torch.Tensor, true_sigma: torch.Tensor) -> dict[str, float]:
    """Compute relative Frobenius covariance error and empirical mean L2 norm error."""
    x64 = samples.detach().to(device="cpu", dtype=torch.float64)
    sig64 = true_sigma.detach().to(device="cpu", dtype=torch.float64)
    mean_x = x64.mean(dim=0)
    xc = x64 - mean_x.unsqueeze(0)
    emp_cov = (xc.T @ xc) / max(float(x64.shape[0] - 1), 1.0)
    frob_err = float((emp_cov - sig64).norm(p="fro").item())
    true_norm = float(sig64.norm(p="fro").item())
    rel_frob = frob_err / max(true_norm, 1e-12)
    diag_rel = float((torch.diag(emp_cov) - torch.diag(sig64)).norm().item() / max(torch.diag(sig64).norm().item(), 1e-12))
    return {
        "cov_rel_frob_err": rel_frob,
        "cov_frob_err": frob_err,
        "cov_diag_rel_err": diag_rel,
        "mean_l2_err": float(mean_x.norm().item()),
        "trace_ratio": float(torch.trace(emp_cov).item() / max(torch.trace(sig64).item(), 1e-12)),
    }


def _save_rows(rows: list[dict[str, Any]], base_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not rows:
        return out
    csv_path = base_path.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    out["csv"] = str(csv_path)
    try:
        import pandas as pd

        pq_path = base_path.with_suffix(".parquet")
        pd.DataFrame(rows).to_parquet(pq_path, index=False)
        out["parquet"] = str(pq_path)
    except Exception:
        pass
    return out


def _save_summary(run_path: Path, summary: dict[str, Any]) -> None:
    path = run_path / "offline_eval_summary.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    temporary.replace(path)


def evaluate_run_offline(
    run_dir: str | Path,
    device: str = "auto",
    n_samples: int = 5000,
    num_steps: int | None = None,
    gen_batch_size: int | None = None,
    ref_split: str = "val_cal",
    allow_test_unlock: bool = False,
    save_samples: bool = False,
    nl_eval_n: int = 1024,
    compare_sde: bool = False,
    inception_weights: str | None = None,
    cifar_root: str | None = None,
    checkpoints: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate all saved raw checkpoints in `run_dir` completely offline."""
    if ref_split == "test" and not allow_test_unlock:
        raise PermissionError(
            "Zero-leakage guard: `test` split is locked until Day 7 (Dec. 12). "
            "Use ref_split='val_cal' (or pass --allow-test-unlock on Day 7+)."
        )

    run_path = Path(run_dir)
    ckpt_dir = run_path / "ckpts"
    ckpt_paths = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No ckpt_step_*.pt checkpoints found in {ckpt_dir}")

    dev = torch.device("cuda:0" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))

    if checkpoints is not None:
        requested = set(checkpoints)
        ckpt_paths = [p for p in ckpt_paths if int(p.stem.rsplit("_", 1)[1]) in requested]
        if len(ckpt_paths) != len(requested):
            raise FileNotFoundError(f"One or more requested checkpoints are absent in {run_path}.")
    first_payload = torch.load(ckpt_paths[0], map_location="cpu", weights_only=True)
    cfg = first_payload["cfg"]
    seed = int(first_payload.get("seed", cfg.get("experiment", {}).get("seed", 0)))
    data_cfg = cfg.get("data", {})
    noise_cfg = cfg.get("noise", {})
    optim_cfg = cfg.get("optim", {})

    domain = str(data_cfg.get("domain", "synthetic")).strip().lower()
    is_image = domain == "cifar10"
    num_steps = num_steps if num_steps is not None else (35 if is_image else 30)
    gen_batch_size = gen_batch_size if gen_batch_size is not None else (256 if is_image else 2048)
    if cifar_root is not None:
        data_cfg = dict(data_cfg, root=cifar_root)
    splits, dist = load_data(data_cfg, seed, include_test=ref_split == "test")
    # Verify split checksums match checkpoint metadata
    saved_cksums = first_payload.get("split_checksums", {})
    for sk in ("train", "val_probe", "val_target", "val_cal", "test"):
        if sk in saved_cksums and splits["checksums"].get(sk) != saved_cksums[sk]:
            raise RuntimeError(f"Split checksum mismatch on '{sk}' during offline eval of {run_path}!")

    if is_image:
        model = _instantiate_model_from_cfg(cfg, splits, dist).to(dev)
        rows = evaluate_checkpoints(
            model, ckpt_paths, cfg, splits, dev, n_samples, num_steps, gen_batch_size,
            ref_split, inception_weights, (run_path / "samples") if save_samples else None, compare_sde,
        )
        heun = [r for r in rows if r["sampler"] == "heun"]
        summary = {
            "run_dir": str(run_path), "seed": seed, "ref_split": ref_split,
            "n_samples": n_samples, "num_steps": num_steps, "n_ckpts": len(ckpt_paths),
            "saved_paths": _save_rows(rows, run_path / "offline_eval"),
            "final_row": heun[-1],
            "tau_mem": {space: sustained_onset(
                [r["step"] for r in heun], [r[f"{space}_copy_positive"] for r in heun]
            ) for space in ("pixel", "inception")},
        }
        _save_summary(run_path, summary)
        return summary

    sigma_min = float(noise_cfg.get("sigma_min", SYNTHETIC_SIGMA_MIN))
    sigma_max = float(noise_cfg.get("sigma_max", SYNTHETIC_SIGMA_MAX))
    num_bins = int(noise_cfg.get("num_bins", NUM_NOISE_BINS))
    _, sigma_centers = get_noise_bins(sigma_min=sigma_min, sigma_max=sigma_max, num_bins=num_bins, device=dev, dtype=torch.float32)

    ref_pool = splits[ref_split]
    m_ref = min(int(n_samples), int(ref_pool.shape[0]))
    ref_x = ref_pool[:m_ref].to(device=dev, dtype=torch.float32)

    val_target_pool = splits["val_target"]
    nl_n = min(int(nl_eval_n), int(val_target_pool.shape[0]))
    nl_x0 = val_target_pool[:nl_n].to(device=dev, dtype=torch.float32)

    model = _instantiate_model_from_cfg(cfg, splits=splits, dist=dist).to(dev)
    batch_size_tr = int(optim_cfg.get("batch_size", 64))
    train_pool = splits["train"]
    calibration = None
    if train_pool is not None and cfg.get("eval", {}).get("copy_detection", False):
        calibration = calibrate_copy_detector(
            train_pool, splits["val_cal"], dev, make_torch_generator(derive_seed(seed, "planted_copies"), "cpu")
        )
    realized_test_fpr = None
    if calibration is not None and ref_split == "test":
        test_d, _ = nearest_two(splits["test"], train_pool, dev)
        realized_test_fpr = float((ratios(test_d) <= calibration.threshold).float().mean())
    n_train_eff = float(splits["train"].shape[0]) if splits["train"] is not None else float("inf")
    target_k4 = dist.target_kurtosis(dtype=torch.float64).numpy()
    u_basis = dist.U

    samples_dir = run_path / "samples"
    if save_samples:
        samples_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for ck_path in ckpt_paths:
        payload = torch.load(ck_path, map_location=dev, weights_only=False)
        step = int(payload["step"])
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        gen = make_torch_generator(derive_seed(seed, "offline_heun", step), "cpu")
        samples = heun_ode_sample(
            model=model,
            n_samples=int(n_samples),
            dim=int(dist.dim),
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            num_steps=int(num_steps),
            device=dev,
            generator=gen,
            batch_size=int(gen_batch_size),
        )
        if save_samples:
            np.save(samples_dir / f"heun_step_{step:07d}.npy", samples.detach().cpu().numpy().astype(np.float32))

        kurt_rmse, kurt_per_mode = evaluate_kurtosis_rmse(
            samples=samples,
            target_kurtosis=target_k4,
            eigenbasis_U=u_basis,
            return_per_mode=True,
        )
        kurt_rmse_top4 = float(np.sqrt(np.mean((kurt_per_mode[:4] - target_k4[:4]) ** 2)))
        kurt_rmse_5_16 = float(np.sqrt(np.mean((kurt_per_mode[4:16] - target_k4[4:16]) ** 2)))
        kurt_rmse_17_32 = float(np.sqrt(np.mean((kurt_per_mode[16:32] - target_k4[16:32]) ** 2)))
        kurt_rmse_33_64 = float(np.sqrt(np.mean((kurt_per_mode[32:] - target_k4[32:]) ** 2)))

        cov_stats = compute_covariance_errors(samples, dist.Sigma)
        mmd_stats = compute_multiscale_rbf_mmd2(samples[:m_ref], ref_x)
        nl_stats = evaluate_nonlinear_residual(
            model=model,
            x0=nl_x0,
            bin_centers=sigma_centers,
            Sigma=dist.Sigma,
            m_star_fn=dist.posterior_mean,
            eps_seed=derive_seed(seed, "offline_nl_residual"),
        )

        epoch_val = (float(step) * float(batch_size_tr) / n_train_eff) if math.isfinite(n_train_eff) and n_train_eff > 0 else float("nan")
        row: dict[str, Any] = {
            "step": step,
            "epoch": epoch_val,
            "kurtosis_rmse": float(kurt_rmse),
            "kurtosis_rmse_band_1_4": kurt_rmse_top4,
            "kurtosis_rmse_band_5_16": kurt_rmse_5_16,
            "kurtosis_rmse_band_17_32": kurt_rmse_17_32,
            "kurtosis_rmse_band_33_64": kurt_rmse_33_64,
            "kurtosis_mean": float(np.mean(kurt_per_mode)),
            "kurtosis_top4_mean": float(np.mean(kurt_per_mode[:4])),
            "nl_component_energy_mean": float(nl_stats["nl_component_energy_mean"]),
            "dist_to_opt_linear_mean": float(nl_stats["dist_to_opt_linear_mean"]),
            "linear_excess_risk_mean": float(nl_stats["linear_excess_risk_mean"]),
            "nl_excess_risk_mean": float(nl_stats["nl_excess_risk_mean"]),
            **cov_stats,
            **mmd_stats,
        }
        if calibration is not None:
            row.update(evaluate_copy_detector(samples, train_pool, calibration, dev))
            if realized_test_fpr is not None:
                row["copy_realized_test_fpr"] = realized_test_fpr
        rows.append(row)

    saved_paths = _save_rows(rows, run_path / "offline_eval")
    summary = {
        "run_dir": str(run_path),
        "dist": dist.name,
        "model_id": cfg.get("model", {}).get("id"),
        "seed": seed,
        "ref_split": ref_split,
        "n_samples": int(n_samples),
        "num_steps": int(num_steps),
        "n_ckpts": len(rows),
        "saved_paths": saved_paths,
        "final_row": rows[-1] if rows else {},
        "tau_mem": sustained_onset(
            [r["step"] for r in rows], [r["copy_positive"] for r in rows]
        ) if calibration and calibration.passed else None,
    }
    _save_summary(run_path, summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Decoupled offline Heun ODE & distributional evaluator.")
    p.add_argument("--run-dir", type=str, required=True, help="Experiment output directory containing ckpts/.")
    p.add_argument("--device", type=str, default="auto", help="Target device ('auto', 'cuda:0', 'cpu').")
    p.add_argument("--n-samples", type=int, default=5000, help="Generated Heun ODE sample budget M (default 5000).")
    p.add_argument("--num-steps", type=int, help="Heun steps (default 30 synthetic / 35 CIFAR-10).")
    p.add_argument("--gen-bs", type=int, help="Heun ODE batch size.")
    p.add_argument("--ref-split", type=str, default="val_cal", choices=["val_cal", "val_target", "test"], help="Reference pool for MMD.")
    p.add_argument("--allow-test-unlock", action="store_true", help="Explicit guard required to access locked test split (Day 7+).")
    p.add_argument("--save-samples", action="store_true", help="Optionally save generated samples under git-ignored samples/.")
    p.add_argument("--steps", type=int, nargs="+", help="Evaluate selected saved update counts.")
    p.add_argument("--compare-sde", action="store_true", help="Pair CIFAR Heun with NFE-matched EDM SDE.")
    p.add_argument("--inception-weights", help="Optional local torch-fidelity Inception weights.")
    p.add_argument("--cifar-root", help="Override the CIFAR-10 root recorded by training.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = evaluate_run_offline(
        run_dir=args.run_dir,
        device=args.device,
        n_samples=args.n_samples,
        num_steps=args.num_steps,
        gen_batch_size=args.gen_bs,
        ref_split=args.ref_split,
        allow_test_unlock=args.allow_test_unlock,
        save_samples=args.save_samples,
        compare_sde=args.compare_sde, inception_weights=args.inception_weights,
        cifar_root=args.cifar_root, checkpoints=args.steps,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
