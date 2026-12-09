"""Canonical CLI launcher for DATA 8014 diffusion training-dynamics experiments.

Usage:
    python scripts/run_exp.py --config configs/smoke_test.yaml
    CUDA_VISIBLE_DEVICES=0 python scripts/run_exp.py --config configs/pilot_exp1_gauss.yaml --resume
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.cifar10 import build_cifar10_splits
from src.data.synthetic import build_synthetic_splits, make_synthetic_distribution
from src.engine.trainer import train_denoiser
from src.models import M2aFixedHermiteDenoiser, build_model
from src.utils.noise import get_domain_sigma_bounds
from src.utils.seed import set_seed


def _resolve_device(device_arg: str | None) -> torch.device:
    if device_arg is None or device_arg.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _instantiate_model_from_cfg(
    cfg: Mapping[str, Any],
    splits: Mapping[str, Any],
    dist: Any,
) -> torch.nn.Module:
    model_cfg = dict(cfg.get("model", {}))
    noise_cfg = cfg.get("noise", {})
    model_id = str(model_cfg.pop("id", "m3")).strip().lower()

    if model_id in ("m5a", "m5b"):
        model_cfg.setdefault("sigma_data", float(noise_cfg.get("sigma_data", 1.0)))
        return build_model(model_id, **model_cfg)

    dim = int(model_cfg.pop("dim", getattr(dist, "dim", 64)))
    sigma_data = float(model_cfg.pop("sigma_data", noise_cfg.get("sigma_data", 1.0)))
    sigma_min = float(noise_cfg.get("sigma_min", 1e-2))
    sigma_max = float(noise_cfg.get("sigma_max", 80.0))
    q_type = str(noise_cfg.get("q_type", "log_uniform"))

    kwargs: dict[str, Any] = {"dim": dim, "sigma_data": sigma_data}

    if model_id in ("m1", "m1_linear"):
        kwargs.update(
            {
                "sigma_min": sigma_min,
                "sigma_max": sigma_max,
                "n_basis": int(model_cfg.get("n_basis", noise_cfg.get("num_bins", 10))),
                "width_scale": float(model_cfg.get("width_scale", 1.0)),
                "q_type": q_type,
                "init_std": float(model_cfg.get("init_std", 0.0)),
            }
        )
    elif model_id in ("m2a", "m2a_hermite"):
        rank = int(model_cfg.get("rank", 8))
        train_x = splits.get("train", None)
        if train_x is None:
            # Population stream (N=inf): fit PCA on deterministic training-only draw or dist eigenbasis
            pca_components = dist.U[:, :rank].to(torch.float32)
            pca_eigenvalues = dist.eigvals[:rank].to(torch.float32)
            pca_mean = torch.zeros(dim, dtype=torch.float32)
        else:
            pca_components, pca_eigenvalues, pca_mean = M2aFixedHermiteDenoiser.fit_pca(train_x, rank=rank)
        kwargs.update(
            {
                "sigma_min": sigma_min,
                "sigma_max": sigma_max,
                "n_basis": int(model_cfg.get("n_basis", noise_cfg.get("num_bins", 10))),
                "width_scale": float(model_cfg.get("width_scale", 1.0)),
                "q_type": q_type,
                "rank": rank,
                "pca_components": pca_components,
                "pca_eigenvalues": pca_eigenvalues,
                "pca_mean": pca_mean,
                "init_std": float(model_cfg.get("init_std", 0.0)),
            }
        )
    elif model_id in ("m2b", "m2b_frozen_mlp"):
        kwargs.update(
            {
                "width": int(model_cfg.get("width", 256)),
                "n_hidden_layers": int(model_cfg.get("n_hidden_layers", 3)),
                "time_dim": int(model_cfg.get("time_dim", 64)),
                "seed": int(model_cfg.get("trunk_seed", cfg.get("experiment", {}).get("seed", 42))),
                "init_std": float(model_cfg.get("init_std", 0.0)),
            }
        )
    elif model_id in ("m3", "m3_mlp"):
        kwargs.update(
            {
                "width": int(model_cfg.get("width", 256)),
                "depth": int(model_cfg.get("depth", 4)),
                "time_dim": int(model_cfg.get("time_dim", 64)),
            }
        )
    elif model_id in ("m4", "m4_decoupled_mlp"):
        kwargs.update(
            {
                "width": int(model_cfg.get("width", 256)),
                "depth": int(model_cfg.get("depth", 4)),
                "time_dim": int(model_cfg.get("time_dim", 64)),
                "sigma_min": sigma_min,
                "sigma_max": sigma_max,
                "cutoffs": model_cfg.get("cutoffs", None),
            }
        )
    else:
        kwargs.update(model_cfg)

    model = build_model(model_id, **kwargs)
    if model_id in ("m1", "m1_linear") and "basis_adjacent_mix" in model_cfg:
        size = model.basis.n_basis
        mixing = torch.eye(size, dtype=torch.float64)
        mixing += float(model_cfg["basis_adjacent_mix"]) * torch.eye(size, dtype=torch.float64).roll(1, dims=0).tril(-1)
        model = model.with_basis(model.basis.transform_basis(mixing))
    return model


def run_experiment_from_config(
    cfg_or_path: str | Path | Mapping[str, Any],
    device: str | None = None,
    resume: bool = False,
    results_dir: str | Path | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    """Load a YAML config (or dict), build dataset/splits/model, and execute training."""
    if isinstance(cfg_or_path, (str, Path)):
        with Path(cfg_or_path).open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh)
    else:
        cfg = copy.deepcopy(dict(cfg_or_path))

    exp_cfg = cfg.setdefault("experiment", {})
    data_cfg = cfg.setdefault("data", {})
    noise_cfg = cfg.setdefault("noise", {})

    if seed_override is not None:
        exp_cfg["seed"] = int(seed_override)
    seed = int(exp_cfg.get("seed", 0))
    set_seed(seed)

    if results_dir is not None:
        exp_cfg["results_dir"] = str(results_dir)
    elif "results_dir" not in exp_cfg:
        shared_root = os.environ.get("RESULTS_DIR", os.environ.get("DIFF_SHARED_DIR", "results"))
        exp_name = str(exp_cfg.get("name", f"run_seed{seed}"))
        exp_cfg["results_dir"] = str(Path(shared_root) / exp_name)

    domain = str(data_cfg.get("domain", "synthetic")).strip().lower()
    default_smin, default_smax = get_domain_sigma_bounds(domain)
    noise_cfg.setdefault("sigma_min", default_smin)
    noise_cfg.setdefault("sigma_max", default_smax)
    noise_cfg.setdefault("sigma_data", 1.0)
    noise_cfg.setdefault("num_bins", 10)

    splits, dist = load_data(data_cfg, seed)
    model = _instantiate_model_from_cfg(cfg, splits=splits, dist=dist)
    return train_denoiser(cfg, model, splits, dist, _resolve_device(device), resume=resume)


def load_data(data_cfg: Mapping[str, Any], seed: int, *, include_test: bool = False):
    domain = str(data_cfg.get("domain", "synthetic")).strip().lower()
    if domain == "cifar10":
        return build_cifar10_splits(
            data_cfg.get("root", "data/cifar10"), int(data_cfg.get("n_train", 5000)),
            seed, include_test=include_test,
        ), None
    if domain != "synthetic":
        raise ValueError(f"Unknown data domain {domain!r}.")

    dist_name = str(data_cfg.get("dist", "Gauss-Spec"))
    dist_kwargs: dict[str, Any] = {
        "dim": int(data_cfg.get("dim", 64)),
        "dist_seed": int(data_cfg.get("dist_seed", 0)),
    }
    for opt_key in ("alpha", "rank", "signal_frac", "mu0", "num_components", "between_frac"):
        if opt_key in data_cfg and data_cfg[opt_key] is not None:
            dist_kwargs[opt_key] = data_cfg[opt_key]

    dist = make_synthetic_distribution(dist_name, **dist_kwargs)

    n_train_raw = data_cfg.get("n_train", 5000)
    if isinstance(n_train_raw, str) and n_train_raw.strip().lower() in ("inf", "infinity", "none"):
        n_train: int | float | None = None
    else:
        n_train = n_train_raw

    splits = build_synthetic_splits(
        dist=dist,
        n_train=n_train,
        seed=seed,
        n_val_probe=int(data_cfg.get("n_val_probe", 2000)),
        n_val_target=int(data_cfg.get("n_val_target", 2000)),
        n_val_cal=int(data_cfg.get("n_val_cal", 20000)),
        n_test=int(data_cfg.get("n_test", 10000)),
        max_train_pool=int(data_cfg.get("max_train_pool", 5000)),
        device="cpu",
        dtype=torch.float32,
    )

    return splits, dist


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a DATA 8014 diffusion training-dynamics experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML experiment config.")
    parser.add_argument("--device", type=str, default="auto", help="Device (e.g. 'cuda:0', 'cpu', or 'auto').")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in results_dir.")
    parser.add_argument("--results-dir", type=str, default=None, help="Override output results directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional integer seed override.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_experiment_from_config(
        cfg_or_path=args.config,
        device=args.device,
        resume=args.resume,
        results_dir=args.results_dir,
        seed_override=args.seed,
    )
    print(
        json.dumps(
            {
                "run_dir": summary["run_dir"],
                "final_step": summary["final_step"],
                "seed": summary["seed"],
                "final_R_star": summary["final_metrics"].get("R_star"),
                "final_val_loss_wtrain": summary["final_metrics"].get("val_loss_wtrain"),
                "n_probes": len(summary["probe_files"]),
                "n_ckpts": len(summary["ckpt_files"]),
                "kurtosis_rmse": summary["kurtosis_rmse"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
