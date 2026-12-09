"""Unified Rev. 3 diffusion denoiser trainer with inline FP32 Exp 2 probes and checkpoint resume.

Conforms to Rev. 3 docs/EXPERIMENTAL_SPEC.md (§2, §4.2, §5.2):
- Exact 1/(2d) F-space normalized weighting (E_q[w_F] == 1) and cancellation-free FP32 F_target.
- Supports full_gd, sgd, adam, and adamw with constant LR, zero WD/clipping in Core.
- Dense scalar & grouped-mode logging every `log_every` steps to CSV + Parquet (when pyarrow available),
  tracking both w_train-matched val loss and w_eval=1/c_out^2-weighted R_* (plus low/mid/high bands).
- Model-only `.pt` checkpoints at preset log-early + linear-late probe steps (no per-ckpt optimizer
  states on disk), plus a single overwritten `resume_latest.pt` for exact `--resume`.
- Inline FP32 Exp 2 probe execution (eager mode on `model._orig_mod`) with pre-registered forecasts.
"""

from __future__ import annotations

import csv
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.data.cifar10 import radial_dct_modes
from src.engine.sampler import heun_ode_sample
from src.probes.exp1_modes import (
    evaluate_kurtosis_rmse,
    evaluate_mode_risks,
    evaluate_nonlinear_residual,
    extract_acquisition_times,
)
from src.probes.exp2_influence import _forward_d_and_f, _model_supports_return_f, run_inline_exp2_probe
from src.utils.noise import (
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    get_noise_bins,
    q_density_ratio,
    sample_sigma,
    sample_sigma_in_bin,
    weight_f,
    weighted_loss,
)
from src.utils.seed import derive_seed, make_torch_generator, set_seed


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _should_log_step(
    step: int,
    total_steps: int,
    log_every: int,
    early_log_phases: Sequence[tuple[int, int]] = (),
) -> bool:
    """Return True if `step` is on the canonical `log_every` grid or an early fine-logging phase."""
    if step == 0 or step == total_steps or (step % log_every == 0):
        return True
    for until_s, stride_s in early_log_phases:
        if step <= until_s:
            return (step % stride_s) == 0
    return False


def build_default_probe_steps(total_steps: int, log_every: int = 500, n_ckpts: int = 16) -> list[int]:
    """Build log-early + linear-late probe checkpoints aligned to multiples of `log_every`."""
    total = int(total_steps)
    stride = max(1, int(log_every))
    if total <= stride:
        return sorted({0, total})

    # Combine log-spaced early points (first 30%) and linear late points
    n_early = max(3, n_ckpts // 3)
    n_late = max(3, n_ckpts - n_early)
    early_end = max(stride, int(round((0.25 * total) / stride)) * stride)
    early_raw = np.geomspace(stride, max(stride, early_end), num=n_early)
    late_raw = np.linspace(early_end, total, num=n_late)

    steps = {0, total}
    for val in np.concatenate([early_raw, late_raw]):
        snapped = int(round(float(val) / stride)) * stride
        snapped = max(0, min(total, snapped))
        steps.add(snapped)
    return sorted(steps)


def _save_records_csv_and_parquet(rows: list[dict[str, Any]], base_path: Path) -> dict[str, str]:
    """Save list of scalar dicts to CSV (always) and Parquet (when pandas+pyarrow available)."""
    out_paths: dict[str, str] = {}
    csv_path = base_path.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        out_paths["csv"] = str(csv_path)

        try:
            import pandas as pd

            df = pd.DataFrame(rows)
            pq_path = base_path.with_suffix(".parquet")
            df.to_parquet(pq_path, index=False)
            out_paths["parquet"] = str(pq_path)
        except Exception:
            pass
    return out_paths


def _save_probe_npz(probe_res: Mapping[str, Any], out_path: Path) -> None:
    """Persist structured Exp 2 probe arrays into a compact compressed .npz file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "mode_names": np.asarray(probe_res["mode_names"], dtype=str),
        "sigma_edges": np.asarray(probe_res["sigma_edges"], dtype=np.float64),
        "sigma_centers": np.asarray(probe_res["sigma_centers"], dtype=np.float64),
        "q_probs": np.asarray(probe_res["q_probs"], dtype=np.float64),
        "base_val_L_eval": np.asarray(probe_res["base_val_L_eval"], dtype=np.float64),
        "base_val_L_wtrain": np.asarray(probe_res["base_val_L_wtrain"], dtype=np.float64),
        "base_train_L_eval": np.asarray(probe_res["base_train_L_eval"], dtype=np.float64),
        "base_train_L_wtrain": np.asarray(probe_res["base_train_L_wtrain"], dtype=np.float64),
        "base_val_Q": np.asarray(probe_res["base_val_Q"], dtype=np.float64),
        "base_train_Q": np.asarray(probe_res["base_train_Q"], dtype=np.float64),
        "delta_L_val_eval_emp": np.asarray(probe_res["delta_L_val_eval_emp"], dtype=np.float64),
        "delta_L_val_wtrain_emp": np.asarray(probe_res["delta_L_val_wtrain_emp"], dtype=np.float64),
        "delta_L_train_eval_emp": np.asarray(probe_res["delta_L_train_eval_emp"], dtype=np.float64),
        "delta_L_train_wtrain_emp": np.asarray(probe_res["delta_L_train_wtrain_emp"], dtype=np.float64),
        "I_val_emp": np.asarray(probe_res["I_val_emp"], dtype=np.float64),
        "I_train_emp": np.asarray(probe_res["I_train_emp"], dtype=np.float64),
        "delta_L_val_eval_jvp": np.asarray(probe_res["delta_L_val_eval_jvp"], dtype=np.float64),
        "delta_L_val_wtrain_jvp": np.asarray(probe_res["delta_L_val_wtrain_jvp"], dtype=np.float64),
        "delta_L_train_eval_jvp": np.asarray(probe_res["delta_L_train_eval_jvp"], dtype=np.float64),
        "delta_L_train_wtrain_jvp": np.asarray(probe_res["delta_L_train_wtrain_jvp"], dtype=np.float64),
        "I_val_jvp": np.asarray(probe_res["I_val_jvp"], dtype=np.float64),
        "I_train_jvp": np.asarray(probe_res["I_train_jvp"], dtype=np.float64),
        "v_hat_val_emp": np.asarray(probe_res["v_hat_val_emp"], dtype=np.float64),
        "v_hat_val_jvp": np.asarray(probe_res["v_hat_val_jvp"], dtype=np.float64),
    }
    iv_dict = probe_res.get("intervention_forecasts", {})
    iv_names = sorted(iv_dict.keys())
    arrays["intervention_names"] = np.asarray(iv_names, dtype=str)
    for iv_name in iv_names:
        iv_data = iv_dict[iv_name]
        safe = iv_name.replace("/", "_").replace(" ", "_")
        arrays[f"iv_{safe}_q_probs"] = np.asarray(iv_data["q_probs"], dtype=np.float64)
        arrays[f"iv_{safe}_v_hat_val_emp"] = np.asarray(iv_data["v_hat_val_emp"], dtype=np.float64)
        arrays[f"iv_{safe}_v_hat_val_jvp"] = np.asarray(iv_data["v_hat_val_jvp"], dtype=np.float64)
        arrays[f"iv_{safe}_delta_L_val_eval_emp"] = np.asarray(iv_data["delta_L_val_eval_emp"], dtype=np.float64)
        arrays[f"iv_{safe}_delta_L_val_eval_jvp"] = np.asarray(iv_data["delta_L_val_eval_jvp"], dtype=np.float64)

    np.savez_compressed(out_path, **arrays)


def _build_fixed_stratified_eval_batch(
    pool: torch.Tensor,
    n_eval: int,
    num_bins: int,
    sigma_min: float,
    sigma_max: float,
    sigma_data: float,
    dist: Any,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build a fixed, bin-stratified FP32 evaluation batch for noise-free checkpoint tracking."""
    n_total = min(int(n_eval), int(pool.shape[0]))
    per_bin = max(1, n_total // num_bins)
    x0_list: list[torch.Tensor] = []
    s_list: list[torch.Tensor] = []
    e_list: list[torch.Tensor] = []

    for b in range(num_bins):
        gen = make_torch_generator(derive_seed(seed, "fixed_eval_bin", b), "cpu")
        if per_bin <= pool.shape[0]:
            idx = torch.randperm(pool.shape[0], generator=gen)[:per_bin]
        else:
            idx = torch.randint(0, pool.shape[0], (per_bin,), generator=gen)
        x0_b = pool[idx.to(pool.device)].to(device=device, dtype=torch.float32)
        s_b = sample_sigma_in_bin(
            b,
            per_bin,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            num_bins=num_bins,
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        e_b = torch.randn(x0_b.shape, generator=gen, device="cpu", dtype=torch.float32).to(device=device)
        x0_list.append(x0_b)
        s_list.append(s_b)
        e_list.append(e_b)

    x0_all = torch.cat(x0_list, dim=0)
    s_all = torch.cat(s_list, dim=0)
    e_all = torch.cat(e_list, dim=0)
    s_view = s_all.view(-1, *([1] * (x0_all.ndim - 1)))
    x_sigma_all = x0_all + s_view * e_all

    if dist is not None and hasattr(dist, "posterior_mean"):
        m_star_all = dist.posterior_mean(x_sigma_all, s_all).to(device=device, dtype=torch.float32)
    else:
        m_star_all = None

    return {
        "x0": x0_all,
        "sigma": s_all,
        "eps": e_all,
        "x_sigma": x_sigma_all,
        "m_star": m_star_all,
    }


def _eval_wtrain_loss_fp32(
    model: torch.nn.Module,
    batch: Mapping[str, torch.Tensor],
    w_f_fn: Any,
    q_type: str,
    sigma_min: float,
    sigma_max: float,
    sigma_data: float,
    num_bins: int,
    q_probs: Sequence[float] | None = None,
    micro_batch_size: int | None = None,
) -> float:
    """Evaluate exact w_train-weighted denoising loss on a q_0-stratified batch via importance weight."""
    raw_model = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()
    device = batch["x0"].device
    ctx = torch.amp.autocast(device_type="cuda", enabled=False) if device.type == "cuda" else nullcontext()
    try:
        with torch.no_grad(), ctx:
            x0 = batch["x0"]
            sigma = batch["sigma"]
            eps = batch["eps"]
            x_sigma = batch["x_sigma"]
            micro_bs = micro_batch_size or len(x_sigma)
            pred_f = torch.cat([
                _forward_d_and_f(raw_model, x, s, sigma_data=sigma_data)[1]
                for x, s in zip(x_sigma.split(micro_bs), sigma.split(micro_bs), strict=True)
            ])
            wf = w_f_fn(sigma).to(device=device, dtype=torch.float32).reshape(-1)
            q_ratio = q_density_ratio(
                q_num=q_type,
                q_den="log_uniform",
                sigma=sigma,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                num_bins=num_bins,
                q_num_probs=q_probs,
            ).to(device=device, dtype=torch.float32).reshape(-1)
            loss_val = weighted_loss(
                pred_x0=None,
                x0=x0,
                sigma=sigma,
                w_f=wf * q_ratio,
                mode="f",
                pred_f=pred_f,
                eps=eps,
                sigma_data=sigma_data,
                reduction="mean",
            )
            return float(loss_val.item())
    finally:
        if was_training:
            raw_model.train()


def _build_optimizer(model: torch.nn.Module, optim_cfg: Mapping[str, Any]) -> tuple[torch.optim.Optimizer, str, float]:
    opt_type = str(optim_cfg.get("type", "adam")).strip().lower()
    lr = float(optim_cfg.get("lr", 1e-3))
    wd = float(optim_cfg.get("weight_decay", 0.0))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has zero trainable parameters.")

    if opt_type in ("full_gd", "gd", "sgd"):
        momentum = float(optim_cfg.get("momentum", 0.0))
        opt = torch.optim.SGD(trainable_params, lr=lr, momentum=momentum, weight_decay=wd)
    elif opt_type == "adam":
        betas_raw = optim_cfg.get("betas", [0.9, 0.999])
        betas = (float(betas_raw[0]), float(betas_raw[1]))
        eps = float(optim_cfg.get("eps", 1e-8))
        opt = torch.optim.Adam(trainable_params, lr=lr, betas=betas, eps=eps, weight_decay=wd)
    elif opt_type == "adamw":
        betas_raw = optim_cfg.get("betas", [0.9, 0.999])
        betas = (float(betas_raw[0]), float(betas_raw[1]))
        eps = float(optim_cfg.get("eps", 1e-8))
        opt = torch.optim.AdamW(trainable_params, lr=lr, betas=betas, eps=eps, weight_decay=wd)
    else:
        raise ValueError(f"Unsupported optimizer type {opt_type!r}. Expected full_gd|gd|sgd|adam|adamw.")
    return opt, opt_type, lr


def _load_existing_csv(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            parsed: dict[str, Any] = {}
            for k, v in row.items():
                if v is None or v == "":
                    parsed[k] = float("nan")
                else:
                    try:
                        fv = float(v)
                        parsed[k] = int(fv) if (k == "step" and fv.is_integer()) else fv
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
    return rows


def train_denoiser(
    cfg: Mapping[str, Any],
    model: torch.nn.Module,
    splits: Mapping[str, Any],
    dist: Any,
    device: torch.device | str,
    resume: bool = False,
) -> dict[str, Any]:
    """Train a diffusion denoiser under unified 1/(2d) F-space normalized weighting.

    Args:
        cfg: Nested experiment configuration dict (see `configs/smoke_test.yaml`).
        model: Denoiser nn.Module (`M1`..`M4`, or compatible EDM model).
        splits: Dict from `build_synthetic_splits` with keys `train`, `val_probe`,
            `val_target`, `val_cal`, `test`, optional `checksums`.
        dist: SyntheticDistribution instance (or None for natural-image runs).
        device: Target torch device (`'cpu'`, `'cuda:0'`, etc.).
        resume: If True, resume from `resume_latest.pt` (or latest `ckpt_step_*.pt`) in `run_dir`.

    Returns:
        Dictionary with paths to saved logs/probes/checkpoints, final metrics,
        acquisition times, nonlinear residual summary, and optional sampled kurtosis RMSE.
    """
    dev = torch.device(device)
    exp_cfg = cfg.get("experiment", {})
    noise_cfg = dict(cfg.get("noise", {}))
    optim_cfg = cfg.get("optim", {})
    log_cfg = cfg.get("logging", {})
    probe_cfg = cfg.get("probe", {})
    eval_cfg = cfg.get("eval", {})

    seed = int(exp_cfg.get("seed", 0))
    set_seed(seed)

    results_root = Path(exp_cfg.get("results_dir", os.environ.get("RESULTS_DIR", "results/default_run")))
    run_dir = results_root
    ckpt_dir = run_dir / "ckpts"
    probe_dir = run_dir / "probes"
    run_dir.mkdir(parents=True, exist_ok=True)
    if bool(log_cfg.get("save_checkpoints", True)):
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if bool(probe_cfg.get("enabled", True)):
        probe_dir.mkdir(parents=True, exist_ok=True)

    sigma_min = float(noise_cfg.get("sigma_min", SYNTHETIC_SIGMA_MIN))
    sigma_max = float(noise_cfg.get("sigma_max", SYNTHETIC_SIGMA_MAX))
    sigma_data = float(noise_cfg.get("sigma_data", 1.0))
    num_bins = int(noise_cfg.get("num_bins", NUM_NOISE_BINS))
    q_type = str(noise_cfg.get("q_type", "log_uniform"))
    w_type = str(noise_cfg.get("w_type", "edm"))
    qw_target_q = noise_cfg.get("qw_target_q", None)
    q_probs_cfg = noise_cfg.get("q_probs", None)
    qw_target_probs_cfg = noise_cfg.get("qw_target_probs", None)

    noise_cfg_full: dict[str, Any] = {
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "sigma_data": sigma_data,
        "num_bins": num_bins,
        "q_type": q_type,
        "w_type": w_type,
        "qw_target_q": qw_target_q,
        "q_probs": q_probs_cfg,
        "qw_target_probs": qw_target_probs_cfg,
    }

    def w_f_fn(sig: torch.Tensor) -> torch.Tensor:
        return weight_f(
            w_type=w_type,
            q_type=q_type,
            sigma=sig,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
            qw_target_q=qw_target_q,
            num_bins=num_bins,
            q_probs=q_probs_cfg,
            qw_target_probs=qw_target_probs_cfg,
        )

    sigma_edges, sigma_centers = get_noise_bins(
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        num_bins=num_bins,
        device=dev,
        dtype=torch.float32,
    )

    model = model.to(dev)
    optimizer, opt_type, lr = _build_optimizer(model, optim_cfg)

    total_steps = int(optim_cfg.get("total_steps", 1000))
    batch_size = int(optim_cfg.get("batch_size", 64))
    log_every = max(1, int(log_cfg.get("log_every", 500)))
    raw_early_phases = log_cfg.get("early_log_phases", None)
    early_log_phases: list[tuple[int, int]] = []
    if raw_early_phases:
        for pair in raw_early_phases:
            until_s, stride_s = int(pair[0]), max(1, int(pair[1]))
            if until_s > 0:
                early_log_phases.append((until_s, stride_s))
        early_log_phases.sort(key=lambda x: x[0])
    raw_probe_steps = log_cfg.get("probe_steps", None)
    if raw_probe_steps is None:
        probe_steps = build_default_probe_steps(total_steps=total_steps, log_every=log_every)
    else:
        probe_steps = sorted({int(s) for s in raw_probe_steps if 0 <= int(s) <= total_steps})
    probe_step_set = set(probe_steps)

    mp_mode = str(optim_cfg.get("mixed_precision", "none")).strip().lower()
    use_amp = dev.type == "cuda" and mp_mode in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if mp_mode == "bf16" else torch.float16
    use_scaler = dev.type == "cuda" and mp_mode == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if dev.type == "cuda" else None

    train_pool: torch.Tensor | None = splits.get("train", None)
    val_probe_pool: torch.Tensor = splits["val_probe"]
    val_target_pool: torch.Tensor = splits["val_target"]
    n_train_effective = float(train_pool.shape[0]) if train_pool is not None else float("inf")

    if dist is not None and hasattr(dist, "grouped_modes"):
        modes_V = dist.grouped_modes(device=dev, dtype=torch.float32)
    elif val_target_pool.ndim == 4 and val_target_pool.shape[1:] == (3, 32, 32):
        modes_V = radial_dct_modes(dev)
    else:
        dim_fallback = int(val_target_pool.reshape(val_target_pool.shape[0], -1).shape[1])
        modes_V = {"all": torch.eye(dim_fallback, device=dev, dtype=torch.float32)}

    eval_bs = int(eval_cfg.get("eval_batch_size", 1024))
    eval_micro_bs = eval_cfg.get("micro_batch_size")
    fixed_train_batch = None
    if eval_cfg.get("track_train_loss", False) and train_pool is not None:
        fixed_train_batch = _build_fixed_stratified_eval_batch(
            train_pool, eval_bs, num_bins, sigma_min, sigma_max, sigma_data,
            None, derive_seed(seed, "trainer_train_eval"), dev,
        )

    def _matched_loss(batch):
        return _eval_wtrain_loss_fp32(
            model, batch, w_f_fn, q_type, sigma_min, sigma_max, sigma_data, num_bins,
            q_probs=q_probs_cfg, micro_batch_size=eval_micro_bs,
        )

    vt_eval_batch = _build_fixed_stratified_eval_batch(
        val_target_pool,
        n_eval=eval_bs,
        num_bins=num_bins,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        sigma_data=sigma_data,
        dist=dist,
        seed=derive_seed(seed, "trainer_val_target_eval"),
        device=dev,
    )
    vp_eval_batch = _build_fixed_stratified_eval_batch(
        val_probe_pool,
        n_eval=eval_bs,
        num_bins=num_bins,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        sigma_data=sigma_data,
        dist=dist,
        seed=derive_seed(seed, "trainer_val_probe_eval"),
        device=dev,
    )

    metrics_rows: list[dict[str, Any]] = []
    probe_summary_rows: list[dict[str, Any]] = []
    val_target_evb_history: list[dict[str, Any]] = []
    val_probe_evb_history: list[dict[str, Any]] = []
    ckpt_files: list[str] = []
    probe_files: list[str] = []

    start_step = 0
    fork_source = exp_cfg.get("fork_from")
    step_gen = make_torch_generator(derive_seed(seed, "train_loop"), "cpu")

    # Optional resume from latest checkpoint
    do_resume = bool(resume or cfg.get("resume", False))
    if do_resume:
        resume_file = ckpt_dir / "resume_latest.pt"
        if resume_file.exists():
            state = torch.load(resume_file, map_location=dev, weights_only=False)
            raw_m = getattr(model, "_orig_mod", model)
            raw_m.load_state_dict(state["model_state_dict"])
            if "optimizer_state_dict" in state and state["optimizer_state_dict"] is not None:
                optimizer.load_state_dict(state["optimizer_state_dict"])
            start_step = int(state["step"])
            if start_step > total_steps:
                raise ValueError(f"Checkpoint step {start_step} exceeds requested step {total_steps}.")
            if use_scaler and state.get("scaler_state"):
                scaler.load_state_dict(state["scaler_state"])
            if "gen_state" in state and state["gen_state"] is not None:
                step_gen.set_state(state["gen_state"].cpu())
            metrics_rows = _load_existing_csv(run_dir / "metrics.csv")
            metrics_rows = [r for r in metrics_rows if int(r.get("step", -1)) <= start_step]
            probe_summary_rows = _load_existing_csv(run_dir / "probe_summary.csv")
            probe_summary_rows = [r for r in probe_summary_rows if int(r.get("step", -1)) <= start_step]
        else:
            existing_ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
            if existing_ckpts:
                latest = existing_ckpts[-1]
                state = torch.load(latest, map_location=dev, weights_only=False)
                raw_m = getattr(model, "_orig_mod", model)
                raw_m.load_state_dict(state["model_state_dict"])
                start_step = int(state["step"])
                metrics_rows = _load_existing_csv(run_dir / "metrics.csv")
                metrics_rows = [r for r in metrics_rows if int(r.get("step", -1)) <= start_step]
                probe_summary_rows = _load_existing_csv(run_dir / "probe_summary.csv")
                probe_summary_rows = [r for r in probe_summary_rows if int(r.get("step", -1)) <= start_step]

        if start_step > 0:
            ckpt_files = sorted(str(p) for p in ckpt_dir.glob("ckpt_step_*.pt"))
            probe_files = sorted(str(p) for p in probe_dir.glob("probe_step_*.npz"))
            mc_path = run_dir / "mode_curves.npz"
            if resume_file.exists() and "val_target_history" in state:
                val_target_evb_history = state["val_target_history"]
                val_probe_evb_history = state["val_probe_history"]
            elif mc_path.exists():
                mc_data = np.load(mc_path, allow_pickle=False)
                prev_steps = mc_data["steps"]
                prev_modes = [str(m) for m in mc_data["mode_names"].tolist()]
                for idx_s, st_val in enumerate(prev_steps.tolist()):
                    if int(st_val) <= start_step:
                        val_target_evb_history.append(
                            {
                                "step": int(st_val),
                                "E_vb": {
                                    m: mc_data["val_target_E_vb"][idx_s, mi].tolist()
                                    for mi, m in enumerate(prev_modes)
                                },
                                "R_star_per_bin": mc_data["val_target_R_star_per_bin"][idx_s].tolist(),
                            }
                        )
                        val_probe_evb_history.append(
                            {
                                "step": int(st_val),
                                "E_vb": {
                                    m: mc_data["val_probe_E_vb"][idx_s, mi].tolist()
                                    for mi, m in enumerate(prev_modes)
                                },
                                "R_star_per_bin": mc_data["val_probe_R_star_per_bin"][idx_s].tolist(),
                            }
                        )

    if fork_source and not (do_resume and (ckpt_dir / "resume_latest.pt").exists()):
        state = torch.load(fork_source, map_location=dev, weights_only=True)
        if state["seed"] != seed or state["split_checksums"] != splits.get("checksums", {}):
            raise ValueError("Fork seed or splits differ from the parent.")
        start_step = int(state["step"])
        if not 0 < start_step < total_steps:
            raise ValueError("Fork step must precede the end step.")
        getattr(model, "_orig_mod", model).load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        step_gen.set_state(state["gen_state"].cpu())
        if use_scaler and state.get("scaler_state"):
            scaler.load_state_dict(state["scaler_state"])

    def _log_step(step: int, last_train_loss: float) -> dict[str, Any]:
        epoch_val = (
            (float(step) * float(batch_size) / n_train_effective)
            if math.isfinite(n_train_effective) and n_train_effective > 0
            else float("nan")
        )
        vt_res = evaluate_mode_risks(
            model=model,
            x0=vt_eval_batch["x0"],
            sigma=vt_eval_batch["sigma"],
            eps=vt_eval_batch["eps"],
            m_star=vt_eval_batch["m_star"],
            modes_V=modes_V,
            w_eval_fn=None,
            sigma_edges=sigma_edges,
            sigma_data=sigma_data,
            micro_batch_size=eval_micro_bs,
        )
        vp_res = evaluate_mode_risks(
            model=model,
            x0=vp_eval_batch["x0"],
            sigma=vp_eval_batch["sigma"],
            eps=vp_eval_batch["eps"],
            m_star=vp_eval_batch["m_star"],
            modes_V=modes_V,
            w_eval_fn=None,
            sigma_edges=sigma_edges,
            sigma_data=sigma_data,
            micro_batch_size=eval_micro_bs,
        )
        vt_loss_wtr = _matched_loss(vt_eval_batch)
        vp_loss_wtr = _matched_loss(vp_eval_batch)

        row: dict[str, Any] = {
            "step": int(step),
            "is_canonical_grid": int((step % log_every == 0) or (step == total_steps)),
            "epoch": float(epoch_val),
            "train_loss": float(last_train_loss),
            "val_loss_wtrain": float(vt_loss_wtr),
            "val_probe_loss_wtrain": float(vp_loss_wtr),
            "R_star": float(vt_res["R_star"]),
            "R_star_low": float(vt_res["R_star_low"]),
            "R_star_mid": float(vt_res["R_star_mid"]),
            "R_star_high": float(vt_res["R_star_high"]),
            "val_probe_R_star": float(vp_res["R_star"]),
        }
        if fixed_train_batch is not None:
            row["train_loss_wtrain_fixed"] = _matched_loss(fixed_train_batch)
        for m_name, val in vt_res["E_v"].items():
            row[f"E_v_{m_name}"] = float(val)
        for m_name, val in vp_res["E_v"].items():
            row[f"val_probe_E_v_{m_name}"] = float(val)

        metrics_rows.append(row)
        val_target_evb_history.append({"step": int(step), "E_vb": vt_res["E_vb"], "R_star_per_bin": vt_res["R_star_per_bin"]})
        val_probe_evb_history.append({"step": int(step), "E_vb": vp_res["E_vb"], "R_star_per_bin": vp_res["R_star_per_bin"]})
        return row

    fork_steps = set(log_cfg.get("fork_steps", ()))

    def _training_state(step: int) -> dict[str, Any]:
        raw_m = getattr(model, "_orig_mod", model)
        return {
            "step": step,
            "seed": seed,
            "split_checksums": splits.get("checksums", {}),
            "model_state_dict": raw_m.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "gen_state": step_gen.get_state(),
            "scaler_state": scaler.state_dict() if use_scaler else None,
        }

    def _handle_checkpoint_and_probe(step: int) -> None:
        raw_m = getattr(model, "_orig_mod", model)
        if bool(log_cfg.get("save_checkpoints", True)):
            # Raw model weights ONLY (zero optimizer state disk bloat per ckpt)
            ckpt_path = ckpt_dir / f"ckpt_step_{step:07d}.pt"
            torch.save(
                {
                    "step": int(step),
                    "seed": int(seed),
                    "model_state_dict": {k: v.detach().cpu() for k, v in raw_m.state_dict().items()},
                    "split_checksums": splits.get("checksums", {}),
                    "cfg": dict(cfg),
                },
                ckpt_path,
            )
            ckpt_files.append(str(ckpt_path))

        if bool(probe_cfg.get("enabled", True)):
            probe_bs = int(probe_cfg.get("probe_batch_size", 512))
            probe_mbs = probe_cfg.get("probe_micro_bs", None)
            probe_eval_bs = probe_cfg.get("eval_batch_size", None)
            prereg_iv = probe_cfg.get("preregistered_interventions", None)

            probe_res = run_inline_exp2_probe(
                model=model,
                optimizer=optimizer,
                opt_type=opt_type,
                lr=lr,
                train_pool=train_pool,
                val_probe_pool=val_probe_pool,
                dist_or_mstar=dist,
                modes_V=modes_V,
                noise_cfg=noise_cfg_full,
                w_f_fn=w_f_fn,
                preregistered_interventions=prereg_iv,
                probe_batch_size=probe_bs,
                probe_micro_bs=int(probe_mbs) if probe_mbs is not None else None,
                eval_batch_size=int(probe_eval_bs) if probe_eval_bs is not None else None,
                eval_micro_bs=probe_cfg.get("eval_micro_bs"),
                seed=derive_seed(seed, "inline_probe", step),
            )
            npz_path = probe_dir / f"probe_step_{step:07d}.npz"
            _save_probe_npz(probe_res, npz_path)
            probe_files.append(str(npz_path))

            p_row: dict[str, Any] = {
                "step": int(step),
                "adam_precond_initialized": int(bool(probe_res.get("adam_precond_initialized", False))),
                "r_star_vel_emp": float(probe_res["r_star_vel_emp"]),
                "r_star_vel_jvp": float(probe_res["r_star_vel_jvp"]),
                "overfit_inner_wtrain": float(probe_res["overfit_inner_wtrain"]),
                "overfit_inner_weval": float(probe_res["overfit_inner_weval"]),
                "baseline2_mean_offdiag_cos": float(probe_res["baseline2_mean_offdiag_cos"]),
                "baseline2_scalar_train_vel": float(probe_res["baseline2_scalar_train_vel"]),
                "baseline2_train_loss": float(probe_res["baseline2_train_loss"]),
            }
            for k, v in probe_res.get("live_adam_diag", {}).items():
                p_row[k] = float(v)
            for iv_name, iv_data in probe_res.get("intervention_forecasts", {}).items():
                safe = iv_name.replace("/", "_").replace(" ", "_")
                p_row[f"iv_{safe}_r_star_vel_emp"] = float(iv_data["r_star_vel_emp"])
                p_row[f"iv_{safe}_r_star_vel_jvp"] = float(iv_data["r_star_vel_jvp"])
            probe_summary_rows.append(p_row)

        _save_records_csv_and_parquet(probe_summary_rows, run_dir / "probe_summary")
        if step in fork_steps:
            _atomic_torch_save(_training_state(step), ckpt_dir / f"fork_step_{step:07d}.pt")
        if bool(log_cfg.get("save_checkpoints", True)) and bool(log_cfg.get("save_resume_state", True)):
            _atomic_torch_save(
                dict(_training_state(step), val_target_history=val_target_evb_history,
                     val_probe_history=val_probe_evb_history),
                ckpt_dir / "resume_latest.pt",
            )

    # Step 0 evaluation & probe (unless resuming past step 0)
    last_train_loss = float("nan")
    if not metrics_rows:
        _log_step(start_step, last_train_loss=last_train_loss)
    if start_step == 0:
        if 0 in probe_step_set:
            _handle_checkpoint_and_probe(0)

    # Main training loop (cache small train_pool on target device to avoid per-step host->device copies)
    train_pool_dev: torch.Tensor | None = None
    if train_pool is not None and (train_pool.numel() * 4 <= 256 * 1024 * 1024):
        train_pool_dev = train_pool.to(device=dev, dtype=torch.float32)

    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp) if dev.type == "cuda" else nullcontext()
    supports_return_f = _model_supports_return_f(getattr(model, "_orig_mod", model))
    model.train()
    for step in range(start_step + 1, total_steps + 1):
        # Sample training batch x0
        if train_pool is None:
            if dist is None:
                raise ValueError("Both splits['train'] and dist are None.")
            x0_batch = dist.sample(batch_size, generator=step_gen, device=dev, dtype=torch.float32)
        elif opt_type in ("full_gd", "gd"):
            x0_batch = train_pool_dev if train_pool_dev is not None else train_pool.to(device=dev, dtype=torch.float32)
        else:
            idx = torch.randint(0, train_pool.shape[0], (batch_size,), generator=step_gen, device="cpu")
            if train_pool_dev is not None:
                x0_batch = train_pool_dev[idx.to(device=dev)]
            else:
                x0_batch = train_pool[idx.to(train_pool.device)].to(device=dev, dtype=torch.float32)

        cur_bs = int(x0_batch.shape[0])
        sigma_b = sample_sigma(
            q_type=q_type,
            n=cur_bs,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            device=dev,
            generator=step_gen,
            num_bins=num_bins,
            q_probs=q_probs_cfg,
            dtype=torch.float32,
        )
        eps_b = torch.randn(x0_batch.shape, generator=step_gen, device="cpu", dtype=torch.float32).to(device=dev)
        s_view = sigma_b.view(-1, *([1] * (x0_batch.ndim - 1)))
        x_sigma_b = x0_batch + s_view * eps_b
        wf_b = w_f_fn(sigma_b).to(device=dev, dtype=torch.float32).reshape(-1)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            if supports_return_f:
                out = model(x_sigma_b, sigma_b, return_f=True)
                pred_f = out[1] if isinstance(out, tuple) else out
                loss = weighted_loss(
                    pred_x0=None,
                    x0=x0_batch,
                    sigma=sigma_b,
                    w_f=wf_b,
                    mode="f",
                    pred_f=pred_f,
                    eps=eps_b,
                    sigma_data=sigma_data,
                    reduction="mean",
                )
            else:
                pred_x0 = model(x_sigma_b, sigma_b)
                if isinstance(pred_x0, tuple):
                    pred_x0 = pred_x0[0]
                loss = weighted_loss(
                    pred_x0=pred_x0,
                    x0=x0_batch,
                    sigma=sigma_b,
                    w_f=wf_b,
                    mode="x0",
                    sigma_data=sigma_data,
                    reduction="mean",
                )

        if use_scaler and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        should_log = _should_log_step(step, total_steps, log_every, early_log_phases)
        should_probe = step in probe_step_set or step in fork_steps
        is_canonical = (step % log_every == 0) or (step == total_steps)
        if should_log:
            last_train_loss = float(loss.detach().item())
            _log_step(step, last_train_loss=last_train_loss)
            if is_canonical or should_probe:
                _save_records_csv_and_parquet(metrics_rows, run_dir / "metrics")
        if should_probe:
            _handle_checkpoint_and_probe(step)

    metrics_paths = _save_records_csv_and_parquet(metrics_rows, run_dir / "metrics")
    probe_summary_paths = _save_records_csv_and_parquet(probe_summary_rows, run_dir / "probe_summary")

    # Save dense per-bin E_vb history for Baseline 3/3b and prospective evaluation
    if val_target_evb_history:
        evb_steps = np.asarray([h["step"] for h in val_target_evb_history], dtype=np.int64)
        mode_names = list(modes_V.keys())
        vt_evb_arr = np.asarray(
            [[h["E_vb"][m] for m in mode_names] for h in val_target_evb_history],
            dtype=np.float64,
        )
        vp_evb_arr = np.asarray(
            [[h["E_vb"][m] for m in mode_names] for h in val_probe_evb_history],
            dtype=np.float64,
        )
        vt_rbin_arr = np.asarray([h["R_star_per_bin"] for h in val_target_evb_history], dtype=np.float64)
        vp_rbin_arr = np.asarray([h["R_star_per_bin"] for h in val_probe_evb_history], dtype=np.float64)
        np.savez_compressed(
            run_dir / "mode_curves.npz",
            steps=evb_steps,
            mode_names=np.asarray(mode_names, dtype=str),
            sigma_edges=sigma_edges.cpu().numpy(),
            sigma_centers=sigma_centers.cpu().numpy(),
            val_target_E_vb=vt_evb_arr,
            val_probe_E_vb=vp_evb_arr,
            val_target_R_star_per_bin=vt_rbin_arr,
            val_probe_R_star_per_bin=vp_rbin_arr,
        )

    # Extract Exp 1 acquisition times from logged val_target curves
    acq_thresholds = tuple(float(t) for t in eval_cfg.get("acquisition_thresholds", [0.5, 0.2]))
    acq_consec = int(eval_cfg.get("acquisition_consecutive", 3))
    logged_steps = [int(r["step"]) for r in metrics_rows]
    mode_curves = {m: [float(r[f"E_v_{m}"]) for r in metrics_rows] for m in modes_V.keys()}
    acquisition_times = extract_acquisition_times(
        mode_curves,
        thresholds=acq_thresholds,
        consecutive=acq_consec,
        steps=logged_steps,
        relative=True,
    )

    # Optional Exp 1 nonlinear residual at discrete bin centers
    nonlinear_residual: dict[str, Any] | None = None
    if bool(eval_cfg.get("run_nonlinear_residual", True)) and dist is not None and hasattr(dist, "Sigma"):
        nl_n = min(int(eval_bs), int(val_target_pool.shape[0]))
        nonlinear_residual = evaluate_nonlinear_residual(
            model=model,
            x0=val_target_pool[:nl_n].to(device=dev, dtype=torch.float32),
            bin_centers=sigma_centers,
            Sigma=dist.Sigma,
            m_star_fn=dist.posterior_mean,
            eps_seed=derive_seed(seed, "nonlinear_residual"),
        )

    # Optional post-train Heun ODE sampling + standardized excess kurtosis RMSE (e.g. smoke test)
    kurtosis_rmse: float | None = None
    if bool(eval_cfg.get("sample_after_train", False)):
        n_gen = int(eval_cfg.get("sample_n", 5000))
        gen_steps = int(eval_cfg.get("sample_steps", 30))
        gen_bs = int(eval_cfg.get("sample_batch_size", 2048))
        dim_val = int(dist.dim) if dist is not None else int(val_target_pool.shape[1])
        s_gen = make_torch_generator(derive_seed(seed, "heun_sample"), "cpu")
        samples = heun_ode_sample(
            model=getattr(model, "_orig_mod", model),
            n_samples=n_gen,
            dim=dim_val,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            num_steps=gen_steps,
            device=dev,
            generator=s_gen,
            batch_size=gen_bs,
        )
        if dist is not None and hasattr(dist, "target_kurtosis") and hasattr(dist, "U"):
            kurtosis_rmse = float(
                evaluate_kurtosis_rmse(
                    samples=samples,
                    target_kurtosis=dist.target_kurtosis(),
                    eigenbasis_U=dist.U,
                )
            )

    summary = {
        "run_dir": str(run_dir),
        "final_step": int(total_steps),
        "seed": int(seed),
        "opt_type": opt_type,
        "early_log_phases": [list(p) for p in early_log_phases],
        "metrics_paths": metrics_paths,
        "probe_summary_paths": probe_summary_paths,
        "ckpt_files": ckpt_files,
        "probe_files": probe_files,
        "final_metrics": metrics_rows[-1] if metrics_rows else {},
        "acquisition_times": acquisition_times,
        "nonlinear_residual": nonlinear_residual,
        "kurtosis_rmse": kurtosis_rmse,
        "split_checksums": splits.get("checksums", {}),
    }
    summary_path = run_dir / "run_summary.json"
    temporary = summary_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    temporary.replace(summary_path)
    return summary
