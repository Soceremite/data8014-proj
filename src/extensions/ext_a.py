"""Shift A Optional Appendix Stress Tests (Rev. 4+ Scale-Up):
  - A+1: 3-Seed Lazy-to-Rich & Mode-Projected NTK Drift (Condition C2)
  - A+2: 3-Seed Optimizer Geometry Spectrum Reshaping (Condition C3)
  - A+3: 3-Seed Cross-Dimension Scaling Law (d in {32, 64, 128})
  - A+4: Condition C1 Curvature-SNR Phase Transition (eta_probe x B_probe x ckpt)

Strictly isolated from Core (`src/extensions/ext_a.py`, outputs in `results/ext_A/`).
Zero evaluation on locked `test` split (uses `train`, `val_probe`, `val_target` only).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.synthetic import build_synthetic_splits, make_synthetic_distribution
from src.engine.sampler import heun_ode_sample
from src.models import M1LinearDenoiser, M2bFrozenMLPDenoiser, M3TrainableMLP, M4DecoupledMLP
from src.probes.exp1_modes import (
    evaluate_kurtosis_rmse,
    evaluate_mode_risks,
    evaluate_nonlinear_residual,
    extract_acquisition_times,
)
from src.probes.exp2_influence import run_inline_exp2_probe
from src.theory.ode_solver import compute_moments, evaluate_trajectory_risk, solve_gd_trajectory, solve_ode_trajectory
from src.utils.noise import (
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    c_in,
    c_out,
    c_skip,
    f_target,
    get_noise_bins,
    q_bin_probs,
    sample_sigma,
    sample_sigma_in_bin,
    weight_f,
    weighted_loss,
)
from src.utils.seed import derive_seed, make_torch_generator, set_seed


class LazyRichScaledWrapper(nn.Module):
    """Chizat-Bach alpha-scaling wrapper: F_alpha(z) = alpha * (F_theta(z) - F_{theta_0}(z))."""

    def __init__(self, base_model: nn.Module, alpha: float = 1.0) -> None:
        super().__init__()
        self.base_model = base_model
        self.alpha = float(alpha)
        self.sigma_data = float(getattr(base_model, "sigma_data", 1.0))

        self.init_model = copy.deepcopy(base_model)
        for p in self.init_model.parameters():
            p.requires_grad_(False)
        self.init_model.eval()

    def forward_F(self, x_sigma: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        f_cur = self.base_model.forward_F(x_sigma, sigma)  # type: ignore[operator]
        with torch.no_grad():
            f_0 = self.init_model.forward_F(x_sigma, sigma)  # type: ignore[operator]
        return self.alpha * (f_cur - f_0)

    def forward(
        self,
        x_sigma: torch.Tensor,
        sigma: torch.Tensor,
        return_f: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        f_out = self.forward_F(x_sigma, sigma)
        s = sigma.reshape(-1).to(device=x_sigma.device, dtype=x_sigma.dtype)
        cs = c_skip(s, self.sigma_data).view(-1, 1)
        co = c_out(s, self.sigma_data).view(-1, 1)
        d_out = cs * x_sigma + co * f_out
        return (d_out, f_out) if return_f else d_out


def _centered_cka(k_mat: np.ndarray, y_vec: np.ndarray) -> float:
    """Linear CKA between symmetric kernel K (n, n) and rank-1 target kernel y y^T."""
    n = k_mat.shape[0]
    y = y_vec.reshape(n, 1).astype(np.float64)
    yc = y - y.mean(axis=0, keepdims=True)
    k64 = k_mat.astype(np.float64)
    kc = k64 - k64.mean(axis=1, keepdims=True) - k64.mean(axis=0, keepdims=True) + k64.mean()
    num = float((yc.T @ kc @ yc).item())
    denom = float(np.linalg.norm(kc, ord="fro") * np.sum(yc * yc))
    if denom <= 1e-18:
        return 0.0
    return float(num / denom)


def _compute_mode_ntk_and_odd_grad(
    model: nn.Module,
    x_sigma: torch.Tensor,
    sigma: torch.Tensor,
    mode_vec: torch.Tensor,
    sigma_data: float = 1.0,
) -> tuple[np.ndarray, torch.Tensor]:
    """Compute per-sample mode-projected NTK K_v = J_v J_v^T and odd-weighted sensitivity vector."""
    was_training = model.training
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    n = int(x_sigma.shape[0])
    v = mode_vec.reshape(-1).to(device=x_sigma.device, dtype=torch.float32)

    try:
        jac_rows: list[torch.Tensor] = []
        for i in range(n):
            xi = x_sigma[i : i + 1]
            si = sigma[i : i + 1]
            d_i = model(xi, si)
            if isinstance(d_i, tuple):
                d_i = d_i[0]
            scalar_i = (d_i.reshape(-1) * v).sum()
            grads_i = torch.autograd.grad(scalar_i, params, retain_graph=False, allow_unused=True)
            flat_i = torch.cat(
                [
                    (g.detach().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1))
                    for g, p in zip(grads_i, params)
                ]
            )
            jac_rows.append(flat_i)
        j_mat = torch.stack(jac_rows, dim=0).to(dtype=torch.float64)
        k_v = (j_mat @ j_mat.T).detach().cpu().numpy()

        d_all = model(x_sigma, sigma)
        if isinstance(d_all, tuple):
            d_all = d_all[0]
        x_tilde = c_in(sigma, sigma_data=sigma_data).view(-1, 1).to(x_sigma.device, x_sigma.dtype) * x_sigma
        odd_scalar = ((x_tilde @ v) * (d_all @ v)).mean()
        g_odd_tuple = torch.autograd.grad(odd_scalar, params, retain_graph=False, allow_unused=True)
        g_odd = torch.cat(
            [
                (g.detach().reshape(-1).to(torch.float64) if g is not None else torch.zeros(p.numel(), device=p.device, dtype=torch.float64))
                for g, p in zip(g_odd_tuple, params)
            ]
        ).cpu()
    finally:
        if was_training:
            model.train()
    return k_v, g_odd


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _aggregate_seed_rows(rows: list[dict[str, Any]], group_key: str, meta_keys: Sequence[str], metric_keys: Sequence[str]) -> list[dict[str, Any]]:
    """Aggregate per-seed dicts into mean + std rows preserving order."""
    order: list[Any] = []
    buckets: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        gk = r[group_key]
        if gk not in buckets:
            buckets[gk] = []
            order.append(gk)
        buckets[gk].append(r)

    agg_rows: list[dict[str, Any]] = []
    for gk in order:
        grp = buckets[gk]
        out: dict[str, Any] = {group_key: gk, "n_seeds": len(grp)}
        for mk in meta_keys:
            if mk in grp[0]:
                out[mk] = grp[0][mk]
        for k in metric_keys:
            vals = [float(x[k]) for x in grp if x.get(k) is not None and math.isfinite(float(x[k]))]
            if vals:
                out[k] = float(np.mean(vals))
                out[f"{k}_std"] = float(np.std(vals, ddof=0))
            else:
                out[k] = None
                out[f"{k}_std"] = None
        agg_rows.append(out)
    return agg_rows


# =============================================================================
# A+1: 3-Seed Lazy-to-Rich & Mode-Projected NTK Drift (Condition C2)
# =============================================================================

def run_ext_a1_lazy_rich(
    out_dir: str | Path = "results/ext_A/a1_lazy_rich",
    device: str = "cuda:0",
    seeds: Sequence[int] = (0, 101, 102),
    total_steps: int = 12000,
    n_ntk_samples: int = 64,
) -> dict[str, Any]:
    """Run 3-seed Appendix A+1: 6 Chizat-Bach scales + 5 widths + M2b lazy baseline."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dist = make_synthetic_distribution("NonGauss-4thPair", dim=64, alpha=1.5, mu0=0.9, dist_seed=0)
    modes_v = dist.grouped_modes(device=dev, dtype=torch.float32)
    v1 = dist.U[:, 0].to(device=dev, dtype=torch.float32)
    v32 = dist.U[:, 31].to(device=dev, dtype=torch.float32)
    sigma_edges, sigma_centers = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS, device=dev)

    # 10 distinct configs: M2b + 6 alpha scales at W=256 + 4 extra widths at alpha=1.0
    configs = [
        ("m2b_lazy_W256", "m2b", 256, 1.0, 1e-3),
        ("m3_rich_alpha0.10_W256", "m3", 256, 0.10, 1e-2),
        ("m3_rich_alpha0.25_W256", "m3", 256, 0.25, 4e-3),
        ("m3_rich_alpha0.50_W256", "m3", 256, 0.50, 2e-3),
        ("m3_std_alpha1.00_W256", "m3", 256, 1.00, 1e-3),
        ("m3_lazy_alpha2.00_W256", "m3", 256, 2.00, 5e-4),
        ("m3_lazy_alpha4.00_W256", "m3", 256, 4.00, 2.5e-4),
        ("m3_std_alpha1.00_W64", "m3", 64, 1.00, 1e-3),
        ("m3_std_alpha1.00_W128", "m3", 128, 1.00, 1e-3),
        ("m3_std_alpha1.00_W512", "m3", 512, 1.00, 1e-3),
        ("m3_std_alpha1.00_W1024", "m3", 1024, 1.00, 1e-3),
    ]
    probe_ckpts = sorted({0, 1000, 3000, 6000, total_steps})

    traj_rows: list[dict[str, Any]] = []
    per_seed_summary: list[dict[str, Any]] = []

    for seed in [int(s) for s in seeds]:
        splits = build_synthetic_splits(dist=dist, n_train=5000, seed=seed, n_val_probe=2000, n_val_target=2000, n_val_cal=20000, n_test=10000)
        train_pool = splits["train"]
        val_probe_pool = splits["val_probe"]
        val_target_pool = splits["val_target"]
        assert train_pool is not None
        train_gpu = train_pool.to(dev)

        gen_ntk = make_torch_generator(derive_seed(seed, "ext_a1_ntk"), "cpu")
        x0_ntk = val_probe_pool[:n_ntk_samples].to(device=dev, dtype=torch.float32)
        s_ntk = torch.full((n_ntk_samples,), 1.0, device=dev, dtype=torch.float32)
        eps_ntk = torch.randn(x0_ntk.shape, generator=gen_ntk, dtype=torch.float32).to(dev)
        xs_ntk = x0_ntk + s_ntk.unsqueeze(1) * eps_ntk

        cov_x = dist.Sigma + 1.0 * torch.eye(dist.dim, dtype=torch.float64)
        a_opt_t = torch.linalg.solve(cov_x, dist.Sigma)
        m_lin_ntk = (xs_ntk.detach().cpu().double() @ a_opt_t).numpy()
        m_star_ntk = dist.posterior_mean(xs_ntk.detach().cpu().double(), 1.0).numpy()
        m_nl_ntk = m_star_ntk - m_lin_ntk
        u1_np = dist.U[:, 0].numpy()
        u32_np = dist.U[:, 31].numpy()
        y_lin_v1, y_nl_v1 = m_lin_ntk @ u1_np, m_nl_ntk @ u1_np
        y_lin_v32, y_nl_v32 = m_lin_ntk @ u32_np, m_nl_ntk @ u32_np

        gen_ev = make_torch_generator(derive_seed(seed, "ext_a1_eval"), "cpu")
        x0_ev = val_target_pool[:1024].to(device=dev, dtype=torch.float32)
        s_ev = sample_sigma("log_uniform", 1024, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, device=dev, generator=gen_ev)
        e_ev = torch.randn(x0_ev.shape, generator=gen_ev, dtype=torch.float32).to(dev)
        m_star_ev = dist.posterior_mean(x0_ev + s_ev.unsqueeze(1) * e_ev, s_ev).to(dev)

        for label, kind, width, alpha, lr in configs:
            set_seed(seed)
            if kind == "m2b":
                model: nn.Module = M2bFrozenMLPDenoiser(dim=64, width=width, n_hidden_layers=3, seed=42).to(dev)
            else:
                raw_m3 = M3TrainableMLP(dim=64, width=width, depth=4, time_dim=64).to(dev)
                model = LazyRichScaledWrapper(raw_m3, alpha=alpha).to(dev)

            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
            step_gen = make_torch_generator(derive_seed(seed, "ext_a1_train", label), "cpu")

            k1_0, g1_0 = _compute_mode_ntk_and_odd_grad(model, xs_ntk, s_ntk, v1)
            k32_0, _ = _compute_mode_ntk_and_odd_grad(model, xs_ntk, s_ntk, v32)
            k1_0_norm = max(float(np.linalg.norm(k1_0, ord="fro")), 1e-18)
            k32_0_norm = max(float(np.linalg.norm(k32_0, ord="fro")), 1e-18)
            g1_0_norm = max(float(g1_0.norm().item()), 1e-18)

            def _record(step: int) -> dict[str, Any]:
                ev_res = evaluate_mode_risks(model, x0_ev, s_ev, e_ev, m_star_ev, modes_v, sigma_edges=sigma_edges)
                nl_res = evaluate_nonlinear_residual(model, val_target_pool[:1024].to(dev), sigma_centers, dist.Sigma, dist.posterior_mean, eps_seed=seed)
                k1_t, g1_t = _compute_mode_ntk_and_odd_grad(model, xs_ntk, s_ntk, v1)
                k32_t, _ = _compute_mode_ntk_and_odd_grad(model, xs_ntk, s_ntk, v32)

                rec = {
                    "seed": seed,
                    "config": label,
                    "kind": kind,
                    "width": width,
                    "alpha": alpha,
                    "lr": lr,
                    "step": step,
                    "R_star": float(ev_res["R_star"]),
                    "E_v_band_1_4": float(ev_res["E_v"]["band_1_4"]),
                    "E_v_band_33_64": float(ev_res["E_v"]["band_33_64"]),
                    "linear_excess_risk_mean": float(nl_res["linear_excess_risk_mean"]),
                    "nl_excess_risk_mean": float(nl_res["nl_excess_risk_mean"]),
                    "nl_component_energy_mean": float(nl_res["nl_component_energy_mean"]),
                    "ntk_drift_v1": float(np.linalg.norm(k1_t - k1_0, ord="fro") / k1_0_norm),
                    "ntk_drift_v32": float(np.linalg.norm(k32_t - k32_0, ord="fro") / k32_0_norm),
                    "odd_grad_cos_v1": float((g1_t @ g1_0).item() / max(float(g1_t.norm().item()) * g1_0_norm, 1e-18)),
                    "cka_v1_lin": _centered_cka(k1_t, y_lin_v1),
                    "cka_v1_nl": _centered_cka(k1_t, y_nl_v1),
                    "cka_v32_lin": _centered_cka(k32_t, y_lin_v32),
                    "cka_v32_nl": _centered_cka(k32_t, y_nl_v32),
                }
                traj_rows.append(rec)
                return rec

            last_rec = _record(0)
            model.train()
            for step in range(1, total_steps + 1):
                idx = torch.randint(0, train_pool.shape[0], (64,), generator=step_gen)
                x0_b = train_gpu[idx.to(dev)]
                sig_b = sample_sigma("log_uniform", 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, device=dev, generator=step_gen)
                eps_b = torch.randn(x0_b.shape, generator=step_gen, dtype=torch.float32).to(dev)
                xs_b = x0_b + sig_b.unsqueeze(1) * eps_b
                wf_b = weight_f("edm", "log_uniform", sig_b, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX).to(dev)

                opt.zero_grad(set_to_none=True)
                _, pred_f = model(xs_b, sig_b, return_f=True)
                loss = weighted_loss(None, x0_b, sig_b, wf_b, mode="f", pred_f=pred_f, eps=eps_b)
                loss.backward()
                opt.step()

                if step in probe_ckpts:
                    last_rec = _record(step)
                    model.train()

            s_gen = make_torch_generator(derive_seed(seed, "ext_a1_heun", label), "cpu")
            samples = heun_ode_sample(model, n_samples=5000, dim=64, sigma_min=SYNTHETIC_SIGMA_MIN, sigma_max=SYNTHETIC_SIGMA_MAX, num_steps=30, device=dev, generator=s_gen, batch_size=2048)
            kurt_rmse, per_mode_k = evaluate_kurtosis_rmse(samples, dist.target_kurtosis(), eigenbasis_U=dist.U, return_per_mode=True)
            band14_kurt_rmse = float(np.sqrt(np.mean((per_mode_k[:4] - (-2.0 * 0.9**4)) ** 2)))
            final_rec = dict(last_rec)
            final_rec["final_kurtosis_rmse"] = float(kurt_rmse)
            final_rec["band14_kurtosis_rmse"] = band14_kurt_rmse
            per_seed_summary.append(final_rec)
            print(
                f"[A+1 s{seed}] {label:25s} | R*={final_rec['R_star']:.4f} | NL={final_rec['nl_excess_risk_mean']:.4f} | "
                f"K_top4={band14_kurt_rmse:.3f} | NTK_v1={final_rec['ntk_drift_v1']:.2f}",
                flush=True,
            )

    agg_summary = _aggregate_seed_rows(
        per_seed_summary,
        group_key="config",
        meta_keys=("kind", "width", "alpha", "lr"),
        metric_keys=(
            "R_star", "E_v_band_1_4", "E_v_band_33_64", "linear_excess_risk_mean",
            "nl_excess_risk_mean", "ntk_drift_v1", "ntk_drift_v32", "odd_grad_cos_v1",
            "cka_v1_lin", "cka_v1_nl", "cka_v32_lin", "final_kurtosis_rmse", "band14_kurtosis_rmse",
        ),
    )
    _save_csv(traj_rows, out_path / "a1_ntk_trajectory.csv")
    _save_csv(per_seed_summary, out_path / "a1_summary_per_seed.csv")
    _save_csv(agg_summary, out_path / "a1_summary.csv")
    with (out_path / "a1_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(agg_summary, fh, indent=2)
    return {"out_dir": str(out_path), "summary": agg_summary}


# =============================================================================
# A+2: 3-Seed Optimizer Geometry Spectrum Reshaping (Condition C3)
# =============================================================================

@torch.no_grad()
def _project_edm2_unit_norm_(model: nn.Module) -> None:
    """Force unit L2 norm on each output-neuron row of Linear weight matrices (Karras et al. CVPR 2024 EDM2)."""
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and mod.weight.ndim == 2:
            w = mod.weight.data
            w.div_(w.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8))


def run_ext_a2_optimizer_spectrum(
    out_dir: str | Path = "results/ext_A/a2_optimizer_spectrum",
    device: str = "cuda:0",
    seeds: Sequence[int] = (0, 101, 102),
    total_steps: int = 15000,
) -> dict[str, Any]:
    """Run 3-seed Appendix A+2 on dual-resolution early grid (10/50/500) across 10 optimizer configs."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dist = make_synthetic_distribution("Gauss-Spec", dim=64, alpha=1.5, dist_seed=0)
    modes_v = dist.grouped_modes(device=dev, dtype=torch.float32)
    sigma_edges, _ = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS, device=dev)

    # (label, model_id, opt_kind, lr, momentum, weight_decay, use_edm2_norm)
    run_specs = [
        ("m1_full_gd", "m1", "full_gd", 0.25, 0.0, 0.0, False),
        ("m1_sgd_b64", "m1", "sgd", 0.25, 0.0, 0.0, False),
        ("m1_sgd_mom09_b64", "m1", "sgd", 0.05, 0.9, 0.0, False),
        ("m1_adam_b64", "m1", "adam", 1e-3, 0.0, 0.0, False),
        ("m3_full_gd", "m3", "full_gd", 5e-2, 0.0, 0.0, False),
        ("m3_sgd_b64", "m3", "sgd", 5e-2, 0.0, 0.0, False),
        ("m3_sgd_mom09_b64", "m3", "sgd", 2e-2, 0.9, 0.0, False),
        ("m3_adam_b64", "m3", "adam", 1e-3, 0.0, 0.0, False),
        ("m3_adamw_wd1e2_b64", "m3", "adamw", 1e-3, 0.0, 1e-2, False),
        ("m3_adam_edm2_unitnorm", "m3", "adam", 1e-3, 0.0, 0.0, True),
    ]

    def _should_log(st: int) -> bool:
        if st == 0 or st == total_steps or (st % 500 == 0):
            return True
        if st <= 200:
            return (st % 10) == 0
        if st <= 2000:
            return (st % 50) == 0
        return False

    all_curves: list[dict[str, Any]] = []
    per_seed_summary: list[dict[str, Any]] = []

    for seed in [int(s) for s in seeds]:
        splits = build_synthetic_splits(dist=dist, n_train=5000, seed=seed, n_val_probe=2000, n_val_target=2000, n_val_cal=20000, n_test=10000)
        train_pool = splits["train"]
        val_target_pool = splits["val_target"]
        assert train_pool is not None
        train_gpu = train_pool.to(dev)

        gen_ev = make_torch_generator(derive_seed(seed, "ext_a2_eval"), "cpu")
        x0_ev = val_target_pool[:1024].to(device=dev, dtype=torch.float32)
        s_ev = sample_sigma("log_uniform", 1024, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, device=dev, generator=gen_ev)
        e_ev = torch.randn(x0_ev.shape, generator=gen_ev, dtype=torch.float32).to(dev)
        m_star_ev = dist.posterior_mean(x0_ev + s_ev.unsqueeze(1) * e_ev, s_ev).to(dev)

        for label, model_id, opt_kind, lr, mom, wd, use_edm2_norm in run_specs:
            set_seed(seed)
            if model_id == "m1":
                model: nn.Module = M1LinearDenoiser(dim=64, sigma_min=SYNTHETIC_SIGMA_MIN, sigma_max=SYNTHETIC_SIGMA_MAX).to(dev)
            else:
                model = M3TrainableMLP(dim=64, width=256, depth=4, time_dim=64).to(dev)
                if use_edm2_norm:
                    _project_edm2_unit_norm_(model)

            params = [p for p in model.parameters() if p.requires_grad]
            if opt_kind in ("full_gd", "sgd"):
                opt: torch.optim.Optimizer = torch.optim.SGD(params, lr=lr, momentum=mom, weight_decay=wd)
            elif opt_kind == "adamw":
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
            else:
                opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)

            step_gen = make_torch_generator(derive_seed(seed, "ext_a2_train", label), "cpu")
            logged_steps: list[int] = []
            mode_hist: dict[str, list[float]] = {m: [] for m in modes_v}

            def _eval_log(step: int) -> dict[str, Any]:
                res = evaluate_mode_risks(model, x0_ev, s_ev, e_ev, m_star_ev, modes_v, sigma_edges=sigma_edges)
                logged_steps.append(step)
                row: dict[str, Any] = {
                    "seed": seed, "run": label, "model_id": model_id, "opt": opt_kind,
                    "edm2_norm": use_edm2_norm, "step": step, "R_star": float(res["R_star"]),
                }
                for m_name, val in res["E_v"].items():
                    mode_hist[m_name].append(float(val))
                    row[f"E_v_{m_name}"] = float(val)
                if seed == seeds[0]:
                    all_curves.append(row)
                return row

            last_row = _eval_log(0)
            model.train()
            for step in range(1, total_steps + 1):
                if opt_kind == "full_gd":
                    x0_b = train_gpu
                else:
                    idx = torch.randint(0, train_pool.shape[0], (64,), generator=step_gen)
                    x0_b = train_gpu[idx.to(dev)]
                cur_bs = int(x0_b.shape[0])
                sig_b = sample_sigma("log_uniform", cur_bs, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, device=dev, generator=step_gen)
                eps_b = torch.randn(x0_b.shape, generator=step_gen, dtype=torch.float32).to(dev)
                xs_b = x0_b + sig_b.unsqueeze(1) * eps_b
                wf_b = weight_f("edm", "log_uniform", sig_b, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX).to(dev)

                opt.zero_grad(set_to_none=True)
                _, pred_f = model(xs_b, sig_b, return_f=True)
                loss = weighted_loss(None, x0_b, sig_b, wf_b, mode="f", pred_f=pred_f, eps=eps_b)
                loss.backward()
                opt.step()
                if use_edm2_norm:
                    _project_edm2_unit_norm_(model)

                if _should_log(step):
                    last_row = _eval_log(step)
                    model.train()

            acq = extract_acquisition_times(mode_hist, thresholds=(0.5, 0.2), consecutive=3, steps=logged_steps, relative=True)

            def _spread(num_key: str, den_key: str, rho: float) -> float | None:
                t_num, t_den = acq[num_key][rho], acq[den_key][rho]
                if t_num is None or t_den is None or float(t_den) <= 0.0:
                    return None
                return float(t_num) / float(t_den)

            rec: dict[str, Any] = {
                "seed": seed,
                "run": label,
                "model_id": model_id,
                "opt": opt_kind,
                "lr": lr,
                "momentum": mom,
                "weight_decay": wd,
                "edm2_norm": use_edm2_norm,
                "final_R_star": float(last_row["R_star"]),
                "tau50_band_1_4": acq["band_1_4"][0.5],
                "tau50_band_5_16": acq["band_5_16"][0.5],
                "tau50_band_17_32": acq["band_17_32"][0.5],
                "tau50_band_33_64": acq["band_33_64"][0.5],
                "tau20_band_1_4": acq["band_1_4"][0.2],
                "tau20_band_33_64": acq["band_33_64"][0.2],
                "spread50_tail_over_top": _spread("band_33_64", "band_1_4", 0.5),
                "spread20_tail_over_top": _spread("band_33_64", "band_1_4", 0.2),
                "spread50_mid_over_top": _spread("band_17_32", "band_1_4", 0.5),
            }
            per_seed_summary.append(rec)
            print(
                f"[A+2 s{seed}] {label:22s} | R*={rec['final_R_star']:.4f} | "
                f"tau50(top/tail)={rec['tau50_band_1_4']}/{rec['tau50_band_33_64']} | spread50={rec['spread50_tail_over_top']}",
                flush=True,
            )

    agg_summary = _aggregate_seed_rows(
        per_seed_summary,
        group_key="run",
        meta_keys=("model_id", "opt", "lr", "momentum", "weight_decay", "edm2_norm"),
        metric_keys=(
            "final_R_star", "tau50_band_1_4", "tau50_band_33_64", "tau20_band_1_4",
            "tau20_band_33_64", "spread50_tail_over_top", "spread20_tail_over_top", "spread50_mid_over_top",
        ),
    )
    _save_csv(all_curves, out_path / "a2_curves.csv")
    _save_csv(per_seed_summary, out_path / "a2_summary_per_seed.csv")
    _save_csv(agg_summary, out_path / "a2_summary.csv")
    with (out_path / "a2_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(agg_summary, fh, indent=2)
    return {"out_dir": str(out_path), "summary": agg_summary}


# =============================================================================
# A+3: 3-Seed Cross-Dimension Scaling Law (d in {32, 64, 128})
# =============================================================================

def _dim_adaptive_modes(dist: Any, device: torch.device) -> dict[str, torch.Tensor]:
    u = dist.U.to(device=device, dtype=torch.float32)
    d = int(dist.dim)
    q1 = max(4, d // 8)
    q2 = d // 4
    q3 = d // 2
    return {
        "top_4": u[:, 0:4],
        "mid_hi": u[:, 4:q2] if q2 > 4 else u[:, 4:q3],
        "mid_lo": u[:, q2:q3] if q2 > 4 else u[:, q1:q3],
        "tail_half": u[:, q3:d],
    }


def run_ext_a3_dim_scaling(
    out_dir: str | Path = "results/ext_A/a3_dim_scaling",
    device: str = "cuda:0",
    dims: Sequence[int] = (32, 64, 128),
    seeds: Sequence[int] = (0, 101, 102),
    total_steps: int = 15000,
) -> dict[str, Any]:
    """Run 3-seed Appendix A+3: Cross-dimension scaling (d in {32, 64, 128}) on Gauss-Spec vs NonGauss-4thPair."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sigma_edges, sigma_centers = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS, device=dev)

    def _should_log(st: int) -> bool:
        if st == 0 or st == total_steps or (st % 500 == 0):
            return True
        if st <= 200:
            return (st % 10) == 0
        if st <= 2000:
            return (st % 50) == 0
        return False

    per_seed_rows: list[dict[str, Any]] = []
    for d in [int(x) for x in dims]:
        for dist_name, dk in [("Gauss-Spec", {"alpha": 1.5}), ("NonGauss-4thPair", {"alpha": 1.5, "mu0": 0.9})]:
            dist = make_synthetic_distribution(dist_name, dim=d, dist_seed=0, **dk)
            modes_v = _dim_adaptive_modes(dist, dev)
            target_k = dist.target_kurtosis().numpy()

            for seed in [int(s) for s in seeds]:
                splits = build_synthetic_splits(dist=dist, n_train=5000, seed=seed, n_val_probe=2000, n_val_target=2000, n_val_cal=20000, n_test=10000)
                train_pool = splits["train"]
                val_target_pool = splits["val_target"]
                assert train_pool is not None
                train_gpu = train_pool.to(dev)

                gen_ev = make_torch_generator(derive_seed(seed, "ext_a3_eval", d, dist_name), "cpu")
                x0_ev = val_target_pool[:1024].to(device=dev, dtype=torch.float32)
                s_ev = sample_sigma("log_uniform", 1024, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, device=dev, generator=gen_ev)
                e_ev = torch.randn(x0_ev.shape, generator=gen_ev, dtype=torch.float32).to(dev)
                m_star_ev = dist.posterior_mean(x0_ev + s_ev.unsqueeze(1) * e_ev, s_ev).to(dev)

                for model_id, opt_kind, lr in [("m1", "full_gd", 0.25), ("m3", "adam", 1e-3)]:
                    set_seed(seed)
                    if model_id == "m1":
                        model: nn.Module = M1LinearDenoiser(dim=d, sigma_min=SYNTHETIC_SIGMA_MIN, sigma_max=SYNTHETIC_SIGMA_MAX).to(dev)
                        opt: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=lr)
                    else:
                        model = M3TrainableMLP(dim=d, width=256, depth=4, time_dim=64).to(dev)
                        opt = torch.optim.Adam(model.parameters(), lr=lr)

                    step_gen = make_torch_generator(derive_seed(seed, "ext_a3_train", d, dist_name, model_id), "cpu")
                    logged_steps: list[int] = []
                    mode_hist: dict[str, list[float]] = {m: [] for m in modes_v}

                    def _log(st: int) -> dict[str, Any]:
                        res = evaluate_mode_risks(model, x0_ev, s_ev, e_ev, m_star_ev, modes_v, sigma_edges=sigma_edges)
                        logged_steps.append(st)
                        for mk, val in res["E_v"].items():
                            mode_hist[mk].append(float(val))
                        return res

                    last_res = _log(0)
                    model.train()
                    for step in range(1, total_steps + 1):
                        if opt_kind == "full_gd":
                            x0_b = train_gpu
                        else:
                            idx = torch.randint(0, train_pool.shape[0], (64,), generator=step_gen)
                            x0_b = train_gpu[idx.to(dev)]
                        cur_bs = int(x0_b.shape[0])
                        sig_b = sample_sigma("log_uniform", cur_bs, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, device=dev, generator=step_gen)
                        eps_b = torch.randn(x0_b.shape, generator=step_gen, dtype=torch.float32).to(dev)
                        xs_b = x0_b + sig_b.unsqueeze(1) * eps_b
                        wf_b = weight_f("edm", "log_uniform", sig_b, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX).to(dev)

                        opt.zero_grad(set_to_none=True)
                        _, pred_f = model(xs_b, sig_b, return_f=True)
                        loss = weighted_loss(None, x0_b, sig_b, wf_b, mode="f", pred_f=pred_f, eps=eps_b)
                        loss.backward()
                        opt.step()

                        if _should_log(step):
                            last_res = _log(step)
                            model.train()

                    acq = extract_acquisition_times(mode_hist, thresholds=(0.5, 0.2), consecutive=3, steps=logged_steps, relative=True)
                    nl_res = evaluate_nonlinear_residual(model, val_target_pool[:1024].to(dev), sigma_centers, dist.Sigma, dist.posterior_mean, eps_seed=seed)

                    s_gen = make_torch_generator(derive_seed(seed, "ext_a3_heun", d, dist_name, model_id), "cpu")
                    samples = heun_ode_sample(model, n_samples=5000, dim=d, sigma_min=SYNTHETIC_SIGMA_MIN, sigma_max=SYNTHETIC_SIGMA_MAX, num_steps=30, device=dev, generator=s_gen, batch_size=2048)
                    kurt_all, per_mode_k = evaluate_kurtosis_rmse(samples, target_k, eigenbasis_U=dist.U, return_per_mode=True)
                    kurt_top4 = float(np.sqrt(np.mean((per_mode_k[:4] - target_k[:4]) ** 2)))
                    kurt_tail = float(np.sqrt(np.mean((per_mode_k[d // 2 :] - target_k[d // 2 :]) ** 2)))

                    samp_c = samples.double().cpu() - samples.double().cpu().mean(dim=0, keepdim=True)
                    cov_gen = (samp_c.T @ samp_c) / float(samples.shape[0] - 1)
                    cov_err = float(torch.linalg.norm(cov_gen - dist.Sigma, ord="fro").item() / torch.linalg.norm(dist.Sigma, ord="fro").item())

                    key_label = f"d{d}_{dist_name}_{model_id}"
                    rec = {
                        "config": key_label,
                        "dim": d,
                        "dist": dist_name,
                        "model_id": model_id,
                        "opt": opt_kind,
                        "seed": seed,
                        "lambda1_over_smax2": float(dist.eigvals[0].item() / (SYNTHETIC_SIGMA_MAX ** 2)),
                        "final_R_star": float(last_res["R_star"]),
                        "nl_excess_risk": float(nl_res["nl_excess_risk_mean"]),
                        "kurt_rmse_all": float(kurt_all),
                        "kurt_rmse_top4": kurt_top4,
                        "kurt_rmse_tail": kurt_tail,
                        "cov_rel_frob_err": cov_err,
                        "tau50_top4": acq["top_4"][0.5],
                        "tau50_tail": acq["tail_half"][0.5],
                        "tau20_top4": acq["top_4"][0.2],
                        "tau20_tail": acq["tail_half"][0.2],
                    }
                    per_seed_rows.append(rec)
                    print(
                        f"[A+3 s{seed}] {key_label:28s} | R*={rec['final_R_star']:.4f} | NL={rec['nl_excess_risk']:.4f} | "
                        f"K_top4={kurt_top4:.3f} | K_tail={kurt_tail:.3f} | tau50(4/tail)={rec['tau50_top4']}/{rec['tau50_tail']}",
                        flush=True,
                    )

    agg_rows = _aggregate_seed_rows(
        per_seed_rows,
        group_key="config",
        meta_keys=("dim", "dist", "model_id", "opt", "lambda1_over_smax2"),
        metric_keys=(
            "final_R_star", "nl_excess_risk", "kurt_rmse_all", "kurt_rmse_top4",
            "kurt_rmse_tail", "cov_rel_frob_err", "tau50_top4", "tau50_tail", "tau20_top4", "tau20_tail",
        ),
    )
    _save_csv(per_seed_rows, out_path / "a3_summary_per_seed.csv")
    _save_csv(agg_rows, out_path / "a3_summary.csv")
    with (out_path / "a3_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(agg_rows, fh, indent=2)
    return {"out_dir": str(out_path), "summary": agg_rows}


# =============================================================================
# A+4: Condition C1 Curvature-SNR Phase Transition Sweep
# =============================================================================

def _find_ckpt_dir(model_tag: str, seed: int) -> Path | None:
    """Locate saved Pilot (seed 0) or Confirmation (seeds 101-105) checkpoint dir."""
    shared_env = os.environ.get("DIFF_SHARED_DIR")
    if seed == 0:
        pilot_map = {
            "m1_gd": REPO_ROOT / "results" / "pilot_exp1_nongauss_m1_gd" / "ckpts",
            "m1_adam": REPO_ROOT / "results" / "pilot_exp1_nongauss_m1_adam" / "ckpts",
            "m2b_adam": REPO_ROOT / "results" / "pilot_exp1_nongauss_m2b_adam" / "ckpts",
            "m3_adam": REPO_ROOT / "results" / "pilot_exp1_nongauss" / "ckpts",
            "m4_adam": REPO_ROOT / "results" / "pilot_exp1_nongauss_m4_edm" / "ckpts",
        }
        p = pilot_map.get(model_tag)
        if p is not None and p.exists():
            return p
    else:
        conf_name = {
            "m1_gd": "exp1_nongauss_m1_gd",
            "m1_adam": "exp1_nongauss_m1_adam",
            "m2b_adam": "exp1_nongauss_m2b_adam",
            "m3_adam": "exp1_nongauss_m3_edm",
            "m4_adam": "exp1_nongauss_m4_edm",
        }.get(model_tag)
        if conf_name:
            roots = []
            if shared_env:
                roots.append(Path(shared_env) / "results" / "confirm_exp1" / f"{conf_name}_seed{seed}" / "ckpts")
            roots.append(REPO_ROOT / "results" / "confirm_exp1" / f"{conf_name}_seed{seed}" / "ckpts")
            for r in roots:
                if r.exists():
                    return r
    return None


def _instantiate_model_from_tag(model_tag: str, device: torch.device) -> tuple[nn.Module, str]:
    if model_tag == "m1_gd":
        return M1LinearDenoiser(dim=64).to(device), "full_gd"
    if model_tag == "m1_adam":
        return M1LinearDenoiser(dim=64).to(device), "adam"
    if model_tag == "m2b_adam":
        return M2bFrozenMLPDenoiser(dim=64, width=256, n_hidden_layers=3, seed=42).to(device), "adam"
    if model_tag == "m3_adam":
        return M3TrainableMLP(dim=64, width=256, depth=4, time_dim=64).to(device), "adam"
    if model_tag == "m4_adam":
        return M4DecoupledMLP(dim=64, width=256, depth=4, time_dim=64).to(device), "adam"
    raise ValueError(f"Unknown model_tag {model_tag}")


def run_ext_a4_c1_curvature_snr(
    out_dir: str | Path = "results/ext_A/a4_c1_curvature_snr",
    device: str = "cuda:0",
    seeds: Sequence[int] = (0, 101, 102),
    ckpts: Sequence[int] = (500, 2000, 4000, 10000, 30000),
) -> dict[str, Any]:
    """Run Appendix A+4: Quantitative Condition C1 phase-transition sweep (eta_probe x B_probe x ckpt).

    Evaluates curvature ratio kappa = ||I_emp - I_jvp||_F / (||I_jvp||_F + 1e-12) and median elementwise
    kappa against emp-vs-JVP correlation and signed quadratic bias across trained checkpoints of
    M1-GD, M1-Adam, M2b-Adam, M3-Adam, and M4-Adam on NonGauss-4thPair.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dist = make_synthetic_distribution("NonGauss-4thPair", dim=64, alpha=1.5, mu0=0.9, dist_seed=0)
    modes_v = dist.grouped_modes(device=dev, dtype=torch.float32)
    noise_cfg = {
        "sigma_min": SYNTHETIC_SIGMA_MIN,
        "sigma_max": SYNTHETIC_SIGMA_MAX,
        "sigma_data": 1.0,
        "num_bins": NUM_NOISE_BINS,
        "q_type": "log_uniform",
        "w_type": "edm",
        "qw_target_q": None,
    }
    w_f_fn = lambda sig: weight_f("edm", "log_uniform", sig, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX)

    # Sweep grids:
    # (1) Step-size sweep at fixed B_probe=512 across all models & ckpts
    # (2) Batch-size sweep B_probe in {128, 512, 2048} at nominal eta on M3-Adam & M1-GD
    model_tags = ["m1_gd", "m1_adam", "m2b_adam", "m3_adam", "m4_adam"]
    rows: list[dict[str, Any]] = []

    for seed in [int(s) for s in seeds]:
        splits = build_synthetic_splits(dist=dist, n_train=5000, seed=seed, n_val_probe=2000, n_val_target=2000, n_val_cal=20000, n_test=10000)
        train_pool = splits["train"]
        val_probe_pool = splits["val_probe"]
        assert train_pool is not None

        for mtag in model_tags:
            cdir = _find_ckpt_dir(mtag, seed)
            if cdir is None:
                continue
            model, opt_type = _instantiate_model_from_tag(mtag, dev)
            eta_grid = [0.01, 0.05, 0.25, 0.75] if opt_type == "full_gd" else [1e-4, 3e-4, 1e-3, 3e-3]
            nominal_eta = 0.25 if opt_type == "full_gd" else 1e-3

            for ckpt_step in [int(c) for c in ckpts]:
                ck_file = cdir / f"ckpt_step_{ckpt_step:07d}.pt"
                if not ck_file.exists():
                    continue
                state = torch.load(ck_file, map_location=dev, weights_only=False)
                model.load_state_dict(state["model_state_dict"])
                model.eval()

                sweep_pairs: list[tuple[float, int, str]] = [(e, 512, "eta_sweep") for e in eta_grid]
                if mtag in ("m1_gd", "m3_adam"):
                    for bp in (128, 1024):
                        sweep_pairs.append((nominal_eta, bp, "bprobe_sweep"))

                for eta_p, bp, sweep_kind in sweep_pairs:
                    res = run_inline_exp2_probe(
                        model=model,
                        optimizer=None,
                        opt_type=opt_type,
                        lr=eta_p,
                        train_pool=train_pool,
                        val_probe_pool=val_probe_pool,
                        dist_or_mstar=dist,
                        modes_V=modes_v,
                        noise_cfg=noise_cfg,
                        w_f_fn=w_f_fn,
                        preregistered_interventions=None,
                        probe_batch_size=bp,
                        eval_batch_size=256,
                        seed=derive_seed(seed, "ext_a4", mtag, ckpt_step, bp),
                    )
                    i_emp = np.asarray(res["I_val_emp"], dtype=np.float64).reshape(-1)
                    i_jvp = np.asarray(res["I_val_jvp"], dtype=np.float64).reshape(-1)
                    dl_emp = np.asarray(res["delta_L_val_eval_emp"], dtype=np.float64).reshape(-1)
                    dl_jvp = np.asarray(res["delta_L_val_eval_jvp"], dtype=np.float64).reshape(-1)

                    quad_i = i_emp - i_jvp
                    quad_dl = dl_emp - dl_jvp
                    kappa_rms_i = float(np.linalg.norm(quad_i) / max(float(np.linalg.norm(i_jvp)), 1e-15))
                    kappa_rms_dl = float(np.linalg.norm(quad_dl) / max(float(np.linalg.norm(dl_jvp)), 1e-15))
                    active_mask = np.abs(i_jvp) > (0.05 * np.max(np.abs(i_jvp)) + 1e-15)
                    kappa_med_i = float(np.median(np.abs(quad_i[active_mask]) / np.abs(i_jvp[active_mask]))) if np.any(active_mask) else float("nan")

                    corr_i = float(np.corrcoef(i_emp, i_jvp)[0, 1]) if (np.std(i_emp) > 1e-15 and np.std(i_jvp) > 1e-15) else float("nan")
                    corr_dl = float(np.corrcoef(dl_emp, dl_jvp)[0, 1]) if (np.std(dl_emp) > 1e-15 and np.std(dl_jvp) > 1e-15) else float("nan")
                    sign_agree_dl = float(np.mean(np.sign(dl_emp) == np.sign(dl_jvp)))
                    quad_pos_frac = float(np.mean(quad_dl > 0.0))

                    rows.append(
                        {
                            "seed": seed,
                            "model_tag": mtag,
                            "opt_type": opt_type,
                            "step": ckpt_step,
                            "eta_probe": eta_p,
                            "b_probe": bp,
                            "sweep_kind": sweep_kind,
                            "R_star_base": float(np.mean(res["base_val_L_eval"])),
                            "kappa_rms_I": kappa_rms_i,
                            "kappa_med_I": kappa_med_i,
                            "kappa_rms_dL": kappa_rms_dl,
                            "corr_I_emp_jvp": corr_i,
                            "corr_dL_emp_jvp": corr_dl,
                            "sign_agree_dL": sign_agree_dl,
                            "mean_quad_bias_dL": float(np.mean(quad_dl)),
                            "quad_positive_frac_dL": quad_pos_frac,
                        }
                    )
            _save_csv(rows, out_path / "a4_c1_sweep_per_seed.csv")
            print(f"[A+4 s{seed}] Finished {mtag} ({len([r for r in rows if r['seed']==seed and r['model_tag']==mtag])} pts)", flush=True)

    _save_csv(rows, out_path / "a4_c1_sweep_per_seed.csv")
    # Build clean group summary by (model_tag, step, eta_probe, b_probe)
    for r in rows:
        r["cell_id"] = f"{r['model_tag']}_s{r['step']}_e{r['eta_probe']:g}_b{r['b_probe']}"
    agg = _aggregate_seed_rows(
        rows,
        group_key="cell_id",
        meta_keys=("model_tag", "opt_type", "step", "eta_probe", "b_probe", "sweep_kind"),
        metric_keys=("R_star_base", "kappa_rms_I", "kappa_med_I", "kappa_rms_dL", "corr_I_emp_jvp", "corr_dL_emp_jvp", "sign_agree_dL", "mean_quad_bias_dL", "quad_positive_frac_dL"),
    )
    _save_csv(agg, out_path / "a4_summary.csv")
    with (out_path / "a4_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(agg, fh, indent=2)
    return {"out_dir": str(out_path), "n_rows": len(rows), "n_cells": len(agg)}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Shift A optional Appendix stress tests A+1, A+2, A+3, A+4.")
    p.add_argument("--module", choices=["a1", "a2", "a3", "a4", "all"], default="all")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seeds", type=str, default="0,101,102")
    p.add_argument("--out-root", type=str, default="results/ext_A")
    args = p.parse_args(argv)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    root = Path(args.out_root)
    if args.module in ("a1", "all"):
        run_ext_a1_lazy_rich(out_dir=root / "a1_lazy_rich", device=args.device, seeds=seeds)
    if args.module in ("a2", "all"):
        run_ext_a2_optimizer_spectrum(out_dir=root / "a2_optimizer_spectrum", device=args.device, seeds=seeds)
    if args.module in ("a3", "all"):
        run_ext_a3_dim_scaling(out_dir=root / "a3_dim_scaling", device=args.device, seeds=seeds)
    if args.module in ("a4", "all"):
        run_ext_a4_c1_curvature_snr(out_dir=root / "a4_c1_curvature_snr", device=args.device, seeds=seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
