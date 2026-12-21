"""Phase 1 GPU-Accelerated Solution & Falsification Suite on Fresh Disjoint Seeds (201-205).

Strictly isolated from Shift A/B/C locked artifacts (zero modification to manifest/freeze/test_release).
All evaluations use fresh, disjoint seeds (201-205) with strictly separated
(train, val_probe, val_target, val_cal, test) splits and exact 1/(2d) EDM F-space loss (E_q[w_F] = 1).

Modules:
  - sw : Weighting & Architecture Solutions (W1a Floored Min-SNR, W1b Cosine-Annealed Min-SNR->EDM,
         W2 Parameter-Efficient 3-Head Split Output M3) vs EDM, static Min-SNR-5, and 3-tower M4.
         Uses BatchedEDMMLP to train all S seeds simultaneously on GPU (~10x speedup).
  - sm : Safe Anti-Memorization Early Stopping (M1: stop_tau_cand, stop_val_min_causal,
         stop_val_min_30k vs unstopped final_30k) across 6 copying cells + 2 generalizing controls,
         PLUS inline Module R2 (Train vs Val Coding Rate R_eps, effective rank, feature NN ratio,
         and Hutchinson Jacobian norm along tau_gen -> tau_cand -> tau_mem!).
  - sp : Curvature- & Momentum-Aware Prospective Forecasting (P1: K=20/50 Live-Adam Shadow Rollouts;
         P2: Causal Past-Val Calibrated JVP) vs zero_pred, baseline3/3b, and raw JVP on Task 1a,
         Task 1b forks, Task 2 risk AUROC, and tau_cand overfit corroboration recall on GPU.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_offline import compute_multiscale_rbf_mmd2
from src.data.synthetic import build_synthetic_splits, make_synthetic_distribution
from src.engine.sampler import heun_ode_sample
from src.extensions.batched_mlp import BatchedEDMMLP, batched_edm_f_loss
from src.extensions.ext_rep_geometry import (
    coding_rate_bits,
    effective_rank,
    extract_hidden_features,
    feature_nn_ratio,
    hutchinson_jacobian_rms,
)
from src.models.linear_fixed import _SinusoidalNoiseEmbed, _edm_coeffs
from src.models.mlp import M3TrainableMLP, M4DecoupledMLP, _ResMLPBlock
from src.probes.exp1_modes import (
    evaluate_kurtosis_rmse,
    evaluate_mode_risks,
    extract_acquisition_times,
)
from src.probes.exp2_influence import (
    restore_training_state,
    run_inline_exp2_probe,
    snapshot_training_state,
)
from src.probes.exp4_memorization import (
    calibrate_copy_detector,
    evaluate_copy_detector,
    nearest_two,
    ratios,
    sustained_onset,
)
from src.utils.noise import (
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    bin_expected_wf,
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


# ---------------------------------------------------------------------------
# 1. Parameter-efficient W2 architecture: Shared M3 trunk + 3 noise-routed heads
# ---------------------------------------------------------------------------

class M3SplitHeadMLP(nn.Module):
    """Shared 4-layer M3 trunk with 3 disjoint linear readout heads routed by M4 bin cutoffs.

    Adds only 2 * (width * dim + dim) = 32,896 params (+8.6% over M3's 381,248; vs +200% for M4),
    isolating readout-level vs trunk-level cross-noise interference.
    """

    def __init__(
        self,
        dim: int = 64,
        width: int = 256,
        depth: int = 4,
        time_dim: int = 64,
        sigma_data: float = 1.0,
        sigma_min: float = SYNTHETIC_SIGMA_MIN,
        sigma_max: float = SYNTHETIC_SIGMA_MAX,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.width = int(width)
        self.depth = int(depth)
        self.sigma_data = float(sigma_data)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        log_ratio = math.log10(self.sigma_max / self.sigma_min)
        c0 = self.sigma_min * (10.0 ** (0.3 * log_ratio))
        c1 = self.sigma_min * (10.0 ** (0.7 * log_ratio))
        self.cutoffs = (float(c0), float(c1))

        self.in_proj = nn.Linear(self.dim, self.width)
        self.time_emb = _SinusoidalNoiseEmbed(int(time_dim), self.width)
        self.blocks = nn.ModuleList([_ResMLPBlock(self.width) for _ in range(self.depth)])
        self.out_norm = nn.LayerNorm(self.width)
        self.heads = nn.ModuleList([nn.Linear(self.width, self.dim) for _ in range(3)])

    def forward_F(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        c_in, _, _, c_noise, s_flat = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        t_emb = self.time_emb(c_noise)
        h = self.in_proj(c_in * x_sigma)
        for blk in self.blocks:
            h = blk(h, t_emb)
        h = F.silu(self.out_norm(h))
        c0, c1 = self.cutoffs
        m0 = (s_flat < c0).to(dtype=h.dtype).unsqueeze(-1)
        m1 = ((s_flat >= c0) & (s_flat < c1)).to(dtype=h.dtype).unsqueeze(-1)
        m2 = (s_flat >= c1).to(dtype=h.dtype).unsqueeze(-1)
        return m0 * self.heads[0](h) + m1 * self.heads[1](h) + m2 * self.heads[2](h)

    def forward(
        self,
        x_sigma: torch.Tensor,
        sigma: torch.Tensor | float,
        return_f: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        c_in, c_skip, c_out, _, _ = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        f_out = self.forward_F(x_sigma, sigma)
        d_out = c_skip * x_sigma + c_out * f_out
        return (d_out, f_out) if return_f else d_out


# ---------------------------------------------------------------------------
# 2. Exact E_q[w_F] = 1 weighting helpers (W1a Floored & W1b Cosine-Annealed)
# ---------------------------------------------------------------------------

def _floored_min_snr_norm(
    floor_val: float = 0.25,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    sigma_data: float = 1.0,
) -> float:
    lo, hi = math.log(sigma_min), math.log(sigma_max)
    split = math.log(sigma_data / math.sqrt(5.0))
    nodes, weights = np.polynomial.legendre.leggauss(64)
    intervals = [(lo, split), (split, hi)] if lo < split < hi else [(lo, hi)]
    total = 0.0
    for a, b in intervals:
        u = 0.5 * (b + a) + 0.5 * (b - a) * nodes
        sig = torch.tensor(np.exp(u), dtype=torch.float64)
        wf = weight_f(
            "min_snr_5", "log_uniform", sig, sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data
        ).numpy()
        wf_fl = np.maximum(wf, float(floor_val))
        total += ((b - a) / (hi - lo)) * float(np.dot(0.5 * weights, wf_fl))
    return total


_FLOORED_NORM_SYNTH_025 = _floored_min_snr_norm(0.25, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, 1.0)


def make_schedule_wf_fn(
    schedule: str,
    total_steps: int,
    q_type: str = "log_uniform",
    qw_target_q: str | None = None,
    floor_val: float = 0.25,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    sigma_data: float = 1.0,
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    sched = schedule.strip().lower()
    norm_fl = (
        _FLOORED_NORM_SYNTH_025
        if (abs(floor_val - 0.25) < 1e-12 and abs(sigma_min - SYNTHETIC_SIGMA_MIN) < 1e-12)
        else _floored_min_snr_norm(floor_val, sigma_min, sigma_max, sigma_data)
    )

    def _fn(sigma: torch.Tensor, step: int) -> torch.Tensor:
        orig_shape = sigma.shape
        s_flat = sigma.reshape(-1)
        if sched == "edm":
            out = weight_f(
                "edm", q_type, s_flat, sigma_min=sigma_min, sigma_max=sigma_max,
                sigma_data=sigma_data, qw_target_q=qw_target_q,
            )
        elif sched == "min_snr_5":
            out = weight_f(
                "min_snr_5", q_type, s_flat, sigma_min=sigma_min, sigma_max=sigma_max,
                sigma_data=sigma_data, qw_target_q=qw_target_q,
            )
        elif sched == "floored_msnr":
            wf = weight_f(
                "min_snr_5", "log_uniform", s_flat, sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data
            )
            out = torch.clamp(wf, min=float(floor_val)) / float(norm_fl)
        elif sched == "annealed_msnr":
            frac = min(max(float(step) / float(max(total_steps, 1)), 0.0), 1.0)
            alpha = 0.5 * (1.0 + math.cos(math.pi * frac))
            wf_m = weight_f(
                "min_snr_5", "log_uniform", s_flat, sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data
            )
            out = (1.0 - alpha) * torch.ones_like(wf_m) + alpha * wf_m
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        return out.view(orig_shape)

    return _fn


# ---------------------------------------------------------------------------
# 3. Common deterministic evaluation helpers (GPU-capable)
# ---------------------------------------------------------------------------

def _dual_res_steps(total_steps: int = 30000) -> set[int]:
    steps = set(range(0, 201, 10)) | set(range(250, 2001, 50)) | set(range(2500, total_steps + 1, 500))
    return {s for s in steps if s <= total_steps}


def _make_fixed_eval_batch(
    pool: torch.Tensor,
    dist: Any,
    n_samples: int,
    seed: int,
    tag: str,
    stratified_no_replace: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    gen = make_torch_generator(derive_seed(seed, tag), "cpu")
    if stratified_no_replace:
        perm = torch.randperm(len(pool), generator=gen)[:n_samples]
        x0 = pool[perm].float()
        per_bin = n_samples // NUM_NOISE_BINS
        sigma = torch.cat(
            [
                sample_sigma_in_bin(
                    b, per_bin, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float32
                )
                for b in range(NUM_NOISE_BINS)
            ],
            dim=0,
        )
    else:
        idx = torch.randint(0, len(pool), (n_samples,), generator=gen)
        x0 = pool[idx].float()
        sigma = sample_sigma(
            "log_uniform", n_samples, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float32
        )
    eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32)
    x_sig = x0 + sigma.unsqueeze(1) * eps
    m_star = dist.posterior_mean(x_sig, sigma).float()
    dev = torch.device(device)
    return {
        "x0": x0.to(dev),
        "sigma": sigma.to(dev),
        "eps": eps.to(dev),
        "x_sigma": x_sig.to(dev),
        "m_star": m_star.to(dev),
    }


@torch.no_grad()
def _eval_batch_full(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    modes: Mapping[str, torch.Tensor],
    edges: torch.Tensor,
    wf_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, Any]:
    was_train = model.training
    model.eval()
    res = evaluate_mode_risks(
        model, batch["x0"], batch["sigma"], batch["eps"], batch["m_star"], modes, sigma_edges=edges
    )
    _, f_pred = model(batch["x_sigma"], batch["sigma"], return_f=True)
    d_star = batch["m_star"]
    s = batch["sigma"]
    cs = c_skip(s).unsqueeze(1)
    co = c_out(s).unsqueeze(1).clamp_min(1e-12)
    f_star = (d_star - cs * batch["x_sigma"]) / co
    sq_per_sample = 0.5 * (f_pred - f_star).square().mean(dim=1)
    bin_ids = torch.bucketize(s, edges[1:-1], right=False).clamp(0, NUM_NOISE_BINS - 1)
    per_bin_r = []
    for b in range(NUM_NOISE_BINS):
        mask = bin_ids == b
        per_bin_r.append(float(sq_per_sample[mask].mean().item()) if mask.any() else float("nan"))
    out = {
        "R_star": float(res["R_star"]),
        "E_vb": res["E_vb"],
        "E_v": res["E_v"],
        "per_bin_R": per_bin_r,
    }
    if wf_fn is not None:
        wf = wf_fn(s)
        ft = f_target(batch["x0"], batch["eps"], s)
        out["loss_wtrain"] = float((0.5 * wf * (f_pred - ft).square().mean(dim=1)).mean().item())
    if was_train:
        model.train()
    return out


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    npos = int(labels.sum())
    nneg = len(labels) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((rankdata(scores)[labels == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def _three_point_slope(hist: Mapping[int, np.ndarray | float], step: int, floor: np.ndarray | float):
    pts = (step - 1000, step - 500, step)
    if any(p not in hist for p in pts):
        return None
    vals = np.stack([hist[p] for p in pts])
    if not np.isfinite(vals).all():
        return None
    logs = np.log(vals + floor)
    return (logs[2] - logs[0]) / 1000.0


def _qw_scale_adam(q_type: str, w_type: str, qw_target_q: str | None = None) -> np.ndarray:
    q = q_bin_probs(q_type, NUM_NOISE_BINS).numpy()
    args = dict(
        w_type=w_type, q_type=q_type, sigma_min=SYNTHETIC_SIGMA_MIN,
        sigma_max=SYNTHETIC_SIGMA_MAX, sigma_data=1.0, qw_target_q=qw_target_q, num_bins=NUM_NOISE_BINS,
    )
    scale = q * bin_expected_wf(**args).numpy()
    lo, hi = math.log(SYNTHETIC_SIGMA_MIN), math.log(SYNTHETIC_SIGMA_MAX)
    edges = np.linspace(lo, hi, NUM_NOISE_BINS + 1)
    split = math.log(1.0 / math.sqrt(5.0))
    nodes, weights = np.polynomial.legendre.leggauss(32)
    second_moment = 0.0
    for left, right, p_bin in zip(edges[:-1], edges[1:], q, strict=True):
        intervals = [(left, split), (split, right)] if left < split < right else [(left, right)]
        for a, b in intervals:
            sigma = torch.tensor(np.exp(0.5 * (b + a) + 0.5 * (b - a) * nodes))
            wf = weight_f(sigma=sigma, **args).numpy()
            second_moment += p_bin * (b - a) / (right - left) * float(np.dot(0.5 * weights, wf ** 2))
    return scale / math.sqrt(second_moment)


# ---------------------------------------------------------------------------
# 4. MODULE S-W: Batched-Seed GPU Weighting & Architecture Solutions
# ---------------------------------------------------------------------------

def run_module_sw(
    out_dir: Path,
    seeds: Sequence[int],
    device: torch.device,
    total_steps: int = 30000,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = ["m3_edm", "m3_min_snr_5", "m3_floored_msnr", "m3_annealed_msnr", "m4_edm", "m3_split_head"]
    dists = ["Gauss-Spec", "NonGauss-4thPair"]
    edges = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS)[0].to(device)
    log_steps = _dual_res_steps(total_steps)
    log_lo, log_hi = math.log(SYNTHETIC_SIGMA_MIN), math.log(SYNTHETIC_SIGMA_MAX)
    S = len(seeds)
    s_idx_grid = torch.arange(S, device=device).unsqueeze(1)

    t_all = time.time()
    rows: list[dict[str, Any]] = []

    for dist_name in dists:
        dist = make_synthetic_distribution(dist_name, dim=64, alpha=1.5, dist_seed=0)
        modes = dist.grouped_modes(device=device, dtype=torch.float32)

        # Build paired splits once per distribution across all 6 arms
        splits_list = [build_synthetic_splits(dist, n_train=5000, seed=int(s)) for s in seeds]
        train_stack = torch.stack([sp["train"].float().to(device) for sp in splits_list], dim=0)  # (S, 5000, 64)
        vt_batches = [
            _make_fixed_eval_batch(sp["val_target"], dist, 1020, int(s), "sw_val_target", device=device)
            for sp, s in zip(splits_list, seeds)
        ]
        test_batches = [
            _make_fixed_eval_batch(
                sp["test"], dist, 10000, int(s), "sw_test_strat", stratified_no_replace=True, device=device
            )
            for sp, s in zip(splits_list, seeds)
        ]

        for arm in arms:
            t0 = time.time()
            canon_models: list[nn.Module] = []
            for s in seeds:
                set_seed(derive_seed(int(s), "model_init"))
                if arm == "m4_edm":
                    m: nn.Module = M4DecoupledMLP(dim=64, width=256).to(device)
                elif arm == "m3_split_head":
                    m = M3SplitHeadMLP(dim=64, width=256).to(device)
                else:
                    m = M3TrainableMLP(dim=64, width=256).to(device)
                canon_models.append(m)

            sched = "edm" if arm in ("m4_edm", "m3_split_head") else {
                "m3_edm": "edm",
                "m3_min_snr_5": "min_snr_5",
                "m3_floored_msnr": "floored_msnr",
                "m3_annealed_msnr": "annealed_msnr",
            }[arm]
            n_params = sum(p.numel() for p in canon_models[0].parameters())
            wf_fn = make_schedule_wf_fn(sched, total_steps=total_steps)
            batched = BatchedEDMMLP(canon_models, device=device)
            opt = torch.optim.Adam(batched.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, fused=True)
            tgen_gpu = torch.Generator(device=device).manual_seed(derive_seed(int(seeds[0]), "sw_gpu_train", dist_name))

            logged_steps: list[int] = []
            ev_hists: list[dict[str, list[float]]] = [
                {k: [] for k in ("band_1_4", "band_5_16", "band_17_32", "band_33_64")} for _ in range(S)
            ]

            def _log(step_val: int) -> None:
                batched.sync_to_models(canon_models)
                logged_steps.append(step_val)
                for i in range(S):
                    ev = _eval_batch_full(canon_models[i], vt_batches[i], modes, edges)
                    for k in ev_hists[i]:
                        ev_hists[i][k].append(float(ev["E_v"][k]))

            _log(0)
            for step in range(1, total_steps + 1):
                batched.train()
                idx = torch.randint(0, 5000, (S, 64), generator=tgen_gpu, device=device)
                x0 = train_stack[s_idx_grid, idx]
                u = torch.rand((S, 64), generator=tgen_gpu, device=device)
                sig = torch.exp(log_lo + u * (log_hi - log_lo))
                eps = torch.randn((S, 64, 64), generator=tgen_gpu, device=device)
                x_sig = x0 + sig.unsqueeze(-1) * eps
                wf = wf_fn(sig, step)

                opt.zero_grad(set_to_none=True)
                pred_f = batched.forward_F(x_sig, sig)
                loss = batched_edm_f_loss(pred_f, x0, eps, sig, wf)
                loss.backward()
                opt.step()

                if step in log_steps:
                    _log(step)

            batched.sync_to_models(canon_models)
            steps_arr = np.array(logged_steps, dtype=np.int64)
            for i, s in enumerate(seeds):
                acq = extract_acquisition_times(
                    {k: np.array(v, dtype=np.float64) for k, v in ev_hists[i].items()},
                    thresholds=(0.5, 0.2),
                    consecutive=3,
                    steps=steps_arr.tolist(),
                )
                test_res = _eval_batch_full(canon_models[i], test_batches[i], modes, edges)
                per_bin = test_res["per_bin_R"]
                samp_gen = make_torch_generator(derive_seed(int(s), "sw_heun_sample"), "cpu")
                samples = heun_ode_sample(
                    canon_models[i], 5000, 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX,
                    num_steps=30, device=device, generator=samp_gen, batch_size=2500,
                ).cpu()
                kurt_rmse_all, kurt_per_mode = evaluate_kurtosis_rmse(
                    samples, dist.target_kurtosis(), eigenbasis_U=dist.U, return_per_mode=True
                )
                target_k = dist.target_kurtosis().numpy()
                kurt_rmse_1_4 = float(np.sqrt(np.mean((kurt_per_mode[:4] - target_k[:4]) ** 2)))
                mmd = compute_multiscale_rbf_mmd2(
                    samples.to(device), splits_list[i]["test"][:5000].float().to(device)
                )
                cov_s = torch.cov(samples.T.double())
                cov_t = dist.Sigma.double()
                cov_err = float(torch.linalg.norm(cov_s - cov_t, ord="fro") / torch.linalg.norm(cov_t, ord="fro"))
                row: dict[str, Any] = {
                    "dist": dist_name, "arm": arm, "seed": int(s), "params": n_params,
                    "tau50_band_1_4": acq["band_1_4"][0.5],
                    "tau50_band_5_16": acq["band_5_16"][0.5],
                    "tau50_band_17_32": acq["band_17_32"][0.5],
                    "tau50_band_33_64": acq["band_33_64"][0.5],
                    "tau20_band_1_4": acq["band_1_4"][0.2],
                    "tau20_band_33_64": acq["band_33_64"][0.2],
                    "R_test": test_res["R_star"],
                    "R_test_low": float(np.mean(per_bin[0:3])),
                    "R_test_mid": float(np.mean(per_bin[3:7])),
                    "R_test_high": float(np.mean(per_bin[7:10])),
                    "kurtosis_rmse": float(kurt_rmse_all),
                    "kurtosis_rmse_band_1_4": kurt_rmse_1_4,
                    "cov_rel_frob_err": cov_err,
                    "mmd2_multiscale_mean": float(mmd["mmd2_multiscale_mean"]),
                    "elapsed_s": round(time.time() - t0, 1),
                }
                for b in range(NUM_NOISE_BINS):
                    row[f"R_test_bin{b}"] = per_bin[b]
                rows.append(row)
            print(f"[S-W] {dist_name} | {arm:16s} ({S} seeds) done in {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows).sort_values(["dist", "arm", "seed"]).reset_index(drop=True)
    df.to_csv(out_dir / "sw_per_seed.csv", index=False)
    agg_cols = [
        "tau50_band_1_4", "tau50_band_33_64", "tau20_band_1_4", "R_test",
        "R_test_low", "R_test_mid", "R_test_high", "kurtosis_rmse", "kurtosis_rmse_band_1_4",
        "mmd2_multiscale_mean", "R_test_bin0", "R_test_bin4", "R_test_bin9",
    ]
    summary = df.groupby(["dist", "arm", "params"], as_index=False)[agg_cols].agg(["mean", "std"])
    summary.columns = ["_".join([c for c in col if c]).rstrip("_") for col in summary.columns]
    summary.to_csv(out_dir / "sw_summary.csv", index=False)
    print(f"\n=== [S-W] SUMMARY ({time.time()-t_all:.1f}s total) ===")
    disp = df.groupby(["dist", "arm", "params"], as_index=False)[
        ["tau50_band_1_4", "tau50_band_33_64", "R_test", "R_test_low", "R_test_mid", "R_test_high",
         "kurtosis_rmse", "mmd2_multiscale_mean"]
    ].mean()
    print(disp.to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# 5. MODULE S-M + R2: Anti-Memorization Early Stopping & Representation Geometry
# ---------------------------------------------------------------------------

SM_CELLS: list[tuple[str, int, int]] = [
    ("Gauss-Spec", 256, 256),
    ("Gauss-Spec", 512, 256),
    ("NonGauss-4thPair", 256, 128),
    ("NonGauss-4thPair", 256, 512),
    ("NonGauss-4thPair", 512, 256),
    ("NonGauss-4thPair", 1000, 512),
    ("NonGauss-4thPair", 1000, 256),
    ("NonGauss-4thPair", 5000, 512),
]

R2_GEOM_STEPS: tuple[int, ...] = (0, 500, 1000, 2000, 3000, 5000, 8000, 12000, 16000, 20000, 25000, 30000)


def run_module_sm(
    out_dir: Path,
    seeds: Sequence[int],
    device: torch.device,
    total_steps: int = 30000,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    edges = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS)[0].to(device)
    log_lo, log_hi = math.log(SYNTHETIC_SIGMA_MIN), math.log(SYNTHETIC_SIGMA_MAX)
    S = len(seeds)
    s_idx_grid = torch.arange(S, device=device).unsqueeze(1)
    wf_ones = lambda s: torch.ones_like(s)
    geom_steps = {s for s in R2_GEOM_STEPS if s <= total_steps}

    t_all = time.time()
    rows: list[dict[str, Any]] = []
    r2_rows: list[dict[str, Any]] = []

    for dist_name, n_train, width in SM_CELLS:
        t0 = time.time()
        dist = make_synthetic_distribution(dist_name, dim=64, alpha=1.5, dist_seed=0)
        modes = dist.grouped_modes(device=device, dtype=torch.float32)

        splits_list = [build_synthetic_splits(dist, n_train=n_train, seed=int(s)) for s in seeds]
        train_stack = torch.stack([sp["train"].float().to(device) for sp in splits_list], dim=0)  # (S, N, 64)
        vt_batches = [
            _make_fixed_eval_batch(sp["val_target"], dist, 1020, int(s), "sm_val_target", device=device)
            for sp, s in zip(splits_list, seeds)
        ]
        tr_batches = [
            _make_fixed_eval_batch(sp["train"], dist, min(1020, n_train), int(s), "sm_train_fixed", device=device)
            for sp, s in zip(splits_list, seeds)
        ]
        test_batches = [
            _make_fixed_eval_batch(
                sp["test"], dist, 10000, int(s), "sm_test_strat", stratified_no_replace=True, device=device
            )
            for sp, s in zip(splits_list, seeds)
        ]

        # Sample-size-matched (M = min(N, 1000)) train vs val probes at bins (1=low, 4=mid, 8=high) for R2!
        m_match = min(n_train, 1000)
        r2_probes: list[dict[str, Any]] = []
        for sp, s in zip(splits_list, seeds):
            g_r2 = make_torch_generator(derive_seed(int(s), "r2_mem_geom"), "cpu")
            x_tr_m = sp["train"][:m_match].float()
            x_va_m = sp["val_target"][:m_match].float()
            pb_dict: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for b in (1, 4, 8):
                sb = sample_sigma_in_bin(b, m_match, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=g_r2)
                eps_m = torch.randn((m_match, 64), generator=g_r2)
                pb_dict[b] = (x_tr_m + sb.unsqueeze(1) * eps_m, x_va_m + sb.unsqueeze(1) * eps_m, sb)
            r2_probes.append(pb_dict)

        # Calibrate 1% FPR copy detector per seed
        calibrations = []
        realized_fprs = []
        for sp, s in zip(splits_list, seeds):
            cal_gen = make_torch_generator(derive_seed(int(s), "sm_copy_cal"), "cpu")
            cal = calibrate_copy_detector(sp["train"].float(), sp["val_cal"].float(), device, cal_gen)
            calibrations.append(cal)
            test_d, _ = nearest_two(sp["test"].float(), sp["train"].float(), device)
            realized_fprs.append(float((ratios(test_d) <= cal.threshold).float().mean().item()))

        canon_models = []
        for s in seeds:
            set_seed(derive_seed(int(s), "model_init"))
            canon_models.append(M3TrainableMLP(dim=64, width=width).to(device))
        batched = BatchedEDMMLP(canon_models, device=device)
        opt = torch.optim.Adam(batched.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, fused=True)
        tgen_gpu = torch.Generator(device=device).manual_seed(derive_seed(int(seeds[0]), "sm_gpu_train", dist_name, n_train, width))

        # Per-seed causal state tracking
        canon_steps: list[int] = []
        val_losses = [[] for _ in range(S)]
        tr_losses = [[] for _ in range(S)]
        r_vals = [[] for _ in range(S)]
        best_val_loss = [float("inf")] * S
        best_val_step = [0] * S
        best_val_state: list[dict[str, torch.Tensor] | None] = [None] * S
        recent_states: list[dict[int, dict[str, torch.Tensor]]] = [{} for _ in range(S)]
        tau_cand_step: list[int | None] = [None] * S
        tau_cand_trig: list[int | None] = [None] * S
        tau_cand_state: list[dict[str, torch.Tensor] | None] = [None] * S
        val_min_causal_step: list[int | None] = [None] * S
        val_min_causal_state: list[dict[str, torch.Tensor] | None] = [None] * S

        def _clone_cpu(m: nn.Module) -> dict[str, torch.Tensor]:
            return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        def _check_canon(step_val: int) -> None:
            batched.sync_to_models(canon_models)
            canon_steps.append(step_val)
            for i in range(S):
                ev_v = _eval_batch_full(canon_models[i], vt_batches[i], modes, edges, wf_fn=wf_ones)
                ev_t = _eval_batch_full(canon_models[i], tr_batches[i], modes, edges, wf_fn=wf_ones)
                vl = float(ev_v["loss_wtrain"])
                tl = float(ev_t["loss_wtrain"])
                val_losses[i].append(vl)
                tr_losses[i].append(tl)
                r_vals[i].append(float(ev_v["R_star"]))

                st = _clone_cpu(canon_models[i])
                recent_states[i][step_val] = st
                for old_s in list(recent_states[i].keys()):
                    if old_s < step_val - 1500:
                        del recent_states[i][old_s]

                if vl < best_val_loss[i]:
                    best_val_loss[i] = vl
                    best_val_step[i] = step_val
                    best_val_state[i] = st

                if tau_cand_step[i] is None and len(canon_steps) >= 4:
                    det = [False]
                    for j in range(1, len(canon_steps)):
                        det.append((val_losses[i][j] > val_losses[i][j - 1]) and (tr_losses[i][j] < tr_losses[i][j - 1]))
                    onset = sustained_onset(canon_steps, det, consecutive=3, cadence=500)
                    if onset is not None:
                        tau_cand_step[i] = int(onset)
                        tau_cand_trig[i] = int(step_val)
                        tau_cand_state[i] = copy.deepcopy(recent_states[i][onset])
                        val_min_causal_step[i] = int(best_val_step[i])
                        val_min_causal_state[i] = copy.deepcopy(best_val_state[i])

                # Inline Module R2 Representation Geometry at selected checkpoints!
                if step_val in geom_steps:
                    # Also measure live Heun-30 copy rate at R2 geometry checkpoints (fast on RTX 5090!)
                    s_val = int(seeds[i])
                    if step_val in (0, 2000, 5000, 10000, 16000, 25000, total_steps):
                        g_s = make_torch_generator(derive_seed(s_val, "r2_copy_snap"), "cpu")
                        samps = heun_ode_sample(
                            canon_models[i], 2000, 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX,
                            num_steps=30, device=device, generator=g_s, batch_size=2000,
                        ).cpu()
                        csnap = evaluate_copy_detector(samps, splits_list[i]["train"].float(), calibrations[i], device)
                        snap_copy = float(csnap["copy_rate"])
                    else:
                        snap_copy = float("nan")

                    for b_id, b_lbl in ((1, "low"), (4, "mid"), (8, "high")):
                        xtr_b, xva_b, sb = r2_probes[i][b_id]
                        z_tr = extract_hidden_features(canon_models[i], xtr_b, sb)
                        z_va = extract_hidden_features(canon_models[i], xva_b, sb)
                        r_tr = coding_rate_bits(z_tr, eps=0.5, unit_norm=True)
                        r_va = coding_rate_bits(z_va, eps=0.5, unit_norm=True)
                        rk_tr = effective_rank(z_tr, unit_norm=True, center=True)
                        rk_va = effective_rank(z_va, unit_norm=True, center=True)
                        nn_tr = feature_nn_ratio(z_tr, z_tr, exclude_self=True)
                        nn_va = feature_nn_ratio(z_va, z_tr, exclude_self=False)
                        jac_tr = hutchinson_jacobian_rms(
                            canon_models[i], xtr_b[:128], sb[:128], n_probes=4, seed=derive_seed(s_val, step_val, b_id, "tr")
                        ) if b_id in (1, 4) else float("nan")
                        jac_va = hutchinson_jacobian_rms(
                            canon_models[i], xva_b[:128], sb[:128], n_probes=4, seed=derive_seed(s_val, step_val, b_id, "va")
                        ) if b_id in (1, 4) else float("nan")
                        r2_rows.append(
                            {
                                "dist": dist_name, "n": n_train, "width": width, "seed": s_val,
                                "step": step_val, "regime": b_lbl, "bin": b_id,
                                "val_loss": vl, "train_loss": tl, "R_val": float(ev_v["R_star"]),
                                "snap_copy_rate": snap_copy,
                                "R_eps_train": r_tr, "R_eps_val": r_va, "delta_R_tv": r_tr - r_va,
                                "eff_rank_train": rk_tr, "eff_rank_val": rk_va, "delta_rank_tv": rk_tr - rk_va,
                                "feat_nn_ratio_train": nn_tr, "feat_nn_ratio_val": nn_va,
                                "jac_rms_train": jac_tr, "jac_rms_val": jac_va,
                                "delta_jac_tv": jac_tr - jac_va if np.isfinite(jac_tr) else float("nan"),
                            }
                        )

        _check_canon(0)
        ones_wf = torch.ones((S, 64), device=device, dtype=torch.float32)
        for step in range(1, total_steps + 1):
            batched.train()
            idx = torch.randint(0, n_train, (S, 64), generator=tgen_gpu, device=device)
            x0 = train_stack[s_idx_grid, idx]
            u = torch.rand((S, 64), generator=tgen_gpu, device=device)
            sig = torch.exp(log_lo + u * (log_hi - log_lo))
            eps = torch.randn((S, 64, 64), generator=tgen_gpu, device=device)
            x_sig = x0 + sig.unsqueeze(-1) * eps
            opt.zero_grad(set_to_none=True)
            pred_f = batched.forward_F(x_sig, sig)
            loss = batched_edm_f_loss(pred_f, x0, eps, sig, ones_wf)
            loss.backward()
            opt.step()
            if step % 500 == 0:
                _check_canon(step)

        batched.sync_to_models(canon_models)
        for i, s in enumerate(seeds):
            final_state = _clone_cpu(canon_models[i])
            r0 = r_vals[i][0]
            tau_gen = sustained_onset(canon_steps, [r <= 0.15 * r0 for r in r_vals[i]], consecutive=3, cadence=500)
            policies = [
                ("final_30k", total_steps, total_steps, final_state),
                (
                    "stop_tau_cand",
                    tau_cand_step[i] if tau_cand_step[i] is not None else total_steps,
                    tau_cand_trig[i] if tau_cand_trig[i] is not None else total_steps,
                    tau_cand_state[i] if tau_cand_state[i] is not None else final_state,
                ),
                (
                    "stop_val_min_causal",
                    val_min_causal_step[i] if val_min_causal_step[i] is not None else best_val_step[i],
                    tau_cand_trig[i] if tau_cand_trig[i] is not None else total_steps,
                    val_min_causal_state[i] if val_min_causal_state[i] is not None else best_val_state[i],
                ),
                ("stop_val_min_30k", best_val_step[i], total_steps, best_val_state[i]),
            ]
            for policy_name, ckpt_step, compute_steps, state in policies:
                canon_models[i].load_state_dict({k: v.to(device) for k, v in state.items()})
                canon_models[i].eval()
                test_res = _eval_batch_full(canon_models[i], test_batches[i], modes, edges)
                samp_gen = make_torch_generator(derive_seed(int(s), "sm_heun_sample"), "cpu")
                samples = heun_ode_sample(
                    canon_models[i], 5000, 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX,
                    num_steps=30, device=device, generator=samp_gen, batch_size=2500,
                ).cpu()
                kurt_rmse_all = float(evaluate_kurtosis_rmse(samples, dist.target_kurtosis(), eigenbasis_U=dist.U))
                mmd = compute_multiscale_rbf_mmd2(
                    samples.to(device), splits_list[i]["test"][:5000].float().to(device)
                )
                cstats = evaluate_copy_detector(samples, splits_list[i]["train"].float(), calibrations[i], device)
                rows.append(
                    {
                        "dist": dist_name, "n": n_train, "width": width, "seed": int(s),
                        "policy": policy_name, "ckpt_step": int(ckpt_step), "compute_steps": int(compute_steps),
                        "tau_gen": tau_gen, "tau_cand": tau_cand_step[i],
                        "R_test": test_res["R_star"],
                        "mmd2_multiscale_mean": float(mmd["mmd2_multiscale_mean"]),
                        "kurtosis_rmse": kurt_rmse_all,
                        "copy_rate": float(cstats["copy_rate"]),
                        "copy_positive": bool(cstats["copy_positive"]),
                        "realized_test_fpr": realized_fprs[i],
                        "elapsed_s": round(time.time() - t0, 1),
                    }
                )
        print(f"[S-M + R2] {dist_name} N={n_train} w={width} ({S} seeds) done in {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows).sort_values(["dist", "n", "width", "policy", "seed"]).reset_index(drop=True)
    df.to_csv(out_dir / "sm_per_seed.csv", index=False)
    df_r2 = pd.DataFrame(r2_rows)
    df_r2.to_csv(out_dir / "r2_memorization_geometry.csv", index=False)

    summary = df.groupby(["dist", "n", "width", "policy"], as_index=False).agg(
        ckpt_step=("ckpt_step", "mean"),
        compute_steps=("compute_steps", "mean"),
        R_test=("R_test", "mean"),
        mmd2=("mmd2_multiscale_mean", "mean"),
        kurt_rmse=("kurtosis_rmse", "mean"),
        copy_pct=("copy_rate", lambda x: 100.0 * x.mean()),
        copy_pos_cnt=("copy_positive", "sum"),
    )
    summary.to_csv(out_dir / "sm_summary.csv", index=False)
    print(f"\n=== [S-M] EARLY STOPPING SUMMARY ({time.time()-t_all:.1f}s total) ===")
    print(summary.to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# 6. MODULE S-P: Short Live-Adam Shadow Rollout (P1) & Causal Calibrated JVP (P2)
# ---------------------------------------------------------------------------

SP_ORIGINS: tuple[int, ...] = (500, 1000, 2000, 4000, 6000, 8000, 10000)
SP_EVAL_ORIGINS: tuple[int, ...] = (1000, 2000, 4000, 6000, 8000, 10000)
SP_FORK_STEPS: tuple[int, ...] = (1000, 2000, 4000, 8000)
SP_EXP4_CELLS: list[tuple[str, int, int]] = [
    ("Gauss-Spec", 256, 256),
    ("NonGauss-4thPair", 128, 64),
    ("NonGauss-4thPair", 256, 512),
    ("NonGauss-4thPair", 512, 256),
    ("NonGauss-4thPair", 1000, 512),
    ("NonGauss-4thPair", 5000, 512),
]
SP_INTERVENTIONS: dict[str, tuple[str, str, str | None]] = {
    "min_snr_5": ("log_uniform", "min_snr_5", None),
    "q_low_edm": ("q_low", "edm", None),
    "qw_control_edm": ("q_low", "edm", "log_uniform"),
}


def _run_live_adam_shadow(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    train_pool: torch.Tensor,
    vp_batch: Mapping[str, torch.Tensor],
    modes: Mapping[str, torch.Tensor],
    edges: torch.Tensor,
    q_type: str,
    w_type: str,
    qw_target_q: str | None,
    train_rng_state: torch.Tensor,
    k_steps: Sequence[int] = (20, 50),
    base_wf_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[int, dict[str, Any]]:
    dev = next(model.parameters()).device
    snap = snapshot_training_state(model, opt)
    max_k = max(k_steps)
    gen = torch.Generator(device="cpu")
    gen.set_state(train_rng_state.clone())
    n_train = len(train_pool)

    base_ev = _eval_batch_full(model, vp_batch, modes, edges, wf_fn=base_wf_fn)
    mode_names = list(modes.keys())
    base_Q = np.stack([base_ev["E_vb"][m] for m in mode_names])

    out: dict[int, dict[str, Any]] = {}
    try:
        for k in range(1, max_k + 1):
            model.train()
            idx = torch.randint(0, n_train, (64,), generator=gen).to(dev)
            x0 = train_pool[idx]
            sigma = sample_sigma(q_type, 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen).to(dev)
            eps = torch.randn(x0.shape, generator=gen).to(dev)
            x_sig = x0 + sigma.unsqueeze(1) * eps
            wf = weight_f(
                w_type, q_type, sigma, sigma_min=SYNTHETIC_SIGMA_MIN, sigma_max=SYNTHETIC_SIGMA_MAX,
                sigma_data=1.0, qw_target_q=qw_target_q,
            )
            opt.zero_grad(set_to_none=True)
            _, f_pred = model(x_sig, sigma, return_f=True)
            loss = weighted_loss(None, x0, sigma, wf, mode="f", pred_f=f_pred, eps=eps)
            loss.backward()
            opt.step()

            if k in k_steps:
                ev_k = _eval_batch_full(model, vp_batch, modes, edges, wf_fn=base_wf_fn)
                Q_k = np.stack([ev_k["E_vb"][m] for m in mode_names])
                out[k] = {
                    "Q_k": Q_k,
                    "Q_0": base_Q,
                    "R_delta": float(ev_k["R_star"] - base_ev["R_star"]),
                    "wtrain_delta": float(ev_k.get("loss_wtrain", 0.0) - base_ev.get("loss_wtrain", 0.0)),
                }
    finally:
        restore_training_state(model, opt, snap)
    return out


def _causal_ridge_gamma(past_x: list[np.ndarray], past_y: list[np.ndarray], lam: float = 1e-3) -> float:
    if not past_x:
        return 0.0
    x = np.concatenate([a.ravel() for a in past_x])
    y = np.concatenate([b.ravel() for b in past_y])
    denom = float(np.dot(x, x)) + lam
    if denom <= 1e-18:
        return 0.0
    return float(np.clip(np.dot(x, y) / denom, 0.0, 1.0))


def _run_one_sp_gpu(
    cohort: str,
    dist_name: str,
    n_train: int,
    width: int,
    seed: int,
    run_forks: bool,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    t0 = time.time()
    total_steps = 12000 if cohort == "exp3" else 30000
    dist = make_synthetic_distribution(dist_name, dim=64, alpha=1.5, dist_seed=0)
    splits = build_synthetic_splits(dist, n_train=n_train, seed=seed)
    modes = dist.grouped_modes(device=device, dtype=torch.float32)
    mode_names = list(modes.keys())
    edges = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS)[0].to(device)

    vp_batch = _make_fixed_eval_batch(splits["val_probe"], dist, 1020, seed, "sp_val_probe", device=device)
    vt_batch = _make_fixed_eval_batch(splits["val_target"], dist, 1020, seed, "sp_val_target", device=device)
    tr_fixed = _make_fixed_eval_batch(splits["train"], dist, min(1020, n_train), seed, "sp_train_fixed", device=device)
    test_batch = _make_fixed_eval_batch(
        splits["test"], dist, 10000, seed, "sp_test_strat", stratified_no_replace=True, device=device
    )

    set_seed(derive_seed(seed, "model_init"))
    model = M3TrainableMLP(dim=64, width=width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    train_gen = make_torch_generator(derive_seed(seed, "sp_train_loop"), "cpu")
    train_pool = splits["train"].float().to(device)
    val_probe_pool = splits["val_probe"].float().to(device)
    wf_ones = lambda s: torch.ones_like(s)

    noise_cfg = {
        "sigma_min": SYNTHETIC_SIGMA_MIN, "sigma_max": SYNTHETIC_SIGMA_MAX,
        "sigma_data": 1.0, "num_bins": NUM_NOISE_BINS, "q_type": "log_uniform", "w_type": "edm",
    }
    prereg_ivs = [
        {"name": name, "q_type": q, "w_type": w, "qw_target_q": qw}
        for name, (q, w, qw) in SP_INTERVENTIONS.items()
    ] if run_forks else []

    vp_Q_hist: dict[int, np.ndarray] = {}
    vp_R_hist: dict[int, float] = {}
    vt_loss_hist: dict[int, float] = {}
    tr_loss_hist: dict[int, float] = {}
    test_Q_hist: dict[int, np.ndarray] = {}
    test_R_hist: dict[int, float] = {}
    probe_cache: dict[int, dict[str, Any]] = {}
    shadow_cache: dict[int, dict[int, dict[str, Any]]] = {}
    fork_rows: list[dict[str, Any]] = []
    test_steps_needed = {s for s in SP_EVAL_ORIGINS} | {s + 2000 for s in SP_EVAL_ORIGINS}

    def _record_canon(step: int) -> None:
        ev_vp = _eval_batch_full(model, vp_batch, modes, edges, wf_fn=wf_ones)
        vp_Q_hist[step] = np.stack([ev_vp["E_vb"][m] for m in mode_names])
        vp_R_hist[step] = float(ev_vp["R_star"])
        if cohort == "exp4":
            ev_vt = _eval_batch_full(model, vt_batch, modes, edges, wf_fn=wf_ones)
            ev_tr = _eval_batch_full(model, tr_fixed, modes, edges, wf_fn=wf_ones)
            vt_loss_hist[step] = float(ev_vt["loss_wtrain"])
            tr_loss_hist[step] = float(ev_tr["loss_wtrain"])
        if step in test_steps_needed:
            ev_te = _eval_batch_full(model, test_batch, modes, edges)
            test_Q_hist[step] = np.stack([ev_te["E_vb"][m] for m in mode_names])
            test_R_hist[step] = float(ev_te["R_star"])

        if step in SP_ORIGINS:
            pr = run_inline_exp2_probe(
                model=model, optimizer=opt, opt_type="adam", lr=1e-3,
                train_pool=train_pool, val_probe_pool=val_probe_pool,
                dist_or_mstar=dist, modes_V=modes, noise_cfg=noise_cfg,
                w_f_fn=wf_ones, preregistered_interventions=(prereg_ivs if step in SP_FORK_STEPS else None),
                probe_batch_size=512, eval_batch_size=256, seed=derive_seed(seed, "sp_probe", step),
            )
            probe_cache[step] = pr

            sh = _run_live_adam_shadow(
                model, opt, train_pool, vp_batch, modes, edges,
                q_type="log_uniform", w_type="edm", qw_target_q=None,
                train_rng_state=train_gen.get_state(), k_steps=(20, 50), base_wf_fn=wf_ones,
            )
            shadow_cache[step] = sh

            if run_forks and step in SP_FORK_STEPS:
                floor = np.maximum(1e-4 * vp_Q_hist[0], 1e-15)
                b3_slope = _three_point_slope(vp_Q_hist, step, floor)
                base_qw = _qw_scale_adam("log_uniform", "edm", None)
                snap_fork = snapshot_training_state(model, opt)
                rng_snap = train_gen.get_state().clone()

                past_jvp_x, past_sh50_x, past_y = [], [], []
                for s_prev in sorted(probe_cache.keys()):
                    if s_prev >= step:
                        continue
                    h_p = step - s_prev
                    denom_p = vp_Q_hist[s_prev] + floor
                    y_p = np.log((vp_Q_hist[step] + floor) / denom_p)
                    x_jvp_p = h_p * probe_cache[s_prev]["v_hat_val_jvp"] / denom_p
                    sh_p = shadow_cache[s_prev][50]
                    x_sh_p = np.log((sh_p["Q_k"] + floor) / (sh_p["Q_0"] + floor))
                    past_jvp_x.append(x_jvp_p)
                    past_sh50_x.append(x_sh_p)
                    past_y.append(y_p)
                gamma_jvp = _causal_ridge_gamma(past_jvp_x, past_y, lam=1.0)
                if past_sh50_x:
                    xs = np.concatenate([a.ravel() for a in past_sh50_x])
                    ys = np.concatenate([b.ravel() for b in past_y])
                    gamma_sh50 = float(np.clip(np.dot(xs, ys) / (np.dot(xs, xs) + 1e-2), 0.0, 20.0))
                else:
                    gamma_sh50 = 1.0

                for iv_name, (iq, iw, iqw) in SP_INTERVENTIONS.items():
                    sh_iv = _run_live_adam_shadow(
                        model, opt, train_pool, vp_batch, modes, edges,
                        q_type=iq, w_type=iw, qw_target_q=iqw,
                        train_rng_state=rng_snap, k_steps=(20, 50), base_wf_fn=wf_ones,
                    )
                    gen_f = torch.Generator(device="cpu")
                    gen_f.set_state(rng_snap.clone())
                    try:
                        for _ in range(2000):
                            model.train()
                            idx_f = torch.randint(0, n_train, (64,), generator=gen_f).to(device)
                            x0_f = train_pool[idx_f]
                            sig_f = sample_sigma(iq, 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen_f).to(device)
                            eps_f = torch.randn(x0_f.shape, generator=gen_f).to(device)
                            xs_f = x0_f + sig_f.unsqueeze(1) * eps_f
                            wf_f = weight_f(
                                iw, iq, sig_f, sigma_min=SYNTHETIC_SIGMA_MIN,
                                sigma_max=SYNTHETIC_SIGMA_MAX, sigma_data=1.0, qw_target_q=iqw,
                            )
                            opt.zero_grad(set_to_none=True)
                            _, fp_f = model(xs_f, sig_f, return_f=True)
                            loss_f = weighted_loss(None, x0_f, sig_f, wf_f, mode="f", pred_f=fp_f, eps=eps_f)
                            loss_f.backward()
                            opt.step()
                        te_fut = _eval_batch_full(model, test_batch, modes, edges)
                        Q_fut_test = np.stack([te_fut["E_vb"][m] for m in mode_names])
                    finally:
                        restore_training_state(model, opt, snap_fork)

                    H = 2000
                    actual = np.log((Q_fut_test + floor) / (test_Q_hist[step] + floor))
                    denom = vp_Q_hist[step] + floor
                    v_jvp_iv = pr["intervention_forecasts"][iv_name]["v_hat_val_jvp"]
                    jvp_raw = H * v_jvp_iv / denom
                    d20 = np.log((sh_iv[20]["Q_k"] + floor) / (sh_iv[20]["Q_0"] + floor))
                    d50 = np.log((sh_iv[50]["Q_k"] + floor) / (sh_iv[50]["Q_0"] + floor))
                    pow_fac_50 = math.log(1.0 + H / float(step)) / math.log(1.0 + 50.0 / float(step))
                    iv_scale = _qw_scale_adam(iq, iw, iqw) / base_qw

                    preds = {
                        "zero_pred": np.zeros_like(actual),
                        "baseline3b": H * b3_slope * iv_scale if b3_slope is not None else np.full_like(actual, np.nan),
                        "jvp_raw": jvp_raw,
                        "jvp_causal_cal": gamma_jvp * jvp_raw,
                        "shadow_K20_raw": d20,
                        "shadow_K50_raw": d50,
                        "shadow_K50_pow": pow_fac_50 * d50,
                        "shadow_K50_cal": gamma_sh50 * d50,
                    }
                    for pname, pred in preds.items():
                        a_flat, p_flat = actual.ravel(), pred.ravel()
                        if not np.isfinite(p_flat).all():
                            continue
                        fork_rows.append(
                            {
                                "cohort": "exp3", "task": "1b", "seed": seed,
                                "run": f"{dist_name}_fork_{step}_{iv_name}",
                                "step": step, "predictor": pname,
                                "rmse": float(np.sqrt(np.mean((p_flat - a_flat) ** 2))),
                                "spearman": float(spearmanr(a_flat, p_flat).statistic) if np.ptp(p_flat) > 0 else float("nan"),
                            }
                        )

    _record_canon(0)
    for step in range(1, total_steps + 1):
        model.train()
        idx = torch.randint(0, n_train, (64,), generator=train_gen).to(device)
        x0 = train_pool[idx]
        sigma = sample_sigma("log_uniform", 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=train_gen).to(device)
        eps = torch.randn(x0.shape, generator=train_gen).to(device)
        x_sig = x0 + sigma.unsqueeze(1) * eps
        opt.zero_grad(set_to_none=True)
        _, f_pred = model(x_sig, sigma, return_f=True)
        loss = weighted_loss(None, x0, sigma, torch.ones_like(sigma), mode="f", pred_f=f_pred, eps=eps)
        loss.backward()
        opt.step()
        if step % 500 == 0:
            _record_canon(step)

    floor = np.maximum(1e-4 * vp_Q_hist[0], 1e-15)
    run_id = f"{dist_name}_n{n_train}_w{width}"
    t1a_records: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    t2_labels: list[float] = []
    t2_scores: dict[str, list[float]] = {k: [] for k in ("baseline3", "jvp_raw", "shadow_K20_risk", "shadow_K50_risk")}

    for step in SP_EVAL_ORIGINS:
        fut = step + 2000
        if fut not in test_Q_hist:
            continue
        H = 2000
        actual = np.log((test_Q_hist[fut] + floor) / (test_Q_hist[step] + floor))
        denom = vp_Q_hist[step] + floor
        pr = probe_cache[step]
        jvp_raw = H * pr["v_hat_val_jvp"] / denom
        b3 = _three_point_slope(vp_Q_hist, step, floor)

        past_jvp_x, past_sh50_x, past_y = [], [], []
        for s_prev in sorted(probe_cache.keys()):
            if s_prev >= step:
                continue
            h_p = step - s_prev
            denom_p = vp_Q_hist[s_prev] + floor
            y_p = np.log((vp_Q_hist[step] + floor) / denom_p)
            x_jvp_p = h_p * probe_cache[s_prev]["v_hat_val_jvp"] / denom_p
            sh_p = shadow_cache[s_prev][50]
            x_sh_p = np.log((sh_p["Q_k"] + floor) / (sh_p["Q_0"] + floor))
            past_jvp_x.append(x_jvp_p)
            past_sh50_x.append(x_sh_p)
            past_y.append(y_p)
        gamma_jvp = _causal_ridge_gamma(past_jvp_x, past_y, lam=1.0)
        xs = np.concatenate([a.ravel() for a in past_sh50_x])
        ys = np.concatenate([b.ravel() for b in past_y])
        gamma_sh50 = float(np.clip(np.dot(xs, ys) / (np.dot(xs, xs) + 1e-2), 0.0, 20.0))

        sh20 = shadow_cache[step][20]
        sh50 = shadow_cache[step][50]
        d20 = np.log((sh20["Q_k"] + floor) / (sh20["Q_0"] + floor))
        d50 = np.log((sh50["Q_k"] + floor) / (sh50["Q_0"] + floor))
        pow_fac_50 = math.log(1.0 + H / float(step)) / math.log(1.0 + 50.0 / float(step))

        preds = {
            "zero_pred": np.zeros_like(actual),
            "baseline3": H * b3 if b3 is not None else np.full_like(actual, np.nan),
            "jvp_raw": jvp_raw,
            "jvp_causal_cal": gamma_jvp * jvp_raw,
            "shadow_K20_raw": d20,
            "shadow_K50_raw": d50,
            "shadow_K50_pow": pow_fac_50 * d50,
            "shadow_K50_cal": gamma_sh50 * d50,
        }
        for pname, pred in preds.items():
            if np.isfinite(pred).all():
                a_list, p_list = t1a_records.setdefault(pname, ([], []))
                a_list.append(actual.ravel())
                p_list.append(pred.ravel())

        r_inc = float(test_R_hist[fut] - test_R_hist[step] > 0.0)
        b3_r = _three_point_slope(vp_R_hist, step, 1e-4 * vp_R_hist[0])
        if b3_r is not None:
            t2_labels.append(r_inc)
            t2_scores["baseline3"].append(float(b3_r))
            t2_scores["jvp_raw"].append(float(H * pr["r_star_vel_jvp"]))
            t2_scores["shadow_K20_risk"].append(float(sh20["R_delta"]))
            t2_scores["shadow_K50_risk"].append(float(sh50["R_delta"]))

    path_rows: list[dict[str, Any]] = []
    for pname, (a_list, p_list) in t1a_records.items():
        a_all = np.concatenate(a_list)
        p_all = np.concatenate(p_list)
        path_rows.append(
            {
                "cohort": cohort, "task": "1a", "seed": seed, "run": run_id,
                "step": -1, "predictor": pname,
                "rmse": float(np.sqrt(np.mean((p_all - a_all) ** 2))),
                "spearman": float(spearmanr(a_all, p_all).statistic) if np.ptp(p_all) > 0 else float("nan"),
                "auroc": float("nan"),
            }
        )
    lbl_arr = np.array(t2_labels, dtype=np.float64)
    for pname, s_list in t2_scores.items():
        path_rows.append(
            {
                "cohort": cohort, "task": "2", "seed": seed, "run": run_id,
                "step": -1, "predictor": pname,
                "rmse": float("nan"), "spearman": float("nan"),
                "auroc": _auc(lbl_arr, np.array(s_list, dtype=np.float64)),
            }
        )

    corrob_row: dict[str, Any] | None = None
    if cohort == "exp4":
        csteps = sorted(vt_loss_hist.keys())
        det = [False]
        for i in range(1, len(csteps)):
            s0, s1 = csteps[i - 1], csteps[i]
            det.append((vt_loss_hist[s1] > vt_loss_hist[s0]) and (tr_loss_hist[s1] < tr_loss_hist[s0]))
        tau_cand = sustained_onset(csteps, det, consecutive=3, cadence=500)
        jvp_win = sh50_win = jvp_any = sh50_any = False
        if tau_cand is not None:
            for ps_step, pr in probe_cache.items():
                if ps_step >= tau_cand:
                    if pr["overfit_inner_wtrain"] > 0:
                        jvp_any = True
                        if ps_step <= tau_cand + 1000:
                            jvp_win = True
                    if shadow_cache[ps_step][50]["wtrain_delta"] > 0:
                        sh50_any = True
                        if ps_step <= tau_cand + 1000:
                            sh50_win = True
        corrob_row = {
            "run": run_id, "seed": seed, "tau_cand": tau_cand,
            "jvp_corrob_win1k": jvp_win, "shadow50_corrob_win1k": sh50_win,
            "jvp_corrob_any": jvp_any, "shadow50_corrob_any": sh50_any,
        }

    return {"path_rows": path_rows, "fork_rows": fork_rows, "corrob": corrob_row, "elapsed_s": time.time() - t0}


def run_module_sp(out_dir: Path, seeds: Sequence[int], device: torch.device) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, str, int, int, int, bool]] = []
    for d in ("Gauss-Spec", "NonGauss-4thPair"):
        for s in seeds:
            tasks.append(("exp3", d, 5000, 256, int(s), True))
    for d, n, w in SP_EXP4_CELLS:
        for s in seeds:
            tasks.append(("exp4", d, n, w, int(s), False))

    print(f"[S-P] Running {len(tasks)} base runs (+ 120 forks + K=20/50 shadow) sequentially on {device}...", flush=True)
    t0 = time.time()
    all_rows: list[dict[str, Any]] = []
    corrob_rows: list[dict[str, Any]] = []
    for i, (cohort, d, n, w, s, rf) in enumerate(tasks, 1):
        res = _run_one_sp_gpu(cohort, d, n, w, s, rf, device)
        all_rows.extend(res["path_rows"])
        all_rows.extend(res["fork_rows"])
        if res["corrob"] is not None:
            corrob_rows.append(res["corrob"])
        if i % 4 == 0 or i == len(tasks):
            print(f"[S-P] Done {i}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "sp_per_run.csv", index=False)

    seed_agg = df.groupby(["cohort", "task", "predictor", "seed"], as_index=False).agg(
        runs=("run", "count"), rmse=("rmse", "mean"), spearman=("spearman", "mean"), auroc=("auroc", "mean"),
    )
    seed_agg.to_csv(out_dir / "sp_per_seed.csv", index=False)

    overall = seed_agg.groupby(["cohort", "task", "predictor"], as_index=False).agg(
        seeds=("seed", "count"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
    )
    overall.to_csv(out_dir / "sp_overall.csv", index=False)
    print("\n=== [S-P] FORECASTING & RISK RANKING SUMMARY (Fresh seeds 201-205) ===")
    print(overall.to_string(index=False), flush=True)

    if corrob_rows:
        cdf = pd.DataFrame(corrob_rows)
        cdf.to_csv(out_dir / "sp_overfit_corroboration.csv", index=False)
        cand_df = cdf[cdf.tau_cand.notna()]
        print(f"\n=== [S-P] OVERFIT CORROBORATION ON {len(cand_df)}/{len(cdf)} tau_cand RUNS ===")
        print(
            f"  1-step JVP  (win1k): {cand_df.jvp_corrob_win1k.sum()}/{len(cand_df)} | (any >= cand): {cand_df.jvp_corrob_any.sum()}/{len(cand_df)}\n"
            f"  K=50 Shadow (win1k): {cand_df.shadow50_corrob_win1k.sum()}/{len(cand_df)} | (any >= cand): {cand_df.shadow50_corrob_any.sum()}/{len(cand_df)}",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", choices=["sw", "sm", "sp", "all"], default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results/ext_solutions")
    p.add_argument("--steps", type=int, default=30000)
    args = p.parse_args()

    dev = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.module in ("sw", "all"):
        run_module_sw(args.out, args.seeds, dev, total_steps=args.steps)
    if args.module in ("sm", "all"):
        run_module_sm(args.out, args.seeds, dev, total_steps=args.steps)
    if args.module in ("sp", "all"):
        run_module_sp(args.out, args.seeds, dev)


if __name__ == "__main__":
    main()
