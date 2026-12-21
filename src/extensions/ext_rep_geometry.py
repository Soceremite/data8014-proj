"""Prof. Yi Ma DATA 8014 Representation Geometry, Coding-Rate & MCR^2 Diagnostics (Module R).

Implements exact base-2 coding rate R_eps(Z), conditional coding rate R_eps^c(Z | Pi),
MCR^2 coding rate reduction Delta R_eps = R_eps - R_eps^c (Ch. 4 / HW3), effective rank
r_eff(Z), cross-scale linear CKA, low-rank subspace probe R^2 (wang2026lowdim), and
train-vs-val representation divergence + Hutchinson Jacobian norm across the edge of
memorization (buchanan2025edge / Book Sec. 3.3).

All evaluations run on fresh disjoint seeds (201-205 synthetic; 201-203 CIFAR-10),
strictly isolated from locked Shift A/B/C test artifacts.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.synthetic import GMMCrossDistribution, build_synthetic_splits, make_synthetic_distribution
from src.extensions.batched_mlp import BatchedEDMMLP, batched_edm_f_loss
from src.models.linear_fixed import M2bFrozenMLPDenoiser, _edm_coeffs
from src.models.mlp import M3TrainableMLP, M4DecoupledMLP
from src.probes.exp1_modes import evaluate_mode_risks
from src.utils.noise import (
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    get_noise_bins,
    sample_sigma,
    sample_sigma_in_bin,
    weighted_loss,
)
from src.utils.seed import derive_seed, make_torch_generator, set_seed


# ---------------------------------------------------------------------------
# 1. Exact DATA 8014 / Ch. 4 Representation Geometry Primitives
# ---------------------------------------------------------------------------

def unit_normalize_rows(Z: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Project feature rows onto the unit sphere S^{d-1} (HW3 Part 3c scale control)."""
    z64 = Z.detach().to(device="cpu", dtype=torch.float64)
    norms = torch.linalg.norm(z64, dim=-1, keepdim=True)
    mean_norm = float(norms.mean().item())
    return z64 / norms.clamp_min(1e-12), mean_norm


def coding_rate_bits(Z: torch.Tensor, eps: float = 0.5, unit_norm: bool = True) -> float:
    """Exact base-2 coding rate R_eps(Z) = 0.5 * log2 det(I_d + (d / (N * eps^2)) Z^T Z)."""
    z = unit_normalize_rows(Z)[0] if unit_norm else Z.detach().to(device="cpu", dtype=torch.float64)
    n, d = z.shape
    if n == 0 or d == 0:
        return float("nan")
    coef = float(d) / (float(n) * float(eps) * float(eps))
    # Use smaller of d x d or N x N via Sylvester's determinant identity
    if d <= n:
        mat = torch.eye(d, dtype=torch.float64) + coef * (z.T @ z)
    else:
        mat = torch.eye(n, dtype=torch.float64) + coef * (z @ z.T)
    mat = 0.5 * (mat + mat.T)
    sign, logdet = torch.linalg.slogdet(mat)
    if float(sign.item()) <= 0.0:
        return float("nan")
    return float(0.5 * logdet.item() / math.log(2.0))


def mcr2_rate_reduction(
    Z: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.5,
    unit_norm: bool = True,
) -> dict[str, float]:
    """Compute whole-data R_eps(Z), conditional R_eps^c(Z | Pi), and MCR^2 Delta R_eps."""
    z = unit_normalize_rows(Z)[0] if unit_norm else Z.detach().to(device="cpu", dtype=torch.float64)
    lbl = labels.detach().cpu().long()
    n = z.shape[0]
    r_tot = coding_rate_bits(z, eps=eps, unit_norm=False)
    r_cond = 0.0
    for k in torch.unique(lbl).tolist():
        mask = lbl == k
        nk = int(mask.sum().item())
        if nk > 0:
            r_cond += (float(nk) / float(n)) * coding_rate_bits(z[mask], eps=eps, unit_norm=False)
    return {
        "R_eps": float(r_tot),
        "R_eps_c": float(r_cond),
        "Delta_R": float(r_tot - r_cond),
    }


def effective_rank(Z: torch.Tensor, unit_norm: bool = True, center: bool = True) -> float:
    """Roy & Vetterli spectral entropy effective rank exp(-sum p_i log p_i) (width-invariant)."""
    z = unit_normalize_rows(Z)[0] if unit_norm else Z.detach().to(device="cpu", dtype=torch.float64)
    if center:
        z = z - z.mean(dim=0, keepdim=True)
    # Singular values of Z give eigenvalues of Z^T Z = s^2
    s = torch.linalg.svdvals(z)
    lam = s.square()
    tot = float(lam.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = (lam / tot).clamp_min(1e-18)
    ent = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(ent))


def linear_cka(Za: torch.Tensor, Zb: torch.Tensor) -> float:
    """Rotation- and scale-invariant linear CKA between representations on paired inputs."""
    a = Za.detach().to(device="cpu", dtype=torch.float64)
    b = Zb.detach().to(device="cpu", dtype=torch.float64)
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    cross = a.T @ b
    ga = a.T @ a
    gb = b.T @ b
    denom = float(torch.linalg.norm(ga, ord="fro").item() * torch.linalg.norm(gb, ord="fro").item())
    if denom <= 1e-18:
        return float("nan")
    return float(cross.square().sum().item() / denom)


def ridge_subspace_r2(
    Z_fit: torch.Tensor,
    Y_fit: torch.Tensor,
    Z_eval: torch.Tensor,
    Y_eval: torch.Tensor,
    lam: float = 1e-2,
) -> float:
    """Out-of-sample linear-probe R^2 predicting subspace coordinates Y from features Z."""
    zf = Z_fit.detach().to(device="cpu", dtype=torch.float64)
    yf = Y_fit.detach().to(device="cpu", dtype=torch.float64)
    ze = Z_eval.detach().to(device="cpu", dtype=torch.float64)
    ye = Y_eval.detach().to(device="cpu", dtype=torch.float64)
    z_mu = zf.mean(dim=0, keepdim=True)
    y_mu = yf.mean(dim=0, keepdim=True)
    zf_c = zf - z_mu
    yf_c = yf - y_mu
    ze_c = ze - z_mu
    ye_c = ye - y_mu
    d = zf_c.shape[1]
    n = zf_c.shape[0]
    gram = (zf_c.T @ zf_c) / float(n) + float(lam) * torch.eye(d, dtype=torch.float64)
    rhs = (zf_c.T @ yf_c) / float(n)
    w = torch.linalg.solve(gram, rhs)
    pred = ze_c @ w
    mse = float((pred - ye_c).square().sum().item())
    var = float(ye_c.square().sum().item())
    return float(1.0 - mse / max(var, 1e-18))


def feature_nn_ratio(Z_query: torch.Tensor, Z_ref: torch.Tensor, exclude_self: bool = False) -> float:
    """Median d1/d2 nearest-neighbor ratio in unit-normalized hidden feature space."""
    zq = unit_normalize_rows(Z_query)[0]
    zr = unit_normalize_rows(Z_ref)[0]
    dist = torch.cdist(zq, zr).clamp_min(0.0)
    k = 3 if exclude_self else 2
    vals = dist.topk(k, dim=1, largest=False).values
    d1 = vals[:, 1] if exclude_self else vals[:, 0]
    d2 = vals[:, 2] if exclude_self else vals[:, 1]
    ratio = torch.where(d2 > 1e-12, d1 / d2, torch.ones_like(d1))
    return float(ratio.median().item())


def hutchinson_jacobian_rms(
    model: nn.Module,
    x_sigma: torch.Tensor,
    sigma: torch.Tensor,
    n_probes: int = 4,
    seed: int = 0,
) -> float:
    """Estimate RMS denoiser input Jacobian sqrt(E[||dD/dx||_F^2 / d]) via Rademacher Hutchinson probes."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    x = x_sigma.detach().to(dev, dtype=torch.float32)
    s = sigma.detach().to(dev, dtype=torch.float32)
    gen = make_torch_generator(seed, "cpu")
    acc = 0.0
    d = x.shape[1]
    for _ in range(n_probes):
        v = (torch.randint(0, 2, x.shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(dev)
        x_req = x.detach().requires_grad_(True)
        d_out = model(x_req, s)
        # Vector-Jacobian product v^T J_D(x)
        vjp = torch.autograd.grad((d_out * v).sum(), x_req, create_graph=False)[0]
        acc += float(vjp.square().sum(dim=-1).mean().item()) / float(d)
    if was_train:
        model.train()
    return float(math.sqrt(max(acc / float(n_probes), 0.0)))


@torch.no_grad()
def extract_hidden_features(
    model: nn.Module,
    x_sigma: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Extract pre-readout normalized hidden representation Z(x_sigma, sigma) for 64D models."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    x = x_sigma.to(dev, dtype=torch.float32)
    s = sigma.to(dev, dtype=torch.float32)

    if isinstance(model, M2bFrozenMLPDenoiser):
        z = model.extract_features(x, s)
    elif isinstance(model, M3TrainableMLP):
        c_in, _, _, c_noise, _ = _edm_coeffs(s, model.sigma_data, x.ndim, dev, x.dtype)
        bb = model.backbone
        t_emb = bb.time_emb(c_noise)
        h = bb.in_proj(c_in * x)
        for blk in bb.blocks:
            h = blk(h, t_emb)
        z = F.silu(bb.out_norm(h))
    elif isinstance(model, M4DecoupledMLP):
        c_in, _, _, c_noise, s_flat = _edm_coeffs(s, model.sigma_data, x.ndim, dev, x.dtype)
        x_in = c_in * x
        m0, m1, m2 = model._tower_gates(s_flat, x.dtype)
        zs = []
        for tw in model.towers:
            t_emb = tw.time_emb(c_noise)
            h = tw.in_proj(x_in)
            for blk in tw.blocks:
                h = blk(h, t_emb)
            zs.append(F.silu(tw.out_norm(h)))
        z = m0 * zs[0] + m1 * zs[1] + m2 * zs[2]
    elif hasattr(model, "heads") and hasattr(model, "blocks"):
        # M3SplitHeadMLP
        c_in, _, _, c_noise, _ = _edm_coeffs(s, model.sigma_data, x.ndim, dev, x.dtype)
        t_emb = model.time_emb(c_noise)
        h = model.in_proj(c_in * x)
        for blk in model.blocks:
            h = blk(h, t_emb)
        z = F.silu(model.out_norm(h))
    else:
        raise TypeError(f"Unsupported model for hidden feature extraction: {type(model)}")

    if was_train:
        model.train()
    return z.detach().cpu()


# ---------------------------------------------------------------------------
# 2. Exact labeled sampling helper for GMM-Cross (bit-identical to synthetic.py)
# ---------------------------------------------------------------------------

def sample_gmm_with_labels(
    dist: GMMCrossDistribution,
    n: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = make_torch_generator(seed, "cpu")
    u_comp = torch.rand(int(n), generator=gen, dtype=torch.float64)
    comp = torch.floor(u_comp * float(dist.num_components)).long().clamp(0, dist.num_components - 1)
    z = torch.randn(int(n), dist.dim, generator=gen, dtype=torch.float64)
    x0 = torch.empty(int(n), dist.dim, dtype=torch.float64)
    for k in range(dist.num_components):
        mask = comp == k
        if mask.any():
            sqrt_d = torch.sqrt(dist.D_comp[k])
            x0[mask] = dist.means[k].unsqueeze(0) + (z[mask] * sqrt_d.unsqueeze(0)) @ dist.Q_comp[k].T
    return x0.to(dtype=torch.float32), comp


# ---------------------------------------------------------------------------
# 3. Module R1: Low-Rank Subspace Compression & Spontaneous MCR^2 (Seeds 201-205)
# ---------------------------------------------------------------------------

R1_CKPTS: tuple[int, ...] = (0, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 30000)


def _eval_r1_snapshot(
    dist_name: str,
    dist: Any,
    model_name: str,
    model: nn.Module,
    seed: int,
    step: int,
    vp_x0: torch.Tensor,
    vt_x0: torch.Tensor,
    vt_labels: torch.Tensor | None,
    vt_full_batch: Mapping[str, torch.Tensor],
    modes: Mapping[str, torch.Tensor],
    edges: torch.Tensor,
    per_bin_sigmas: list[torch.Tensor],
    per_bin_eps_vp: list[torch.Tensor],
    per_bin_eps_vt: list[torch.Tensor],
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Measure coding rate, MCR^2 / low-rank subspace probes, cross-scale CKA, and end-to-end risk."""
    # End-to-end denoising risk on fixed val_target
    ev = evaluate_mode_risks(
        model,
        vt_full_batch["x0"].to(device),
        vt_full_batch["sigma"].to(device),
        vt_full_batch["eps"].to(device),
        vt_full_batch["m_star"].to(device),
        {k: v.to(device) for k, v in modes.items()},
        sigma_edges=edges.to(device),
    )

    bin_rows: list[dict[str, Any]] = []
    z_for_cka: dict[int, torch.Tensor] = {}
    u_sig = dist.U[:, : getattr(dist, "rank", 8)].to(dtype=torch.float32)
    u_orth = dist.U[:, getattr(dist, "rank", 8) :].to(dtype=torch.float32)

    for b in range(NUM_NOISE_BINS):
        sb_vt = per_bin_sigmas[b][: len(vt_x0)]
        x_sig_vt = vt_x0 + sb_vt.unsqueeze(1) * per_bin_eps_vt[b]
        z_vt = extract_hidden_features(model, x_sig_vt, sb_vt)
        _, raw_norm = unit_normalize_rows(z_vt)

        if b in (1, 4, 8):
            z_for_cka[b] = z_vt

        row: dict[str, Any] = {
            "dist": dist_name,
            "model": model_name,
            "seed": seed,
            "step": step,
            "bin": b,
            "sigma_mid": float(sb_vt.mean().item()),
            "R_star_overall": float(ev["R_star"]),
            "R_star_bin": float(ev["R_star_per_bin"][b]),
            "R_eps_05": coding_rate_bits(z_vt, eps=0.5, unit_norm=True),
            "R_eps_02": coding_rate_bits(z_vt, eps=0.2, unit_norm=True),
            "eff_rank": effective_rank(z_vt, unit_norm=True, center=True),
            "raw_feat_norm": raw_norm,
        }

        if dist_name == "GMM-Cross":
            assert vt_labels is not None
            m05 = mcr2_rate_reduction(z_vt, vt_labels, eps=0.5, unit_norm=True)
            m02 = mcr2_rate_reduction(z_vt, vt_labels, eps=0.2, unit_norm=True)
            row.update(
                {
                    "R_eps_c_05": m05["R_eps_c"],
                    "Delta_R_05": m05["Delta_R"],
                    "Delta_R_02": m02["Delta_R"],
                    "E_between": float(ev["E_vb"]["between_cluster"][b]),
                    "E_within_top": float(ev["E_vb"]["within_pca_top"][b]),
                    "E_within_tail": float(ev["E_vb"]["within_pca_tail"][b]),
                }
            )
        else:
            # Gauss-LowRank (rank=8): signal vs orthogonal subspace probe & output energy ratio
            sb_vp = per_bin_sigmas[b][: len(vp_x0)]
            x_sig_vp = vp_x0 + sb_vp.unsqueeze(1) * per_bin_eps_vp[b]
            z_vp = extract_hidden_features(model, x_sig_vp, sb_vp)
            r2_sig = ridge_subspace_r2(z_vp, vp_x0 @ u_sig, z_vt, vt_x0 @ u_sig, lam=1e-2)
            r2_orth = ridge_subspace_r2(z_vp, vp_x0 @ u_orth, z_vt, vt_x0 @ u_orth, lam=1e-2)
            with torch.no_grad():
                d_hat = model(x_sig_vt.to(device), sb_vt.to(device)).cpu()
                m_star = dist.posterior_mean(x_sig_vt, sb_vt).float()
            sig_e = float((d_hat @ u_sig).square().sum().item())
            tot_e = float(d_hat.square().sum().item())
            bayes_sig_e = float((m_star @ u_sig).square().sum().item())
            bayes_tot_e = float(m_star.square().sum().item())
            row.update(
                {
                    "probe_r2_signal": r2_sig,
                    "probe_r2_orth": r2_orth,
                    "output_sig_energy_frac": sig_e / max(tot_e, 1e-18),
                    "bayes_sig_energy_frac": bayes_sig_e / max(bayes_tot_e, 1e-18),
                    "E_signal": float(ev["E_vb"]["signal"][b]),
                    "E_orthogonal": float(ev["E_vb"]["orthogonal"][b]),
                }
            )
        bin_rows.append(row)

    cka_row = {
        "dist": dist_name,
        "model": model_name,
        "seed": seed,
        "step": step,
        "R_star_overall": float(ev["R_star"]),
        "cka_low_mid": linear_cka(z_for_cka[1], z_for_cka[4]),
        "cka_mid_high": linear_cka(z_for_cka[4], z_for_cka[8]),
        "cka_low_high": linear_cka(z_for_cka[1], z_for_cka[8]),
    }
    return bin_rows, cka_row


def run_module_r1(
    out_dir: Path,
    seeds: Sequence[int],
    device: torch.device,
    total_steps: int = 30000,
) -> None:
    """Run Module R1 across Gauss-LowRank (r=8) and GMM-Cross (K=8) for raw_input, M2b, M3, M4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    edges, _ = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS)
    ckpt_set = {s for s in R1_CKPTS if s <= total_steps}
    all_bin_rows: list[dict[str, Any]] = []
    all_cka_rows: list[dict[str, Any]] = []
    t_start = time.time()

    for dist_name in ("Gauss-LowRank", "GMM-Cross"):
        dist_kwargs = {"rank": 8, "signal_frac": 0.95} if dist_name == "Gauss-LowRank" else {"num_components": 8}
        dist = make_synthetic_distribution(dist_name, dim=64, dist_seed=0, **dist_kwargs)
        modes = dist.grouped_modes(dtype=torch.float32)

        # Build per-seed splits and fixed per-bin evaluation probes (N=1000 paired across bins)
        n_probe = 1000
        seed_data: list[dict[str, Any]] = []
        for s in seeds:
            splits = build_synthetic_splits(dist, n_train=5000, seed=int(s))
            vp_x0 = splits["val_probe"][:n_probe].float()
            vt_x0 = splits["val_target"][:n_probe].float()
            vt_labels = None
            if dist_name == "GMM-Cross":
                vt_full, lbl_full = sample_gmm_with_labels(
                    dist, 2000, derive_seed(int(s), dist.name, "split", "val_target")
                )
                assert torch.allclose(vt_full[:n_probe], vt_x0, atol=1e-5), "GMM label split mismatch!"
                vt_labels = lbl_full[:n_probe]

            # Fixed val_target batch for R_*
            g_vt = make_torch_generator(derive_seed(int(s), "r1_vt_full"), "cpu")
            idx_vt = torch.randint(0, len(splits["val_target"]), (1020,), generator=g_vt)
            x0_vt = splits["val_target"][idx_vt].float()
            sig_vt = sample_sigma("log_uniform", 1020, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=g_vt)
            eps_vt = torch.randn(x0_vt.shape, generator=g_vt)
            m_vt = dist.posterior_mean(x0_vt + sig_vt.unsqueeze(1) * eps_vt, sig_vt).float()
            vt_full_batch = {"x0": x0_vt, "sigma": sig_vt, "eps": eps_vt, "m_star": m_vt}

            g_pb = make_torch_generator(derive_seed(int(s), "r1_per_bin"), "cpu")
            per_bin_sigmas = [
                sample_sigma_in_bin(b, n_probe, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=g_pb)
                for b in range(NUM_NOISE_BINS)
            ]
            per_bin_eps_vp = [torch.randn((n_probe, 64), generator=g_pb) for _ in range(NUM_NOISE_BINS)]
            per_bin_eps_vt = [torch.randn((n_probe, 64), generator=g_pb) for _ in range(NUM_NOISE_BINS)]

            # Log raw noisy input baseline (zero-network representation reference!)
            u_sig = dist.U[:, : getattr(dist, "rank", 8)].to(dtype=torch.float32)
            u_orth = dist.U[:, getattr(dist, "rank", 8) :].to(dtype=torch.float32)
            x_for_cka: dict[int, torch.Tensor] = {}
            for b in range(NUM_NOISE_BINS):
                sb = per_bin_sigmas[b]
                x_sig_vt = vt_x0 + sb.unsqueeze(1) * per_bin_eps_vt[b]
                if b in (1, 4, 8):
                    x_for_cka[b] = x_sig_vt
                raw_row: dict[str, Any] = {
                    "dist": dist_name, "model": "raw_input", "seed": int(s), "step": 0, "bin": b,
                    "sigma_mid": float(sb.mean().item()),
                    "R_star_overall": float("nan"), "R_star_bin": float("nan"),
                    "R_eps_05": coding_rate_bits(x_sig_vt, eps=0.5, unit_norm=True),
                    "R_eps_02": coding_rate_bits(x_sig_vt, eps=0.2, unit_norm=True),
                    "eff_rank": effective_rank(x_sig_vt, unit_norm=True, center=True),
                    "raw_feat_norm": unit_normalize_rows(x_sig_vt)[1],
                }
                if dist_name == "GMM-Cross":
                    assert vt_labels is not None
                    m05 = mcr2_rate_reduction(x_sig_vt, vt_labels, eps=0.5, unit_norm=True)
                    m02 = mcr2_rate_reduction(x_sig_vt, vt_labels, eps=0.2, unit_norm=True)
                    raw_row.update({"R_eps_c_05": m05["R_eps_c"], "Delta_R_05": m05["Delta_R"], "Delta_R_02": m02["Delta_R"]})
                else:
                    x_sig_vp = vp_x0 + sb.unsqueeze(1) * per_bin_eps_vp[b]
                    raw_row.update(
                        {
                            "probe_r2_signal": ridge_subspace_r2(x_sig_vp, vp_x0 @ u_sig, x_sig_vt, vt_x0 @ u_sig, lam=1e-2),
                            "probe_r2_orth": ridge_subspace_r2(x_sig_vp, vp_x0 @ u_orth, x_sig_vt, vt_x0 @ u_orth, lam=1e-2),
                        }
                    )
                all_bin_rows.append(raw_row)
            all_cka_rows.append(
                {
                    "dist": dist_name, "model": "raw_input", "seed": int(s), "step": 0,
                    "R_star_overall": float("nan"),
                    "cka_low_mid": linear_cka(x_for_cka[1], x_for_cka[4]),
                    "cka_mid_high": linear_cka(x_for_cka[4], x_for_cka[8]),
                    "cka_low_high": linear_cka(x_for_cka[1], x_for_cka[8]),
                }
            )

            seed_data.append(
                {
                    "seed": int(s),
                    "train_gpu": splits["train"].float().to(device),
                    "vp_x0": vp_x0,
                    "vt_x0": vt_x0,
                    "vt_labels": vt_labels,
                    "vt_full_batch": vt_full_batch,
                    "per_bin_sigmas": per_bin_sigmas,
                    "per_bin_eps_vp": per_bin_eps_vp,
                    "per_bin_eps_vt": per_bin_eps_vt,
                }
            )

        # Model 1: M2b frozen-feature baseline (representation is fixed; evaluate at step 0 and trained 30k)
        print(f"[R1] {dist_name} | M2b (frozen features, {len(seeds)} seeds)...", flush=True)
        for sd in seed_data:
            s = sd["seed"]
            set_seed(derive_seed(s, "r1_m2b_init"))
            m2b = M2bFrozenMLPDenoiser(dim=64, width=256, n_hidden_layers=3, seed=s).to(device)
            opt = torch.optim.Adam([m2b.beta], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
            tgen = make_torch_generator(derive_seed(s, "r1_train_loop"), "cpu")
            tr_gpu = sd["train_gpu"]
            # Evaluate at step 0 and 30k (plus 1k, 5k for risk curve; features Z are frozen!)
            for step in range(0, total_steps + 1):
                if step in (0, 1000, 5000, total_steps):
                    b_rows, c_row = _eval_r1_snapshot(
                        dist_name, dist, "m2b_frozen", m2b, s, step,
                        sd["vp_x0"], sd["vt_x0"], sd["vt_labels"], sd["vt_full_batch"],
                        modes, edges, sd["per_bin_sigmas"], sd["per_bin_eps_vp"], sd["per_bin_eps_vt"], device,
                    )
                    all_bin_rows.extend(b_rows)
                    all_cka_rows.append(c_row)
                if step == total_steps:
                    break
                m2b.train()
                idx = torch.randint(0, len(tr_gpu), (64,), generator=tgen).to(device)
                x0 = tr_gpu[idx]
                sig = sample_sigma("log_uniform", 64, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=tgen).to(device)
                eps = torch.randn(x0.shape, generator=tgen).to(device)
                opt.zero_grad(set_to_none=True)
                _, f_pred = m2b(x0 + sig.unsqueeze(1) * eps, sig, return_f=True)
                loss = weighted_loss(None, x0, sig, torch.ones_like(sig), mode="f", pred_f=f_pred, eps=eps)
                loss.backward()
                opt.step()

        # Models 2 & 3: M3 (shared) and M4 (3-tower decoupled) trained in batched S-seed mode on GPU
        S = len(seeds)
        train_stack = torch.stack([sd["train_gpu"] for sd in seed_data], dim=0)  # (S, 5000, 64)
        n_train = train_stack.shape[1]
        s_idx_grid = torch.arange(S, device=device).unsqueeze(1)
        log_lo = math.log(SYNTHETIC_SIGMA_MIN)
        log_hi = math.log(SYNTHETIC_SIGMA_MAX)

        for model_name, cls in (("m3_shared", M3TrainableMLP), ("m4_decoupled", M4DecoupledMLP)):
            t_m = time.time()
            print(f"[R1] {dist_name} | {model_name} (batched S={S} on {device})...", flush=True)
            canon_models = []
            for sd in seed_data:
                set_seed(derive_seed(sd["seed"], "model_init"))
                canon_models.append(cls(dim=64, width=256).to(device))
            batched = BatchedEDMMLP(canon_models, device=device)
            opt = torch.optim.Adam(batched.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, fused=True)
            tgen_gpu = torch.Generator(device=device).manual_seed(derive_seed(int(seeds[0]), "r1_gpu", dist_name, model_name))

            def _eval_ckpt(step_val: int) -> None:
                batched.sync_to_models(canon_models)
                for i, sd in enumerate(seed_data):
                    b_rows, c_row = _eval_r1_snapshot(
                        dist_name, dist, model_name, canon_models[i], sd["seed"], step_val,
                        sd["vp_x0"], sd["vt_x0"], sd["vt_labels"], sd["vt_full_batch"],
                        modes, edges, sd["per_bin_sigmas"], sd["per_bin_eps_vp"], sd["per_bin_eps_vt"], device,
                    )
                    all_bin_rows.extend(b_rows)
                    all_cka_rows.append(c_row)

            if 0 in ckpt_set:
                _eval_ckpt(0)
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
                if step in ckpt_set:
                    _eval_ckpt(step)
            print(f"[R1] Finished {dist_name} | {model_name} in {time.time()-t_m:.1f}s", flush=True)

    df_bins = pd.DataFrame(all_bin_rows)
    df_cka = pd.DataFrame(all_cka_rows)
    df_bins.to_csv(out_dir / "r1_rep_geometry_bins.csv", index=False)
    df_cka.to_csv(out_dir / "r1_rep_geometry_cka.csv", index=False)

    # Compact summaries at final step (and peak MCR^2 across bins)
    gmm_fin = df_bins[(df_bins.dist == "GMM-Cross") & (df_bins.step.isin([0, total_steps]))]
    print("\n=== [R1] GMM-Cross MCR^2 Delta_R_05 & eff_rank Summary (mean over seeds) ===")
    print(
        gmm_fin.groupby(["model", "step"], as_index=False)[
            ["R_star_overall", "R_eps_05", "R_eps_c_05", "Delta_R_05", "eff_rank"]
        ].mean().to_string(index=False),
        flush=True,
    )
    lr_fin = df_bins[(df_bins.dist == "Gauss-LowRank") & (df_bins.step.isin([0, total_steps]))]
    print("\n=== [R1] Gauss-LowRank (r=8) Subspace Recovery & eff_rank Summary (mean over seeds) ===")
    print(
        lr_fin.groupby(["model", "step"], as_index=False)[
            ["R_star_overall", "R_eps_05", "eff_rank", "probe_r2_signal", "probe_r2_orth", "output_sig_energy_frac"]
        ].mean().to_string(index=False),
        flush=True,
    )
    print("\n=== [R1] Cross-Scale CKA at Final Step ===")
    print(
        df_cka[df_cka.step.isin([0, total_steps])].groupby(["dist", "model", "step"], as_index=False)[
            ["cka_low_mid", "cka_mid_high", "cka_low_high"]
        ].mean().to_string(index=False),
        flush=True,
    )
    print(f"[R1] Total elapsed: {time.time()-t_start:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results/ext_solutions")
    p.add_argument("--steps", type=int, default=30000)
    args = p.parse_args()
    run_module_r1(args.out, args.seeds, torch.device(args.device), total_steps=args.steps)


if __name__ == "__main__":
    main()
