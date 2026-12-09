"""Environment sanity check & empirical throughput benchmark for DATA 8014 diffusion dynamics.

Upgraded (Rev. 3) to match the actual experimental models, FP32 inline Exp 2 probing
with frozen Adam preconditioner + 10-JVP directional derivatives, offline Heun/KID/NN
evaluation timing, peak VRAM reporting, and optional dual-GPU contention benchmarking.

Usage:
    # Fast GPU / BF16 / torch.compile / multi-mount disk check
    python scripts/check_env_5090.py

    # Full Day 1 empirical throughput benchmark (M3 64D + M5a UNet + M5b ViT-lite + KID/NN)
    python scripts/check_env_5090.py --benchmark

    # Safe batch size on 8 GB fallback GPUs (e.g. local RTX 5060)
    python scripts/check_env_5090.py --benchmark --gen-bs 128

    # Include concurrent 2-GPU contention check on 2x RTX 5090 server
    python scripts/check_env_5090.py --benchmark --gen-bs 256 --dual-gpu
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")


# ---------------------------------------------------------------------------
# EDM Preconditioning & Cancellation-Free FP32 Target / Loss Helpers (Rev. 3)
# ---------------------------------------------------------------------------

def _edm_f_target(x0, eps, sigma, sigma_data: float = 1.0):
    """Cancellation-free FP32 F_target = (sigma*x0/s_d - s_d*eps) / sqrt(sigma^2 + s_d^2)."""
    import torch

    s = sigma.float().view(-1, *([1] * (x0.ndim - 1)))
    denom = torch.sqrt(s.square() + sigma_data * sigma_data)
    return (s * x0.float() / sigma_data - sigma_data * eps.float()) / denom


def _edm_f_loss(f_pred, f_target, w_f=None):
    """Exact (1 / 2d) MSE in F-space with E_q[w_F] = 1 normalization convention."""
    sq = (f_pred.float() - f_target.float()).square()
    per_sample = 0.5 * sq.flatten(1).mean(dim=1)
    if w_f is not None:
        per_sample = per_sample * w_f.float()
    return per_sample.mean()


def _sample_log_uniform_sigma(batch_size: int, sigma_min: float, sigma_max: float, device):
    import torch

    u = torch.rand(batch_size, device=device, dtype=torch.float32)
    log_min = math.log(sigma_min)
    log_max = math.log(sigma_max)
    return torch.exp(log_min + u * (log_max - log_min))


def _build_sinusoidal_embed(embed_dim: int, out_dim: int):
    import torch
    import torch.nn as nn

    class SinusoidalNoiseEmbed(nn.Module):
        def __init__(self, e_dim: int, o_dim: int):
            super().__init__()
            half = e_dim // 2
            freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
            self.register_buffer("freqs", freqs)
            self.mlp = nn.Sequential(
                nn.Linear(e_dim, o_dim),
                nn.SiLU(),
                nn.Linear(o_dim, o_dim),
            )

        def forward(self, c_noise):
            args = c_noise.float().unsqueeze(-1) * self.freqs.unsqueeze(0)
            emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
            return self.mlp(emb.to(self.mlp[0].weight.dtype))

    return SinusoidalNoiseEmbed(embed_dim, out_dim)


def _wrap_edm_precond(net, sigma_data: float = 1.0):
    import torch
    import torch.nn as nn

    class EDMPrecondWrapper(nn.Module):
        def __init__(self, inner: nn.Module, s_data: float):
            super().__init__()
            self.net = inner
            self.sigma_data = float(s_data)

        def _coeffs(self, sigma, ndim: int):
            s = sigma.float().clamp_min(1e-8)
            sd = self.sigma_data
            sd2 = sd * sd
            s2 = s.square()
            shape = (-1,) + (1,) * (ndim - 1)
            c_in = (1.0 / torch.sqrt(s2 + sd2)).view(shape)
            c_skip = (sd2 / (s2 + sd2)).view(shape)
            c_out = ((s * sd) / torch.sqrt(s2 + sd2)).view(shape)
            c_noise = 0.25 * torch.log(s)
            return c_in, c_skip, c_out, c_noise

        def forward_F(self, x_noisy, sigma):
            c_in, _, _, c_noise = self._coeffs(sigma, x_noisy.ndim)
            x_in = (c_in * x_noisy.float()).to(x_noisy.dtype)
            return self.net(x_in, c_noise)

        def forward(self, x_noisy, sigma):
            c_in, c_skip, c_out, c_noise = self._coeffs(sigma, x_noisy.ndim)
            x_in = (c_in * x_noisy.float()).to(x_noisy.dtype)
            f_out = self.net(x_in, c_noise)
            return c_skip * x_noisy.float() + c_out * f_out.float()

    return EDMPrecondWrapper(net, sigma_data)


# ---------------------------------------------------------------------------
# Realistic Proxy Models Matching Rev. 3 EXPERIMENTAL_SPEC.md
# ---------------------------------------------------------------------------

def _build_m3_mlp_64d(width: int = 256, depth: int = 4, sigma_data: float = 1.0):
    """M3 64D 4-layer Residual MLP with LayerNorm, SiLU, sinusoidal log-sigma, EDM preconditioning."""
    import torch.nn as nn
    import torch.nn.functional as F

    class ResMLPBlock(nn.Module):
        def __init__(self, w: int):
            super().__init__()
            self.norm = nn.LayerNorm(w)
            self.fc = nn.Linear(w, w)

        def forward(self, x, t_emb):
            return x + self.fc(F.silu(self.norm(x) + t_emb))

    class M3Backbone(nn.Module):
        def __init__(self, w: int, n_layers: int):
            super().__init__()
            self.in_proj = nn.Linear(64, w)
            self.time_emb = _build_sinusoidal_embed(64, w)
            self.blocks = nn.ModuleList([ResMLPBlock(w) for _ in range(n_layers)])
            self.out_norm = nn.LayerNorm(w)
            self.out_proj = nn.Linear(w, 64)

        def forward(self, x, c_noise):
            t_emb = self.time_emb(c_noise)
            h = self.in_proj(x)
            for blk in self.blocks:
                h = blk(h, t_emb)
            return self.out_proj(F.silu(self.out_norm(h)))

    return _wrap_edm_precond(M3Backbone(width, depth), sigma_data=sigma_data)


def _build_m5a_unet_32(base_ch: int = 48, sigma_data: float = 1.0):
    """M5a ~2.91M-param 32x32 Compact UNet with log-sigma FiLM, 8x8 bottleneck attention & EDM."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlockFiLM(nn.Module):
        def __init__(self, in_c: int, out_c: int, t_dim: int):
            super().__init__()
            self.norm1 = nn.GroupNorm(8, in_c)
            self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
            self.film = nn.Linear(t_dim, out_c * 2)
            self.norm2 = nn.GroupNorm(8, out_c)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
            self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

        def forward(self, x, t_emb):
            h = self.conv1(F.silu(self.norm1(x)))
            scale, shift = self.film(F.silu(t_emb)).chunk(2, dim=-1)
            h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
            h = self.conv2(F.silu(h))
            return h + self.skip(x)

    class BottleneckAttention2d(nn.Module):
        """Explicit QKV attention at 8x8 (64 tokens) — 100% torch.func.jvp-compatible."""

        def __init__(self, ch: int, num_heads: int = 4):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = ch // num_heads
            self.scale = self.head_dim ** -0.5
            self.norm = nn.GroupNorm(8, ch)
            self.qkv = nn.Conv2d(ch, ch * 3, 1)
            self.proj = nn.Conv2d(ch, ch, 1)

        def forward(self, x):
            b, c, h, w = x.shape
            n = h * w
            qkv = self.qkv(self.norm(x)).view(b, 3, self.num_heads, self.head_dim, n)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, H, D, N)
            attn = torch.matmul(q.transpose(-2, -1), k) * self.scale  # (B, H, N, N)
            attn = torch.softmax(attn, dim=-1)
            out = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, c, h, w)
            return x + self.proj(out)

    class CompactUNet32(nn.Module):
        def __init__(self, c: int):
            super().__init__()
            t_dim = c * 4
            self.time_emb = _build_sinusoidal_embed(c, t_dim)
            self.in_conv = nn.Conv2d(3, c, 3, padding=1)
            self.d1 = ResBlockFiLM(c, c, t_dim)
            self.down1 = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
            self.d2 = ResBlockFiLM(c * 2, c * 2, t_dim)
            self.down2 = nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1)
            self.mid1 = ResBlockFiLM(c * 4, c * 4, t_dim)
            self.mid_attn = BottleneckAttention2d(c * 4, num_heads=4)
            self.mid2 = ResBlockFiLM(c * 4, c * 4, t_dim)
            self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
            self.u2 = ResBlockFiLM(c * 4, c * 2, t_dim)
            self.up1 = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
            self.u1 = ResBlockFiLM(c * 2, c, t_dim)
            self.out_conv = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

        def forward(self, x, c_noise):
            t_emb = self.time_emb(c_noise)
            h0 = self.in_conv(x)
            h1 = self.d1(h0, t_emb)
            h2 = self.d2(self.down1(h1), t_emb)
            hm = self.mid1(self.down2(h2), t_emb)
            hm = self.mid_attn(hm)
            hm = self.mid2(hm, t_emb)
            hu2 = self.u2(torch.cat([self.up2(hm), h2], dim=1), t_emb)
            hu1 = self.u1(torch.cat([self.up1(hu2), h1], dim=1), t_emb)
            return self.out_conv(hu1)

    return _wrap_edm_precond(CompactUNet32(base_ch), sigma_data=sigma_data)


def _build_m5b_vit_lite_32(
    dim: int = 288,
    depth: int = 6,
    num_heads: int = 6,
    time_dim: int = 64,
    sigma_data: float = 1.0,
):
    """M5b ~6.75M-param 32x32 Patch-MLP/ViT-lite (4x4 patches, 64 tokens, AdaLN-log-sigma, EDM; FLOPs-matched to M5a)."""
    import torch
    import torch.nn as nn

    class AdaLNBlock(nn.Module):
        def __init__(self, d: int, heads: int, t_dim: int, mlp_ratio: int = 4):
            super().__init__()
            self.heads = heads
            self.head_dim = d // heads
            self.scale = self.head_dim ** -0.5
            self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
            self.qkv = nn.Linear(d, d * 3)
            self.proj = nn.Linear(d, d)
            self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
            self.mlp = nn.Sequential(
                nn.Linear(d, d * mlp_ratio),
                nn.SiLU(),
                nn.Linear(d * mlp_ratio, d),
            )
            self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, d * 6))

        def forward(self, x, t_emb):
            b, n, d = x.shape
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(t_emb).chunk(6, dim=-1)
            h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
            qkv = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d)
            x = x + gate_msa.unsqueeze(1) * self.proj(out)

            h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
            x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
            return x

    class PatchViTLite32(nn.Module):
        def __init__(self, d: int, n_layers: int, heads: int, t_dim: int):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, d, kernel_size=4, stride=4)  # 8x8 = 64 tokens
            self.pos_embed = nn.Parameter(torch.randn(1, 64, d) * 0.02)
            self.time_emb = _build_sinusoidal_embed(t_dim, t_dim)
            self.blocks = nn.ModuleList([AdaLNBlock(d, heads, t_dim) for _ in range(n_layers)])
            self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
            self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, d * 2))
            self.unpatch = nn.Linear(d, 3 * 16)

        def forward(self, x, c_noise):
            b = x.shape[0]
            t_emb = self.time_emb(c_noise)
            tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
            for blk in self.blocks:
                tokens = blk(tokens, t_emb)
            shift, scale = self.final_ada(t_emb).chunk(2, dim=-1)
            tokens = self.final_norm(tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            patches = self.unpatch(tokens).view(b, 8, 8, 3, 4, 4)
            return patches.permute(0, 3, 1, 4, 2, 5).reshape(b, 3, 32, 32)

    return _wrap_edm_precond(PatchViTLite32(dim, depth, num_heads, time_dim), sigma_data=sigma_data)


# ---------------------------------------------------------------------------
# Realistic Inline FP32 Exp 2 Probe, Offline Heun ODE, KID & NN Benchmarks
# ---------------------------------------------------------------------------

def _count_fwd_macs(model, sample_shape: Tuple[int, ...], device) -> float:
    """Measure exact per-image forward MACs (Conv2d, ConvTranspose2d, Linear, Attention QK^T/AV)."""
    import torch
    import torch.nn as nn

    total_macs = [0.0]
    hooks = []

    def _conv2d_hook(mod, inp, out):
        x_in = inp[0]
        b = max(x_in.shape[0], 1)
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_per_grp = mod.in_channels // mod.groups
        total_macs[0] += float(out.numel() // b) * float(c_in_per_grp * k_h * k_w)

    def _conv_t2d_hook(mod, inp, _out):
        x_in = inp[0]
        b, c_in, h_in, w_in = x_in.shape
        k_h, k_w = mod.kernel_size
        c_out_per_grp = mod.out_channels // mod.groups
        total_macs[0] += float((x_in.numel() // max(b, 1)) * c_out_per_grp * k_h * k_w)

    def _linear_hook(mod, inp, _out):
        x_in = inp[0]
        b = max(x_in.shape[0], 1)
        total_macs[0] += float(x_in.numel() // b) * float(mod.out_features)

    def _attn_hook(mod, inp, _out):
        x_in = inp[0]
        if x_in.ndim == 4:
            # BottleneckAttention2d: (B, C, H, W) -> N = H*W tokens of dim C
            _, c, h, w = x_in.shape
            n = h * w
            total_macs[0] += 2.0 * float(n * n * c)
        elif x_in.ndim == 3:
            # AdaLNBlock: (B, N, D) -> N tokens of dim D
            _, n, d = x_in.shape
            total_macs[0] += 2.0 * float(n * n * d)

    for m in model.modules():
        cls_name = m.__class__.__name__
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv2d_hook))
        elif isinstance(m, nn.ConvTranspose2d):
            hooks.append(m.register_forward_hook(_conv_t2d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))
        elif cls_name in ("BottleneckAttention2d", "AdaLNBlock"):
            hooks.append(m.register_forward_hook(_attn_hook))

    was_training = model.training
    model.eval()
    try:
        x_dummy = torch.zeros((1,) + sample_shape, device=device, dtype=torch.float32)
        sig_dummy = torch.ones(1, device=device, dtype=torch.float32)
        with torch.no_grad():
            _ = model.forward_F(x_dummy, sig_dummy)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    return total_macs[0]


def _clone_state_to_cpu(obj):
    import torch

    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_state_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_state_to_cpu(v) for v in obj)
    return obj


def _benchmark_inline_exp2_probe(
    model,
    opt,
    x_upd,
    x_eval,
    sigma_min: float,
    sigma_max: float,
    lr: float,
    device,
    n_bins: int = 10,
    probe_micro_bs: int | None = None,
) -> Tuple[float, bool, float]:
    """Benchmark full 10-bin inline FP32 Exp 2 probe:
    - Real CPU RAM snapshot/restore of weights & Adam optimizer state
    - Frozen Adam preconditioner P_tau = (sqrt(v_hat) + eps)^-1 (zero stale momentum)
    - Supports gradient accumulation over microbatches (probe_micro_bs) for B_probe >= 512/256
    - Live Adam opt.step() + state restore diagnostic on bin 0
    - Strict FP32 evaluation (autocast disabled — avoids BF16 cancellation)
    - 10-JVP directional derivatives via torch.func.jvp (all modes/bins simultaneously)
    - Zero stale gradients left on GPU after completion
    """
    import torch

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    total_upd = x_upd.shape[0]
    micro_bs = total_upd if probe_micro_bs is None else min(probe_micro_bs, total_upd)

    bin_sigmas = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), steps=n_bins, device=device, dtype=torch.float32
    )
    eps_upd = torch.randn_like(x_upd, dtype=torch.float32)
    eps_eval = torch.randn_like(x_eval, dtype=torch.float32)
    opt_eps = opt.param_groups[0].get("eps", 1e-8)
    _, beta2 = opt.param_groups[0].get("betas", (0.9, 0.999))

    jvp_native = True
    t0 = time.perf_counter()

    # Ensure strictly FP32 inside the entire inline Exp 2 probe (Rev. 3 P0-4)
    with torch.amp.autocast("cuda", enabled=False):
        opt.zero_grad(set_to_none=True)

        # 1. Real RAM snapshot of weights & live Adam moment buffers
        orig_weights_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        orig_opt_cpu = _clone_state_to_cpu(opt.state_dict())

        # 2. Precompute frozen Adam preconditioner P_tau = 1 / (sqrt(v_hat) + eps)
        precond: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            st = opt.state.get(param, {})
            if "exp_avg_sq" in st:
                step_val = st["step"]
                step_f = float(step_val.item()) if torch.is_tensor(step_val) else float(step_val)
                bias_corr2 = max(1.0 - (beta2 ** max(step_f, 1.0)), 1e-12)
                v_hat = st["exp_avg_sq"].float() / bias_corr2
                precond[name] = 1.0 / (torch.sqrt(v_hat) + opt_eps)
            else:
                precond[name] = torch.ones_like(param, dtype=torch.float32)

        # 3. Baseline no-update FP32 eval on 10 bins x 2 splits (train + val_probe)
        with torch.no_grad():
            for b_idx in range(n_bins):
                sig_b = bin_sigmas[b_idx].expand(x_eval.shape[0])
                x_noisy_b = x_eval.float() + sig_b.view(-1, *([1] * (x_eval.ndim - 1))) * eps_eval
                _ = model.forward_F(x_noisy_b, sig_b)  # train split
                _ = model.forward_F(x_noisy_b, sig_b)  # val_probe split

        buffers_detached = {k: v.detach() for k, v in model.named_buffers()}

        # 4. Per-bin probe (a = 0 .. n_bins-1)
        for a_idx in range(n_bins):
            opt.zero_grad(set_to_none=True)
            for start in range(0, total_upd, micro_bs):
                end = min(start + micro_bs, total_upd)
                chunk_x = x_upd[start:end].float()
                chunk_eps = eps_upd[start:end]
                sig_a = bin_sigmas[a_idx].expand(chunk_x.shape[0])
                x_noisy_a = chunk_x + sig_a.view(-1, *([1] * (chunk_x.ndim - 1))) * chunk_eps
                f_target_a = _edm_f_target(chunk_x, chunk_eps, sig_a, sigma_data=model.sigma_data)
                f_pred_a = model.forward_F(x_noisy_a, sig_a)
                loss_a = _edm_f_loss(f_pred_a, f_target_a) * (float(chunk_x.shape[0]) / float(total_upd))
                loss_a.backward()

            # Build pure marginal frozen-preconditioner step: Delta_theta_a = -lr * P_tau * g_a
            delta_dict: Dict[str, torch.Tensor] = {}
            for name, param in model.named_parameters():
                g = param.grad.float() if param.grad is not None else torch.zeros_like(param, dtype=torch.float32)
                delta_dict[name] = (-lr) * precond[name] * g

            # Exercise real live Adam opt.step() + RAM Adam state restore on bin 0 (diagnostic path)
            if a_idx == 0:
                opt.step()
                model.load_state_dict(orig_weights_cpu)
                opt.load_state_dict(orig_opt_cpu)

            # Apply marginal frozen-preconditioner step & evaluate all 10 bins x 2 splits in FP32
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.add_(delta_dict[name].to(param.dtype))
                for b_idx in range(n_bins):
                    sig_b = bin_sigmas[b_idx].expand(x_eval.shape[0])
                    x_noisy_b = x_eval.float() + sig_b.view(-1, *([1] * (x_eval.ndim - 1))) * eps_eval
                    _ = model.forward_F(x_noisy_b, sig_b)  # train split
                    _ = model.forward_F(x_noisy_b, sig_b)  # val_probe split

            # Restore weights from RAM snapshot
            model.load_state_dict(orig_weights_cpu)

            # 10-JVP directional derivative pass (1 JVP per bin a across all 10 eval bins b x 2 splits)
            base_params = {k: v.detach() for k, v in model.named_parameters()}
            try:
                with torch.no_grad():
                    def _jvp_fn(p_dict):
                        merged = {**p_dict, **buffers_detached}
                        outputs = []
                        for b_idx in range(n_bins):
                            sig_j = bin_sigmas[b_idx].expand(x_eval.shape[0])
                            x_j = x_eval.float() + sig_j.view(-1, *([1] * (x_eval.ndim - 1))) * eps_eval
                            # Evaluate both train & val_probe directional derivatives
                            outputs.append(torch.func.functional_call(model, merged, (x_j, sig_j)).mean())
                            outputs.append(torch.func.functional_call(model, merged, (x_j, sig_j)).mean())
                        return torch.stack(outputs).sum()

                    _, _ = torch.func.jvp(_jvp_fn, (base_params,), (delta_dict,))
            except NotImplementedError:
                jvp_native = False

            opt.zero_grad(set_to_none=True)

        # Final sanity guarantee: zero stale gradients left on GPU
        opt.zero_grad(set_to_none=True)

    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return elapsed_s, jvp_native, peak_gb


def _benchmark_heun_ode(
    model,
    sample_shape: Tuple[int, ...],
    n_nfes: int,
    total_samples: int,
    init_bs: int,
    amp_dtype,
    device,
    sigma_min: float,
    sigma_max: float,
) -> Tuple[float, int, float]:
    """Benchmark Heun ODE generation with OOM fallback guard and peak VRAM tracking."""
    import torch

    bs = min(init_bs, total_samples)
    while bs >= 16:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            x_g = torch.randn((bs,) + sample_shape, device=device, dtype=torch.float32)
            sigmas = torch.logspace(
                math.log10(sigma_max), math.log10(sigma_min), steps=n_nfes, device=device, dtype=torch.float32
            )
            # Warmup 2 NFEs
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                for step_i in range(2):
                    _ = model(x_g, sigmas[step_i].expand(bs))
            torch.cuda.synchronize(device)

            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                for step_i in range(n_nfes):
                    _ = model(x_g, sigmas[step_i].expand(bs))
            torch.cuda.synchronize(device)
            dt_batch = time.perf_counter() - t0
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            scaled_s = dt_batch * (float(total_samples) / float(bs))
            del x_g
            return scaled_s, bs, peak_gb
        except torch.cuda.OutOfMemoryError:
            print(f"  [WARN] CUDA OOM during Heun ODE at gen_bs={bs}; halving batch size...")
            bs //= 2
            torch.cuda.empty_cache()

    raise RuntimeError("Heun ODE benchmark ran out of CUDA memory even at gen_bs=16.")


def _benchmark_inception_kid(
    gen_bs: int,
    amp_dtype,
    device,
    total_images: int = 5000,
) -> Tuple[float | None, float]:
    """Offline-safe InceptionV3 (weights=None) 299x299 resize + forward timing for KID."""
    import torch
    import torch.nn.functional as F

    try:
        from torchvision.models import inception_v3
    except ImportError:
        return None, 0.0

    bs = min(128, gen_bs)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    inc = inception_v3(weights=None, init_weights=False, aux_logits=False).to(device).eval()
    x_raw = torch.randn(bs, 3, 32, 32, device=device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        for _ in range(3):
            x_up = F.interpolate(x_raw, size=(299, 299), mode="bilinear", align_corners=False)
            _ = inc(x_up)
    torch.cuda.synchronize(device)

    n_iters = 10
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        for _ in range(n_iters):
            x_up = F.interpolate(x_raw, size=(299, 299), mode="bilinear", align_corners=False)
            _ = inc(x_up)
    torch.cuda.synchronize(device)
    dt_per_batch = (time.perf_counter() - t0) / n_iters
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    scaled_s = dt_per_batch * (float(total_images) / float(bs))
    del inc, x_raw
    torch.cuda.empty_cache()
    return scaled_s, peak_gb


def _benchmark_nn_cdist(
    n_query: int,
    n_train: int,
    feat_dim: int,
    device,
    query_chunk: int = 500,
) -> Tuple[float, float]:
    """Chunked GPU torch.cdist + top-2 NN search for d1/d2 copy-detector timing."""
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    q_mat = torch.randn(n_query, feat_dim, device=device, dtype=torch.float32)
    t_mat = torch.randn(n_train, feat_dim, device=device, dtype=torch.float32)

    # Warmup 1 chunk
    d0 = torch.cdist(q_mat[: min(query_chunk, n_query)], t_mat, p=2.0)
    _ = torch.topk(d0, k=2, dim=1, largest=False)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_query, query_chunk):
            end = min(start + query_chunk, n_query)
            dists = torch.cdist(q_mat[start:end], t_mat, p=2.0)
            vals, _ = torch.topk(dists, k=2, dim=1, largest=False)
            _ = vals[:, 0] / vals[:, 1].clamp_min(1e-8)
    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    del q_mat, t_mat
    torch.cuda.empty_cache()
    return elapsed_s, peak_gb


# ---------------------------------------------------------------------------
# Single-Architecture Training + Probe + Offline Eval Benchmark Driver
# ---------------------------------------------------------------------------

def _benchmark_cifar_backbone(
    label: str,
    model,
    device,
    amp_dtype,
    gen_bs: int,
    train_steps: int,
    n_ckpts: int,
    kid_5k_s: float | None,
    nn_5k_s: float,
) -> Dict[str, float]:
    import torch

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    fwd_macs = _count_fwd_macs(model, sample_shape=(3, 32, 32), device=device)
    fwd_flops = 2.0 * fwd_macs
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    train_bs = 128
    x_img = torch.randn(train_bs, 3, 32, 32, device=device, dtype=torch.float32)
    sigma_min, sigma_max = 4e-3, 160.0

    # 1. Training throughput (includes per-step sigma/eps sampling & FP32 F_target)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        sig = _sample_log_uniform_sigma(train_bs, sigma_min, sigma_max, device)
        eps = torch.randn_like(x_img)
        x_noisy = x_img + sig.view(-1, 1, 1, 1) * eps
        f_tgt = _edm_f_target(x_img, eps, sig, sigma_data=1.0)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f_pred = model.forward_F(x_noisy, sig)
            loss = _edm_f_loss(f_pred, f_tgt)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize(device)

    n_iter = 60
    t0 = time.perf_counter()
    for _ in range(n_iter):
        opt.zero_grad(set_to_none=True)
        sig = _sample_log_uniform_sigma(train_bs, sigma_min, sigma_max, device)
        eps = torch.randn_like(x_img)
        x_noisy = x_img + sig.view(-1, 1, 1, 1) * eps
        f_tgt = _edm_f_target(x_img, eps, sig, sigma_data=1.0)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f_pred = model.forward_F(x_noisy, sig)
            loss = _edm_f_loss(f_pred, f_tgt)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize(device)
    train_sps = n_iter / (time.perf_counter() - t0)
    train_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # 2. Inline FP32 Exp 2 probe (B_probe=256 via 2x128 accum + RAM snapshot + frozen P_tau + 10-JVP)
    del x_img
    probe_bs = 256
    probe_micro_bs = 128
    x_probe_upd = torch.randn(probe_bs, 3, 32, 32, device=device, dtype=torch.float32)
    eval_bs = min(128, gen_bs)
    x_eval = torch.randn(eval_bs, 3, 32, 32, device=device, dtype=torch.float32)
    probe_s, jvp_ok, probe_vram = _benchmark_inline_exp2_probe(
        model=model,
        opt=opt,
        x_upd=x_probe_upd,
        x_eval=x_eval,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        lr=2e-4,
        device=device,
        n_bins=10,
        probe_micro_bs=probe_micro_bs,
    )
    del x_probe_upd, x_eval

    # 3. Offline Heun-35 ODE (69 NFEs) scaled to 5,000 and 2,048 images
    heun_5k_s, used_bs, heun_vram = _benchmark_heun_ode(
        model=model,
        sample_shape=(3, 32, 32),
        n_nfes=69,
        total_samples=5000,
        init_bs=gen_bs,
        amp_dtype=amp_dtype,
        device=device,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
    )
    heun_2k_s = heun_5k_s * (2048.0 / 5000.0)

    online_min = (float(train_steps) / train_sps + n_ckpts * probe_s) / 60.0
    offline_per_ckpt_s = heun_5k_s + (kid_5k_s or 0.0) + nn_5k_s
    offline_min = (n_ckpts * offline_per_ckpt_s) / 60.0
    total_min = online_min + offline_min

    jvp_tag = "10-JVP native" if jvp_ok else "JVP fallback"
    print(
        f"[{label} | {n_params / 1e6:.2f}M params | {fwd_macs / 1e6:.1f}M fwd MACs/img "
        f"({fwd_flops / 1e6:.1f}M fwd FLOPs, ~{3.0 * fwd_flops / 1e9:.2f}G fwd+bwd) | {amp_dtype}]\n"
        f"  Train (B=128): {train_sps:.1f} steps/s (peak {train_vram:.2f} GB) | "
        f"Inline FP32 Probe (B_probe={probe_bs} via 2x{probe_micro_bs}, {jvp_tag}): "
        f"{probe_s:.2f} s/ckpt (peak {probe_vram:.2f} GB)\n"
        f"  Offline Heun-35 ODE (gen_bs={used_bs}, peak {heun_vram:.2f} GB): "
        f"{heun_5k_s:.1f} s/5k imgs ({heun_2k_s:.1f} s/2k imgs)\n"
        f"  -> Projected 1 run ({train_steps // 1000}k steps + {n_ckpts} ckpts): "
        f"Online {online_min:.1f} min + Offline(5k+KID+NN) {offline_min:.1f} min = {total_min:.1f} min/GPU"
    )

    del model, opt
    torch.cuda.empty_cache()
    return {
        "params_m": n_params / 1e6,
        "fwd_macs_m": fwd_macs / 1e6,
        "fwd_flops_m": fwd_flops / 1e6,
        "train_sps": train_sps,
        "probe_s": probe_s,
        "heun_5k_s": heun_5k_s,
        "online_min": online_min,
        "offline_min": offline_min,
        "total_min": total_min,
    }


def _dual_gpu_worker(rank: int, base_ch: int, barrier, out_queue) -> None:
    import torch

    try:
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = _build_m5a_unet_32(base_ch=base_ch).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=2e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        x_img = torch.randn(128, 3, 32, 32, device=device, dtype=torch.float32)

        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            sig = _sample_log_uniform_sigma(128, 4e-3, 160.0, device)
            eps = torch.randn_like(x_img)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = _edm_f_loss(model.forward_F(x_img + sig.view(-1, 1, 1, 1) * eps, sig), _edm_f_target(x_img, eps, sig))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize(device)

        barrier.wait(timeout=120)
        n_iter = 60
        t0 = time.perf_counter()
        for _ in range(n_iter):
            opt.zero_grad(set_to_none=True)
            sig = _sample_log_uniform_sigma(128, 4e-3, 160.0, device)
            eps = torch.randn_like(x_img)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = _edm_f_loss(model.forward_F(x_img + sig.view(-1, 1, 1, 1) * eps, sig), _edm_f_target(x_img, eps, sig))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize(device)
        sps = n_iter / (time.perf_counter() - t0)
        out_queue.put((rank, sps))
    except Exception as exc:
        print(f"  [WARN] Dual-GPU worker rank {rank} failed: {exc}", file=sys.stderr)
        raise


def run_dual_gpu_contention(single_gpu_sps: float, base_ch: int) -> None:
    import torch.multiprocessing as mp

    print("\n=== Dual-GPU Concurrent Job Contention Check (cuda:0 + cuda:1) ===")
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_dual_gpu_worker, args=(rank, base_ch, barrier, q))
        for rank in range(2)
    ]
    for p in procs:
        p.start()

    deadline = time.monotonic() + 180.0
    for p in procs:
        remaining = max(deadline - time.monotonic(), 0.1)
        p.join(timeout=remaining)
        if p.is_alive():
            print(f"  [WARN] Dual-GPU worker PID {p.pid} timed out after 180s; terminating workers.")
            for wp in procs:
                if wp.is_alive():
                    wp.terminate()
            for wp in procs:
                wp.join(timeout=5)
            return
        if p.exitcode != 0:
            print(f"  [WARN] Dual-GPU worker exited with code {p.exitcode}; skipping summary.")
            for wp in procs:
                if wp.is_alive():
                    wp.terminate()
            for wp in procs:
                wp.join(timeout=5)
            return

    results = sorted([q.get(timeout=30) for _ in range(2)])
    agg_sps = sum(sps for _, sps in results)
    eff = 100.0 * agg_sps / max(2.0 * single_gpu_sps, 1e-9)
    for rank, sps in results:
        print(f"  GPU {rank} concurrent M5a train: {sps:.1f} steps/s")
    print(f"  Aggregate 2-GPU throughput: {agg_sps:.1f} steps/s ({eff:.1f}% of 2x single-GPU)")


def run_benchmark(args: argparse.Namespace) -> None:
    import torch

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    num_gpus = torch.cuda.device_count()
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(
        f"\n=== Empirical Throughput Benchmark on cuda:{args.device} "
        f"(Visible GPUs: {num_gpus} | Train AMP: {amp_dtype} | Probe: strict FP32) ==="
    )

    # -----------------------------------------------------------------------
    # 1. Synthetic 64D M3 Residual MLP (W=256, B=64 per Rev. 3 P1-7)
    # -----------------------------------------------------------------------
    m3 = _build_m3_mlp_64d(width=256, depth=4, sigma_data=1.0).to(device)
    m3_params = sum(p.numel() for p in m3.parameters())
    opt_m3 = torch.optim.Adam(m3.parameters(), lr=1e-3)
    syn_bs = 64
    x_syn = torch.randn(syn_bs, 64, device=device, dtype=torch.float32)
    sigma_min_syn, sigma_max_syn = 1e-2, 80.0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(20):
        opt_m3.zero_grad(set_to_none=True)
        sig = _sample_log_uniform_sigma(syn_bs, sigma_min_syn, sigma_max_syn, device)
        eps = torch.randn_like(x_syn)
        f_pred = m3.forward_F(x_syn + sig.unsqueeze(-1) * eps, sig)
        loss = _edm_f_loss(f_pred, _edm_f_target(x_syn, eps, sig))
        loss.backward()
        opt_m3.step()
    torch.cuda.synchronize(device)

    n_syn = 400
    t0 = time.perf_counter()
    for _ in range(n_syn):
        opt_m3.zero_grad(set_to_none=True)
        sig = _sample_log_uniform_sigma(syn_bs, sigma_min_syn, sigma_max_syn, device)
        eps = torch.randn_like(x_syn)
        f_pred = m3.forward_F(x_syn + sig.unsqueeze(-1) * eps, sig)
        loss = _edm_f_loss(f_pred, _edm_f_target(x_syn, eps, sig))
        loss.backward()
        opt_m3.step()
    torch.cuda.synchronize(device)
    syn_sps = n_syn / (time.perf_counter() - t0)
    syn_train_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # 64D 10-bin inline FP32 Exp 2 probe (B_probe=512, frozen Adam P_tau + 10-JVP)
    del x_syn
    syn_probe_bs = 512
    x_syn_upd = torch.randn(syn_probe_bs, 64, device=device, dtype=torch.float32)
    x_syn_eval = torch.randn(200, 64, device=device, dtype=torch.float32)
    syn_probe_s, syn_jvp_ok, syn_probe_vram = _benchmark_inline_exp2_probe(
        model=m3,
        opt=opt_m3,
        x_upd=x_syn_upd,
        x_eval=x_syn_eval,
        sigma_min=sigma_min_syn,
        sigma_max=sigma_max_syn,
        lr=1e-3,
        device=device,
        n_bins=10,
        probe_micro_bs=syn_probe_bs,
    )

    # 64D 5,000-sample 30-step Heun ODE (59 NFEs) & full-train d1/d2 NN search
    syn_heun_s, syn_gen_bs, syn_heun_vram = _benchmark_heun_ode(
        model=m3,
        sample_shape=(64,),
        n_nfes=59,
        total_samples=5000,
        init_bs=5000,
        amp_dtype=torch.float32,
        device=device,
        sigma_min=sigma_min_syn,
        sigma_max=sigma_max_syn,
    )
    syn_nn_s, _ = _benchmark_nn_cdist(n_query=5000, n_train=5000, feat_dim=64, device=device, query_chunk=1000)

    syn_run_s = 30000.0 / syn_sps + args.n_ckpts * (syn_probe_s + syn_heun_s + syn_nn_s)
    print(
        f"[64D M3 ResMLP | {m3_params / 1e3:.1f}K params | B={syn_bs} | FP32]\n"
        f"  Train: {syn_sps:.1f} steps/s (30k ~ {30000.0 / syn_sps:.1f} s, peak {syn_train_vram:.2f} GB) | "
        f"Inline FP32 Probe (B_probe={syn_probe_bs}, {'10-JVP' if syn_jvp_ok else 'fallback'}): "
        f"{syn_probe_s:.3f} s/ckpt (peak {syn_probe_vram:.2f} GB)\n"
        f"  5k Heun-30 ODE (bs={syn_gen_bs}, peak {syn_heun_vram:.2f} GB): {syn_heun_s:.3f} s/ckpt | "
        f"5k-vs-5k d1/d2 NN: {syn_nn_s:.3f} s/ckpt\n"
        f"  -> Projected 1 run (30k steps + {args.n_ckpts} ckpts): {syn_run_s / 60.0:.2f} min/GPU\n"
    )
    del m3, opt_m3, x_syn_upd, x_syn_eval
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 2. Shared CIFAR-10 Offline Eval Overhead (InceptionV3 KID + d1/d2 NN)
    # -----------------------------------------------------------------------
    kid_5k_s, kid_vram = _benchmark_inception_kid(gen_bs=args.gen_bs, amp_dtype=amp_dtype, device=device, total_images=5000)
    nn_5k_s, nn5_vram = _benchmark_nn_cdist(n_query=5000, n_train=5000, feat_dim=3072, device=device, query_chunk=500)
    nn_40k_s, nn40_vram = _benchmark_nn_cdist(n_query=5000, n_train=40000, feat_dim=3072, device=device, query_chunk=500)
    if kid_5k_s is not None:
        print(
            f"[CIFAR-10 Offline Eval Proxies]\n"
            f"  InceptionV3 KID (5k imgs, 299x299): {kid_5k_s:.1f} s/ckpt (peak {kid_vram:.2f} GB)\n"
            f"  d1/d2 pixel NN (5k vs 5k): {nn_5k_s:.2f} s/ckpt (peak {nn5_vram:.2f} GB) | "
            f"(5k vs 40k Tier B3): {nn_40k_s:.2f} s/ckpt (peak {nn40_vram:.2f} GB)\n"
        )
    else:
        print(
            f"[CIFAR-10 Offline Eval Proxies]\n"
            f"  [WARN] torchvision not installed — skipped InceptionV3 KID proxy.\n"
            f"  d1/d2 pixel NN (5k vs 5k): {nn_5k_s:.2f} s/ckpt | (5k vs 40k): {nn_40k_s:.2f} s/ckpt\n"
        )

    # -----------------------------------------------------------------------
    # 3. CIFAR-10 M5a Standard UNet (base_ch=96, 11.61M) & FLOPs-Matched M5b DiT-S/4 (dim=384, d=12, 25.04M)
    # -----------------------------------------------------------------------
    m5a_stats = _benchmark_cifar_backbone(
        label=f"CIFAR-10 M5a UNet (ch={args.base_ch}, FiLM+Attn+EDM)",
        model=_build_m5a_unet_32(base_ch=args.base_ch, sigma_data=1.0),
        device=device,
        amp_dtype=amp_dtype,
        gen_bs=args.gen_bs,
        train_steps=args.train_steps,
        n_ckpts=args.n_ckpts,
        kid_5k_s=kid_5k_s,
        nn_5k_s=nn_5k_s,
    )
    print()
    m5b_stats = _benchmark_cifar_backbone(
        label=f"CIFAR-10 M5b DiT-S/4 (dim={args.m5b_dim}, d={args.m5b_depth}, heads=6, AdaLN+EDM)",
        model=_build_m5b_vit_lite_32(dim=args.m5b_dim, depth=args.m5b_depth, num_heads=6, time_dim=args.m5b_time_dim, sigma_data=1.0),
        device=device,
        amp_dtype=amp_dtype,
        gen_bs=args.gen_bs,
        train_steps=args.train_steps,
        n_ckpts=args.n_ckpts,
        kid_5k_s=kid_5k_s,
        nn_5k_s=nn_5k_s,
    )

    flops_delta_pct = 100.0 * (m5b_stats["fwd_macs_m"] - m5a_stats["fwd_macs_m"]) / max(m5a_stats["fwd_macs_m"], 1e-9)
    flops_match_ok = abs(flops_delta_pct) <= 15.0
    flops_status = "PASS (within ±15%)" if flops_match_ok else "WARN (exceeds ±15% spec!)"
    print(
        f"\n[Compute Matching Check] M5a: {m5a_stats['fwd_macs_m']:.1f}M fwd MACs/img | "
        f"M5b: {m5b_stats['fwd_macs_m']:.1f}M fwd MACs/img | "
        f"Delta: {flops_delta_pct:+.1f}% -> {flops_status}"
    )

    # -----------------------------------------------------------------------
    # 4. Tier Wall-Clock Summary (Parallelized Across Visible GPUs)
    # -----------------------------------------------------------------------
    g = max(num_gpus, 1)
    tier_b1_h = (6.0 * m5a_stats["total_min"]) / g / 60.0
    tier_b2_h = (6.0 * m5a_stats["total_min"] + 6.0 * m5b_stats["total_min"]) / g / 60.0
    tier_b3_extra_nn_min = args.n_ckpts * max(nn_40k_s - nn_5k_s, 0.0) / 60.0
    tier_b3_h = tier_b2_h + (6.0 * (m5a_stats["total_min"] + tier_b3_extra_nn_min)) / g / 60.0
    tier_b3_plus_h = (21.0 * m5a_stats["total_min"] + 15.0 * m5b_stats["total_min"] + 6.0 * tier_b3_extra_nn_min) / g / 60.0

    print(
        f"\n=== Projected Clean Factorial CIFAR-10 Wall-Clock ({g} GPU(s), {args.train_steps // 1000}k steps, {args.n_ckpts} ckpts) ===\n"
        f"  Tier B1 (6 runs: M5a x 2 weights x 3 seeds):                   {tier_b1_h:.2f} h\n"
        f"  Tier B2 (12 runs: M5a + M5b x 2 weights x 3 seeds):            {tier_b2_h:.2f} h\n"
        f"  Tier B3 (18 runs: Tier B2 + 6 M5a N-scaling runs):             {tier_b3_h:.2f} h\n"
        f"  Tier B3+ (36 runs: M5a/M5b x 3iv + dual N-scale + qw/cap):     {tier_b3_plus_h:.2f} h\n"
        f"  Note: Keep online training+probe decoupled from offline Heun/KID/NN evals.\n"
        f"  Record measured rows into docs/DECISION_LOG.md §2 before launching CIFAR-10!"
    )

    if args.dual_gpu:
        if num_gpus < 2:
            print("\n[WARN] --dual-gpu requested, but fewer than 2 CUDA GPUs are visible; skipping contention check.")
        else:
            run_dual_gpu_contention(single_gpu_sps=m5a_stats["train_sps"], base_ch=args.base_ch)


def _check_disk_mount(label: str, path_str: str) -> None:
    p = Path(path_str).expanduser().resolve()
    probe = p
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024 ** 3)
    status = "OK" if free_gb >= 50.0 else "WARN"
    print(f"[{status}] Free disk space ({label} -> {probe}): {free_gb:.1f} GB (recommend >= 50 GB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUDA/RTX 5090 environment and benchmark DATA 8014 proxies.")
    parser.add_argument("--benchmark", action="store_true", help="Run full M3 + M5a + M5b + KID + NN benchmark.")
    parser.add_argument("--gen-bs", type=int, default=128, help="Heun ODE batch size (128 safe for 8GB; 256 on 5090).")
    parser.add_argument("--train-steps", type=int, default=50000, help="Projected CIFAR-10 training steps per run.")
    parser.add_argument("--n-ckpts", type=int, default=15, help="Projected number of probe/eval checkpoints per run.")
    parser.add_argument("--base-ch", type=int, default=96, help="M5a UNet base channels (96 -> 11.61M params, 1510M MACs).")
    parser.add_argument("--m5b-dim", type=int, default=384, help="M5b DiT-S/4 dim (384, d=12 -> 25.04M params, 1403M MACs, -7.1% vs M5a).")
    parser.add_argument("--m5b-depth", type=int, default=12, help="M5b DiT-S/4 transformer depth.")
    parser.add_argument("--m5b-time-dim", type=int, default=128, help="M5b DiT-S/4 timestep embedding dim.")
    parser.add_argument("--device", type=int, default=0, help="Primary CUDA device index.")
    parser.add_argument("--dual-gpu", action="store_true", help="Run 2-GPU concurrent training contention check.")
    parser.add_argument("--results-dir", type=str, default=None, help="Optional results dir for disk quota check.")
    args = parser.parse_args()

    if args.base_ch <= 0 or args.base_ch % 8 != 0:
        print(f"[FAIL] --base-ch must be a positive multiple of 8 (got {args.base_ch}).")
        return 1
    if args.m5b_dim <= 0 or args.m5b_dim % 6 != 0:
        print(f"[FAIL] --m5b-dim must be a positive multiple of 6 (got {args.m5b_dim}).")
        return 1

    print(f"Python: {sys.version}")
    try:
        import torch
    except ImportError:
        print("[FAIL] PyTorch is not installed. Install stable PyTorch >= 2.7 with CUDA 12.8 (cu128); see requirements.txt.")
        return 1

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA compiled version: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("[WARN] No CUDA GPU detected. Only synthetic CPU mode is available.")
        return 1

    num_gpus = torch.cuda.device_count()
    print(f"Visible GPUs: {num_gpus}")
    if num_gpus < 2:
        print("[WARN] Fewer than 2 GPUs detected; dual-GPU job parallelism (2x RTX 5090) is unavailable on this host.")

    if args.device < 0 or args.device >= num_gpus:
        print(f"[FAIL] --device {args.device} out of range (visible GPUs: {num_gpus}).")
        return 1

    for idx in range(num_gpus):
        torch.cuda.set_device(idx)
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        bf16_ok = torch.cuda.is_bf16_supported()
        print(
            f"  GPU {idx}: {props.name} | sm_{props.major}{props.minor} | "
            f"{vram_gb:.1f} GB VRAM | BF16 supported: {bf16_ok}"
        )

    for idx in range(num_gpus):
        torch.cuda.set_device(idx)
        device = torch.device(f"cuda:{idx}")
        bf16_ok = torch.cuda.is_bf16_supported()
        test_dtype = torch.bfloat16 if bf16_ok else torch.float16
        dtype_name = "BF16" if bf16_ok else "FP16 (BF16 unsupported fallback)"
        if not bf16_ok:
            print(f"  [WARN] GPU {idx} does not support BF16; falling back to FP16 + GradScaler.")
        try:
            a = torch.randn(2048, 2048, device=device, dtype=test_dtype)
            b = torch.randn(2048, 2048, device=device, dtype=test_dtype)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            c = a @ b
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert torch.isfinite(c).all(), f"Non-finite output in {dtype_name} matmul"
            print(f"  [OK] GPU {idx} {dtype_name} 2048x2048 matmul succeeded ({dt_ms:.2f} ms)")
        except Exception as exc:
            print(
                f"  [FAIL] GPU {idx} kernel execution failed: {exc}\n"
                "         Hint: RTX 5090 (sm_120) requires stable PyTorch >= 2.7/2.8 built with cu128."
            )
            return 1

    torch.cuda.set_device(args.device)

    try:
        device = torch.device(f"cuda:{args.device}")
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 256),
            torch.nn.SiLU(),
            torch.nn.Linear(256, 64),
        ).to(device)
        compiled = torch.compile(model)
        x = torch.randn(256, 64, device=device)
        out = compiled(x)
        assert out.shape == (256, 64)
        print(
            f"[OK] torch.compile smoke test passed on cuda:{args.device} "
            "(IMPORTANT: always run inline Exp 2 probes in eager FP32 mode on model._orig_mod)"
        )
    except Exception as exc:
        print(f"[WARN] torch.compile failed ({exc}); eager mode works fine and is recommended for probed runs.")

    # Multi-path disk quota checks (workspace, $RESULTS_DIR, ~/.cache)
    _check_disk_mount("workspace", ".")
    results_dir = args.results_dir or os.environ.get("RESULTS_DIR")
    if results_dir:
        _check_disk_mount("RESULTS_DIR", results_dir)
    _check_disk_mount("cache", "~/.cache")

    if args.benchmark:
        run_benchmark(args)

    print("\nAll core GPU checks completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
