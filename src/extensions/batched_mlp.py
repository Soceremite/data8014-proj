"""Exact batched multi-seed GPU training wrappers for canonical 64D EDM MLP models.

Stacks S independent canonical models (M3TrainableMLP, M4DecoupledMLP, M3SplitHeadMLP)
along dim 0 using torch.bmm + fused FP32 Adam so all S seeds train simultaneously on one
RTX 5090 GPU (~7-10x faster than sequential Python loops) while syncing back to the exact
canonical nn.Module instances for evaluation, representation probing, and Heun sampling.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mlp import M3TrainableMLP, M4DecoupledMLP


def _batched_layernorm(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mu) * torch.rsqrt(var + eps) * w + b


class _BatchedBackbone(nn.Module):
    """Exact batched version of _M3Backbone with optional 3-head split readout."""

    def __init__(
        self,
        S: int,
        dim: int,
        width: int,
        depth: int,
        time_dim: int = 64,
        n_heads: int = 1,
    ) -> None:
        super().__init__()
        self.S = S
        self.dim = dim
        self.width = width
        self.depth = depth
        self.time_dim = time_dim
        self.n_heads = n_heads

        half = time_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
        self.register_buffer("freqs", freqs)

        self.in_w = nn.Parameter(torch.empty(S, dim, width))
        self.in_b = nn.Parameter(torch.empty(S, 1, width))
        self.t_w1 = nn.Parameter(torch.empty(S, time_dim, width))
        self.t_b1 = nn.Parameter(torch.empty(S, 1, width))
        self.t_w2 = nn.Parameter(torch.empty(S, width, width))
        self.t_b2 = nn.Parameter(torch.empty(S, 1, width))

        self.blk_ln_w = nn.ParameterList([nn.Parameter(torch.empty(S, 1, width)) for _ in range(depth)])
        self.blk_ln_b = nn.ParameterList([nn.Parameter(torch.empty(S, 1, width)) for _ in range(depth)])
        self.blk_fc_w = nn.ParameterList([nn.Parameter(torch.empty(S, width, width)) for _ in range(depth)])
        self.blk_fc_b = nn.ParameterList([nn.Parameter(torch.empty(S, 1, width)) for _ in range(depth)])

        self.out_ln_w = nn.Parameter(torch.empty(S, 1, width))
        self.out_ln_b = nn.Parameter(torch.empty(S, 1, width))

        self.head_w = nn.ParameterList([nn.Parameter(torch.empty(S, width, dim)) for _ in range(n_heads)])
        self.head_b = nn.ParameterList([nn.Parameter(torch.empty(S, 1, dim)) for _ in range(n_heads)])

    def forward_hidden(self, x_in: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        # x_in: (S, B, dim), c_noise: (S, B)
        args = c_noise.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        te = torch.bmm(F.silu(torch.bmm(emb, self.t_w1) + self.t_b1), self.t_w2) + self.t_b2
        h = torch.bmm(x_in, self.in_w) + self.in_b
        for i in range(self.depth):
            hn = _batched_layernorm(h, self.blk_ln_w[i], self.blk_ln_b[i])
            h = h + torch.bmm(F.silu(hn + te), self.blk_fc_w[i]) + self.blk_fc_b[i]
        return F.silu(_batched_layernorm(h, self.out_ln_w, self.out_ln_b))

    def forward(
        self,
        x_in: torch.Tensor,
        c_noise: torch.Tensor,
        gates: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.forward_hidden(x_in, c_noise)
        if self.n_heads == 1:
            return torch.bmm(h, self.head_w[0]) + self.head_b[0]
        assert gates is not None and len(gates) == 3
        m0, m1, m2 = gates
        return (
            m0 * (torch.bmm(h, self.head_w[0]) + self.head_b[0])
            + m1 * (torch.bmm(h, self.head_w[1]) + self.head_b[1])
            + m2 * (torch.bmm(h, self.head_w[2]) + self.head_b[2])
        )

    @torch.no_grad()
    def copy_from_backbones(self, modules: Sequence[nn.Module], split_heads: bool = False) -> None:
        for i, mod in enumerate(modules):
            self.in_w[i].copy_(mod.in_proj.weight.T)
            self.in_b[i, 0].copy_(mod.in_proj.bias)
            self.t_w1[i].copy_(mod.time_emb.mlp[0].weight.T)
            self.t_b1[i, 0].copy_(mod.time_emb.mlp[0].bias)
            self.t_w2[i].copy_(mod.time_emb.mlp[2].weight.T)
            self.t_b2[i, 0].copy_(mod.time_emb.mlp[2].bias)
            for l_idx, blk in enumerate(mod.blocks):
                self.blk_ln_w[l_idx][i, 0].copy_(blk.norm.weight)
                self.blk_ln_b[l_idx][i, 0].copy_(blk.norm.bias)
                self.blk_fc_w[l_idx][i].copy_(blk.fc.weight.T)
                self.blk_fc_b[l_idx][i, 0].copy_(blk.fc.bias)
            self.out_ln_w[i, 0].copy_(mod.out_norm.weight)
            self.out_ln_b[i, 0].copy_(mod.out_norm.bias)
            if split_heads:
                for h_idx in range(3):
                    self.head_w[h_idx][i].copy_(mod.heads[h_idx].weight.T)
                    self.head_b[h_idx][i, 0].copy_(mod.heads[h_idx].bias)
            else:
                self.head_w[0][i].copy_(mod.out_proj.weight.T)
                self.head_b[0][i, 0].copy_(mod.out_proj.bias)

    @torch.no_grad()
    def copy_to_backbones(self, modules: Sequence[nn.Module], split_heads: bool = False) -> None:
        for i, mod in enumerate(modules):
            mod.in_proj.weight.copy_(self.in_w[i].T)
            mod.in_proj.bias.copy_(self.in_b[i, 0])
            mod.time_emb.mlp[0].weight.copy_(self.t_w1[i].T)
            mod.time_emb.mlp[0].bias.copy_(self.t_b1[i, 0])
            mod.time_emb.mlp[2].weight.copy_(self.t_w2[i].T)
            mod.time_emb.mlp[2].bias.copy_(self.t_b2[i, 0])
            for l_idx, blk in enumerate(mod.blocks):
                blk.norm.weight.copy_(self.blk_ln_w[l_idx][i, 0])
                blk.norm.bias.copy_(self.blk_ln_b[l_idx][i, 0])
                blk.fc.weight.copy_(self.blk_fc_w[l_idx][i].T)
                blk.fc.bias.copy_(self.blk_fc_b[l_idx][i, 0])
            mod.out_norm.weight.copy_(self.out_ln_w[i, 0])
            mod.out_norm.bias.copy_(self.out_ln_b[i, 0])
            if split_heads:
                for h_idx in range(3):
                    mod.heads[h_idx].weight.copy_(self.head_w[h_idx][i].T)
                    mod.heads[h_idx].bias.copy_(self.head_b[h_idx][i, 0])
            else:
                mod.out_proj.weight.copy_(self.head_w[0][i].T)
                mod.out_proj.bias.copy_(self.head_b[0][i, 0])


class BatchedEDMMLP(nn.Module):
    """Exact multi-seed batched wrapper for M3TrainableMLP, M4DecoupledMLP, or M3SplitHeadMLP."""

    def __init__(self, models: Sequence[nn.Module], device: torch.device | str) -> None:
        super().__init__()
        self.S = len(models)
        first = models[0]
        self.dim = int(first.dim)
        self.width = int(first.width)
        self.depth = int(first.depth)
        self.sigma_data = float(first.sigma_data)

        if isinstance(first, M3TrainableMLP):
            self.kind = "m3"
            self.cutoffs = None
            self.towers = nn.ModuleList([_BatchedBackbone(self.S, self.dim, self.width, self.depth, 64, 1)])
        elif isinstance(first, M4DecoupledMLP):
            self.kind = "m4"
            self.cutoffs = first.cutoffs
            self.towers = nn.ModuleList(
                [_BatchedBackbone(self.S, self.dim, self.width, self.depth, 64, 1) for _ in range(3)]
            )
        elif hasattr(first, "heads") and hasattr(first, "cutoffs"):
            self.kind = "m3_split_head"
            self.cutoffs = first.cutoffs
            self.towers = nn.ModuleList([_BatchedBackbone(self.S, self.dim, self.width, self.depth, 64, 3)])
        else:
            raise TypeError(f"Unsupported model class for BatchedEDMMLP: {type(first)}")

        self.to(device)
        self.load_from_models(models)

    @torch.no_grad()
    def load_from_models(self, models: Sequence[nn.Module]) -> None:
        if self.kind == "m3":
            self.towers[0].copy_from_backbones([m.backbone for m in models], split_heads=False)
        elif self.kind == "m4":
            for t in range(3):
                self.towers[t].copy_from_backbones([m.towers[t] for m in models], split_heads=False)
        else:
            self.towers[0].copy_from_backbones(models, split_heads=True)

    @torch.no_grad()
    def sync_to_models(self, models: Sequence[nn.Module]) -> None:
        if self.kind == "m3":
            self.towers[0].copy_to_backbones([m.backbone for m in models], split_heads=False)
        elif self.kind == "m4":
            for t in range(3):
                self.towers[t].copy_to_backbones([m.towers[t] for m in models], split_heads=False)
        else:
            self.towers[0].copy_to_backbones(models, split_heads=True)

    def forward_F(self, x_sigma: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        # x_sigma: (S, B, dim), sigma: (S, B)
        s = sigma.clamp_min(1e-12)
        sd = self.sigma_data
        c_in = (1.0 / torch.sqrt(s.square() + sd * sd)).unsqueeze(-1)
        c_noise = 0.25 * torch.log(s)
        x_in = c_in * x_sigma
        if self.kind == "m3":
            return self.towers[0](x_in, c_noise)
        c0, c1 = self.cutoffs
        m0 = (s < c0).to(dtype=x_sigma.dtype).unsqueeze(-1)
        m1 = ((s >= c0) & (s < c1)).to(dtype=x_sigma.dtype).unsqueeze(-1)
        m2 = (s >= c1).to(dtype=x_sigma.dtype).unsqueeze(-1)
        if self.kind == "m3_split_head":
            return self.towers[0](x_in, c_noise, gates=(m0, m1, m2))
        return (
            m0 * self.towers[0](x_in, c_noise)
            + m1 * self.towers[1](x_in, c_noise)
            + m2 * self.towers[2](x_in, c_noise)
        )


def batched_edm_f_loss(
    pred_f: torch.Tensor,
    x0: torch.Tensor,
    eps: torch.Tensor,
    sigma: torch.Tensor,
    wf: torch.Tensor,
    sigma_data: float = 1.0,
) -> torch.Tensor:
    """Return summed-over-seeds exact 1/(2d) EDM F-space loss so each seed's gradient is exact."""
    s = sigma.clamp_min(1e-12)
    sd = float(sigma_data)
    denom = torch.sqrt(s.square() + sd * sd)
    ft = ((s / denom).unsqueeze(-1) * x0 - (sd / denom).unsqueeze(-1) * eps) / sd
    per_sample = 0.5 * (pred_f - ft).square().mean(dim=-1)  # (S, B)
    per_seed = (wf * per_sample).mean(dim=-1)  # (S,)
    return per_seed.sum()
