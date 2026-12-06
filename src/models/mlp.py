"""Trainable neural EDM denoisers: M3 (shared MLP) and M4 (3-tower decoupled MLP)."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear_fixed import _SinusoidalNoiseEmbed, _edm_coeffs


class _ResMLPBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return x + self.fc(F.silu(self.norm(x) + t_emb))


class _M3Backbone(nn.Module):
    """4-layer Residual MLP backbone with LayerNorm, SiLU, and sinusoidal log-sigma conditioning."""

    def __init__(self, dim: int, width: int, depth: int, time_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, width)
        self.time_emb = _SinusoidalNoiseEmbed(time_dim, width)
        self.blocks = nn.ModuleList([_ResMLPBlock(width) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, dim)

    def forward(self, x_in: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(c_noise)
        h = self.in_proj(x_in)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_proj(F.silu(self.out_norm(h)))


class M3TrainableMLP(nn.Module):
    """EDM-preconditioned 4-layer Residual MLP shared across all noise levels."""

    def __init__(
        self,
        dim: int = 64,
        width: int = 256,
        depth: int = 4,
        time_dim: int = 64,
        sigma_data: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.width = int(width)
        self.depth = int(depth)
        self.sigma_data = float(sigma_data)
        self.backbone = _M3Backbone(self.dim, self.width, self.depth, int(time_dim))

    def forward_F(self, x_sigma: torch.Tensor, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        c_in, _, _, c_noise, _ = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        return self.backbone(c_in * x_sigma, c_noise)

    def forward(
        self,
        x_sigma: torch.Tensor,
        sigma: Union[torch.Tensor, float],
        return_f: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        c_in, c_skip, c_out, c_noise, _ = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        f_out = self.backbone(c_in * x_sigma, c_noise)
        d_out = c_skip * x_sigma + c_out * f_out
        if return_f:
            return d_out, f_out
        return d_out


class M4DecoupledMLP(nn.Module):
    """3 full-width disjoint EDM-MLP towers partitioning [sigma_min, sigma_max] into low/mid/high intervals.

    Default cutoffs sit strictly on the 10-bin boundaries between bins 3|4 (30% log10 span)
    and bins 7|8 (70% log10 span), aligning with EXPERIMENTAL_SPEC.md §4.1 & §4.2 without
    straddling any Exp 2 noise bin. Routing uses parameter-independent binary indicator gates
    so forward/backward/torch.func.jvp run with zero dynamic indexing and zero cross-tower leakage.
    """

    def __init__(
        self,
        dim: int = 64,
        width: int = 256,
        depth: int = 4,
        time_dim: int = 64,
        sigma_data: float = 1.0,
        sigma_min: float = 1e-2,
        sigma_max: float = 80.0,
        cutoffs: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.width = int(width)
        self.depth = int(depth)
        self.sigma_data = float(sigma_data)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        if cutoffs is None:
            log_ratio = math.log10(self.sigma_max / self.sigma_min)
            c0 = self.sigma_min * (10.0 ** (0.3 * log_ratio))
            c1 = self.sigma_min * (10.0 ** (0.7 * log_ratio))
            self.cutoffs: Tuple[float, float] = (float(c0), float(c1))
        else:
            if len(cutoffs) != 2 or cutoffs[0] <= 0.0 or cutoffs[1] <= cutoffs[0]:
                raise ValueError(f"cutoffs must be two increasing positive scalars, got {cutoffs}.")
            self.cutoffs = (float(cutoffs[0]), float(cutoffs[1]))

        self.towers = nn.ModuleList(
            [_M3Backbone(self.dim, self.width, self.depth, int(time_dim)) for _ in range(3)]
        )

    def _tower_gates(self, s_flat: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c0, c1 = self.cutoffs
        m0 = (s_flat < c0).to(dtype=dtype).unsqueeze(-1)
        m1 = ((s_flat >= c0) & (s_flat < c1)).to(dtype=dtype).unsqueeze(-1)
        m2 = (s_flat >= c1).to(dtype=dtype).unsqueeze(-1)
        return m0, m1, m2

    def forward_F(self, x_sigma: torch.Tensor, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        c_in, _, _, c_noise, s_flat = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        x_in = c_in * x_sigma
        m0, m1, m2 = self._tower_gates(s_flat, x_sigma.dtype)
        return (
            m0 * self.towers[0](x_in, c_noise)
            + m1 * self.towers[1](x_in, c_noise)
            + m2 * self.towers[2](x_in, c_noise)
        )

    def forward(
        self,
        x_sigma: torch.Tensor,
        sigma: Union[torch.Tensor, float],
        return_f: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        c_in, c_skip, c_out, c_noise, s_flat = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        x_in = c_in * x_sigma
        m0, m1, m2 = self._tower_gates(s_flat, x_sigma.dtype)
        f_out = (
            m0 * self.towers[0](x_in, c_noise)
            + m1 * self.towers[1](x_in, c_noise)
            + m2 * self.towers[2](x_in, c_noise)
        )
        d_out = c_skip * x_sigma + c_out * f_out
        if return_f:
            return d_out, f_out
        return d_out
