"""Controlled model variants for Siyi's convergence study.

Direct x0/epsilon variants retain M3 input scaling and time embedding. Their
output decoding changes, so comparisons also depend on the chosen loss weight.
"""

import torch
from torch import nn
from torch.nn import functional as F

from src.models.linear_fixed import M1LinearDenoiser
from src.models.mlp import M3TrainableMLP, M4DecoupledMLP


class GatedBlock(nn.Module):
    """GLU branch with approximately one width-squared parameter bank."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        hidden = width // 3
        self.gates = nn.Linear(width, 2 * hidden)
        self.out = nn.Linear(hidden, width)

    def forward(self, x, t_emb):
        value, gate = self.gates(self.norm(x) + t_emb).chunk(2, dim=-1)
        return x + self.out(value * F.silu(gate))


def make_model(name: str) -> nn.Module:
    """Build a 64D variant without modifying the original model classes."""
    if name == "m1":
        return M1LinearDenoiser(dim=64, n_basis=10, width_scale=1.0, init_std=0.0)
    if name == "m4":
        return M4DecoupledMLP()
    valid = {
        "m3",
        "zero",
        "half",
        "double",
        "shallow",
        "narrow",
        "no_norm",
        "x0",
        "eps",
        "eps_matched",
        "gated",
    }
    if name not in valid:
        raise ValueError(f"Unknown convergence model {name!r}")
    model = M3TrainableMLP(
        width=128 if name == "narrow" else 256, depth=1 if name == "shallow" else 4
    )
    if name in {"zero", "half", "double"}:
        with torch.no_grad():
            for parameter in model.backbone.out_proj.parameters():
                parameter.mul_({"zero": 0.0, "half": 0.5, "double": 2.0}[name])
    if name == "no_norm":
        model.backbone.out_norm = nn.Identity()
        for block in model.backbone.blocks:
            block.norm = nn.Identity()
    if name == "gated":
        model.backbone.blocks = nn.ModuleList(
            [GatedBlock(model.width) for _ in range(model.depth)]
        )
    return model


def predict(
    model: nn.Module, name: str, y: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Decode all model outputs into the same clean-data coordinate system."""
    if name == "x0":
        return model.forward_F(y, sigma)
    if name in {"eps", "eps_matched"}:
        scale = torch.as_tensor(sigma, device=y.device, dtype=y.dtype)
        if scale.numel() == 1:
            scale = scale.expand(y.shape[0])
        return y - scale.reshape(-1, *([1] * (y.ndim - 1))) * model.forward_F(y, sigma)
    return model(y, sigma)
