"""Model definitions for DATA 8014 diffusion training-dynamics experiments."""

from .image_edm import build_dit, build_unet
from .linear_fixed import (
    M1LinearDenoiser,
    M2aFixedHermiteDenoiser,
    M2bFrozenMLPDenoiser,
    NoiseRBFBasis,
)
from .mlp import M3TrainableMLP, M4DecoupledMLP


def build_model(model_id: str, **kwargs):
    """Instantiate a synthetic-domain denoiser by canonical ID (M1, M2a, M2b, M3, M4)."""
    key = model_id.strip().lower()
    registry = {
        "m5a": build_unet,
        "m5b": build_dit,
        "m1": M1LinearDenoiser,
        "m1_linear": M1LinearDenoiser,
        "m2a": M2aFixedHermiteDenoiser,
        "m2a_hermite": M2aFixedHermiteDenoiser,
        "m2b": M2bFrozenMLPDenoiser,
        "m2b_frozen_mlp": M2bFrozenMLPDenoiser,
        "m3": M3TrainableMLP,
        "m3_mlp": M3TrainableMLP,
        "m4": M4DecoupledMLP,
        "m4_decoupled_mlp": M4DecoupledMLP,
    }
    if key not in registry:
        raise ValueError(f"Unknown model_id {model_id!r}; expected one of {sorted(registry.keys())}.")
    return registry[key](**kwargs)


__all__ = [
    "NoiseRBFBasis",
    "M1LinearDenoiser",
    "M2aFixedHermiteDenoiser",
    "M2bFrozenMLPDenoiser",
    "M3TrainableMLP",
    "M4DecoupledMLP",
    "build_model",
]
