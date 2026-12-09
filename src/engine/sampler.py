"""Deterministic 2nd-order Heun PF-ODE and stochastic EDM SDE samplers."""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Tuple, Union

import torch


def _karras_sigmas(
    sigma_min: float,
    sigma_max: float,
    num_steps: int,
    rho: float,
    device: torch.device,
) -> torch.Tensor:
    """Return Karras EDM sigma schedule of length num_steps + 1 ending at 0.0."""
    if sigma_min <= 0.0 or sigma_max <= sigma_min:
        raise ValueError(f"Invalid sigma schedule bounds [{sigma_min}, {sigma_max}].")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    if num_steps == 1:
        return torch.tensor([sigma_max, 0.0], device=device, dtype=torch.float64)

    inv_rho = 1.0 / float(rho)
    step_idx = torch.arange(num_steps, device=device, dtype=torch.float64)
    t_steps = (
        (sigma_max ** inv_rho)
        + (step_idx / float(num_steps - 1)) * ((sigma_min ** inv_rho) - (sigma_max ** inv_rho))
    ) ** float(rho)
    return torch.cat([t_steps, torch.zeros(1, device=device, dtype=torch.float64)])


def _sample_randn(
    shape: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """Sample Gaussian noise respecting generator device even when CPU generator targets CUDA."""
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    if generator.device == device:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    return torch.randn(shape, device=generator.device, dtype=dtype, generator=generator).to(device=device)


@torch.no_grad()
def edm_sde_sample(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    n_samples: int,
    dim: Union[int, Sequence[int]],
    sigma_min: float,
    sigma_max: float,
    num_steps: int = 30,
    rho: float = 7.0,
    S_churn: float = 0.0,
    S_tmin: float = 0.0,
    S_tmax: float = float("inf"),
    S_noise: float = 1.0,
    device: Union[str, torch.device] = "cpu",
    generator: Optional[torch.Generator] = None,
    batch_size: int = 2048,
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """EDM stochastic sampler (Karras et al. 2022 Algorithm 2). Reduces identically to Heun ODE when S_churn=0."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    dev = torch.device(device)
    sample_shape = (int(dim),) if isinstance(dim, int) else tuple(int(v) for v in dim)
    if initial_noise is not None and initial_noise.shape != (n_samples,) + sample_shape:
        raise ValueError("Initial noise shape does not match the requested samples.")
    t_steps = _karras_sigmas(sigma_min, sigma_max, num_steps, rho, dev)

    was_training = getattr(model, "training", None)
    if was_training is not None:
        model.eval()

    chunks = []
    try:
        for start in range(0, n_samples, batch_size):
            bs = min(batch_size, n_samples - start)
            if initial_noise is None:
                noise = _sample_randn((bs,) + sample_shape, dev, torch.float32, generator)
            else:
                noise = initial_noise[start:start + bs].to(dev, dtype=torch.float32)
            x_next = noise * float(t_steps[0].item())

            for i in range(num_steps):
                t_cur = float(t_steps[i].item())
                t_next = float(t_steps[i + 1].item())
                x_cur = x_next

                gamma = (
                    min(float(S_churn) / float(num_steps), math.sqrt(2.0) - 1.0)
                    if (S_churn > 0.0 and S_tmin <= t_cur <= S_tmax)
                    else 0.0
                )
                t_hat = t_cur * (1.0 + gamma)
                if gamma > 0.0:
                    eps = _sample_randn((bs,) + sample_shape, dev, torch.float32, generator) * float(S_noise)
                    x_hat = x_cur + math.sqrt(max(t_hat * t_hat - t_cur * t_cur, 0.0)) * eps
                else:
                    x_hat = x_cur

                t_hat_vec = torch.full((bs,), t_hat, device=dev, dtype=torch.float32)
                denoised_cur = model(x_hat, t_hat_vec).float()
                d_cur = (x_hat - denoised_cur) / t_hat
                x_next = x_hat + (t_next - t_hat) * d_cur

                # Apply 2nd-order Heun correction on all steps except the final step to t_next == 0
                if i < num_steps - 1 and t_next > 0.0:
                    t_next_vec = torch.full((bs,), t_next, device=dev, dtype=torch.float32)
                    denoised_next = model(x_next, t_next_vec).float()
                    d_prime = (x_next - denoised_next) / t_next
                    x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

            chunks.append(x_next)
    finally:
        if was_training:
            model.train()

    return torch.cat(chunks, dim=0)


@torch.no_grad()
def heun_ode_sample(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    n_samples: int,
    dim: Union[int, Sequence[int]],
    sigma_min: float,
    sigma_max: float,
    num_steps: int = 30,
    rho: float = 7.0,
    device: Union[str, torch.device] = "cpu",
    generator: Optional[torch.Generator] = None,
    batch_size: int = 2048,
) -> torch.Tensor:
    """Deterministic Karras EDM 2nd-order Heun PF-ODE sampler (2*num_steps - 1 NFEs)."""
    return edm_sde_sample(
        model=model,
        n_samples=n_samples,
        dim=dim,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        num_steps=num_steps,
        rho=rho,
        S_churn=0.0,
        S_tmin=0.0,
        S_tmax=float("inf"),
        S_noise=1.0,
        device=device,
        generator=generator,
        batch_size=batch_size,
    )
