"""EDM preconditioning, noise schedules, F-space normalized weights, and 1/(2d) loss."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np
import torch

SYNTHETIC_SIGMA_MIN: float = 1e-2
SYNTHETIC_SIGMA_MAX: float = 80.0
CIFAR10_SIGMA_MIN: float = 4e-3
CIFAR10_SIGMA_MAX: float = 160.0
NUM_NOISE_BINS: int = 10

_VALID_Q_ALIASES = {
    "log_uniform": "log_uniform",
    "q0": "log_uniform",
    "q_eval": "log_uniform",
    "uniform": "log_uniform",
    "q_low": "q_low",
    "low": "q_low",
    "custom": "custom",
}

_VALID_W_ALIASES = {
    "edm": "edm",
    "eval": "edm",
    "min_snr_5": "min_snr_5",
    "minsnr5": "min_snr_5",
    "minsnr": "min_snr_5",
    "min_snr": "min_snr_5",
    "unif": "unif",
    "uniform": "unif",
}


def _canonical_q(q_type: str) -> str:
    key = q_type.strip().lower()
    if key not in _VALID_Q_ALIASES:
        raise ValueError(f"Unknown q_type '{q_type}'. Expected one of {sorted(_VALID_Q_ALIASES)}.")
    return _VALID_Q_ALIASES[key]


def _canonical_w(w_type: str) -> str:
    key = w_type.strip().lower()
    if key not in _VALID_W_ALIASES:
        raise ValueError(f"Unknown w_type '{w_type}'. Expected one of {sorted(_VALID_W_ALIASES)}.")
    return _VALID_W_ALIASES[key]


def _to_float_tensor(
    val: torch.Tensor | float | int,
    ref: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val
        if not t.is_floating_point():
            t = t.float()
        if t.dtype in (torch.float16, torch.bfloat16):
            t = t.float()
        return t
    dtype = torch.float64 if (ref is not None and ref.dtype == torch.float64) else torch.float32
    device = ref.device if ref is not None else torch.device("cpu")
    return torch.tensor(float(val), dtype=dtype, device=device)


def get_domain_sigma_bounds(domain: str) -> tuple[float, float]:
    """Return canonical (sigma_min, sigma_max) for 'synthetic' or 'cifar10' (sigma_data=1)."""
    key = domain.strip().lower()
    if key in ("synthetic", "syn", "64d"):
        return SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX
    if key in ("cifar10", "cifar", "cifar-10"):
        return CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX
    raise ValueError(f"Unknown domain '{domain}'. Expected 'synthetic' or 'cifar10'.")


def get_noise_bins(
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    num_bins: int = NUM_NOISE_BINS,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (edges, centers) for equal-width log10(sigma) bins.

    Args:
        sigma_min: Lower noise bound (> 0).
        sigma_max: Upper noise bound (> sigma_min).
        num_bins: Number of log-spaced noise bins (default: 10).
        device: Optional target tensor device.
        dtype: Target floating dtype (default: torch.float32).

    Returns:
        edges: Tensor of shape (num_bins + 1,) with bin boundaries.
        centers: Tensor of shape (num_bins,) with geometric centers bar_sigma_b = sqrt(e_b * e_{b+1}).
    """
    if sigma_min <= 0.0 or sigma_max <= sigma_min:
        raise ValueError(f"Require 0 < sigma_min < sigma_max; got ({sigma_min}, {sigma_max}).")
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1; got {num_bins}.")
    u_edges = torch.linspace(
        math.log(sigma_min),
        math.log(sigma_max),
        steps=num_bins + 1,
        dtype=torch.float64,
        device=device,
    )
    edges = torch.exp(u_edges)
    centers = torch.sqrt(edges[:-1] * edges[1:])
    return edges.to(dtype=dtype), centers.to(dtype=dtype)


def assign_noise_bins(sigma: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Map noise levels sigma to 0-indexed bin IDs in [0, len(edges) - 2]."""
    num_bins = int(edges.numel()) - 1
    if num_bins < 1:
        raise ValueError("edges must have at least 2 elements.")
    s = sigma.reshape(-1).to(device=edges.device, dtype=edges.dtype)
    idx = torch.bucketize(s, edges[1:-1], right=False)
    return idx.clamp(0, num_bins - 1)


def c_in(sigma: torch.Tensor | float, sigma_data: float = 1.0) -> torch.Tensor:
    """EDM input scaling c_in(sigma) = 1 / sqrt(sigma^2 + sigma_data^2)."""
    s = _to_float_tensor(sigma)
    sd2 = float(sigma_data) * float(sigma_data)
    return torch.rsqrt(s.square() + sd2)


def c_skip(sigma: torch.Tensor | float, sigma_data: float = 1.0) -> torch.Tensor:
    """EDM skip scaling c_skip(sigma) = sigma_data^2 / (sigma^2 + sigma_data^2)."""
    s = _to_float_tensor(sigma)
    sd2 = float(sigma_data) * float(sigma_data)
    return sd2 / (s.square() + sd2)


def c_out(sigma: torch.Tensor | float, sigma_data: float = 1.0) -> torch.Tensor:
    """EDM output scaling c_out(sigma) = (sigma * sigma_data) / sqrt(sigma^2 + sigma_data^2)."""
    s = _to_float_tensor(sigma)
    sd = float(sigma_data)
    return (s * sd) * torch.rsqrt(s.square() + sd * sd)


def c_noise(sigma: torch.Tensor | float) -> torch.Tensor:
    """EDM noise embedding scalar c_noise(sigma) = 0.25 * ln(sigma)."""
    s = _to_float_tensor(sigma).clamp_min(1e-12)
    return 0.25 * torch.log(s)


def edm_coeffs(
    sigma: torch.Tensor | float,
    sigma_data: float = 1.0,
    ndim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (c_in, c_skip, c_out, c_noise), optionally broadcastable to `ndim`."""
    cin = c_in(sigma, sigma_data=sigma_data)
    cskip = c_skip(sigma, sigma_data=sigma_data)
    cout = c_out(sigma, sigma_data=sigma_data)
    cnoise = c_noise(sigma)
    if ndim is not None and cin.ndim >= 1:
        shape = (-1,) + (1,) * (ndim - 1)
        cin = cin.view(shape)
        cskip = cskip.view(shape)
        cout = cout.view(shape)
        cnoise = cnoise.view(-1)
    return cin, cskip, cout, cnoise


def f_target(
    x0: torch.Tensor,
    eps: torch.Tensor,
    sigma: torch.Tensor | float,
    sigma_data: float = 1.0,
) -> torch.Tensor:
    """Cancellation-free F_target = ((sigma / s_d) * x0 - s_d * eps) / sqrt(sigma^2 + s_d^2).

    Computes in FP32 (or FP64 when any input is FP64) to prevent catastrophic subtraction
    cancellation at small sigma.
    """
    sd = float(sigma_data)
    s_raw = _to_float_tensor(sigma, ref=x0)
    work_dtype = torch.promote_types(
        torch.float32,
        torch.promote_types(x0.dtype, torch.promote_types(eps.dtype, s_raw.dtype)),
    )
    x0_w = x0.to(dtype=work_dtype)
    eps_w = eps.to(dtype=work_dtype)
    s_w = s_raw.to(dtype=work_dtype, device=x0.device)
    if s_w.ndim == 0:
        s_b = s_w
    elif s_w.ndim == 1:
        s_b = s_w.view((-1,) + (1,) * (x0_w.ndim - 1))
    else:
        s_b = s_w
    denom = torch.sqrt(s_b.square() + sd * sd)
    return ((s_b / sd) * x0_w - sd * eps_w) / denom


def q_bin_probs(
    q_type: str,
    num_bins: int = NUM_NOISE_BINS,
    q_probs: Sequence[float] | torch.Tensor | None = None,
    focus_weight: float = 0.7,
) -> torch.Tensor:
    """Return exact probability vector across the `num_bins` equal-width log10(sigma) bins."""
    q_name = _canonical_q(q_type)
    if q_name == "log_uniform":
        return torch.full((num_bins,), 1.0 / float(num_bins), dtype=torch.float64)
    if q_name == "q_low":
        n_low = max(1, num_bins // 2)
        q_focus = torch.zeros(num_bins, dtype=torch.float64)
        q_focus[:n_low] = 1.0 / float(n_low)
        q_0 = torch.full((num_bins,), 1.0 / float(num_bins), dtype=torch.float64)
        probs = float(focus_weight) * q_focus + (1.0 - float(focus_weight)) * q_0
        return probs / probs.sum()
    if q_probs is None:
        raise ValueError("q_probs must be provided when q_type='custom'.")
    probs = torch.as_tensor(q_probs, dtype=torch.float64).reshape(-1)
    if probs.numel() != num_bins:
        raise ValueError(f"Expected {num_bins} bin probabilities, got {probs.numel()}.")
    if (probs <= 0).any():
        raise ValueError("All custom bin probabilities must be strictly positive.")
    return probs / probs.sum()


def sample_sigma_in_bin(
    bin_idx: int,
    n: int,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    num_bins: int = NUM_NOISE_BINS,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample `n` noise levels log-uniformly within a single bin `bin_idx` in [0, num_bins-1]."""
    if not (0 <= int(bin_idx) < num_bins):
        raise ValueError(f"bin_idx={bin_idx} out of range [0, {num_bins - 1}].")
    u_min = math.log(sigma_min)
    u_max = math.log(sigma_max)
    du = (u_max - u_min) / float(num_bins)
    lo = u_min + int(bin_idx) * du
    gen_dev = generator.device if generator is not None else device
    u = torch.rand(n, device=gen_dev, dtype=torch.float64, generator=generator)
    sigma = torch.exp(lo + u * du)
    return sigma.to(device=device, dtype=dtype)


def sample_sigma(
    q_type: str,
    n: int,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    num_bins: int = NUM_NOISE_BINS,
    bin_idx: int | None = None,
    q_probs: Sequence[float] | torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample `n` noise levels from `log_uniform`, bounded `q_low`, or a single bin."""
    if bin_idx is not None:
        return sample_sigma_in_bin(
            bin_idx=bin_idx,
            n=n,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            num_bins=num_bins,
            device=device,
            generator=generator,
            dtype=dtype,
        )
    q_name = _canonical_q(q_type)
    u_min = math.log(sigma_min)
    u_max = math.log(sigma_max)
    gen_dev = generator.device if generator is not None else device

    if q_name == "log_uniform":
        u = torch.rand(n, device=gen_dev, dtype=torch.float64, generator=generator)
        sigma = torch.exp(u_min + u * (u_max - u_min))
        return sigma.to(device=device, dtype=dtype)

    probs = q_bin_probs(q_name, num_bins=num_bins, q_probs=q_probs)
    cdf = torch.cumsum(probs, dim=0).to(device=gen_dev)
    cdf[-1] = 1.0
    u_bin = torch.rand(n, device=gen_dev, dtype=torch.float64, generator=generator)
    bins = torch.searchsorted(cdf, u_bin, right=True).clamp(0, num_bins - 1)
    du = (u_max - u_min) / float(num_bins)
    u_within = torch.rand(n, device=gen_dev, dtype=torch.float64, generator=generator)
    u = u_min + (bins.to(torch.float64) + u_within) * du
    return torch.exp(u).to(device=device, dtype=dtype)


def q_density_ratio(
    q_num: str,
    q_den: str,
    sigma: torch.Tensor,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    num_bins: int = NUM_NOISE_BINS,
    q_num_probs: Sequence[float] | torch.Tensor | None = None,
    q_den_probs: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact pointwise density ratio q_num(sigma) / q_den(sigma) on piecewise-constant log-bins."""
    p_num = q_bin_probs(q_num, num_bins=num_bins, q_probs=q_num_probs)
    p_den = q_bin_probs(q_den, num_bins=num_bins, q_probs=q_den_probs)
    edges, _ = get_noise_bins(sigma_min, sigma_max, num_bins=num_bins, device=sigma.device, dtype=torch.float64)
    bins = assign_noise_bins(sigma.to(torch.float64), edges)
    ratio_per_bin = (p_num / p_den).to(device=sigma.device, dtype=torch.float64)
    out = ratio_per_bin[bins].reshape(sigma.shape)
    out_dtype = torch.float64 if sigma.dtype == torch.float64 else torch.float32
    return out.to(dtype=out_dtype)


def weight_x0(
    w_type: str,
    sigma: torch.Tensor | float,
    sigma_data: float = 1.0,
) -> torch.Tensor:
    """Raw semantic x0-space weight w_x0(sigma) for 'edm', 'min_snr_5', or 'unif'."""
    w_name = _canonical_w(w_type)
    s = _to_float_tensor(sigma).clamp_min(1e-12)
    sd2 = float(sigma_data) * float(sigma_data)
    s2 = s.square()
    if w_name == "edm":
        return (s2 + sd2) / (s2 * sd2)
    if w_name == "min_snr_5":
        snr = sd2 / s2
        return torch.clamp(snr, max=5.0)
    return torch.ones_like(s)


def _raw_wf_numpy(u: np.ndarray, w_name: str, sigma_data: float) -> np.ndarray:
    """Compute c_out^2(e^u) * w_x0_raw(e^u) in FP64 NumPy."""
    if w_name == "edm":
        return np.ones_like(u, dtype=np.float64)
    s2 = np.exp(2.0 * u)
    sd2 = float(sigma_data) * float(sigma_data)
    c_out_sq = (s2 * sd2) / (s2 + sd2)
    if w_name == "min_snr_5":
        w_x0 = np.minimum(sd2 / s2, 5.0)
    elif w_name == "unif":
        w_x0 = np.ones_like(u, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported w_name '{w_name}'.")
    return c_out_sq * w_x0


@lru_cache(maxsize=256)
def _cached_wf_normalizer(
    w_name: str,
    q_name: str,
    probs_tuple: tuple[float, ...],
    sigma_min: float,
    sigma_max: float,
    sigma_data: float,
    num_bins: int,
) -> float:
    """Compute E_{q}[c_out^2 * w_x0_raw] via piecewise 32-pt Gauss-Legendre quadrature."""
    if w_name == "edm":
        return 1.0

    u_edges = np.linspace(math.log(sigma_min), math.log(sigma_max), num_bins + 1, dtype=np.float64)
    u_kink = math.log(float(sigma_data) / math.sqrt(5.0))
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(32)

    total = 0.0
    for b in range(num_bins):
        a, c = float(u_edges[b]), float(u_edges[b + 1])
        sub_intervals = [(a, u_kink), (u_kink, c)] if (w_name == "min_snr_5" and a < u_kink < c) else [(a, c)]
        bin_avg = 0.0
        for lo, hi in sub_intervals:
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            u_pts = mid + half * gl_nodes
            vals = _raw_wf_numpy(u_pts, w_name, sigma_data)
            bin_avg += half * float(np.dot(gl_weights, vals)) / (c - a)
        total += float(probs_tuple[b]) * bin_avg
    return float(total)


def compute_wf_normalizer(
    w_type: str,
    q_type: str,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    sigma_data: float = 1.0,
    num_bins: int = NUM_NOISE_BINS,
    q_probs: Sequence[float] | torch.Tensor | None = None,
) -> float:
    """Return exact quadrature normalization constant Z = E_q[c_out^2 * w_x0_raw]."""
    w_name = _canonical_w(w_type)
    q_name = _canonical_q(q_type)
    probs = q_bin_probs(q_name, num_bins=num_bins, q_probs=q_probs)
    probs_tuple = tuple(round(float(x), 15) for x in probs.tolist())
    return _cached_wf_normalizer(
        w_name,
        q_name,
        probs_tuple,
        float(sigma_min),
        float(sigma_max),
        float(sigma_data),
        int(num_bins),
    )


def weight_f(
    w_type: str,
    q_type: str,
    sigma: torch.Tensor,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    sigma_data: float = 1.0,
    qw_target_q: str | None = None,
    num_bins: int = NUM_NOISE_BINS,
    q_probs: Sequence[float] | torch.Tensor | None = None,
    qw_target_probs: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute F-space loss weight w_F(sigma) strictly normalized to E_q[w_F] == 1.

    Note: Normalization is ALWAYS computed over the full sampling distribution (never per
    minibatch or per single bin), ensuring un-renormalized bin gradients in Exp 2 probes.
    When `qw_target_q` is provided, computes w'_F(sigma) = (q_target(sigma)/q_type(sigma)) *
    w_F^{(target)}(sigma), preserving exact pointwise product q * w_F == q_target * w_F^{(target)}
    and E_{q_type}[w'_F] == 1.
    """
    w_name = _canonical_w(w_type)
    s_t = _to_float_tensor(sigma)
    out_dtype = torch.float64 if (isinstance(sigma, torch.Tensor) and sigma.dtype == torch.float64) else torch.float32

    base_q = qw_target_q if qw_target_q is not None else q_type
    base_probs = qw_target_probs if qw_target_q is not None else q_probs
    z = compute_wf_normalizer(
        w_type=w_name,
        q_type=base_q,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        sigma_data=sigma_data,
        num_bins=num_bins,
        q_probs=base_probs,
    )

    s64 = s_t.to(torch.float64).clamp_min(1e-12)
    co_sq = c_out(s64, sigma_data=sigma_data).square()
    wx0_raw = weight_x0(w_name, s64, sigma_data=sigma_data)
    wf = (co_sq * wx0_raw) / z

    if qw_target_q is not None:
        ratio = q_density_ratio(
            q_num=qw_target_q,
            q_den=q_type,
            sigma=s64,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            num_bins=num_bins,
            q_num_probs=qw_target_probs,
            q_den_probs=q_probs,
        ).to(torch.float64)
        wf = wf * ratio

    return wf.to(dtype=out_dtype)


def weight_x0_normalized(
    w_type: str,
    q_type: str,
    sigma: torch.Tensor,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    sigma_data: float = 1.0,
    qw_target_q: str | None = None,
    num_bins: int = NUM_NOISE_BINS,
    q_probs: Sequence[float] | torch.Tensor | None = None,
    qw_target_probs: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Return normalized x0-space weight w_x0(sigma) = w_F(sigma) / c_out^2(sigma) so E_q[c_out^2 w_x0] == 1."""
    wf = weight_f(
        w_type=w_type,
        q_type=q_type,
        sigma=sigma,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        sigma_data=sigma_data,
        qw_target_q=qw_target_q,
        num_bins=num_bins,
        q_probs=q_probs,
        qw_target_probs=qw_target_probs,
    )
    s = _to_float_tensor(sigma).to(wf.dtype).clamp_min(1e-12)
    co_sq = c_out(s, sigma_data=sigma_data).square()
    return wf / co_sq


def bin_expected_wf(
    w_type: str,
    q_type: str,
    sigma_min: float = SYNTHETIC_SIGMA_MIN,
    sigma_max: float = SYNTHETIC_SIGMA_MAX,
    sigma_data: float = 1.0,
    qw_target_q: str | None = None,
    num_bins: int = NUM_NOISE_BINS,
    q_probs: Sequence[float] | torch.Tensor | None = None,
    qw_target_probs: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact conditional expectation E[w_F(sigma) | sigma in bin b] for all bins."""
    w_name = _canonical_w(w_type)
    q_name = _canonical_q(q_type)
    base_q = qw_target_q if qw_target_q is not None else q_name
    base_probs = qw_target_probs if qw_target_q is not None else q_probs
    z = compute_wf_normalizer(
        w_type=w_name,
        q_type=base_q,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        sigma_data=sigma_data,
        num_bins=num_bins,
        q_probs=base_probs,
    )

    u_edges = np.linspace(math.log(sigma_min), math.log(sigma_max), num_bins + 1, dtype=np.float64)
    u_kink = math.log(float(sigma_data) / math.sqrt(5.0))
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(32)

    p_den = q_bin_probs(q_name, num_bins=num_bins, q_probs=q_probs).numpy()
    p_num = (
        q_bin_probs(_canonical_q(qw_target_q), num_bins=num_bins, q_probs=qw_target_probs).numpy()
        if qw_target_q is not None
        else p_den
    )

    out = np.zeros(num_bins, dtype=np.float64)
    for b in range(num_bins):
        a, c = float(u_edges[b]), float(u_edges[b + 1])
        sub_intervals = [(a, u_kink), (u_kink, c)] if (w_name == "min_snr_5" and a < u_kink < c) else [(a, c)]
        bin_avg = 0.0
        for lo, hi in sub_intervals:
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            u_pts = mid + half * gl_nodes
            vals = _raw_wf_numpy(u_pts, w_name, sigma_data) / z
            bin_avg += half * float(np.dot(gl_weights, vals)) / (c - a)
        out[b] = bin_avg * (p_num[b] / p_den[b])
    return torch.from_numpy(out)


def weighted_loss(
    pred_x0: torch.Tensor | None,
    x0: torch.Tensor,
    sigma: torch.Tensor,
    w_f: torch.Tensor,
    mode: str = "f",
    pred_f: torch.Tensor | None = None,
    eps: torch.Tensor | None = None,
    x_sigma: torch.Tensor | None = None,
    sigma_data: float = 1.0,
    w_x0: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute unified 1/(2d) diffusion denoising loss in 'f' or 'x0' space.

    Args:
        pred_x0: Predicted denoised sample D_theta(x_sigma, sigma), used in mode='x0'.
        x0: Clean target samples of shape (B, ...).
        sigma: Noise levels of shape (B,) or broadcastable.
        w_f: F-space weights of shape (B,), normalized via E_q[w_F] == 1.
        mode: 'f' (recommended FP32 cancellation-free F-space) or 'x0' (x0-space MSE).
        pred_f: Predicted network residual F_theta, required when mode='f'.
        eps: Standard normal noise used for x_sigma = x0 + sigma*eps (used in mode='f').
        x_sigma: Optional fallback noisy input if eps is None in mode='f'.
        sigma_data: Data standard deviation (default: 1.0).
        w_x0: Optional explicit x0-space weight override when mode='x0' (defaults to w_f / c_out^2).
        reduction: 'mean', 'sum', or 'none'.
    """
    m_key = mode.strip().lower()
    if m_key == "f":
        if pred_f is None:
            raise ValueError("pred_f must be provided when mode='f'.")
        if eps is not None:
            f_targ = f_target(x0, eps, sigma, sigma_data=sigma_data)
        elif x_sigma is not None:
            s_t = _to_float_tensor(sigma, ref=x0)
            work_dtype = torch.promote_types(
                torch.float32,
                torch.promote_types(x0.dtype, torch.promote_types(x_sigma.dtype, s_t.dtype)),
            )
            cs = c_skip(s_t.to(work_dtype), sigma_data=sigma_data)
            co = c_out(s_t.to(work_dtype), sigma_data=sigma_data)
            if cs.ndim == 1:
                shape = (-1,) + (1,) * (x0.ndim - 1)
                cs = cs.view(shape)
                co = co.view(shape)
            f_targ = (x0.to(work_dtype) - cs * x_sigma.to(work_dtype)) / co
        else:
            raise ValueError("Either eps or x_sigma must be provided when mode='f'.")

        work_dtype = torch.promote_types(torch.float32, torch.promote_types(pred_f.dtype, f_targ.dtype))
        sq = (pred_f.to(work_dtype) - f_targ.to(work_dtype)).square()
        per_sample = 0.5 * sq.flatten(1).mean(dim=1)
        loss_vec = per_sample * w_f.to(device=per_sample.device, dtype=work_dtype).reshape(-1)
    elif m_key == "x0":
        if pred_x0 is None:
            raise ValueError("pred_x0 must be provided when mode='x0'.")
        work_dtype = torch.promote_types(torch.float32, torch.promote_types(pred_x0.dtype, x0.dtype))
        sq = (pred_x0.to(work_dtype) - x0.to(work_dtype)).square()
        per_sample = 0.5 * sq.flatten(1).mean(dim=1)
        if w_x0 is None:
            s_t = _to_float_tensor(sigma, ref=pred_x0).to(dtype=work_dtype, device=pred_x0.device)
            co_sq = c_out(s_t, sigma_data=sigma_data).square().reshape(-1)
            wx0_eff = w_f.to(device=per_sample.device, dtype=work_dtype).reshape(-1) / co_sq
        else:
            wx0_eff = w_x0.to(device=per_sample.device, dtype=work_dtype).reshape(-1)
        loss_vec = per_sample * wx0_eff
    else:
        raise ValueError(f"Unknown mode '{mode}'. Expected 'f' or 'x0'.")

    if reduction == "mean":
        return loss_vec.mean()
    if reduction == "sum":
        return loss_vec.sum()
    if reduction == "none":
        return loss_vec
    raise ValueError(f"Unknown reduction '{reduction}'. Expected 'mean', 'sum', or 'none'.")
