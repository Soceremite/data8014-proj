"""Experiment 1 mode acquisition, nonlinear residual, kurtosis, and threshold metrics.

Conforms to Rev. 3 docs/EXPERIMENTAL_SPEC.md (§4.2, §5.2):
- Mode excess risk E_v and R_* using exact 1/(2d) scaling and w_eval = 1 / c_out^2.
- Discrete bin-center analytical linear projection for nonlinear residual.
- Standardized excess kurtosis RMSE across eigen-coordinates.
- 3-consecutive-checkpoint acquisition time extraction.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, Mapping, Sequence

import numpy as np
import torch


def _fp32_eval_ctx(device: torch.device):
    """Disable autocast on CUDA so probe/eval metrics always run in FP32."""
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", enabled=False)
    return nullcontext()


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def _as_column_basis(v: torch.Tensor, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalize a mode vector/matrix into shape (dim, r_k)."""
    vt = v.to(device=device, dtype=dtype)
    if vt.ndim == 1:
        if vt.shape[0] != dim:
            raise ValueError(f"Expected 1D mode vector of length {dim}, got {tuple(vt.shape)}")
        return vt.unsqueeze(1)
    if vt.ndim != 2:
        raise ValueError(f"Expected 1D or 2D mode basis, got shape {tuple(vt.shape)}")
    if vt.shape[0] == dim:
        return vt
    if vt.shape[1] == dim:
        return vt.t().contiguous()
    raise ValueError(f"Mode matrix shape {tuple(vt.shape)} is incompatible with dim={dim}")


def _default_w_eval(sigma: torch.Tensor, sigma_data: float = 1.0) -> torch.Tensor:
    """Default F-space-uniform evaluation weight w_eval(sigma) = 1 / c_out(sigma)^2."""
    s2 = sigma.to(dtype=torch.float32) ** 2
    sd2 = float(sigma_data) ** 2
    return (s2 + sd2) / (s2 * sd2)


def _assign_bins(sigma_1d: torch.Tensor, sigma_edges: Sequence[float] | torch.Tensor | None) -> torch.Tensor:
    """Map 1D sigma tensor to integer bin indices in {0, ..., 9}."""
    s = sigma_1d.to(dtype=torch.float64)
    if sigma_edges is not None:
        edges = torch.as_tensor(sigma_edges, device=s.device, dtype=torch.float64).reshape(-1)
        if edges.numel() != 11:
            raise ValueError(f"Expected 11 bin edges for 10 bins, got {edges.numel()}")
        idx = torch.bucketize(s, edges[1:-1], right=False)
        return idx.clamp(0, 9)

    log_s = torch.log10(s.clamp_min(1e-12))
    lo = float(log_s.min().item())
    hi = float(log_s.max().item())
    if hi <= lo + 1e-12:
        return torch.zeros_like(s, dtype=torch.long)
    edges = torch.linspace(lo, hi, 11, device=s.device, dtype=torch.float64)
    idx = torch.bucketize(log_s, edges[1:-1], right=False)
    return idx.clamp(0, 9)


def evaluate_mode_risks(
    model: torch.nn.Module,
    x0: torch.Tensor,
    sigma: torch.Tensor,
    eps: torch.Tensor,
    m_star: torch.Tensor | Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    modes_V: Mapping[str, torch.Tensor],
    w_eval_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    sigma_edges: Sequence[float] | torch.Tensor | None = None,
    sigma_data: float = 1.0,
    micro_batch_size: int | None = None,
) -> dict[str, object]:
    """Compute per-mode squared excess risk E_v, per-bin E_vb, and F-weighted R_*.

    Args:
        model: Denoiser returning D_theta(x_sigma, sigma).
        x0: Clean data batch of shape (N, d) or (N, ...).
        sigma: Noise levels of shape (N,) or (N, 1).
        eps: Standard Gaussian noise matching x0 shape.
        m_star: Exact posterior mean tensor (N, ...), callable m_star(x_sigma, sigma),
            or None (uses x0 as observable target for CIFAR-10).
        modes_V: Mapping from mode-group name to basis tensor of shape (d, r_k) or (d,).
        w_eval_fn: Optional callable w_eval_fn(sigma) -> (N,). Defaults to 1 / c_out^2.
        sigma_edges: Optional 11 log-spaced bin edges for 10 noise bins.
        sigma_data: Data standard deviation (default 1.0).

    Returns:
        Dictionary containing:
            - E_v: dict[str, float] overall per-direction mode risk
            - E_vb: dict[str, list[float]] 10-bin mode risks
            - R_star: float exact 1/(2d) * E[w_eval * ||D_theta - target||_2^2]
            - R_star_low: float (bins 0-2)
            - R_star_mid: float (bins 3-6)
            - R_star_high: float (bins 7-9)
            - R_star_per_bin: list[float] length-10 per-bin R_*
    """
    raw_model = _unwrap_model(model)
    was_training = raw_model.training
    raw_model.eval()

    device = x0.device
    try:
        with torch.no_grad(), _fp32_eval_ctx(device):
            x0_f = x0.to(dtype=torch.float32)
            eps_f = eps.to(device=device, dtype=torch.float32)
            sigma_1d = sigma.to(device=device, dtype=torch.float32).reshape(-1)
            sigma_view = sigma_1d.view(-1, *([1] * (x0_f.ndim - 1)))
            x_sigma = x0_f + sigma_view * eps_f

            micro_bs = micro_batch_size or len(x_sigma)
            predictions = []
            for x_part, sigma_part in zip(x_sigma.split(micro_bs), sigma_1d.split(micro_bs), strict=True):
                pred = raw_model(x_part, sigma_part)
                predictions.append(pred[0] if isinstance(pred, tuple) else pred)
            pred_f = torch.cat(predictions).float()

            if m_star is None:
                target_f = x0_f
            elif callable(m_star):
                target_f = m_star(x_sigma, sigma_1d).to(device=device, dtype=torch.float32)
            else:
                target_f = m_star.to(device=device, dtype=torch.float32)

            err = (pred_f - target_f).reshape(x0_f.shape[0], -1)
            dim = err.shape[1]

            if w_eval_fn is None:
                w_eval = _default_w_eval(sigma_1d, sigma_data=sigma_data)
            else:
                w_eval = w_eval_fn(sigma_1d).to(device=device, dtype=torch.float32).reshape(-1)

            sq_err_sample = (err ** 2).sum(dim=1) / (2.0 * float(dim))
            weighted_sample = w_eval * sq_err_sample
            r_star = float(weighted_sample.mean().item())

            bin_idx = _assign_bins(sigma_1d, sigma_edges)
            r_star_per_bin: list[float] = []
            for b in range(10):
                mask = bin_idx == b
                if bool(mask.any().item()):
                    r_star_per_bin.append(float(weighted_sample[mask].mean().item()))
                else:
                    r_star_per_bin.append(float("nan"))

            def _band_mean(lo_b: int, hi_b: int) -> float:
                mask = (bin_idx >= lo_b) & (bin_idx <= hi_b)
                if bool(mask.any().item()):
                    return float(weighted_sample[mask].mean().item())
                return float("nan")

            r_low = _band_mean(0, 2)
            r_mid = _band_mean(3, 6)
            r_high = _band_mean(7, 9)

            e_v: dict[str, float] = {}
            e_vb: dict[str, list[float]] = {}
            for name, v_mat in modes_V.items():
                v_col = _as_column_basis(v_mat, dim=dim, device=device, dtype=torch.float32)
                proj = err @ v_col
                per_sample_mode = (proj ** 2).mean(dim=1)
                e_v[name] = float(per_sample_mode.mean().item())
                per_bin_vals: list[float] = []
                for b in range(10):
                    mask = bin_idx == b
                    if bool(mask.any().item()):
                        per_bin_vals.append(float(per_sample_mode[mask].mean().item()))
                    else:
                        per_bin_vals.append(float("nan"))
                e_vb[name] = per_bin_vals
    finally:
        if was_training:
            raw_model.train()

    return {
        "E_v": e_v,
        "E_vb": e_vb,
        "R_star": r_star,
        "R_star_low": r_low,
        "R_star_mid": r_mid,
        "R_star_high": r_high,
        "R_star_per_bin": r_star_per_bin,
    }


def evaluate_nonlinear_residual(
    model: torch.nn.Module,
    x0: torch.Tensor,
    bin_centers: Sequence[float] | torch.Tensor,
    Sigma: torch.Tensor,
    m_star_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    eps_seed: int = 0,
) -> dict[str, object]:
    """Compute exact discrete bin-center linear-projection nonlinear residual.

    At each discrete bin center bar_sigma_b:
    - Optimal analytical linear denoiser: m*_lin(x) = Sigma (Sigma + s^2 I)^{-1} x.
    - Model's L^2-orthogonal affine projection using exact Cov(x_s) = Sigma + s^2 I:
      A_theta = E[(D_theta - E[D_theta]) (x_s - E[x_s])^T] (Sigma + s^2 I)^{-1},
      D_nl = D_theta - (E[D_theta] + (x_s - E[x_s]) A_theta^T).
    - If m_star_fn is provided, also reports linear and nonlinear excess risks
      E_lin = E[||D_lin - m*_lin||^2]/d and E_nl = E[||D_nl - (m* - m*_lin)||^2]/d.
    """
    raw_model = _unwrap_model(model)
    was_training = raw_model.training
    raw_model.eval()

    device = x0.device
    x0_f = x0.to(dtype=torch.float32)
    n_samples, dim = x0_f.shape[0], x0_f.shape[1]
    sigma_mat = Sigma.to(device=device, dtype=torch.float64)
    eye_d = torch.eye(dim, device=device, dtype=torch.float64)
    centers = [float(s) for s in torch.as_tensor(bin_centers).reshape(-1).tolist()]

    nl_component_energy: list[float] = []
    dist_to_opt_linear: list[float] = []
    linear_excess_risk: list[float] = []
    nl_excess_risk: list[float] = []

    try:
        with torch.no_grad(), _fp32_eval_ctx(device):
            for b, s_val in enumerate(centers):
                gen = torch.Generator(device=device)
                gen.manual_seed(int(eps_seed) + b * 1009)
                eps_b = torch.randn(x0_f.shape, generator=gen, device=device, dtype=torch.float32)
                sigma_vec = torch.full((n_samples,), s_val, device=device, dtype=torch.float32)
                x_s = x0_f + s_val * eps_b

                pred = raw_model(x_s, sigma_vec)
                if isinstance(pred, tuple):
                    pred = pred[0]
                d_pred = pred.to(dtype=torch.float64)
                x_s64 = x_s.to(dtype=torch.float64)

                cov_x = sigma_mat + (s_val ** 2) * eye_d
                # Optimal linear map A_opt = Sigma @ cov_x^{-1} (symmetric cov_x)
                a_opt_t = torch.linalg.solve(cov_x, sigma_mat)  # (d, d) = cov_x^{-1} Sigma = A_opt^T
                m_lin = x_s64 @ a_opt_t

                x_c = x_s64 - x_s64.mean(dim=0, keepdim=True)
                d_mean = d_pred.mean(dim=0, keepdim=True)
                d_c = d_pred - d_mean
                # Sample OLS affine projection onto x_s so purely linear models (e.g. M1) yield
                # exact D_nl == 0 and Pythagorean decomposition ||D_theta - m*_lin||^2 == ||D_lin - m*_lin||^2 + ||D_nl||^2.
                sample_cov_x = (x_c.t() @ x_c) / float(n_samples)
                cross_cov = (x_c.t() @ d_c) / float(n_samples)  # Cov_emp(x_s, D_theta)
                reg = 1e-10 * (torch.trace(sample_cov_x) / float(dim)).clamp_min(1e-12) * eye_d
                a_theta_t = torch.linalg.solve(sample_cov_x + reg, cross_cov)
                d_lin = d_mean + x_c @ a_theta_t
                d_nl = d_pred - d_lin

                nl_component_energy.append(float(((d_nl ** 2).sum(dim=1) / float(dim)).mean().item()))
                dist_to_opt_linear.append(float((((d_pred - m_lin) ** 2).sum(dim=1) / float(dim)).mean().item()))

                if m_star_fn is not None:
                    m_star_b = m_star_fn(x_s, sigma_vec).to(device=device, dtype=torch.float64)
                    m_nl = m_star_b - m_lin
                    linear_excess_risk.append(float((((d_lin - m_lin) ** 2).sum(dim=1) / float(dim)).mean().item()))
                    nl_excess_risk.append(float((((d_nl - m_nl) ** 2).sum(dim=1) / float(dim)).mean().item()))
    finally:
        if was_training:
            raw_model.train()

    out: dict[str, object] = {
        "bin_centers": centers,
        "nl_component_energy": nl_component_energy,
        "nl_component_energy_mean": float(np.mean(nl_component_energy)) if nl_component_energy else float("nan"),
        "dist_to_opt_linear": dist_to_opt_linear,
        "dist_to_opt_linear_mean": float(np.mean(dist_to_opt_linear)) if dist_to_opt_linear else float("nan"),
    }
    if m_star_fn is not None:
        out["linear_excess_risk"] = linear_excess_risk
        out["linear_excess_risk_mean"] = float(np.mean(linear_excess_risk))
        out["nl_excess_risk"] = nl_excess_risk
        out["nl_excess_risk_mean"] = float(np.mean(nl_excess_risk))
    return out


def evaluate_kurtosis_rmse(
    samples: torch.Tensor | np.ndarray,
    target_kurtosis: float | Sequence[float] | torch.Tensor | np.ndarray,
    eigenbasis_U: torch.Tensor | np.ndarray | None = None,
    return_per_mode: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Compute standardized excess kurtosis RMSE across eigen-coordinates.

    Standardized excess kurtosis per eigen-coordinate Z_j = (samples @ U)_j:
        kappa4_std(Z_j) = E[(Z_j - mean)^4] / (E[(Z_j - mean)^2])^2 - 3.
    """
    x = torch.as_tensor(samples, dtype=torch.float64)
    if x.ndim != 2:
        x = x.reshape(x.shape[0], -1)
    dim = x.shape[1]

    if eigenbasis_U is not None:
        u = torch.as_tensor(eigenbasis_U, device=x.device, dtype=torch.float64)
        if u.shape != (dim, dim):
            raise ValueError(f"Expected eigenbasis_U shape ({dim}, {dim}), got {tuple(u.shape)}")
        z = x @ u
    else:
        z = x

    z_c = z - z.mean(dim=0, keepdim=True)
    m2 = (z_c ** 2).mean(dim=0).clamp_min(1e-12)
    m4 = (z_c ** 4).mean(dim=0)
    kurt_std = (m4 / (m2 ** 2)) - 3.0

    target = torch.as_tensor(target_kurtosis, device=x.device, dtype=torch.float64)
    if target.ndim == 0:
        target = target.expand_as(kurt_std)
    elif target.shape != kurt_std.shape:
        raise ValueError(f"target_kurtosis shape {tuple(target.shape)} != ({dim},)")

    rmse = float(torch.sqrt(((kurt_std - target) ** 2).mean()).item())
    if return_per_mode:
        return rmse, kurt_std.detach().cpu().numpy()
    return rmse


def _extract_single_curve(
    values: Sequence[float] | np.ndarray | torch.Tensor,
    thresholds: Sequence[float],
    consecutive: int,
    steps: Sequence[int | float] | None,
    relative: bool,
) -> dict[float, int | float | None]:
    arr = np.asarray(
        values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values,
        dtype=np.float64,
    ).reshape(-1)
    n = arr.shape[0]
    if steps is not None and len(steps) != n:
        raise ValueError(f"len(steps)={len(steps)} does not match curve length {n}")

    if n == 0:
        return {float(rho): None for rho in thresholds}

    if relative:
        denom = max(float(arr[0]), 1e-12)
        norm_arr = arr / denom
    else:
        norm_arr = arr

    k = int(consecutive)
    if k < 1:
        raise ValueError(f"consecutive must be >= 1, got {consecutive}")

    res: dict[float, int | float | None] = {}
    for rho in thresholds:
        rho_f = float(rho)
        onset: int | float | None = None
        if n >= k:
            below = np.isfinite(norm_arr) & (norm_arr <= rho_f)
            for t in range(0, n - k + 1):
                if bool(np.all(below[t : t + k])):
                    onset = steps[t] if steps is not None else int(t)
                    break
        res[rho_f] = onset
    return res


def extract_acquisition_times(
    curves: Mapping[str, Sequence[float] | np.ndarray | torch.Tensor] | Sequence[float] | np.ndarray | torch.Tensor,
    thresholds: Sequence[float] = (0.5, 0.2),
    consecutive: int = 3,
    steps: Sequence[int | float] | None = None,
    relative: bool = True,
) -> dict[str, dict[float, int | float | None]] | dict[float, int | float | None]:
    """Extract acquisition onset times meeting threshold <= rho for `consecutive` checkpoints.

    Returns the onset checkpoint (start of the first window of length `consecutive`
    where the normalized curve stays <= rho), or None if unreached.
    """
    if isinstance(curves, Mapping):
        return {
            name: _extract_single_curve(vals, thresholds=thresholds, consecutive=consecutive, steps=steps, relative=relative)
            for name, vals in curves.items()
        }
    return _extract_single_curve(curves, thresholds=thresholds, consecutive=consecutive, steps=steps, relative=relative)
