"""Exact quadratic ODE and GD trajectory solvers aligned with the 1/(2d) loss convention."""

from __future__ import annotations

from typing import Any, Sequence

import torch


def compute_moments(
    phi: torch.Tensor,
    targets: torch.Tensor,
    w_f: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact quadratic moments (H, b) in FP64 for the 1/(2d) gradient-flow ODE.

    For F_beta = phi @ beta and L(beta) = (1 / (2d)) E[w_F ||phi @ beta - targets||_2^2],
    the gradient is grad_beta L = H @ beta - b and gradient flow satisfies:
        dot(beta) = -H @ beta + b,
    where H = (1/d) E[w_F * phi^T phi] in R^{P x P} and b = (1/d) E[w_F * phi^T targets] in R^{P x d}.
    """
    if phi.ndim != 2 or targets.ndim != 2:
        raise ValueError(f"Expected 2D phi and targets; got {tuple(phi.shape)} and {tuple(targets.shape)}.")
    if phi.shape[0] != targets.shape[0]:
        raise ValueError(f"Batch mismatch: phi has {phi.shape[0]}, targets has {targets.shape[0]}.")
    n_samples, d = targets.shape
    w = w_f.to(device=phi.device, dtype=torch.float64).reshape(-1)
    if w.numel() != n_samples:
        raise ValueError(f"Expected {n_samples} weights, got {w.numel()}.")

    phi64 = phi.to(dtype=torch.float64)
    targ64 = targets.to(dtype=torch.float64)
    weighted_phi = phi64 * w.unsqueeze(1)
    denom = float(n_samples * d)
    h_mat = (weighted_phi.T @ phi64) / denom
    h_mat = 0.5 * (h_mat + h_mat.T)
    b_mat = (weighted_phi.T @ targ64) / denom
    return h_mat, b_mat


def _phi1(z: torch.Tensor) -> torch.Tensor:
    """Compute (exp(z) - 1) / z accurately near z = 0."""
    small = z.abs() <= 1e-7
    z_safe = torch.where(small, torch.ones_like(z), z)
    exact = torch.expm1(z_safe) / z_safe
    taylor = 1.0 + 0.5 * z + (z * z) / 6.0
    return torch.where(small, taylor, exact)


def solve_ode_trajectory(
    H_D: torch.Tensor,
    b_D: torch.Tensor,
    beta0: torch.Tensor,
    taus: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Analytically solve dot(beta) = -H_D beta + b_D via FP64 eigendecomposition.

    Handles zero and near-zero eigenvalues cleanly without matrix inversion or step-size error.
    Returns tensor of shape (T, P, d) in torch.float64.
    """
    h64 = 0.5 * (H_D.to(torch.float64) + H_D.to(torch.float64).T)
    b64 = b_D.to(device=h64.device, dtype=torch.float64)
    beta64 = beta0.to(device=h64.device, dtype=torch.float64)
    tau_t = torch.as_tensor(taus, device=h64.device, dtype=torch.float64).reshape(-1)

    evals, evecs = torch.linalg.eigh(h64)
    evals = evals.clamp_min(0.0)

    beta0_tilde = evecs.T @ beta64  # (P, d)
    b_tilde = evecs.T @ b64  # (P, d)

    # For each tau: beta_tilde(tau) = exp(-lam * tau) * beta0_tilde + tau * phi1(-lam * tau) * b_tilde
    z = -tau_t.unsqueeze(1) * evals.unsqueeze(0)  # (T, P)
    decay = torch.exp(z).unsqueeze(-1)  # (T, P, 1)
    drive = (tau_t.unsqueeze(1) * _phi1(z)).unsqueeze(-1)  # (T, P, 1)

    beta_tilde_traj = decay * beta0_tilde.unsqueeze(0) + drive * b_tilde.unsqueeze(0)  # (T, P, d)
    return torch.einsum("ij,tjd->tid", evecs, beta_tilde_traj)


def solve_gd_trajectory(
    H_D: torch.Tensor,
    b_D: torch.Tensor,
    beta0: torch.Tensor,
    lr: float,
    steps: int,
    record_steps: Sequence[int] | None = None,
    stride: int = 1,
) -> torch.Tensor:
    """Simulate exact deterministic full-batch GD beta_{k+1} = beta_k - lr * (H_D beta_k - b_D).

    Returns trajectory of shape (K_recorded, P, d) in torch.float64.
    """
    h64 = 0.5 * (H_D.to(torch.float64) + H_D.to(torch.float64).T)
    b64 = b_D.to(device=h64.device, dtype=torch.float64)
    beta = beta0.to(device=h64.device, dtype=torch.float64).clone()
    eta = float(lr)
    n_steps = int(steps)

    if record_steps is not None:
        rec_set = sorted(set(int(s) for s in record_steps))
        if any(s < 0 or s > n_steps for s in rec_set):
            raise ValueError(f"record_steps must lie within [0, {n_steps}].")
        rec_lookup = set(rec_set)
    else:
        if stride < 1:
            raise ValueError(f"stride must be >= 1; got {stride}.")
        rec_lookup = set(range(0, n_steps + 1, int(stride)))

    history: list[torch.Tensor] = []
    if 0 in rec_lookup:
        history.append(beta.clone())

    for k in range(1, n_steps + 1):
        beta = beta - eta * (h64 @ beta - b64)
        if k in rec_lookup:
            history.append(beta.clone())

    return torch.stack(history, dim=0)


def evaluate_trajectory_risk(
    beta_traj: torch.Tensor,
    phi_eval: torch.Tensor,
    m_star_eval: torch.Tensor,
    x_sigma_eval: torch.Tensor,
    sigma_eval: torch.Tensor,
    c_skip_eval: torch.Tensor,
    c_out_eval: torch.Tensor,
    w_eval: torch.Tensor,
    modes_V: dict[str, torch.Tensor],
    bin_idx: torch.Tensor | None = None,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate exact trajectory-matched R_*(tau) and mode excess risks E_v(tau).

    Uses the identical squared-error functional as empirical evaluation:
      - R_*(tau) = (1 / (2d)) E[w_eval * ||D_{beta(tau)}(x_sigma, sigma) - m*(x_sigma, sigma)||_2^2]
      - E_v(tau) = (1 / k_g) E[||V_g^T (D_{beta(tau)}(x_sigma, sigma) - m*(x_sigma, sigma))||_2^2]
    """
    squeeze_t = beta_traj.ndim == 2
    traj = beta_traj.unsqueeze(0) if squeeze_t else beta_traj
    traj64 = traj.to(dtype=torch.float64)
    device = traj64.device
    n_t = traj64.shape[0]

    phi64 = phi_eval.to(device=device, dtype=torch.float64)
    m64 = m_star_eval.to(device=device, dtype=torch.float64)
    x64 = x_sigma_eval.to(device=device, dtype=torch.float64)
    _ = sigma_eval
    cs_col = c_skip_eval.to(device=device, dtype=torch.float64).reshape(-1, 1)
    co_col = c_out_eval.to(device=device, dtype=torch.float64).reshape(-1, 1)
    w_1d = w_eval.to(device=device, dtype=torch.float64).reshape(-1)

    modes64: dict[str, torch.Tensor] = {}
    for name, mat in modes_V.items():
        v = mat.to(device=device, dtype=torch.float64)
        if v.ndim == 1:
            v = v.unsqueeze(-1)
        modes64[name] = v

    r_star = torch.empty(n_t, device=device, dtype=torch.float64)
    e_v = {name: torch.empty(n_t, device=device, dtype=torch.float64) for name in modes64}
    e_vb = (
        {name: torch.full((n_t, num_bins), float("nan"), device=device, dtype=torch.float64) for name in modes64}
        if bin_idx is not None
        else None
    )
    r_bins = (
        torch.full((n_t, num_bins), float("nan"), device=device, dtype=torch.float64)
        if bin_idx is not None
        else None
    )
    bin_idx_dev = bin_idx.to(device=device).reshape(-1) if bin_idx is not None else None

    for t in range(n_t):
        f_pred = phi64 @ traj64[t]
        d_pred = cs_col * x64 + co_col * f_pred
        err = d_pred - m64
        per_sample_r = 0.5 * err.square().mean(dim=1) * w_1d
        r_star[t] = per_sample_r.mean()

        if bin_idx_dev is not None and r_bins is not None:
            for b in range(num_bins):
                mask = bin_idx_dev == b
                if mask.any():
                    r_bins[t, b] = per_sample_r[mask].mean()

        for name, v_g in modes64.items():
            proj_sq = (err @ v_g).square().mean(dim=1)
            e_v[name][t] = proj_sq.mean()
            if bin_idx_dev is not None and e_vb is not None:
                for b in range(num_bins):
                    mask = bin_idx_dev == b
                    if mask.any():
                        e_vb[name][t, b] = proj_sq[mask].mean()

    if squeeze_t:
        out: dict[str, Any] = {
            "R_star": r_star.squeeze(0),
            "E_v": {k: v.squeeze(0) for k, v in e_v.items()},
        }
        if e_vb is not None and r_bins is not None:
            out["E_vb"] = {k: v.squeeze(0) for k, v in e_vb.items()}
            out["R_star_bins"] = r_bins.squeeze(0)
        return out

    out = {"R_star": r_star, "E_v": e_v}
    if e_vb is not None and r_bins is not None:
        out["E_vb"] = e_vb
        out["R_star_bins"] = r_bins
    return out


def dR_star_dtau(
    beta: torch.Tensor,
    H_D: torch.Tensor,
    b_D: torch.Tensor,
    H_star: torch.Tensor,
    b_star: torch.Tensor,
) -> torch.Tensor:
    """Exact time derivative dR_*/dtau = -tr((H_* beta - b_*)^T (H_D beta - b_D)) in FP64."""
    hd = H_D.to(dtype=torch.float64)
    bd = b_D.to(device=hd.device, dtype=torch.float64)
    hs = H_star.to(device=hd.device, dtype=torch.float64)
    bs = b_star.to(device=hd.device, dtype=torch.float64)
    b_t = beta.to(device=hd.device, dtype=torch.float64)

    if b_t.ndim == 2:
        grad_r = hs @ b_t - bs
        grad_l = hd @ b_t - bd
        return -(grad_r * grad_l).sum()
    if b_t.ndim == 3:
        grad_r = torch.einsum("pq,tqd->tpd", hs, b_t) - bs.unsqueeze(0)
        grad_l = torch.einsum("pq,tqd->tpd", hd, b_t) - bd.unsqueeze(0)
        return -(grad_r * grad_l).sum(dim=(-2, -1))
    raise ValueError(f"Expected 2D or 3D beta tensor; got shape {tuple(b_t.shape)}.")
