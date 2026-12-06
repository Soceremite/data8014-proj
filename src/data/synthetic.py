"""64D synthetic distributions with exact closed-form posteriors and zero-leakage splits."""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from typing import Any

import torch

from src.utils.seed import derive_seed, make_torch_generator


def _make_orthogonal_basis(dim: int, seed: int) -> torch.Tensor:
    """Construct a deterministic Haar-orthogonal (dim, dim) matrix in FP64."""
    gen = make_torch_generator(seed, "cpu")
    mat = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    diag_sign = torch.sign(torch.diag(r))
    diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
    return q * diag_sign.unsqueeze(0)


def _power_law_eigvals(dim: int, alpha: float, target_trace: float | None = None) -> torch.Tensor:
    """Power-law eigenvalues lambda_k proportional to k^(-alpha), scaled to target_trace."""
    k = torch.arange(1, dim + 1, dtype=torch.float64)
    raw = torch.pow(k, -float(alpha))
    tr = float(dim) if target_trace is None else float(target_trace)
    return raw * (tr / raw.sum())


def _normalize_sigma_col(sigma: torch.Tensor | float, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return sigma shaped (n, 1) on the target device and dtype."""
    if isinstance(sigma, torch.Tensor):
        s = sigma.to(device=device, dtype=dtype)
    else:
        s = torch.tensor(float(sigma), device=device, dtype=dtype)
    if s.ndim == 0:
        return s.view(1, 1).expand(n, 1)
    if s.ndim == 1:
        if s.numel() == 1:
            return s.view(1, 1).expand(n, 1)
        if s.numel() != n:
            raise ValueError(f"Expected {n} sigma values, got {s.numel()}.")
        return s.view(n, 1)
    if s.ndim == 2 and s.shape == (n, 1):
        return s
    if s.ndim == 2 and s.shape == (1, 1):
        return s.expand(n, 1)
    raise ValueError(f"Incompatible sigma shape {tuple(s.shape)} for batch size {n}.")


class SyntheticDistribution(ABC):
    """Base class for 64D synthetic distributions normalized to tr(Sigma)/d = 1."""

    name: str
    dim: int
    U: torch.Tensor
    eigvals: torch.Tensor
    Sigma: torch.Tensor

    def __init__(self, name: str, dim: int, U: torch.Tensor, eigvals: torch.Tensor, Sigma: torch.Tensor):
        self.name = name
        self.dim = int(dim)
        self.U = U.to(dtype=torch.float64, device="cpu")
        self.eigvals = eigvals.to(dtype=torch.float64, device="cpu")
        self.Sigma = Sigma.to(dtype=torch.float64, device="cpu")

    @abstractmethod
    def sample(
        self,
        n: int,
        generator: torch.Generator | int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Draw `n` i.i.d. clean samples x0 of shape (n, dim)."""

    @abstractmethod
    def posterior_mean(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        """Exact closed-form posterior mean E[X0 | X_sigma = x_sigma]."""

    @abstractmethod
    def log_prob_sigma(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        """Exact marginal log-density log p_sigma(x_sigma) in FP64 for Tweedie verification."""

    def grouped_modes(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        """Return grouped orthonormal probe matrices V_g of shape (dim, k_g)."""
        u = self.U.to(device=device, dtype=dtype)
        modes: dict[str, torch.Tensor] = {
            "band_1_4": u[:, 0:4],
            "band_5_16": u[:, 4:16],
            "band_17_32": u[:, 16:32],
            "band_33_64": u[:, 32:self.dim],
            "mode_1": u[:, 0:1],
            "mode_8": u[:, 7:8],
            "mode_32": u[:, 31:32],
            "mode_64": u[:, self.dim - 1 : self.dim],
        }
        return modes

    def target_kurtosis(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Exact per-eigenmode excess kurtosis kappa_4 / kappa_2^2 along columns of self.U."""
        return torch.zeros(self.dim, device=device, dtype=dtype)


class _AnisotropicGaussianBase(SyntheticDistribution):
    """Shared Gaussian sampler, exact posterior, and FP64 log-density for Sigma = U diag(lam) U^T."""

    def sample(
        self,
        n: int,
        generator: torch.Generator | int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if isinstance(generator, int):
            gen = make_torch_generator(generator, "cpu")
        else:
            gen = generator
        gen_dev = gen.device if gen is not None else device
        z = torch.randn(int(n), self.dim, generator=gen, device=gen_dev, dtype=torch.float64)
        z = z.to(device=device, dtype=torch.float64)
        sqrt_lam = torch.sqrt(self.eigvals).to(device=device, dtype=torch.float64)
        u = self.U.to(device=device, dtype=torch.float64)
        x0 = (z * sqrt_lam.unsqueeze(0)) @ u.T
        return x0.to(dtype=dtype)

    def posterior_mean(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        squeeze_out = x_sigma.ndim == 1
        x_in = x_sigma.unsqueeze(0) if squeeze_out else x_sigma
        work_dtype = torch.float64 if x_in.dtype == torch.float64 else torch.float32
        x_w = x_in.to(dtype=work_dtype)
        s_col = _normalize_sigma_col(sigma, x_w.shape[0], x_w.device, work_dtype)
        lam = self.eigvals.to(device=x_w.device, dtype=work_dtype).unsqueeze(0)
        u = self.U.to(device=x_w.device, dtype=work_dtype)
        y = x_w @ u
        shrink = lam / (lam + s_col.square())
        m = (y * shrink) @ u.T
        m = m.to(dtype=x_sigma.dtype)
        return m.squeeze(0) if squeeze_out else m

    def log_prob_sigma(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        squeeze_out = x_sigma.ndim == 1
        x_in = x_sigma.unsqueeze(0) if squeeze_out else x_sigma
        x64 = x_in.to(dtype=torch.float64)
        s_col = _normalize_sigma_col(sigma, x64.shape[0], x64.device, torch.float64)
        lam = self.eigvals.to(device=x64.device, dtype=torch.float64).unsqueeze(0)
        u = self.U.to(device=x64.device, dtype=torch.float64)
        var = lam + s_col.square()
        y = x64 @ u
        lp = -0.5 * (math.log(2.0 * math.pi) + torch.log(var) + y.square() / var).sum(dim=-1)
        return lp.squeeze(0) if squeeze_out else lp


class GaussSpecDistribution(_AnisotropicGaussianBase):
    """Anisotropic power-law Gaussian with lambda_k proportional to k^(-alpha)."""

    def __init__(self, dim: int = 64, alpha: float = 1.5, dist_seed: int = 0):
        self.alpha = float(alpha)
        self.dist_seed = int(dist_seed)
        eigvals = _power_law_eigvals(dim, alpha=self.alpha)
        u = _make_orthogonal_basis(dim, self.dist_seed)
        sigma_mat = (u * eigvals.unsqueeze(0)) @ u.T
        sigma_mat = 0.5 * (sigma_mat + sigma_mat.T)
        super().__init__(name="Gauss-Spec", dim=dim, U=u, eigvals=eigvals, Sigma=sigma_mat)


class GaussLowRankDistribution(_AnisotropicGaussianBase):
    """Low-rank subspace Gaussian (95% isotropic signal in rank r, 5% isotropic orthogonal floor)."""

    def __init__(self, dim: int = 64, rank: int = 8, signal_frac: float = 0.95, dist_seed: int = 0):
        if not (1 <= int(rank) < int(dim)):
            raise ValueError(f"rank must satisfy 1 <= rank < dim; got rank={rank}, dim={dim}.")
        self.rank = int(rank)
        self.signal_frac = float(signal_frac)
        self.dist_seed = int(dist_seed)

        eigvals = torch.empty(dim, dtype=torch.float64)
        eigvals[: self.rank] = self.signal_frac * float(dim) / float(self.rank)
        eigvals[self.rank :] = (1.0 - self.signal_frac) * float(dim) / float(dim - self.rank)
        u = _make_orthogonal_basis(dim, self.dist_seed)
        sigma_mat = (u * eigvals.unsqueeze(0)) @ u.T
        sigma_mat = 0.5 * (sigma_mat + sigma_mat.T)
        super().__init__(name="Gauss-LowRank", dim=dim, U=u, eigvals=eigvals, Sigma=sigma_mat)

    def grouped_modes(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        """Rotationally invariant signal vs. orthogonal floor subspaces."""
        u = self.U.to(device=device, dtype=dtype)
        return {
            "signal": u[:, : self.rank],
            "orthogonal": u[:, self.rank :],
            "signal_mode_1": u[:, 0:1],
            "orth_mode_1": u[:, self.rank : self.rank + 1],
        }


class NonGauss4thPairDistribution(SyntheticDistribution):
    """Covariance-matched bimodal 4th-cumulant pair sharing exact (U, eigvals) with Gauss-Spec."""

    def __init__(self, dim: int = 64, alpha: float = 1.5, mu0: float = 0.9, dist_seed: int = 0):
        if not (0.0 < float(mu0) < 1.0):
            raise ValueError(f"mu0 must lie in (0, 1); got {mu0}.")
        self.alpha = float(alpha)
        self.mu0 = float(mu0)
        self.v0 = 1.0 - self.mu0 * self.mu0
        self.dist_seed = int(dist_seed)

        eigvals = _power_law_eigvals(dim, alpha=self.alpha)
        u = _make_orthogonal_basis(dim, self.dist_seed)
        sigma_mat = (u * eigvals.unsqueeze(0)) @ u.T
        sigma_mat = 0.5 * (sigma_mat + sigma_mat.T)
        super().__init__(name="NonGauss-4thPair", dim=dim, U=u, eigvals=eigvals, Sigma=sigma_mat)

    def sample(
        self,
        n: int,
        generator: torch.Generator | int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if isinstance(generator, int):
            gen = make_torch_generator(generator, "cpu")
        else:
            gen = generator
        gen_dev = gen.device if gen is not None else device
        u_coin = torch.rand(int(n), self.dim, generator=gen, device=gen_dev, dtype=torch.float64)
        signs = torch.where(u_coin < 0.5, -1.0, 1.0)
        z = torch.randn(int(n), self.dim, generator=gen, device=gen_dev, dtype=torch.float64)
        z_prime = signs * self.mu0 + math.sqrt(self.v0) * z
        z_prime = z_prime.to(device=device, dtype=torch.float64)
        sqrt_lam = torch.sqrt(self.eigvals).to(device=device, dtype=torch.float64)
        u = self.U.to(device=device, dtype=torch.float64)
        x0 = (z_prime * sqrt_lam.unsqueeze(0)) @ u.T
        return x0.to(dtype=dtype)

    def posterior_mean(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        squeeze_out = x_sigma.ndim == 1
        x_in = x_sigma.unsqueeze(0) if squeeze_out else x_sigma
        work_dtype = torch.float64 if x_in.dtype == torch.float64 else torch.float32
        x_w = x_in.to(dtype=work_dtype)
        s_col = _normalize_sigma_col(sigma, x_w.shape[0], x_w.device, work_dtype)
        s2 = s_col.square()
        lam = self.eigvals.to(device=x_w.device, dtype=work_dtype).unsqueeze(0)
        sqrt_lam = torch.sqrt(lam)
        u = self.U.to(device=x_w.device, dtype=work_dtype)

        y = x_w @ u
        denom = lam * self.v0 + s2
        b = self.mu0 * sqrt_lam
        m_y = (lam * self.v0 * y + s2 * b * torch.tanh((b * y) / denom)) / denom
        m = m_y @ u.T
        m = m.to(dtype=x_sigma.dtype)
        return m.squeeze(0) if squeeze_out else m

    def log_prob_sigma(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        squeeze_out = x_sigma.ndim == 1
        x_in = x_sigma.unsqueeze(0) if squeeze_out else x_sigma
        x64 = x_in.to(dtype=torch.float64)
        s_col = _normalize_sigma_col(sigma, x64.shape[0], x64.device, torch.float64)
        s2 = s_col.square()
        lam = self.eigvals.to(device=x64.device, dtype=torch.float64).unsqueeze(0)
        sqrt_lam = torch.sqrt(lam)
        u = self.U.to(device=x64.device, dtype=torch.float64)

        y = x64 @ u
        denom = lam * self.v0 + s2
        b = self.mu0 * sqrt_lam
        lp_pos = -0.5 * ((y - b).square() / denom)
        lp_neg = -0.5 * ((y + b).square() / denom)
        coord_lp = -math.log(2.0) - 0.5 * torch.log(2.0 * math.pi * denom) + torch.logaddexp(lp_pos, lp_neg)
        lp = coord_lp.sum(dim=-1)
        return lp.squeeze(0) if squeeze_out else lp

    def target_kurtosis(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        k4 = -2.0 * (self.mu0 ** 4)
        return torch.full((self.dim,), k4, device=device, dtype=dtype)


class GMMCrossDistribution(SyntheticDistribution):
    """Cross-coordinate K=8 anisotropic Gaussian mixture with exact O(K d^2) posterior."""

    def __init__(
        self,
        dim: int = 64,
        num_components: int = 8,
        alpha: float = 1.0,
        between_frac: float = 0.5,
        dist_seed: int = 0,
    ):
        self.num_components = int(num_components)
        self.alpha = float(alpha)
        self.between_frac = float(between_frac)
        self.dist_seed = int(dist_seed)

        gen_means = make_torch_generator(derive_seed(self.dist_seed, "gmm_means"), "cpu")
        raw_means = torch.randn(self.num_components, dim, generator=gen_means, dtype=torch.float64)
        centered = raw_means - raw_means.mean(dim=0, keepdim=True)
        mean_norm2 = centered.square().sum(dim=1).mean()
        self.means = centered * math.sqrt((self.between_frac * float(dim)) / float(mean_norm2))

        q_list = []
        d_list = []
        within_trace = (1.0 - self.between_frac) * float(dim)
        for k in range(self.num_components):
            q_k = _make_orthogonal_basis(dim, derive_seed(self.dist_seed, "gmm_cov", k))
            d_k = _power_law_eigvals(dim, alpha=self.alpha, target_trace=within_trace)
            q_list.append(q_k)
            d_list.append(d_k)

        self.Q_comp = torch.stack(q_list, dim=0)  # (K, d, d)
        self.D_comp = torch.stack(d_list, dim=0)  # (K, d)
        self.weights = torch.full((self.num_components,), 1.0 / float(self.num_components), dtype=torch.float64)

        sigma_tot = torch.zeros(dim, dim, dtype=torch.float64)
        for k in range(self.num_components):
            cov_k = (self.Q_comp[k] * self.D_comp[k].unsqueeze(0)) @ self.Q_comp[k].T
            mu_k = self.means[k]
            sigma_tot = sigma_tot + self.weights[k] * (cov_k + torch.outer(mu_k, mu_k))
        sigma_tot = 0.5 * (sigma_tot + sigma_tot.T)

        evals, evecs = torch.linalg.eigh(sigma_tot)
        order = torch.argsort(evals, descending=True)
        eigvals = evals[order].clamp_min(1e-12)
        u = evecs[:, order]

        super().__init__(name="GMM-Cross", dim=dim, U=u, eigvals=eigvals, Sigma=sigma_tot)

        # Build mutually orthogonal grouped subspaces: between-cluster vs within-PCA top/tail
        u_bet, s_bet, _ = torch.linalg.svd(self.means.T, full_matrices=False)
        keep = s_bet > 1e-10
        v_between = u_bet[:, keep]
        eye = torch.eye(dim, dtype=torch.float64)
        p_orth = eye - v_between @ v_between.T
        sigma_within = 0.5 * (p_orth @ sigma_tot @ p_orth + (p_orth @ sigma_tot @ p_orth).T)
        w_evals, w_vecs = torch.linalg.eigh(sigma_within)
        w_order = torch.argsort(w_evals, descending=True)
        n_rem = dim - v_between.shape[1]
        v_within = w_vecs[:, w_order[:n_rem]]
        # Re-orthogonalize against v_between to guard roundoff
        q_full, _ = torch.linalg.qr(torch.cat([v_between, v_within], dim=1))
        self._v_between = q_full[:, : v_between.shape[1]]
        n_top = min(16, n_rem)
        self._v_within_top = q_full[:, v_between.shape[1] : v_between.shape[1] + n_top]
        self._v_within_tail = q_full[:, v_between.shape[1] + n_top :]

    def sample(
        self,
        n: int,
        generator: torch.Generator | int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if isinstance(generator, int):
            gen = make_torch_generator(generator, "cpu")
        else:
            gen = generator
        gen_dev = gen.device if gen is not None else device
        n_int = int(n)
        u_comp = torch.rand(n_int, generator=gen, device=gen_dev, dtype=torch.float64)
        comp = torch.floor(u_comp * float(self.num_components)).long().clamp(0, self.num_components - 1)
        z = torch.randn(n_int, self.dim, generator=gen, device=gen_dev, dtype=torch.float64)

        comp_cpu = comp.to("cpu")
        z_cpu = z.to("cpu")
        x0 = torch.empty(n_int, self.dim, dtype=torch.float64)
        for k in range(self.num_components):
            mask = comp_cpu == k
            if mask.any():
                sqrt_d = torch.sqrt(self.D_comp[k])
                x0[mask] = self.means[k].unsqueeze(0) + (z_cpu[mask] * sqrt_d.unsqueeze(0)) @ self.Q_comp[k].T
        return x0.to(device=device, dtype=dtype)

    def _chunk_eval(
        self,
        x_w: torch.Tensor,
        s_col: torch.Tensor,
        need_mean: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = x_w.dtype
        device = x_w.device
        means = self.means.to(device=device, dtype=dtype)
        q_comp = self.Q_comp.to(device=device, dtype=dtype)
        d_comp = self.D_comp.to(device=device, dtype=dtype)
        log_pi = torch.log(self.weights.to(device=device, dtype=dtype)).unsqueeze(0)

        diff = x_w.unsqueeze(1) - means.unsqueeze(0)  # (B, K, d)
        proj = torch.einsum("bkd,kdj->bkj", diff, q_comp)  # (B, K, d)
        var = d_comp.unsqueeze(0) + s_col.square().unsqueeze(1)  # (B, K, d)
        log_det = torch.log(var).sum(dim=-1)  # (B, K)
        quad = (proj.square() / var).sum(dim=-1)  # (B, K)
        log_joint = log_pi - 0.5 * (self.dim * math.log(2.0 * math.pi) + log_det + quad)
        log_p = torch.logsumexp(log_joint, dim=1)  # (B,)

        if not need_mean:
            return log_p, None

        gamma = torch.softmax(log_joint, dim=1)  # (B, K)
        shrink = d_comp.unsqueeze(0) / var
        cond_proj = proj * shrink
        cond_means = means.unsqueeze(0) + torch.einsum("bkj,kdj->bkd", cond_proj, q_comp)
        m_star = (gamma.unsqueeze(-1) * cond_means).sum(dim=1)
        return log_p, m_star

    def posterior_mean(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        squeeze_out = x_sigma.ndim == 1
        x_in = x_sigma.unsqueeze(0) if squeeze_out else x_sigma
        work_dtype = torch.float64 if x_in.dtype == torch.float64 else torch.float32
        x_w = x_in.to(dtype=work_dtype)
        s_col = _normalize_sigma_col(sigma, x_w.shape[0], x_w.device, work_dtype)

        chunk_size = 4096
        if x_w.shape[0] <= chunk_size:
            _, m_star = self._chunk_eval(x_w, s_col, need_mean=True)
        else:
            parts = []
            for start in range(0, x_w.shape[0], chunk_size):
                _, m_part = self._chunk_eval(x_w[start : start + chunk_size], s_col[start : start + chunk_size], True)
                parts.append(m_part)
            m_star = torch.cat(parts, dim=0)

        assert m_star is not None
        out = m_star.to(dtype=x_sigma.dtype)
        return out.squeeze(0) if squeeze_out else out

    def log_prob_sigma(self, x_sigma: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        squeeze_out = x_sigma.ndim == 1
        x_in = x_sigma.unsqueeze(0) if squeeze_out else x_sigma
        x64 = x_in.to(dtype=torch.float64)
        s_col = _normalize_sigma_col(sigma, x64.shape[0], x64.device, torch.float64)

        chunk_size = 4096
        if x64.shape[0] <= chunk_size:
            lp, _ = self._chunk_eval(x64, s_col, need_mean=False)
        else:
            parts = []
            for start in range(0, x64.shape[0], chunk_size):
                lp_part, _ = self._chunk_eval(x64[start : start + chunk_size], s_col[start : start + chunk_size], False)
                parts.append(lp_part)
            lp = torch.cat(parts, dim=0)
        return lp.squeeze(0) if squeeze_out else lp

    def grouped_modes(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        return {
            "between_cluster": self._v_between.to(device=device, dtype=dtype),
            "within_pca_top": self._v_within_top.to(device=device, dtype=dtype),
            "within_pca_tail": self._v_within_tail.to(device=device, dtype=dtype),
            "pca_top1": self.U[:, 0:1].to(device=device, dtype=dtype),
        }

    def target_kurtosis(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Exact analytical per-eigenmode excess kurtosis along columns of self.U."""
        m_proj = self.means @ self.U  # (K, d)
        u_in_q = torch.einsum("dj,kdc->kjc", self.U, self.Q_comp)  # (K, d_mode, d_comp)
        s2_proj = (u_in_q.square() * self.D_comp.unsqueeze(1)).sum(dim=-1)  # (K, d)
        w = self.weights.unsqueeze(1)
        m2 = (w * (m_proj.square() + s2_proj)).sum(dim=0)
        m4 = (w * (m_proj.pow(4) + 6.0 * m_proj.square() * s2_proj + 3.0 * s2_proj.square())).sum(dim=0)
        kurt = m4 / m2.square().clamp_min(1e-24) - 3.0
        return kurt.to(device=device, dtype=dtype)


def make_synthetic_distribution(name: str, **kwargs: Any) -> SyntheticDistribution:
    """Factory creating one of the 4 canonical 64D synthetic distributions."""
    key = name.strip().lower().replace("_", "-")
    if key in ("gauss-spec", "gaussspec"):
        return GaussSpecDistribution(**kwargs)
    if key in ("gauss-lowrank", "gausslowrank", "lowrank"):
        return GaussLowRankDistribution(**kwargs)
    if key in ("nongauss-4thpair", "nongauss4thpair", "4thpair", "nongauss"):
        return NonGauss4thPairDistribution(**kwargs)
    if key in ("gmm-cross", "gmmcross", "gmm"):
        return GMMCrossDistribution(**kwargs)
    raise ValueError(
        f"Unknown synthetic distribution '{name}'. Expected Gauss-Spec, Gauss-LowRank, NonGauss-4thPair, or GMM-Cross."
    )


def compute_split_checksums(splits: dict[str, torch.Tensor | None]) -> dict[str, str]:
    """Compute SHA-256 hex digests for tensor splits."""
    out: dict[str, str] = {}
    for key, val in splits.items():
        if val is None:
            out[key] = "none"
        else:
            arr = val.detach().cpu().contiguous().numpy()
            out[key] = hashlib.sha256(arr.tobytes()).hexdigest()
    return out


def build_synthetic_splits(
    dist: SyntheticDistribution | str,
    n_train: int | float | None,
    seed: int,
    n_val_probe: int = 2000,
    n_val_target: int = 2000,
    n_val_cal: int = 20000,
    n_test: int = 10000,
    max_train_pool: int = 5000,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    **dist_kwargs: Any,
) -> dict[str, Any]:
    """Build strictly disjoint, seed-isolated synthetic data splits and SHA-256 checksums.

    Nested subsets (e.g., n_train in {256, 1024, 5000}) for the same (dist, seed) share
    a common nested training pool prefix while remaining completely disjoint across
    `val_probe`, `val_target`, `val_cal`, `test`, and across different seeds (Pilot 0 vs.
    Confirmation 101-105).
    """
    dist_obj = make_synthetic_distribution(dist, **dist_kwargs) if isinstance(dist, str) else dist

    if n_train is None or (isinstance(n_train, float) and math.isinf(n_train)):
        train_tensor: torch.Tensor | None = None
        n_train_meta: int | float = float("inf")
    else:
        n_tr = int(n_train)
        if n_tr < 0:
            raise ValueError(f"n_train must be >= 0 or inf; got {n_train}.")
        pool_n = max(n_tr, int(max_train_pool))
        gen_tr = make_torch_generator(derive_seed(seed, dist_obj.name, "split", "train"), "cpu")
        train_pool = dist_obj.sample(pool_n, generator=gen_tr, device=device, dtype=dtype)
        train_tensor = train_pool[:n_tr].clone()
        n_train_meta = n_tr

    split_sizes = {
        "val_probe": int(n_val_probe),
        "val_target": int(n_val_target),
        "val_cal": int(n_val_cal),
        "test": int(n_test),
    }
    tensors: dict[str, torch.Tensor | None] = {"train": train_tensor}
    for split_name, size in split_sizes.items():
        gen = make_torch_generator(derive_seed(seed, dist_obj.name, "split", split_name), "cpu")
        tensors[split_name] = dist_obj.sample(size, generator=gen, device=device, dtype=dtype)

    checksums = compute_split_checksums(tensors)
    return {
        "train": tensors["train"],
        "val_probe": tensors["val_probe"],
        "val_target": tensors["val_target"],
        "val_cal": tensors["val_cal"],
        "test": tensors["test"],
        "checksums": checksums,
        "meta": {
            "dist": dist_obj.name,
            "dim": dist_obj.dim,
            "seed": int(seed),
            "n_train": n_train_meta,
            "n_val_probe": int(n_val_probe),
            "n_val_target": int(n_val_target),
            "n_val_cal": int(n_val_cal),
            "n_test": int(n_test),
        },
    }


def partition_pool_indices(
    total_size: int = 50000,
    n_train: int = 5000,
    seed: int = 0,
    n_train_pool: int = 40000,
    n_val_probe: int = 2500,
    n_val_target: int = 2500,
    n_val_cal: int = 5000,
) -> dict[str, torch.Tensor]:
    """Deterministic zero-overlap index partition for CIFAR-10 (40k pool + 2.5k + 2.5k + 5k)."""
    required = int(n_train_pool) + int(n_val_probe) + int(n_val_target) + int(n_val_cal)
    if required > int(total_size):
        raise ValueError(f"Partition sum {required} exceeds total_size {total_size}.")
    if not (0 < int(n_train) <= int(n_train_pool)):
        raise ValueError(f"n_train={n_train} must lie in (0, n_train_pool={n_train_pool}].")

    gen = make_torch_generator(derive_seed(seed, "cifar10_pool_partition"), "cpu")
    perm = torch.randperm(int(total_size), generator=gen)

    p0 = int(n_train_pool)
    p1 = p0 + int(n_val_probe)
    p2 = p1 + int(n_val_target)
    p3 = p2 + int(n_val_cal)

    train_pool = perm[:p0]
    return {
        "train": train_pool[: int(n_train)],
        "train_pool": train_pool,
        "val_probe": perm[p0:p1],
        "val_target": perm[p1:p2],
        "val_cal": perm[p2:p3],
    }
