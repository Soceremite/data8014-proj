"""Linear and fixed-feature EDM-residual denoisers (M1, M2a, M2b) and L^2(q) RBF basis."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.noise import edm_coeffs as _noise_edm_coeffs, q_bin_probs


def _resolve_bin_probs(
    n_basis: int,
    q_type: str = "log_uniform",
    bin_probs: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """Resolve 10-bin noise sampling probabilities via src.utils.noise.q_bin_probs."""
    if bin_probs is not None:
        return q_bin_probs("custom", num_bins=n_basis, q_probs=bin_probs)
    return q_bin_probs(q_type, num_bins=n_basis)


def _edm_coeffs(
    sigma: Union[torch.Tensor, float],
    sigma_data: float,
    x_ndim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute device/dtype-aligned EDM coefficients via src.utils.noise.edm_coeffs."""
    s_flat = torch.as_tensor(sigma, device=device, dtype=dtype).reshape(-1).clamp_min(1e-12)
    c_in, c_skip, c_out, c_noise = _noise_edm_coeffs(s_flat, sigma_data=sigma_data, ndim=x_ndim)
    return (
        c_in.to(device=device, dtype=dtype),
        c_skip.to(device=device, dtype=dtype),
        c_out.to(device=device, dtype=dtype),
        c_noise.to(device=device, dtype=dtype),
        s_flat,
    )


class NoiseRBFBasis(nn.Module):
    """10 log-spaced Gaussian RBFs normalized to unit L^2(q)-norm per basis function.

    Supports exact invertible fixed-span transforms `transform_basis(matrix_A)` that
    re-normalize transformed basis rows to E_q[e_m(sigma)^2] == 1 while preserving
    the exact linear span and global optimum of M1LinearDenoiser.
    """

    def __init__(
        self,
        sigma_min: float = 1e-2,
        sigma_max: float = 80.0,
        n_basis: int = 10,
        width_scale: float = 1.0,
        q_type: str = "log_uniform",
        bin_probs: Optional[Sequence[float]] = None,
        transform_mat: Optional[torch.Tensor] = None,
        quad_pts_per_bin: int = 200,
    ) -> None:
        super().__init__()
        if sigma_min <= 0.0 or sigma_max <= sigma_min:
            raise ValueError(f"Invalid noise range [{sigma_min}, {sigma_max}].")
        if n_basis < 2:
            raise ValueError("n_basis must be >= 2.")

        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.n_basis = int(n_basis)
        self.width_scale = float(width_scale)
        self.q_type = q_type
        self.quad_pts_per_bin = int(quad_pts_per_bin)

        u_min = math.log10(self.sigma_min)
        u_max = math.log10(self.sigma_max)
        centers = torch.linspace(u_min, u_max, self.n_basis, dtype=torch.float64)
        rbf_width = self.width_scale * (u_max - u_min) / max(self.n_basis - 1, 1)

        probs = _resolve_bin_probs(self.n_basis, q_type=q_type, bin_probs=bin_probs)
        self.bin_probs_tuple: Tuple[float, ...] = tuple(float(p) for p in probs.tolist())
        self.rbf_width = float(rbf_width)

        self.register_buffer("centers", centers.to(torch.float32))
        self.register_buffer("bin_probs", probs.to(torch.float32))

        if transform_mat is None:
            init_mat = self._compute_unit_l2_diag(centers, probs)
            self.register_buffer("transform_mat", init_mat.to(torch.float32))
            self.last_effective_matrix: Optional[torch.Tensor] = None
        else:
            t_mat = torch.as_tensor(transform_mat, dtype=torch.float32)
            if t_mat.shape != (self.n_basis, self.n_basis):
                raise ValueError(f"Expected transform_mat shape {(self.n_basis, self.n_basis)}, got {tuple(t_mat.shape)}.")
            self.register_buffer("transform_mat", t_mat)
            self.last_effective_matrix = None

    def _quadrature_grid(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct deterministic FP64 midpoint quadrature grid over the log10(sigma) bins."""
        u_min = math.log10(self.sigma_min)
        u_max = math.log10(self.sigma_max)
        n_bins = len(self.bin_probs_tuple)
        pts_per_bin = self.quad_pts_per_bin
        edges = torch.linspace(u_min, u_max, n_bins + 1, device=device, dtype=torch.float64)
        u_list = []
        w_list = []
        for b in range(n_bins):
            du = (edges[b + 1] - edges[b]) / pts_per_bin
            u_b = edges[b] + (torch.arange(pts_per_bin, device=device, dtype=torch.float64) + 0.5) * du
            w_b = torch.full((pts_per_bin,), self.bin_probs_tuple[b] / pts_per_bin, device=device, dtype=torch.float64)
            u_list.append(u_b)
            w_list.append(w_b)
        return torch.cat(u_list), torch.cat(w_list)

    def _raw_rbf_from_u(self, u: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        diff = (u.unsqueeze(-1) - centers.unsqueeze(0)) / self.rbf_width
        return torch.exp(-0.5 * diff.square())

    def _compute_unit_l2_diag(self, centers_fp64: torch.Tensor, probs_fp64: torch.Tensor) -> torch.Tensor:
        u_q, w_q = self._quadrature_grid(centers_fp64.device)
        psi = self._raw_rbf_from_u(u_q, centers_fp64)
        norms = torch.sqrt((w_q.unsqueeze(-1) * psi.square()).sum(dim=0).clamp_min(1e-18))
        return torch.diag(1.0 / norms)

    @torch.no_grad()
    def l2_norms(self) -> torch.Tensor:
        """Return exact quadrature L^2(q) norms sqrt(E_q[e_m(sigma)^2]) for all basis functions."""
        dev = self.centers.device
        u_q, w_q = self._quadrature_grid(dev)
        psi = self._raw_rbf_from_u(u_q, self.centers.to(torch.float64))
        e_q = psi @ self.transform_mat.to(torch.float64).T
        return torch.sqrt((w_q.unsqueeze(-1) * e_q.square()).sum(dim=0))

    def transform_basis(self, matrix_A: Union[torch.Tensor, Sequence[Sequence[float]]]) -> "NoiseRBFBasis":
        """Apply an invertible linear mixing A and renormalize each new basis function to unit L^2(q) norm.

        Preserves span{e_1, ..., e_M} and M1 global optimum while modifying the Gram spectrum H_D.
        """
        dev = self.centers.device
        a64 = torch.as_tensor(matrix_A, device=dev, dtype=torch.float64)
        if a64.shape != (self.n_basis, self.n_basis):
            raise ValueError(f"Expected matrix_A of shape {(self.n_basis, self.n_basis)}, got {tuple(a64.shape)}.")
        sign, logdet = torch.linalg.slogdet(a64)
        if sign == 0 or not torch.isfinite(logdet) or float(logdet.item()) < -30.0:
            raise ValueError("matrix_A must be well-conditioned and invertible.")

        t_curr64 = self.transform_mat.to(torch.float64)
        raw_t64 = a64 @ t_curr64
        u_q, w_q = self._quadrature_grid(dev)
        psi_q = self._raw_rbf_from_u(u_q, self.centers.to(torch.float64))
        e_tilde = psi_q @ raw_t64.T
        norms = torch.sqrt((w_q.unsqueeze(-1) * e_tilde.square()).sum(dim=0).clamp_min(1e-18))
        d_norm = torch.diag(1.0 / norms)
        new_t64 = d_norm @ raw_t64

        new_basis = NoiseRBFBasis(
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            n_basis=self.n_basis,
            width_scale=self.width_scale,
            q_type=self.q_type,
            bin_probs=self.bin_probs_tuple,
            transform_mat=new_t64.to(self.transform_mat.dtype),
            quad_pts_per_bin=self.quad_pts_per_bin,
        ).to(device=dev, dtype=self.transform_mat.dtype)
        new_basis.last_effective_matrix = (d_norm @ a64).detach().clone()
        return new_basis

    def forward(self, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        dev = self.centers.device
        work_dtype = sigma.dtype if torch.is_tensor(sigma) and sigma.is_floating_point() else self.centers.dtype
        s = torch.as_tensor(sigma, device=dev, dtype=work_dtype).reshape(-1).clamp_min(1e-12)
        u = torch.log10(s)
        psi = self._raw_rbf_from_u(u, self.centers.to(dtype=work_dtype))
        return psi @ self.transform_mat.to(dtype=work_dtype).T


class _BaseLinearReadoutDenoiser(nn.Module):
    """Shared EDM-residual linear readout mixin for M1, M2a, and M2b."""

    sigma_data: float
    beta: nn.Parameter

    def extract_features(self, x_sigma: torch.Tensor, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        raise NotImplementedError

    def forward_F(self, x_sigma: torch.Tensor, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        phi = self.extract_features(x_sigma, sigma)
        return phi @ self.beta

    def forward(
        self,
        x_sigma: torch.Tensor,
        sigma: Union[torch.Tensor, float],
        return_f: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        _, c_skip, c_out, _, _ = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        f_out = self.forward_F(x_sigma, sigma)
        d_out = c_skip * x_sigma + c_out * f_out
        if return_f:
            return d_out, f_out
        return d_out


class M1LinearDenoiser(_BaseLinearReadoutDenoiser):
    """EDM-residual tensor-product linear denoiser: F_beta = (e(sigma) otimes [x_tilde; 1]) @ beta."""

    def __init__(
        self,
        dim: int = 64,
        sigma_data: float = 1.0,
        sigma_min: float = 1e-2,
        sigma_max: float = 80.0,
        n_basis: int = 10,
        width_scale: float = 1.0,
        q_type: str = "log_uniform",
        bin_probs: Optional[Sequence[float]] = None,
        basis: Optional[NoiseRBFBasis] = None,
        init_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.sigma_data = float(sigma_data)
        self.basis = (
            basis
            if basis is not None
            else NoiseRBFBasis(
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                n_basis=n_basis,
                width_scale=width_scale,
                q_type=q_type,
                bin_probs=bin_probs,
            )
        )
        self.feature_dim = self.basis.n_basis * (self.dim + 1)
        weight = torch.zeros(self.feature_dim, self.dim, dtype=torch.float32)
        if init_std > 0.0:
            weight = weight + torch.randn_like(weight) * float(init_std)
        self.beta = nn.Parameter(weight)

    def extract_features(self, x_sigma: torch.Tensor, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        c_in, _, _, _, s_flat = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        x_tilde = c_in * x_sigma
        ones = torch.ones_like(x_tilde[..., :1])
        x_aug = torch.cat([x_tilde, ones], dim=-1)  # (B, dim + 1)
        e = self.basis(s_flat).to(dtype=x_sigma.dtype)  # (B, n_basis)
        return torch.einsum("bm,bk->bmk", e, x_aug).reshape(x_sigma.shape[0], self.feature_dim)

    def with_basis(self, new_basis: NoiseRBFBasis, init_std: float = 0.0) -> "M1LinearDenoiser":
        """Create a sibling M1LinearDenoiser sharing geometry/dimensions with a transformed NoiseRBFBasis."""
        return M1LinearDenoiser(
            dim=self.dim,
            sigma_data=self.sigma_data,
            basis=new_basis,
            init_std=init_std,
        ).to(device=self.beta.device, dtype=self.beta.dtype)


class M2aFixedHermiteDenoiser(_BaseLinearReadoutDenoiser):
    """M2a Fixed-Hermite EDM-residual denoiser (P = 810 features at dim=64, rank=8, n_basis=10).

    Features: (64 linear x_tilde + 16 univariate h2, h3 on top r=8 train-PCA modes + 1 bias) otimes e(sigma),
    where each PCA projection is standardized per-mode by sqrt(lambda_j + sigma^2) before h2, h3.
    """

    def __init__(
        self,
        dim: int = 64,
        rank: int = 8,
        pca_components: Optional[torch.Tensor] = None,
        pca_eigenvalues: Optional[torch.Tensor] = None,
        pca_mean: Optional[torch.Tensor] = None,
        sigma_data: float = 1.0,
        sigma_min: float = 1e-2,
        sigma_max: float = 80.0,
        n_basis: int = 10,
        width_scale: float = 1.0,
        q_type: str = "log_uniform",
        bin_probs: Optional[Sequence[float]] = None,
        basis: Optional[NoiseRBFBasis] = None,
        init_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.sigma_data = float(sigma_data)
        if self.rank <= 0 or self.rank > self.dim:
            raise ValueError(f"rank must be in [1, {self.dim}], got {self.rank}.")

        self.basis = (
            basis
            if basis is not None
            else NoiseRBFBasis(
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                n_basis=n_basis,
                width_scale=width_scale,
                q_type=q_type,
                bin_probs=bin_probs,
            )
        )

        if pca_components is None:
            comp = torch.eye(self.dim, self.rank, dtype=torch.float32)
        else:
            comp = torch.as_tensor(pca_components, dtype=torch.float32)
            if comp.shape != (self.dim, self.rank):
                raise ValueError(f"Expected pca_components shape {(self.dim, self.rank)}, got {tuple(comp.shape)}.")

        if pca_eigenvalues is None:
            evals = torch.ones(self.rank, dtype=torch.float32)
        else:
            evals = torch.as_tensor(pca_eigenvalues, dtype=torch.float32).reshape(-1)
            if evals.shape != (self.rank,):
                raise ValueError(f"Expected pca_eigenvalues shape {(self.rank,)}, got {tuple(evals.shape)}.")

        if pca_mean is None:
            mean = torch.zeros(self.dim, dtype=torch.float32)
        else:
            mean = torch.as_tensor(pca_mean, dtype=torch.float32).reshape(-1)
            if mean.shape != (self.dim,):
                raise ValueError(f"Expected pca_mean shape {(self.dim,)}, got {tuple(mean.shape)}.")

        self.register_buffer("pca_components", comp)
        self.register_buffer("pca_eigenvalues", evals.clamp_min(1e-12))
        self.register_buffer("pca_mean", mean)

        self.spatial_dim = self.dim + 2 * self.rank + 1
        self.feature_dim = self.basis.n_basis * self.spatial_dim  # 10 * 81 = 810 at dim=64, rank=8
        weight = torch.zeros(self.feature_dim, self.dim, dtype=torch.float32)
        if init_std > 0.0:
            weight = weight + torch.randn_like(weight) * float(init_std)
        self.beta = nn.Parameter(weight)

    @staticmethod
    @torch.no_grad()
    def fit_pca(x_train: torch.Tensor, rank: int = 8) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute top-r empirical covariance eigenbasis strictly from training samples."""
        x64 = x_train.detach().to(torch.float64)
        mean = x64.mean(dim=0)
        xc = x64 - mean.unsqueeze(0)
        cov = (xc.T @ xc) / max(xc.shape[0] - 1, 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        idx = torch.argsort(eigvals, descending=True)[:rank]
        top_vals = eigvals[idx].clamp_min(1e-12).to(torch.float32)
        top_vecs = eigvecs[:, idx].to(torch.float32)
        return top_vecs, top_vals, mean.to(torch.float32)

    def extract_features(self, x_sigma: torch.Tensor, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        c_in, _, _, _, s_flat = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        x_tilde = c_in * x_sigma
        x_centered = x_sigma - self.pca_mean.to(dtype=x_sigma.dtype).unsqueeze(0)
        proj = x_centered @ self.pca_components.to(dtype=x_sigma.dtype)  # (B, r)
        denom = torch.sqrt(
            self.pca_eigenvalues.to(dtype=x_sigma.dtype).unsqueeze(0) + s_flat.square().unsqueeze(-1)
        )
        z = proj / denom
        h2 = (z.square() - 1.0) / math.sqrt(2.0)
        h3 = (z * z * z - 3.0 * z) / math.sqrt(6.0)
        ones = torch.ones_like(x_tilde[..., :1])
        spatial = torch.cat([x_tilde, h2, h3, ones], dim=-1)  # (B, 81)
        e = self.basis(s_flat).to(dtype=x_sigma.dtype)  # (B, 10)
        return torch.einsum("bm,bk->bmk", e, spatial).reshape(x_sigma.shape[0], self.feature_dim)


class _SinusoidalNoiseEmbed(nn.Module):
    """Sinusoidal log-sigma embedding matching M3/M4 conditioning."""

    def __init__(self, embed_dim: int, out_dim: int) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be even, got {embed_dim}.")
        half = embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1)
        )
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, c_noise: torch.Tensor) -> torch.Tensor:
        args = c_noise.unsqueeze(-1) * self.freqs.to(dtype=c_noise.dtype).unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class _FrozenResBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return x + self.fc(F.silu(self.norm(x) + t_emb))


class M2bFrozenMLPDenoiser(_BaseLinearReadoutDenoiser):
    """Frozen random 3-layer EDM-MLP trunk (W=256) + trainable EDM-residual readout beta (256, 64)."""

    def __init__(
        self,
        dim: int = 64,
        width: int = 256,
        n_hidden_layers: int = 3,
        time_dim: int = 64,
        sigma_data: float = 1.0,
        seed: int = 42,
        init_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.width = int(width)
        self.n_hidden_layers = int(n_hidden_layers)
        self.sigma_data = float(sigma_data)
        self.feature_dim = self.width

        self.in_proj = nn.Linear(self.dim, self.width)
        self.time_emb = _SinusoidalNoiseEmbed(time_dim, self.width)
        self.blocks = nn.ModuleList([_FrozenResBlock(self.width) for _ in range(self.n_hidden_layers)])
        self.out_norm = nn.LayerNorm(self.width)

        # Deterministic isolated initialization for the frozen random feature trunk
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for mod in (self.in_proj, self.time_emb, self.blocks, self.out_norm):
            for p_name, p in mod.named_parameters():
                if p.ndim >= 2:
                    nn.init.kaiming_normal_(p, nonlinearity="relu", generator=gen)
                elif p_name.endswith("weight"):
                    nn.init.ones_(p)
                else:
                    nn.init.zeros_(p)
                p.requires_grad_(False)

        weight = torch.zeros(self.width, self.dim, dtype=torch.float32)
        if init_std > 0.0:
            weight = weight + torch.randn_like(weight) * float(init_std)
        self.beta = nn.Parameter(weight)

    def extract_features(self, x_sigma: torch.Tensor, sigma: Union[torch.Tensor, float]) -> torch.Tensor:
        c_in, _, _, c_noise, _ = _edm_coeffs(
            sigma, self.sigma_data, x_sigma.ndim, x_sigma.device, x_sigma.dtype
        )
        t_emb = self.time_emb(c_noise)
        h = self.in_proj(c_in * x_sigma)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return F.silu(self.out_norm(h))
