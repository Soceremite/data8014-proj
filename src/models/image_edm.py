"""CIFAR-10 EDM backbones used by both training and the GPU benchmark."""

import math

import torch
from torch import nn
from torch.nn import functional as F

class SinusoidalNoiseEmbed(nn.Module):
    def __init__(self, e_dim: int, o_dim: int):
        super().__init__()
        half = e_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(e_dim, o_dim),
            nn.SiLU(),
            nn.Linear(o_dim, o_dim),
        )

    def forward(self, c_noise):
        args = c_noise.float().unsqueeze(-1) * self.freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))

class EDMPrecondWrapper(nn.Module):
    def __init__(self, inner: nn.Module, sigma_data: float):
        super().__init__()
        self.net = inner
        self.sigma_data = float(sigma_data)

    def _coeffs(self, sigma, ndim: int):
        s = sigma.float().clamp_min(1e-8)
        sd = self.sigma_data
        sd2 = sd * sd
        s2 = s.square()
        shape = (-1,) + (1,) * (ndim - 1)
        c_in = (1.0 / torch.sqrt(s2 + sd2)).view(shape)
        c_skip = (sd2 / (s2 + sd2)).view(shape)
        c_out = ((s * sd) / torch.sqrt(s2 + sd2)).view(shape)
        c_noise = 0.25 * torch.log(s)
        return c_in, c_skip, c_out, c_noise

    def forward_F(self, x_noisy, sigma):
        c_in, _, _, c_noise = self._coeffs(sigma, x_noisy.ndim)
        x_in = (c_in * x_noisy.float()).to(x_noisy.dtype)
        return self.net(x_in, c_noise)

    def forward(self, x_noisy, sigma, return_f=False):
        c_in, c_skip, c_out, c_noise = self._coeffs(sigma, x_noisy.ndim)
        x_in = (c_in * x_noisy.float()).to(x_noisy.dtype)
        f_out = self.net(x_in, c_noise)
        denoised = c_skip * x_noisy.float() + c_out * f_out.float()
        return (denoised, f_out) if return_f else denoised

class ResBlockFiLM(nn.Module):
    def __init__(self, in_c: int, out_c: int, t_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.film = nn.Linear(t_dim, out_c * 2)
        self.norm2 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(F.silu(t_emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)

class BottleneckAttention2d(nn.Module):
    """Explicit QKV attention at 8x8 (64 tokens) — 100% torch.func.jvp-compatible."""

    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x)).view(b, 3, self.num_heads, self.head_dim, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, H, D, N)
        attn = torch.matmul(q.transpose(-2, -1), k) * self.scale  # (B, H, N, N)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, c, h, w)
        return x + self.proj(out)

class UNet32(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        t_dim = c * 4
        self.time_emb = SinusoidalNoiseEmbed(c, t_dim)
        self.in_conv = nn.Conv2d(3, c, 3, padding=1)
        self.d1 = ResBlockFiLM(c, c, t_dim)
        self.down1 = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
        self.d2 = ResBlockFiLM(c * 2, c * 2, t_dim)
        self.down2 = nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1)
        self.mid1 = ResBlockFiLM(c * 4, c * 4, t_dim)
        self.mid_attn = BottleneckAttention2d(c * 4, num_heads=4)
        self.mid2 = ResBlockFiLM(c * 4, c * 4, t_dim)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
        self.u2 = ResBlockFiLM(c * 4, c * 2, t_dim)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
        self.u1 = ResBlockFiLM(c * 2, c, t_dim)
        self.out_conv = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, c_noise):
        t_emb = self.time_emb(c_noise)
        h0 = self.in_conv(x)
        h1 = self.d1(h0, t_emb)
        h2 = self.d2(self.down1(h1), t_emb)
        hm = self.mid1(self.down2(h2), t_emb)
        hm = self.mid_attn(hm)
        hm = self.mid2(hm, t_emb)
        hu2 = self.u2(torch.cat([self.up2(hm), h2], dim=1), t_emb)
        hu1 = self.u1(torch.cat([self.up1(hu2), h1], dim=1), t_emb)
        return self.out_conv(hu1)

class AdaLNBlock(nn.Module):
    def __init__(self, d: int, heads: int, t_dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * mlp_ratio),
            nn.SiLU(),
            nn.Linear(d * mlp_ratio, d),
        )
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, d * 6))

    def forward(self, x, t_emb):
        b, n, d = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(t_emb).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        qkv = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d)
        x = x + gate_msa.unsqueeze(1) * self.proj(out)

        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x

class DiTS4(nn.Module):
    def __init__(self, d: int, n_layers: int, heads: int, t_dim: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, d, kernel_size=4, stride=4)  # 8x8 = 64 tokens
        self.pos_embed = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.time_emb = SinusoidalNoiseEmbed(t_dim, t_dim)
        self.blocks = nn.ModuleList([AdaLNBlock(d, heads, t_dim) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, d * 2))
        self.unpatch = nn.Linear(d, 3 * 16)

    def forward(self, x, c_noise):
        b = x.shape[0]
        t_emb = self.time_emb(c_noise)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            tokens = blk(tokens, t_emb)
        shift, scale = self.final_ada(t_emb).chunk(2, dim=-1)
        tokens = self.final_norm(tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        patches = self.unpatch(tokens).view(b, 8, 8, 3, 4, 4)
        return patches.permute(0, 3, 1, 4, 2, 5).reshape(b, 3, 32, 32)

def build_unet(base_ch=96, sigma_data=1.0):
    return EDMPrecondWrapper(UNet32(base_ch), sigma_data)


def build_dit(dim=384, depth=12, num_heads=6, time_dim=128, sigma_data=1.0):
    return EDMPrecondWrapper(DiTS4(dim, depth, num_heads, time_dim), sigma_data)
