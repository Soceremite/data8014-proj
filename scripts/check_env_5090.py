"""Environment sanity check & empirical throughput benchmark for diffusion dynamics experiments.

Usage:
    # Fast 5-second GPU / BF16 / torch.compile / disk check
    python scripts/check_env_5090.py

    # Full Day 1 empirical throughput benchmark (synthetic 64D MLP + CIFAR-10 ~3M UNet)
    python scripts/check_env_5090.py --benchmark
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time


def _build_compact_unet_32(base_ch: int = 32):
    """Lightweight ~3M-param 32x32 UNet proxy matching M5a compute for empirical timing."""
    import torch
    import torch.nn as nn

    class ResBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.GroupNorm(8, in_c),
                nn.SiLU(),
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.GroupNorm(8, out_c),
                nn.SiLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1),
            )
            self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

        def forward(self, x):
            return self.net(x) + self.skip(x)

    class CompactUNet(nn.Module):
        def __init__(self, c: int):
            super().__init__()
            self.in_conv = nn.Conv2d(3, c, 3, padding=1)
            self.d1 = ResBlock(c, c)
            self.down1 = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
            self.d2 = ResBlock(c * 2, c * 2)
            self.down2 = nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1)
            self.mid1 = ResBlock(c * 4, c * 4)
            self.mid2 = ResBlock(c * 4, c * 4)
            self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
            self.u2 = ResBlock(c * 4, c * 2)
            self.up1 = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
            self.u1 = ResBlock(c * 2, c)
            self.out_conv = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

        def forward(self, x):
            h0 = self.in_conv(x)
            h1 = self.d1(h0)
            h2 = self.d2(self.down1(h1))
            hm = self.mid2(self.mid1(self.down2(h2)))
            hu2 = self.u2(torch.cat([self.up2(hm), h2], dim=1))
            hu1 = self.u1(torch.cat([self.up1(hu2), h1], dim=1))
            return self.out_conv(hu1)

    return CompactUNet(base_ch)


def run_benchmark(device_idx: int = 0) -> None:
    import torch
    import torch.nn as nn

    device = torch.device(f"cuda:{device_idx}")
    num_gpus = torch.cuda.device_count()
    print(f"\n=== Empirical Throughput Benchmark on cuda:{device_idx} (Total visible GPUs: {num_gpus}) ===")

    # 1. Synthetic 64D MLP (W=256, 4 residual layers, batch 256)
    mlp = nn.Sequential(
        nn.Linear(65, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 64),
    ).to(device)
    mlp_params = sum(p.numel() for p in mlp.parameters())
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    x_syn = torch.randn(256, 65, device=device)
    y_syn = torch.randn(256, 64, device=device)

    for _ in range(20):
        opt_mlp.zero_grad(set_to_none=True)
        ((mlp(x_syn) - y_syn) ** 2).mean().backward()
        opt_mlp.step()
    torch.cuda.synchronize(device)

    n_syn = 500
    t0 = time.perf_counter()
    for _ in range(n_syn):
        opt_mlp.zero_grad(set_to_none=True)
        ((mlp(x_syn) - y_syn) ** 2).mean().backward()
        opt_mlp.step()
    torch.cuda.synchronize(device)
    syn_sps = n_syn / (time.perf_counter() - t0)

    # Synthetic 5,000-sample 30-step Heun ODE (59 NFEs)
    x_gen = torch.randn(5000, 65, device=device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(59):
            _ = mlp(x_gen)
    torch.cuda.synchronize(device)
    syn_heun_s = time.perf_counter() - t0

    print(
        f"[64D MLP | {mlp_params/1e3:.1f}K params] "
        f"Train: {syn_sps:.1f} steps/s (30k steps ~ {30000/syn_sps:.1f} s) | "
        f"5k-sample Heun-30 ODE: {syn_heun_s:.3f} s/ckpt"
    )

    # 2. CIFAR-10 Compact UNet (32x32x3, BF16, batch 128)
    unet = _build_compact_unet_32(base_ch=32).to(device)
    unet_params = sum(p.numel() for p in unet.parameters())
    opt_unet = torch.optim.Adam(unet.parameters(), lr=2e-4)
    x_img = torch.randn(128, 3, 32, 32, device=device)
    y_img = torch.randn(128, 3, 32, 32, device=device)

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    for _ in range(10):
        opt_unet.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss = ((unet(x_img) - y_img) ** 2).mean()
        loss.backward()
        opt_unet.step()
    torch.cuda.synchronize(device)

    n_img = 100
    t0 = time.perf_counter()
    for _ in range(n_img):
        opt_unet.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss = ((unet(x_img) - y_img) ** 2).mean()
        loss.backward()
        opt_unet.step()
    torch.cuda.synchronize(device)
    img_sps = n_img / (time.perf_counter() - t0)

    # Inline Exp 2 probe proxy: 10 train steps + 200 eval forward passes (batch 128)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(10):
        opt_unet.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss = ((unet(x_img) - y_img) ** 2).mean()
        loss.backward()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        for _ in range(200):
            _ = unet(x_img)
    torch.cuda.synchronize(device)
    img_probe_s = time.perf_counter() - t0

    # Heun-35 ODE (69 NFEs) single-batch throughput -> scale to 5,000 images
    gen_bs = 256
    x_g = torch.randn(gen_bs, 3, 32, 32, device=device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        for _ in range(69):
            _ = unet(x_g)
    torch.cuda.synchronize(device)
    dt_batch = time.perf_counter() - t0
    img_heun5k_s = dt_batch * (5000.0 / gen_bs)

    run_50k_min = (50000.0 / img_sps + 15 * img_probe_s + 15 * img_heun5k_s) / 60.0
    print(
        f"[CIFAR-10 UNet | {unet_params/1e6:.2f}M params | {amp_dtype}] "
        f"Train: {img_sps:.1f} steps/s | Probe: {img_probe_s:.1f} s/ckpt | "
        f"5k-img Heun-35 ODE: {img_heun5k_s:.1f} s/ckpt"
    )
    print(
        f"  -> Projected 1 run (50k steps + 15 probes + 15x5k ODE): {run_50k_min:.1f} min/GPU\n"
        f"  -> Tier B1 (6 runs across {num_gpus} GPU):  {run_50k_min * 6 / max(num_gpus, 1) / 60:.2f} h wall-clock\n"
        f"  -> Tier B2 (12 runs across {num_gpus} GPU): {run_50k_min * 12 / max(num_gpus, 1) / 60:.2f} h wall-clock\n"
        f"  Record these measured values into docs/DECISION_LOG.md §2 before launching CIFAR-10!"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUDA/RTX 5090 environment and optionally benchmark.")
    parser.add_argument("--benchmark", action="store_true", help="Run empirical 64D MLP + CIFAR-10 UNet timing.")
    args = parser.parse_args()

    print(f"Python: {sys.version}")
    try:
        import torch
    except ImportError:
        print("[FAIL] PyTorch is not installed. Install PyTorch >= 2.7 with CUDA 12.8 (cu128).")
        return 1

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA compiled version: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("[WARN] No CUDA GPU detected. Only synthetic CPU mode is available.")
        return 1

    num_gpus = torch.cuda.device_count()
    print(f"Visible GPUs: {num_gpus}")
    for idx in range(num_gpus):
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024**3)
        print(
            f"  GPU {idx}: {props.name} | sm_{props.major}{props.minor} | "
            f"{vram_gb:.1f} GB VRAM | BF16 supported: {torch.cuda.is_bf16_supported()}"
        )

    for idx in range(num_gpus):
        device = torch.device(f"cuda:{idx}")
        try:
            a = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
            b = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            c = a @ b
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000
            assert torch.isfinite(c).all(), "Non-finite output in BF16 matmul"
            print(f"  [OK] GPU {idx} BF16 2048x2048 matmul succeeded ({dt_ms:.2f} ms)")
        except Exception as exc:
            print(
                f"  [FAIL] GPU {idx} kernel execution failed: {exc}\n"
                "         Hint: RTX 5090 (sm_120) requires PyTorch >= 2.7/2.8 built with cu128."
            )
            return 1

    try:
        device = torch.device("cuda:0")
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 256),
            torch.nn.SiLU(),
            torch.nn.Linear(256, 64),
        ).to(device)
        compiled = torch.compile(model)
        x = torch.randn(256, 64, device=device)
        out = compiled(x)
        assert out.shape == (256, 64)
        print("[OK] torch.compile smoke test passed on cuda:0")
    except Exception as exc:
        print(f"[WARN] torch.compile failed ({exc}); eager mode works fine.")

    usage = shutil.disk_usage(".")
    free_gb = usage.free / (1024**3)
    status = "OK" if free_gb >= 50 else "WARN"
    print(f"[{status}] Free disk space: {free_gb:.1f} GB (recommend >= 50 GB for CIFAR-10 tiers)")

    if args.benchmark:
        run_benchmark(device_idx=0)

    print("\nAll core GPU checks completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
