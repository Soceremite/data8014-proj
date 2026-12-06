"""Quick environment & hardware verification for 2x NVIDIA RTX 5090 (Blackwell sm_120).

Run on Day 1 before launching experiments:
    python scripts/check_env_5090.py
"""

from __future__ import annotations

import shutil
import sys
import time


def main() -> int:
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

    # Test basic kernel execution + BF16 matmul on every visible GPU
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

    # Quick torch.compile smoke test on GPU 0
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
        print(f"[WARN] torch.compile failed ({exc}); fallback to eager mode works fine.")

    # Check free disk space in current workspace
    usage = shutil.disk_usage(".")
    free_gb = usage.free / (1024**3)
    status = "OK" if free_gb >= 50 else "WARN"
    print(f"[{status}] Free disk space: {free_gb:.1f} GB (recommend >= 50 GB for full CIFAR-10 suite)")

    print("\nAll core GPU checks completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
