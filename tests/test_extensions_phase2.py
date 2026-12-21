"""CPU-only unit tests for Phase 2 CIFAR-10 causal bottleneck & weighting suite."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.extensions.ext_cifar_solutions import (
    DEFAULT_CIFAR_ROOT,
    BottleneckedUNet32,
    build_cifar_arm_model,
    extract_cifar_reps,
    get_cifar10_split_labels,
    run_cifar_arm,
)
from src.extensions.ext_solutions import make_schedule_wf_fn
from src.models.image_edm import build_unet
from src.utils.noise import CIFAR10_SIGMA_MAX, CIFAR10_SIGMA_MIN, sample_sigma
from src.utils.seed import make_torch_generator


def test_bottlenecked_unet_param_parity_and_exact_none_equivalence() -> None:
    """Verify BottleneckedUNet32('none') matches canonical UNet32 bit-for-bit and all variants match params."""
    canon = build_unet(base_ch=32, sigma_data=1.0).eval()
    base = build_cifar_arm_model("unet", base_ch=32, sigma_data=1.0).eval()
    base.load_state_dict(canon.state_dict())

    x = torch.randn(4, 3, 32, 32)
    s = torch.tensor([0.05, 0.5, 2.0, 20.0])
    with torch.no_grad():
        y_canon = canon(x, s)
        y_base = base(x, s)
    assert torch.allclose(y_canon, y_base, atol=1e-6)

    n_canon = sum(p.numel() for p in canon.parameters())
    for arch in ("unet", "unet_no_skip32", "unet_skip32_drop05", "unet_no_skip32_16"):
        m = build_cifar_arm_model(arch, base_ch=32, sigma_data=1.0)
        assert sum(p.numel() for p in m.parameters()) == n_canon
        # Verify zero_h1 genuinely changes output vs unet
        if arch == "unet_no_skip32":
            m.load_state_dict(canon.state_dict())
            m.eval()
            with torch.no_grad():
                y_zero = m(x, s)
            assert not torch.allclose(y_zero, y_canon, atol=1e-4)


def test_cifar_rep_extraction_shapes() -> None:
    """Verify both U-Net and DiT extract clean finite 384D representations."""
    x = torch.randn(6, 3, 32, 32)
    s = torch.full((6,), 1.0)
    unet = build_cifar_arm_model("unet", base_ch=96, sigma_data=1.0)
    dit = build_cifar_arm_model("dit", sigma_data=1.0)
    r_u = extract_cifar_reps(unet, x, s, torch.device("cpu"), batch_size=3)
    r_d = extract_cifar_reps(dit, x, s, torch.device("cpu"), batch_size=3)
    assert r_u["bottleneck_384"].shape == (6, 384) and torch.isfinite(r_u["bottleneck_384"]).all()
    assert r_u["preout_384"].shape == (6, 384) and torch.isfinite(r_u["preout_384"]).all()
    assert r_d["tokens_384"].shape == (6, 384) and torch.isfinite(r_d["tokens_384"]).all()


def test_cifar_weighting_unit_expectation() -> None:
    """Verify E_q[w_F] == 1 over CIFAR sigma in [0.004, 160.0] for floored and annealed Min-SNR."""
    gen = make_torch_generator(42, "cpu")
    sig = sample_sigma("log_uniform", 200000, CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, generator=gen)
    for sched in ("edm", "min_snr_5", "floored_msnr", "annealed_msnr"):
        fn = make_schedule_wf_fn(
            sched, total_steps=50000, sigma_min=CIFAR10_SIGMA_MIN, sigma_max=CIFAR10_SIGMA_MAX, sigma_data=1.0
        )
        for st in (0, 25000, 50000):
            mean_w = float(fn(sig, st).mean().item())
            assert abs(mean_w - 1.0) < 0.02, f"CIFAR {sched} step={st} mean={mean_w}"


def test_cifar_locked_seed_guard_and_labels() -> None:
    """Refuse locked Shift B/C seeds (0, 101-103) and verify label split sizes."""
    with pytest.raises(ValueError, match="locked Shift B/C seed"):
        run_cifar_arm("test", "unet", "edm", 1000, 101, torch.device("cpu"), Path("/tmp/unused"))
    if (DEFAULT_CIFAR_ROOT / "cifar-10-batches-py").exists():
        lbls = get_cifar10_split_labels(DEFAULT_CIFAR_ROOT, n_train=1000, seed=201)
        assert lbls["train"].shape == (1000,)
        assert lbls["val_target"].shape == (2500,)
        assert lbls["test"].shape == (10000,)
        assert int(lbls["train"].min()) == 0 and int(lbls["train"].max()) == 9
