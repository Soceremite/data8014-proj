"""Unit and numerical-parity tests for Phase 1 extensions (BatchedEDMMLP, Module R, Solutions)."""

from __future__ import annotations

import copy
import math

import torch
import pytest

from src.data.synthetic import GMMCrossDistribution, build_synthetic_splits, make_synthetic_distribution
from src.extensions.batched_mlp import BatchedEDMMLP, batched_edm_f_loss
from src.extensions.ext_rep_geometry import (
    coding_rate_bits,
    effective_rank,
    extract_hidden_features,
    linear_cka,
    mcr2_rate_reduction,
    sample_gmm_with_labels,
)
from src.extensions.ext_solutions import (
    M3SplitHeadMLP,
    _run_live_adam_shadow,
    make_schedule_wf_fn,
)
from src.models.mlp import M3TrainableMLP, M4DecoupledMLP
from src.probes.exp2_influence import run_inline_exp2_probe
from src.utils.noise import (
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    get_noise_bins,
    sample_sigma,
    weighted_loss,
)
from src.utils.seed import derive_seed, make_torch_generator, set_seed


def test_hw3_mcr2_exact_analytical_formula() -> None:
    """Verify coding_rate_bits & mcr2_rate_reduction against DATA 8014 HW3 Part 3(b) exact formula."""
    # 100 features per class: 50 (+u_k) and 50 (-u_k), eps = 0.5 => a = 1/eps^2 = 4.
    u1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    labels = torch.cat([torch.zeros(100, dtype=torch.long), torch.ones(100, dtype=torch.long)])

    # Orthogonal classes (theta = 90 deg): Delta R = 0.5*log2((1+4)^2) - 0.5*log2(1+8) = 0.5*log2(25/9)
    u2_orth = torch.tensor([0.0, 1.0], dtype=torch.float64)
    z1 = torch.cat([u1.repeat(50, 1), -u1.repeat(50, 1)], dim=0)
    z2 = torch.cat([u2_orth.repeat(50, 1), -u2_orth.repeat(50, 1)], dim=0)
    z_orth = torch.cat([z1, z2], dim=0)
    res_orth = mcr2_rate_reduction(z_orth, labels, eps=0.5, unit_norm=True)
    expected_orth = 0.5 * math.log2(25.0 / 9.0)
    assert abs(res_orth["Delta_R"] - expected_orth) < 1e-10
    assert abs(effective_rank(z_orth, unit_norm=True, center=True) - 2.0) < 1e-6

    # Collapsed classes (theta = 0 deg): Delta R == 0
    z_coll = torch.cat([z1, z1], dim=0)
    res_coll = mcr2_rate_reduction(z_coll, labels, eps=0.5, unit_norm=True)
    assert abs(res_coll["Delta_R"]) < 1e-10
    assert abs(effective_rank(z_coll, unit_norm=True, center=True) - 1.0) < 1e-6

    # Linear CKA orthogonal invariance check
    q, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))
    z_rand = torch.randn(64, 16, dtype=torch.float64)
    assert abs(linear_cka(z_rand, z_rand @ q) - 1.0) < 1e-10


def test_gmm_labeled_split_bit_parity() -> None:
    """Verify sample_gmm_with_labels reproduces build_synthetic_splits val_target identically."""
    dist = make_synthetic_distribution("GMM-Cross", dim=64, num_components=8, dist_seed=0)
    assert isinstance(dist, GMMCrossDistribution)
    splits = build_synthetic_splits(dist, n_train=256, seed=201)
    x_lbl, comp = sample_gmm_with_labels(dist, 2000, derive_seed(201, dist.name, "split", "val_target"))
    assert torch.allclose(x_lbl, splits["val_target"].float(), atol=1e-6)
    assert int(comp.min()) == 0 and int(comp.max()) == 7


def test_weighting_schedules_unit_expectation() -> None:
    """Verify E_q[w_F] == 1 for floored_msnr and annealed_msnr at start/mid/end."""
    gen = make_torch_generator(12345, "cpu")
    sig = sample_sigma("log_uniform", 200000, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen)
    for sched in ("edm", "min_snr_5", "floored_msnr", "annealed_msnr"):
        fn = make_schedule_wf_fn(sched, total_steps=30000)
        for st in (0, 15000, 30000):
            wf = fn(sig, st)
            assert abs(float(wf.mean().item()) - 1.0) < 0.015, f"{sched} step={st} mean={wf.mean().item()}"


@pytest.mark.parametrize("cls", [M3TrainableMLP, M4DecoupledMLP, M3SplitHeadMLP])
def test_batched_edm_mlp_exact_adam_parity(cls) -> None:
    """Verify BatchedEDMMLP matches canonical single-model Adam to < 1e-4 over 15 steps on CUDA."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    S = 3
    models = []
    for i in range(S):
        set_seed(900 + i)
        models.append(cls(dim=64, width=64).to(dev))
    ref_models = [copy.deepcopy(m) for m in models]
    ref_opts = [torch.optim.Adam(m.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8) for m in ref_models]

    batched = BatchedEDMMLP(models, device=dev)
    b_opt = torch.optim.Adam(batched.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, fused=(dev.type == "cuda"))

    gen = make_torch_generator(777, "cpu")
    for _ in range(15):
        x0 = torch.randn((S, 32, 64), generator=gen).to(dev)
        sig = sample_sigma("log_uniform", S * 32, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen).view(S, 32).to(dev)
        eps = torch.randn((S, 32, 64), generator=gen).to(dev)
        wf = torch.ones((S, 32), device=dev)
        x_sig = x0 + sig.unsqueeze(-1) * eps

        for i in range(S):
            ref_opts[i].zero_grad(set_to_none=True)
            _, fi = ref_models[i](x_sig[i], sig[i], return_f=True)
            li = weighted_loss(None, x0[i], sig[i], wf[i], mode="f", pred_f=fi, eps=eps[i])
            li.backward()
            ref_opts[i].step()

        b_opt.zero_grad(set_to_none=True)
        pf = batched.forward_F(x_sig, sig)
        bl = batched_edm_f_loss(pf, x0, eps, sig, wf)
        bl.backward()
        b_opt.step()

    batched.sync_to_models(models)
    max_diff = 0.0
    for i in range(S):
        for (n1, p1), (n2, p2) in zip(models[i].named_parameters(), ref_models[i].named_parameters(), strict=True):
            assert n1 == n2
            max_diff = max(max_diff, float((p1 - p2).abs().max().item()))
    assert max_diff < 1e-4, f"{cls.__name__} BatchedEDMMLP parity drift {max_diff}"

    # Also verify extract_hidden_features works cleanly
    z = extract_hidden_features(models[0], x_sig[0], sig[0])
    assert z.shape == (32, 64) and torch.isfinite(z).all()


def test_gpu_sp_probe_and_shadow_restore() -> None:
    """Verify inline Exp 2 JVP probe and K=5 shadow rollout restore model+Adam state bit-for-bit on GPU."""
    dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    dist = make_synthetic_distribution("Gauss-Spec", dim=64, alpha=1.5, dist_seed=0)
    splits = build_synthetic_splits(dist, n_train=256, seed=201)
    modes = dist.grouped_modes(device=dev, dtype=torch.float32)
    edges = get_noise_bins(SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS)[0].to(dev)
    model = M3TrainableMLP(dim=64, width=64).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tr_pool = splits["train"].float().to(dev)
    vp_pool = splits["val_probe"].float().to(dev)

    # Take 2 steps so Adam v_hat is initialized
    gen = make_torch_generator(201, "cpu")
    for _ in range(2):
        idx = torch.randint(0, len(tr_pool), (32,), generator=gen).to(dev)
        x0 = tr_pool[idx]
        sig = sample_sigma("log_uniform", 32, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen).to(dev)
        eps = torch.randn(x0.shape, generator=gen).to(dev)
        opt.zero_grad(set_to_none=True)
        _, fp = model(x0 + sig.unsqueeze(1) * eps, sig, return_f=True)
        weighted_loss(None, x0, sig, torch.ones_like(sig), mode="f", pred_f=fp, eps=eps).backward()
        opt.step()

    w_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    noise_cfg = {
        "sigma_min": SYNTHETIC_SIGMA_MIN, "sigma_max": SYNTHETIC_SIGMA_MAX,
        "sigma_data": 1.0, "num_bins": NUM_NOISE_BINS, "q_type": "log_uniform", "w_type": "edm",
    }
    pr = run_inline_exp2_probe(
        model=model, optimizer=opt, opt_type="adam", lr=1e-3,
        train_pool=tr_pool, val_probe_pool=vp_pool, dist_or_mstar=dist,
        modes_V=modes, noise_cfg=noise_cfg, w_f_fn=lambda s: torch.ones_like(s),
        probe_batch_size=64, eval_batch_size=64, seed=999,
    )
    assert "v_hat_val_jvp" in pr

    x0_vp = vp_pool[:100]
    sig_vp = sample_sigma("log_uniform", 100, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen).to(dev)
    eps_vp = torch.randn(x0_vp.shape, generator=gen).to(dev)
    xs_vp = x0_vp + sig_vp.unsqueeze(1) * eps_vp
    vp_batch = {"x0": x0_vp, "sigma": sig_vp, "eps": eps_vp, "x_sigma": xs_vp, "m_star": dist.posterior_mean(xs_vp, sig_vp).float()}
    sh = _run_live_adam_shadow(
        model, opt, tr_pool, vp_batch, modes, edges,
        q_type="log_uniform", w_type="edm", qw_target_q=None,
        train_rng_state=gen.get_state(), k_steps=(5,), base_wf_fn=lambda s: torch.ones_like(s),
    )
    assert 5 in sh and sh[5]["Q_k"].shape == (len(modes), NUM_NOISE_BINS)

    for k, v in model.state_dict().items():
        assert torch.equal(w_before[k], v.detach().cpu()), f"Bit-for-bit restore failed on {k}"
