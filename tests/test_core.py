"""Mandatory 7 core unit tests from Rev. 3 docs/EXPERIMENTAL_SPEC.md §5.1.

Staged pytest markers matching the Day 1-3 execution gates:
  - day1: test_posterior_exactness, test_split_disjointness
  - day2: test_ode_matches_gd, test_x0_vs_F_space_equivalence,
          test_weight_normalization_and_qw, test_fixed_span_invariance
  - day3: test_overfitting_sign_and_adam_probe
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.synthetic import (
    GMMCrossDistribution,
    NonGauss4thPairDistribution,
    build_synthetic_splits,
    make_synthetic_distribution,
    partition_pool_indices,
)
from src.models.linear_fixed import (
    M1LinearDenoiser,
    M2aFixedHermiteDenoiser,
    NoiseRBFBasis,
)
from src.models.mlp import M3TrainableMLP
from src.probes.exp1_modes import evaluate_mode_risks
from src.probes.exp2_influence import (
    compute_adam_step_decomposition,
    extract_adam_preconditioner,
    run_inline_exp2_probe,
)
from src.theory.ode_solver import (
    compute_moments,
    dR_star_dtau,
    evaluate_trajectory_risk,
    solve_gd_trajectory,
    solve_ode_trajectory,
)
from src.utils.noise import (
    CIFAR10_SIGMA_MAX,
    CIFAR10_SIGMA_MIN,
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    bin_expected_wf,
    c_out,
    c_skip,
    f_target,
    get_noise_bins,
    q_bin_probs,
    q_density_ratio,
    sample_sigma,
    sample_sigma_in_bin,
    weight_f,
    weight_x0_normalized,
    weighted_loss,
)
from src.utils.seed import make_torch_generator


def _hash_rows(tensor: torch.Tensor) -> set[bytes]:
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
    return {arr[i].tobytes() for i in range(arr.shape[0])}


@pytest.mark.day1
def test_posterior_exactness() -> None:
    """Test 1: Verify exact FP64 Tweedie's identity across all 4 synthetic distributions,
    1D Gauss-Hermite quadrature on NonGauss-4thPair, and 2D IS on GMM-Cross.
    """
    dist_names = ["Gauss-Spec", "Gauss-LowRank", "NonGauss-4thPair", "GMM-Cross"]
    sigmas = [0.01, 0.1, 0.5, 1.0, 5.0, 20.0, 80.0]

    dists = {name: make_synthetic_distribution(name, dim=64, dist_seed=0) for name in dist_names}

    # Verify normalized trace tr(Sigma)/d == 1.0 across all 4 distributions
    for name, dist in dists.items():
        tr_avg = float(torch.trace(dist.Sigma).item()) / float(dist.dim)
        assert abs(tr_avg - 1.0) < 1e-10, f"{name}: tr(Sigma)/d={tr_avg} != 1.0"
        modes = dist.grouped_modes(dtype=torch.float64)
        for m_name, v_mat in modes.items():
            gram = v_mat.T @ v_mat
            eye = torch.eye(v_mat.shape[1], dtype=torch.float64)
            assert torch.allclose(gram, eye, atol=1e-10), f"{name} mode {m_name} not orthonormal"

    # Covariance-matched pair: Gauss-Spec vs. NonGauss-4thPair share exact Sigma & U
    assert torch.allclose(dists["Gauss-Spec"].Sigma, dists["NonGauss-4thPair"].Sigma, atol=1e-12)
    assert torch.allclose(dists["Gauss-Spec"].U, dists["NonGauss-4thPair"].U, atol=1e-12)
    expected_k4 = -2.0 * (0.9 ** 4)
    assert torch.allclose(
        dists["NonGauss-4thPair"].target_kurtosis(dtype=torch.float64),
        torch.full((64,), expected_k4, dtype=torch.float64),
        atol=1e-12,
    )

    # 1. Deterministic FP64 Tweedie's identity: m*(x_sigma, sigma) == x_sigma + sigma^2 * grad log p_sigma
    for name, dist in dists.items():
        gen = make_torch_generator(1000 + len(name), "cpu")
        x0 = dist.sample(12, generator=gen, dtype=torch.float64)
        eps = torch.randn(12, 64, generator=gen, dtype=torch.float64)

        for s_val in sigmas:
            x_sig = (x0 + s_val * eps).detach().requires_grad_(True)
            lp = dist.log_prob_sigma(x_sig, s_val)
            assert lp.shape == (12,) and torch.isfinite(lp).all()
            (grad_lp,) = torch.autograd.grad(lp.sum(), x_sig)
            m_tweedie = x_sig.detach() + (s_val * s_val) * grad_lp.detach()
            m_exact = dist.posterior_mean(x_sig.detach(), s_val)

            rel_l2 = float(((m_exact - m_tweedie).norm() / m_exact.norm().clamp_min(1e-12)).item())
            assert rel_l2 < 1e-10, f"Tweedie rel_l2 failed for {name} at sigma={s_val}: {rel_l2}"
            assert torch.allclose(m_exact, m_tweedie, rtol=1e-10, atol=1e-11), (
                f"Tweedie allclose failed for {name} at sigma={s_val}"
            )

        # Verify 1D input and vector sigma handling
        s_vec = torch.tensor(sigmas[:4], dtype=torch.float64)
        x_batch = x0[:4] + s_vec.unsqueeze(1) * eps[:4]
        x_req = x_batch.detach().requires_grad_(True)
        (g_vec,) = torch.autograd.grad(dist.log_prob_sigma(x_req, s_vec).sum(), x_req)
        m_tw_vec = x_req.detach() + s_vec.unsqueeze(1).square() * g_vec.detach()
        m_ex_vec = dist.posterior_mean(x_batch, s_vec)
        assert torch.allclose(m_ex_vec, m_tw_vec, rtol=1e-10, atol=1e-11)
        assert torch.allclose(dist.posterior_mean(x_batch[0], float(s_vec[0].item())), m_ex_vec[0], atol=1e-12)

    # 2. Independent 1D Gauss-Hermite quadrature check on NonGauss-4thPair
    ng_dist: NonGauss4thPairDistribution = dists["NonGauss-4thPair"]  # type: ignore[assignment]
    t_nodes, w_nodes = np.polynomial.hermite.hermgauss(120)
    g_nodes = math.sqrt(2.0) * t_nodes
    log_w = np.log(w_nodes)
    lam_np = ng_dist.eigvals.numpy()
    u_np = ng_dist.U.numpy()
    mu0 = ng_dist.mu0
    sqrt_v0 = math.sqrt(ng_dist.v0)

    gen_gh = make_torch_generator(2026, "cpu")
    x0_gh = ng_dist.sample(4, generator=gen_gh, dtype=torch.float64)
    eps_gh = torch.randn(4, 64, generator=gen_gh, dtype=torch.float64)
    for s_val in (2.0, 5.0, 20.0):
        x_sig = x0_gh + s_val * eps_gh
        m_exact = ng_dist.posterior_mean(x_sig, s_val).numpy()
        y_np = x_sig.numpy() @ u_np
        m_gh_coords = np.zeros_like(y_np)

        for i in range(y_np.shape[0]):
            for j in range(64):
                sl = math.sqrt(float(lam_np[j]))
                x_pos = sl * (mu0 + sqrt_v0 * g_nodes)
                x_neg = sl * (-mu0 + sqrt_v0 * g_nodes)
                lp_pos = -0.5 * ((y_np[i, j] - x_pos) ** 2) / (s_val * s_val) + log_w
                lp_neg = -0.5 * ((y_np[i, j] - x_neg) ** 2) / (s_val * s_val) + log_w
                log_all = np.concatenate([lp_pos, lp_neg])
                max_lp = float(np.max(log_all))
                weights_norm = np.exp(log_all - max_lp)
                weights_norm /= np.sum(weights_norm)
                x_all = np.concatenate([x_pos, x_neg])
                m_gh_coords[i, j] = float(np.dot(weights_norm, x_all))

        m_gh = m_gh_coords @ u_np.T
        max_diff = float(np.max(np.abs(m_gh - m_exact)))
        assert max_diff < 1e-11, f"Gauss-Hermite mismatch at sigma={s_val}: {max_diff}"

    # 3. 2D Importance Sampling check on GMM-Cross (d=2 avoids high-D IS collapse)
    gmm2 = GMMCrossDistribution(dim=2, num_components=8, dist_seed=7)
    assert abs(float(torch.trace(gmm2.Sigma).item()) / 2.0 - 1.0) < 1e-10
    gen_is = make_torch_generator(777, "cpu")
    x0_pool = gmm2.sample(200_000, generator=gen_is, dtype=torch.float64)
    x0_q = gmm2.sample(3, generator=gen_is, dtype=torch.float64)
    s_is = 2.0
    x_sig_q = x0_q + s_is * torch.randn(3, 2, generator=gen_is, dtype=torch.float64)
    m_exact_q = gmm2.posterior_mean(x_sig_q, s_is)

    for idx in range(3):
        diff = x_sig_q[idx].unsqueeze(0) - x0_pool
        log_w_is = -0.5 * diff.square().sum(dim=-1) / (s_is * s_is)
        log_w_is = log_w_is - log_w_is.max()
        w_is = torch.exp(log_w_is)
        w_norm = w_is / w_is.sum()
        m_is = (w_norm.unsqueeze(1) * x0_pool).sum(dim=0)
        se_vec = torch.sqrt((w_norm.square().unsqueeze(1) * (x0_pool - m_is.unsqueeze(0)).square()).sum(dim=0))
        err_vec = (m_is - m_exact_q[idx]).abs()
        tol = torch.maximum(5.0 * se_vec, torch.full_like(se_vec, 1e-3))
        assert bool((err_vec <= tol).all()), f"2D GMM IS err={err_vec.tolist()} > tol={tol.tolist()}"


@pytest.mark.day1
def test_split_disjointness() -> None:
    """Test 6: Zero overlap across synthetic splits and Pilot vs. Confirmation seeds,
    and zero index overlap + train-only channel standardization for CIFAR-10 splitting.
    """
    # 1. Synthetic splits within seed & across Pilot (seed 0) vs Confirmation (101-105)
    for dist_name in ("Gauss-Spec", "GMM-Cross"):
        pilot = build_synthetic_splits(
            dist=dist_name,
            n_train=1024,
            seed=0,
            n_val_probe=500,
            n_val_target=500,
            n_val_cal=2000,
            n_test=1000,
            max_train_pool=2000,
        )
        split_keys = ["train", "val_probe", "val_target", "val_cal", "test"]
        row_sets = {k: _hash_rows(pilot[k]) for k in split_keys}
        for i, k1 in enumerate(split_keys):
            assert len(row_sets[k1]) == pilot[k1].shape[0]
            for k2 in split_keys[i + 1 :]:
                assert row_sets[k1].isdisjoint(row_sets[k2]), f"{dist_name}: overlap {k1} vs {k2}"

        # Nested training prefix invariance + deterministic checksums
        pilot_256 = build_synthetic_splits(
            dist=dist_name,
            n_train=256,
            seed=0,
            n_val_probe=500,
            n_val_target=500,
            n_val_cal=2000,
            n_test=1000,
            max_train_pool=2000,
        )
        assert torch.equal(pilot_256["train"], pilot["train"][:256])
        assert pilot_256["checksums"]["val_probe"] == pilot["checksums"]["val_probe"]

        # N=inf splits return train=None while preserving disjoint val/test
        inf_split = build_synthetic_splits(
            dist=dist_name,
            n_train=float("inf"),
            seed=0,
            n_val_probe=500,
            n_val_target=500,
            n_val_cal=2000,
            n_test=1000,
        )
        assert inf_split["train"] is None
        assert inf_split["checksums"]["train"] == "none"

        # Disjointness across Pilot (0) and Confirmation seeds (101..105)
        all_pilot_rows = set().union(*row_sets.values())
        seen_confirm_rows: set[bytes] = set()
        for c_seed in (101, 102, 103, 104, 105):
            conf = build_synthetic_splits(
                dist=dist_name,
                n_train=512,
                seed=c_seed,
                n_val_probe=300,
                n_val_target=300,
                n_val_cal=500,
                n_test=400,
                max_train_pool=1000,
            )
            c_rows = set().union(*(_hash_rows(conf[k]) for k in split_keys))
            assert all_pilot_rows.isdisjoint(c_rows), f"{dist_name}: Pilot overlaps seed {c_seed}"
            assert seen_confirm_rows.isdisjoint(c_rows), f"{dist_name}: Confirmation seed {c_seed} overlaps prior"
            seen_confirm_rows |= c_rows

    # 2. CIFAR-10 50,000-image partition_pool_indices disjointness & train-only normalization
    parts_5k = partition_pool_indices(total_size=50000, n_train=5000, seed=0)
    parts_1k = partition_pool_indices(total_size=50000, n_train=1000, seed=0)

    assert parts_5k["train"].shape == (5000,)
    assert parts_5k["train_pool"].shape == (40000,)
    assert parts_5k["val_probe"].shape == (2500,)
    assert parts_5k["val_target"].shape == (2500,)
    assert parts_5k["val_cal"].shape == (5000,)
    assert torch.equal(parts_1k["train"], parts_5k["train"][:1000])

    idx_sets = {
        k: set(parts_5k[k].tolist())
        for k in ("train_pool", "val_probe", "val_target", "val_cal")
    }
    keys = list(idx_sets.keys())
    for i, k1 in enumerate(keys):
        assert len(idx_sets[k1]) == parts_5k[k1].numel()
        for k2 in keys[i + 1 :]:
            assert idx_sets[k1].isdisjoint(idx_sets[k2]), f"CIFAR-10 index overlap {k1} vs {k2}"
    assert set().union(*idx_sets.values()) == set(range(50000))

    # Verify channel mean/std computed strictly from `train` is untouched by val_* mutations
    gen_img = make_torch_generator(99, "cpu")
    pool_imgs = torch.randn(50000, 3, 4, 4, generator=gen_img, dtype=torch.float64) * 2.5 + 1.0
    train_imgs = pool_imgs[parts_5k["train"]]
    mean_tr = train_imgs.mean(dim=(0, 2, 3), keepdim=True)
    std_tr = train_imgs.std(dim=(0, 2, 3), unbiased=False, keepdim=True)

    pool_mut = pool_imgs.clone()
    pool_mut[parts_5k["val_probe"]] += 100.0
    pool_mut[parts_5k["val_target"]] -= 250.0
    pool_mut[parts_5k["val_cal"]] *= 50.0
    train_imgs_mut = pool_mut[parts_5k["train"]]
    assert torch.equal(train_imgs_mut.mean(dim=(0, 2, 3), keepdim=True), mean_tr)
    assert torch.equal(train_imgs_mut.std(dim=(0, 2, 3), unbiased=False, keepdim=True), std_tr)

    normed_tr = (train_imgs - mean_tr) / std_tr
    sigma_data_tr = float(torch.sqrt(normed_tr.var(unbiased=False)).item())
    assert abs(sigma_data_tr - 1.0) < 1e-12


@pytest.mark.day2
def test_ode_matches_gd() -> None:
    """Test 2: M1 & M2a under small-step Full-batch GD on deterministic moments match
    exact ODE trajectory beta(tau), trajectory-evaluated E_v(tau), and dR*/dtau (< 1e-4).
    """
    dist = make_synthetic_distribution("NonGauss-4thPair", dim=64, alpha=1.5, dist_seed=0)
    modes_V = dist.grouped_modes(dtype=torch.float64)
    gen = make_torch_generator(42, "cpu")

    n_tr, n_ev = 96, 96
    x0_tr = dist.sample(n_tr, generator=gen, dtype=torch.float64)
    sigma_tr = sample_sigma("log_uniform", n_tr, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float64)
    eps_tr = torch.randn(n_tr, 64, generator=gen, dtype=torch.float64)
    x_sig_tr = x0_tr + sigma_tr.unsqueeze(1) * eps_tr
    wf_tr = weight_f(
        "min_snr_5", "log_uniform", sigma_tr, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX
    )
    f_targ_tr = f_target(x0_tr, eps_tr, sigma_tr, sigma_data=1.0)

    x0_ev = dist.sample(n_ev, generator=gen, dtype=torch.float64)
    sigma_ev = sample_sigma("log_uniform", n_ev, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float64)
    eps_ev = torch.randn(n_ev, 64, generator=gen, dtype=torch.float64)
    x_sig_ev = x0_ev + sigma_ev.unsqueeze(1) * eps_ev
    m_star_ev = dist.posterior_mean(x_sig_ev, sigma_ev)
    cs_ev = c_skip(sigma_ev, sigma_data=1.0).unsqueeze(1)
    co_ev = c_out(sigma_ev, sigma_data=1.0).unsqueeze(1)
    w_eval_ev = 1.0 / co_ev.squeeze(1).square()
    wf_eval_ev = torch.ones_like(sigma_ev)
    f_star_ev = (m_star_ev - cs_ev * x_sig_ev) / co_ev

    pca_c, pca_l, pca_m = M2aFixedHermiteDenoiser.fit_pca(x0_tr.float(), rank=8)
    models = {
        "M1": M1LinearDenoiser(dim=64, init_std=0.02).double(),
        "M2a": M2aFixedHermiteDenoiser(
            dim=64, rank=8, pca_components=pca_c, pca_eigenvalues=pca_l, pca_mean=pca_m, init_std=0.02
        ).double(),
    }

    for model_name, model in models.items():
        beta0 = model.beta.detach().clone()
        phi_tr = model.extract_features(x_sig_tr, sigma_tr).detach()
        phi_ev = model.extract_features(x_sig_ev, sigma_ev).detach()

        H_D, b_D = compute_moments(phi_tr, f_targ_tr, wf_tr)
        H_star, b_star = compute_moments(phi_ev, f_star_ev, wf_eval_ev)

        max_eig = float(torch.linalg.eigvalsh(H_D).max().item())
        lr = min(1e-3, 5e-4 / max(max_eig, 1.0))
        steps = 200
        record_steps = [0, 50, 100, 150, 200]
        taus = [k * lr for k in record_steps]

        beta_ode = solve_ode_trajectory(H_D, b_D, beta0, taus)
        beta_gd = solve_gd_trajectory(H_D, b_D, beta0, lr=lr, steps=steps, record_steps=record_steps)

        # PyTorch SGD training on identical deterministic batch & 1/(2d) loss
        opt = torch.optim.SGD([model.beta], lr=lr)
        pt_hist = [model.beta.detach().clone()]
        rec_set = set(record_steps)
        for k in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            f_pred = model.forward_F(x_sig_tr, sigma_tr)
            loss = weighted_loss(None, x0_tr, sigma_tr, wf_tr, mode="f", pred_f=f_pred, eps=eps_tr)
            loss.backward()
            opt.step()
            if k in rec_set:
                pt_hist.append(model.beta.detach().clone())
        beta_pt = torch.stack(pt_hist, dim=0)

        pt_vs_gd = float((beta_pt - beta_gd).abs().max().item())
        gd_vs_ode = float((beta_gd - beta_ode).abs().max().item())
        assert pt_vs_gd < 1e-10, f"{model_name}: PyTorch SGD vs GD beta diff={pt_vs_gd}"
        assert gd_vs_ode < 1e-4, f"{model_name}: GD vs ODE beta diff={gd_vs_ode}"

        risk_ode = evaluate_trajectory_risk(
            beta_ode, phi_ev, m_star_ev, x_sig_ev, sigma_ev, cs_ev, co_ev, w_eval_ev, modes_V
        )
        risk_pt = evaluate_trajectory_risk(
            beta_pt, phi_ev, m_star_ev, x_sig_ev, sigma_ev, cs_ev, co_ev, w_eval_ev, modes_V
        )

        r_diff = float((risk_ode["R_star"] - risk_pt["R_star"]).abs().max().item())
        assert r_diff < 1e-4, f"{model_name}: R_star ODE vs PyTorch diff={r_diff}"
        for mode_key in modes_V:
            e_diff = float((risk_ode["E_v"][mode_key] - risk_pt["E_v"][mode_key]).abs().max().item())
            assert e_diff < 1e-4, f"{model_name}: E_v[{mode_key}] ODE vs PyTorch diff={e_diff}"

        # Verify exp1_modes.evaluate_mode_risks (FP32 evaluator) matches ode_solver at final step
        model_fp32 = copy.deepcopy(model).float()
        exp1_res = evaluate_mode_risks(
            model=model_fp32,
            x0=x0_ev.float(),
            sigma=sigma_ev.float(),
            eps=eps_ev.float(),
            m_star=m_star_ev.float(),
            modes_V={k: v.float() for k, v in modes_V.items()},
        )
        assert abs(exp1_res["R_star"] - float(risk_pt["R_star"][-1].item())) < 1e-4
        for mode_key in modes_V:
            assert abs(exp1_res["E_v"][mode_key] - float(risk_pt["E_v"][mode_key][-1].item())) < 1e-4

        # Verify exact dR_*/dtau against central finite difference along ODE trajectory
        dt = 1e-4
        tau_mid = 0.5 * float(taus[-1])
        beta_stencil = solve_ode_trajectory(H_D, b_D, beta0, [tau_mid - dt, tau_mid, tau_mid + dt])
        risk_stencil = evaluate_trajectory_risk(
            beta_stencil, phi_ev, m_star_ev, x_sig_ev, sigma_ev, cs_ev, co_ev, w_eval_ev, modes_V
        )
        dr_fd = float((risk_stencil["R_star"][2] - risk_stencil["R_star"][0]).item()) / (2.0 * dt)
        dr_exact = float(dR_star_dtau(beta_stencil[1], H_D, b_D, H_star, b_star).item())
        assert abs(dr_fd - dr_exact) < 1e-4, f"{model_name}: dR*/dtau mismatch fd={dr_fd} vs exact={dr_exact}"


@pytest.mark.day2
def test_x0_vs_F_space_equivalence() -> None:
    """Test 3: FP64 equivalence of x0-space and F-space weighted losses and all parameter gradients (< 1e-6)."""
    gen = make_torch_generator(123, "cpu")
    n = 32
    x0 = torch.randn(n, 64, generator=gen, dtype=torch.float64)
    eps = torch.randn(n, 64, generator=gen, dtype=torch.float64)
    sigma_sampled = sample_sigma("log_uniform", n - 2, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float64)
    sigma = torch.cat([torch.tensor([SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX], dtype=torch.float64), sigma_sampled])
    x_sigma = x0 + sigma.unsqueeze(1) * eps

    # Verify cancellation-free f_target formula in FP32 matches exact FP64 at sigma=1e-2
    ft_32 = f_target(x0.float(), eps.float(), sigma.float(), sigma_data=1.0)
    ft_64 = f_target(x0, eps, sigma, sigma_data=1.0)
    assert float((ft_32.double() - ft_64).abs().max().item()) < 1e-6

    models = [
        M1LinearDenoiser(dim=64, init_std=0.05).double(),
        M3TrainableMLP(dim=64, width=64, depth=2).double(),
    ]
    for model in models:
        params = [p for p in model.parameters() if p.requires_grad]
        for w_type in ("edm", "min_snr_5"):
            wf = weight_f(w_type, "log_uniform", sigma, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX)
            wx0 = weight_x0_normalized(w_type, "log_uniform", sigma, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX)

            d_pred, f_pred = model(x_sigma, sigma, return_f=True)
            loss_f = weighted_loss(None, x0, sigma, wf, mode="f", pred_f=f_pred, eps=eps)
            loss_x0 = weighted_loss(d_pred, x0, sigma, wf, mode="x0", w_x0=wx0)

            assert abs(float((loss_f - loss_x0).item())) < 1e-6, f"Loss mismatch for {w_type}"

            grads_f = torch.autograd.grad(loss_f, params, retain_graph=True)
            grads_x0 = torch.autograd.grad(loss_x0, params, retain_graph=False)
            for gf, gx in zip(grads_f, grads_x0):
                diff = float((gf - gx).abs().max().item())
                assert diff < 1e-6, f"Grad mismatch for {w_type}: {diff}"


@pytest.mark.day2
def test_weight_normalization_and_qw() -> None:
    """Test 4: Assert |E_q[w_F] - 1| < 1e-3, max(q_0/q_low) <= 4, and qw-invariant equivalence (< 1e-3)."""
    domains = [
        ("synthetic", SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX),
        ("cifar10", CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX),
    ]
    combos = [
        ("edm", "log_uniform", None),
        ("min_snr_5", "log_uniform", None),
        ("unif", "log_uniform", None),
        ("edm", "q_low", None),
        ("min_snr_5", "q_low", None),
        ("edm", "q_low", "log_uniform"),
        ("min_snr_5", "q_low", "log_uniform"),
    ]

    for dom_name, s_min, s_max in domains:
        edges_t, centers_t = get_noise_bins(sigma_min=s_min, sigma_max=s_max, num_bins=NUM_NOISE_BINS, dtype=torch.float64)
        assert edges_t.shape == (NUM_NOISE_BINS + 1,) and centers_t.shape == (NUM_NOISE_BINS,)
        assert abs(float(edges_t[0].item()) - s_min) < 1e-12
        assert abs(float(edges_t[-1].item()) - s_max) < 1e-10
        assert torch.allclose(centers_t, torch.sqrt(edges_t[:-1] * edges_t[1:]), atol=1e-12)
        u_edges = np.linspace(math.log(s_min), math.log(s_max), NUM_NOISE_BINS + 1, dtype=np.float64)

        for w_type, q_type, qw_target in combos:
            probs = q_bin_probs(q_type, num_bins=NUM_NOISE_BINS)

            # 1. Exact internal quadrature check
            bin_wf = bin_expected_wf(
                w_type=w_type, q_type=q_type, sigma_min=s_min, sigma_max=s_max, qw_target_q=qw_target
            )
            exact_mean = float((probs * bin_wf).sum().item())
            assert abs(exact_mean - 1.0) < 1e-6, f"{dom_name} {w_type}/{q_type}/{qw_target}: {exact_mean}"

            # 2. Independent midpoint quadrature check (2,000 pts/bin = 20,000 pts)
            pts_per_bin = 2000
            bin_means = []
            for b in range(NUM_NOISE_BINS):
                du = (u_edges[b + 1] - u_edges[b]) / pts_per_bin
                u_pts = u_edges[b] + (np.arange(pts_per_bin, dtype=np.float64) + 0.5) * du
                s_pts = torch.from_numpy(np.exp(u_pts))
                wf_pts = weight_f(
                    w_type=w_type,
                    q_type=q_type,
                    sigma=s_pts,
                    sigma_min=s_min,
                    sigma_max=s_max,
                    qw_target_q=qw_target,
                )
                bin_means.append(float(wf_pts.mean().item()))
            quad_mean = float(np.dot(probs.numpy(), np.asarray(bin_means)))
            assert abs(quad_mean - 1.0) < 1e-3, f"Midpoint quad failed: {quad_mean}"

            # 3. Stratified Monte Carlo verification with sample_sigma_in_bin (400k/bin => SE < 2.7e-4)
            gen_mc = make_torch_generator(5000 + len(dom_name), "cpu")
            mc_bin_means = []
            for b in range(NUM_NOISE_BINS):
                s_mc = sample_sigma_in_bin(b, 400_000, sigma_min=s_min, sigma_max=s_max, generator=gen_mc, dtype=torch.float64)
                wf_mc = weight_f(
                    w_type=w_type, q_type=q_type, sigma=s_mc, sigma_min=s_min, sigma_max=s_max, qw_target_q=qw_target
                )
                mc_bin_means.append(float(wf_mc.mean().item()))
            mc_mean = float(np.dot(probs.numpy(), np.asarray(mc_bin_means)))
            assert abs(mc_mean - 1.0) < 1e-3, f"Stratified MC failed for {w_type}/{q_type}: {mc_mean}"

        # 4. Bounded importance ratio q_0 / q_low <= 4 and pointwise q_low * w'_F == q_0 * w_F^(0)
        s_grid = torch.exp(torch.linspace(math.log(s_min), math.log(s_max), 2000, dtype=torch.float64))
        ratio = q_density_ratio("log_uniform", "q_low", s_grid, sigma_min=s_min, sigma_max=s_max)
        assert float(ratio.max().item()) <= 4.0
        assert float(ratio.min().item()) >= 0.5

        for w_type in ("edm", "min_snr_5"):
            wf_base = weight_f(w_type, "log_uniform", s_grid, sigma_min=s_min, sigma_max=s_max)
            wf_comp = weight_f(w_type, "q_low", s_grid, sigma_min=s_min, sigma_max=s_max, qw_target_q="log_uniform")
            # Pointwise: (q_low / q_0) * w'_F == w_F^(0) <=> w'_F == (q_0 / q_low) * w_F^(0)
            assert torch.allclose(wf_comp, ratio * wf_base, atol=1e-6)

    # 5. Verify qw-compensated expected objective matches baseline within < 1e-3
    model = M3TrainableMLP(dim=64, width=32, depth=2).double()
    gen_obj = make_torch_generator(31415, "cpu")
    n_per_bin = 100
    n_tot = NUM_NOISE_BINS * n_per_bin
    x0_all = torch.randn(n_tot, 64, generator=gen_obj, dtype=torch.float64)
    eps_all = torch.randn(n_tot, 64, generator=gen_obj, dtype=torch.float64)
    s_bins = [
        sample_sigma_in_bin(b, n_per_bin, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen_obj, dtype=torch.float64)
        for b in range(NUM_NOISE_BINS)
    ]
    s_all = torch.cat(s_bins, dim=0)
    x_sig_all = x0_all + s_all.unsqueeze(1) * eps_all

    with torch.no_grad():
        f_pred = model.forward_F(x_sig_all, s_all)

    q0_p = q_bin_probs("log_uniform").numpy()
    ql_p = q_bin_probs("q_low").numpy()

    for w_type in ("edm", "min_snr_5"):
        wf_0 = weight_f(w_type, "log_uniform", s_all, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX)
        wf_c = weight_f(w_type, "q_low", s_all, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, qw_target_q="log_uniform")
        l_0_vec = weighted_loss(None, x0_all, s_all, wf_0, mode="f", pred_f=f_pred, eps=eps_all, reduction="none")
        l_c_vec = weighted_loss(None, x0_all, s_all, wf_c, mode="f", pred_f=f_pred, eps=eps_all, reduction="none")

        obj_0 = sum(float(q0_p[b]) * float(l_0_vec[b * n_per_bin : (b + 1) * n_per_bin].mean().item()) for b in range(NUM_NOISE_BINS))
        obj_c = sum(float(ql_p[b]) * float(l_c_vec[b * n_per_bin : (b + 1) * n_per_bin].mean().item()) for b in range(NUM_NOISE_BINS))
        assert abs(obj_0 - obj_c) < 1e-3, f"qw expected objective mismatch for {w_type}: {obj_0} vs {obj_c}"


@pytest.mark.day2
def test_fixed_span_invariance() -> None:
    """Test 5: Non-orthogonal invertible L^2(q)-unit-norm transform of M1 e(sigma)
    preserves global optimum D_{beta*} (< 1e-5) while strictly changing H_D's eigenvalues.
    """
    basis0 = NoiseRBFBasis(sigma_min=SYNTHETIC_SIGMA_MIN, sigma_max=SYNTHETIC_SIGMA_MAX, n_basis=10, q_type="log_uniform")
    assert float((basis0.l2_norms() - 1.0).abs().max().item()) < 1e-5

    # Construct explicitly non-orthogonal invertible 10x10 mixing matrix M
    gen_m = make_torch_generator(808, "cpu")
    mat_m = torch.eye(10, dtype=torch.float64) + 0.35 * torch.tril(torch.ones(10, 10, dtype=torch.float64), diagonal=-1)
    mat_m = mat_m + 0.08 * torch.randn(10, 10, generator=gen_m, dtype=torch.float64)
    assert float((mat_m.T @ mat_m - torch.eye(10, dtype=torch.float64)).norm().item()) > 1.0

    basis1 = basis0.transform_basis(mat_m)
    assert float((basis1.l2_norms() - 1.0).abs().max().item()) < 1e-5
    assert basis1.last_effective_matrix is not None
    a_eff = basis1.last_effective_matrix
    assert float((a_eff.T @ a_eff - torch.eye(10, dtype=torch.float64)).norm().item()) > 0.5

    m1_0 = M1LinearDenoiser(dim=64, basis=basis0).double()
    m1_1 = m1_0.with_basis(basis1).double()

    dist = make_synthetic_distribution("Gauss-Spec", dim=64, alpha=1.5, dist_seed=0)
    gen = make_torch_generator(5150, "cpu")
    n_tr = 1024  # > P=650 so H_D is full rank positive definite
    x0 = dist.sample(n_tr, generator=gen, dtype=torch.float64)
    sigma = sample_sigma("log_uniform", n_tr, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float64)
    eps = torch.randn(n_tr, 64, generator=gen, dtype=torch.float64)
    x_sig = x0 + sigma.unsqueeze(1) * eps
    wf = weight_f("edm", "log_uniform", sigma, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX).to(torch.float64)
    f_targ = f_target(x0, eps, sigma, sigma_data=1.0)

    phi_0 = m1_0.extract_features(x_sig, sigma).detach()
    phi_1 = m1_1.extract_features(x_sig, sigma).detach()
    H_0, b_0 = compute_moments(phi_0, f_targ, wf)
    H_1, b_1 = compute_moments(phi_1, f_targ, wf)

    eig_0 = torch.linalg.eigvalsh(H_0)
    eig_1 = torch.linalg.eigvalsh(H_1)
    assert float(eig_0.min().item()) > 1e-9
    assert float((eig_1 - eig_0).abs().max().item()) > 1e-2, "H_D spectrum did not change!"

    beta_0_star = torch.linalg.solve(H_0, b_0)
    beta_1_star = torch.linalg.solve(H_1, b_1)
    m1_0.beta.data.copy_(beta_0_star)
    m1_1.beta.data.copy_(beta_1_star)

    # Evaluate global optima on fresh held-out inputs across all 10 bins
    x0_te = dist.sample(256, generator=gen, dtype=torch.float64)
    s_te = sample_sigma("log_uniform", 256, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen, dtype=torch.float64)
    x_sig_te = x0_te + s_te.unsqueeze(1) * torch.randn(256, 64, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        d0 = m1_0(x_sig_te, s_te)
        d1 = m1_1(x_sig_te, s_te)
    max_diff = float((d0 - d1).abs().max().item())
    assert max_diff < 1e-5, f"Global optimum D_{{beta*}} drifted under fixed-span transform: {max_diff}"

    # Verify q_low L^2(q_low) unit norm transform as well
    basis_ql0 = NoiseRBFBasis(sigma_min=SYNTHETIC_SIGMA_MIN, sigma_max=SYNTHETIC_SIGMA_MAX, n_basis=10, q_type="q_low")
    basis_ql1 = basis_ql0.transform_basis(mat_m)
    assert float((basis_ql0.l2_norms() - 1.0).abs().max().item()) < 1e-5
    assert float((basis_ql1.l2_norms() - 1.0).abs().max().item()) < 1e-5


@pytest.mark.day3
def test_overfitting_sign_and_adam_probe() -> None:
    """Test 7: Verify (1) Delta L_val > 0 <=> <grad L_val, Delta theta> > 0 on a 2-point overfitting toy,
    (2) frozen-preconditioner FP32 Adam step removes stale momentum bias and is strictly linear in g_a,
    (3) momentum-decomposed live Adam matches actual opt.step() (< 1e-6), and
    (4) RAM snapshot/restore in run_inline_exp2_probe leaves weights, grads, and live Adam (m, v) unchanged.
    """
    # 1. Exact 2-point overfitting sign toy: train target = +2.0, val target = -2.0
    class _ToyBiasDenoiser(torch.nn.Module):
        def __init__(self, init_val: float) -> None:
            super().__init__()
            self.bias = torch.nn.Parameter(torch.full((1, 4), float(init_val), dtype=torch.float32))

        def forward(self, x_sigma: torch.Tensor, sigma: torch.Tensor, return_f: bool = False):
            f_out = self.bias.expand(x_sigma.shape[0], 4)
            cs = c_skip(sigma, 1.0).view(-1, 1)
            co = c_out(sigma, 1.0).view(-1, 1)
            d_out = cs * x_sigma + co * f_out
            return (d_out, f_out) if return_f else d_out

    def _toy_loss(mod: torch.nn.Module, x0_b: torch.Tensor, s_b: torch.Tensor, e_b: torch.Tensor) -> torch.Tensor:
        xs = x0_b + s_b.view(-1, 1) * e_b
        _, f_pred = mod(xs, s_b, return_f=True)
        wf = torch.ones_like(s_b)
        return weighted_loss(None, x0_b, s_b, wf, mode="f", pred_f=f_pred, eps=e_b)

    x0_tr = torch.full((2, 4), 2.0, dtype=torch.float32)
    x0_va = torch.full((2, 4), -2.0, dtype=torch.float32)
    s_toy = torch.ones(2, dtype=torch.float32)
    e_toy = torch.zeros(2, 4, dtype=torch.float32)

    # Case A: Overfitting regime (theta=0.4 moves toward +2*sqrt(2), away from -2*sqrt(2) => Delta L_val > 0)
    toy_over = _ToyBiasDenoiser(init_val=0.4)
    l_va_before = _toy_loss(toy_over, x0_va, s_toy, e_toy)
    (g_va,) = torch.autograd.grad(l_va_before, toy_over.bias)
    l_tr_before = _toy_loss(toy_over, x0_tr, s_toy, e_toy)
    (g_tr,) = torch.autograd.grad(l_tr_before, toy_over.bias)
    lr_toy = 1e-4
    delta_theta = -lr_toy * g_tr
    with torch.no_grad():
        toy_over.bias.add_(delta_theta)
    l_va_after = _toy_loss(toy_over, x0_va, s_toy, e_toy)
    delta_l_va = float((l_va_after - l_va_before).item())
    inner_over = float((g_va * delta_theta).sum().item())
    assert delta_l_va > 0.0 and inner_over > 0.0
    assert abs(delta_l_va - inner_over) < 1e-6

    # Case B: Joint improvement regime (theta=-5.0 moves toward both train and val => Delta L_val < 0)
    toy_imp = _ToyBiasDenoiser(init_val=-5.0)
    l_va_b2 = _toy_loss(toy_imp, x0_va, s_toy, e_toy)
    (g_va2,) = torch.autograd.grad(l_va_b2, toy_imp.bias)
    l_tr_b2 = _toy_loss(toy_imp, x0_tr, s_toy, e_toy)
    (g_tr2,) = torch.autograd.grad(l_tr_b2, toy_imp.bias)
    delta_theta2 = -lr_toy * g_tr2
    with torch.no_grad():
        toy_imp.bias.add_(delta_theta2)
    delta_l_va2 = float((_toy_loss(toy_imp, x0_va, s_toy, e_toy) - l_va_b2).item())
    inner_imp = float((g_va2 * delta_theta2).sum().item())
    assert delta_l_va2 < 0.0 and inner_imp < 0.0
    assert abs(delta_l_va2 - inner_imp) < 1e-6

    # Case C: Verify inline Exp 2 probe detects overfitting sign on 2-point conflicting pools
    toy_inline = _ToyBiasDenoiser(init_val=0.2)
    toy_tr_pool = torch.full((2, 4), 5.0, dtype=torch.float32)
    toy_va_pool = torch.full((2, 4), -5.0, dtype=torch.float32)
    toy_res = run_inline_exp2_probe(
        model=toy_inline,
        optimizer=None,
        opt_type="sgd",
        lr=1e-4,
        train_pool=toy_tr_pool,
        val_probe_pool=toy_va_pool,
        dist_or_mstar=None,
        modes_V={"all": torch.eye(4)},
        noise_cfg={
            "sigma_min": SYNTHETIC_SIGMA_MIN,
            "sigma_max": SYNTHETIC_SIGMA_MAX,
            "sigma_data": 1.0,
            "num_bins": NUM_NOISE_BINS,
            "q_type": "log_uniform",
            "w_type": "edm",
        },
        w_f_fn=lambda s: weight_f("edm", "log_uniform", s, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX),
        probe_batch_size=64,
        eval_batch_size=32,
        seed=11,
    )
    q_toy = toy_res["q_probs"]
    emp_val_delta = float(np.sum(q_toy[:, None] * q_toy[None, :] * toy_res["delta_L_val_wtrain_emp"]))
    assert toy_res["overfit_inner_wtrain"] > 0.0 and emp_val_delta > 0.0

    # 2. Frozen-preconditioner linearity, zero stale-momentum bias, & exact live Adam match (< 1e-6)
    torch.manual_seed(2026)
    mlp = M3TrainableMLP(dim=8, width=16, depth=2)
    lr_adam = 1e-3
    opt = torch.optim.Adam(mlp.parameters(), lr=lr_adam, betas=(0.9, 0.999), eps=1e-8)

    gen = make_torch_generator(707, "cpu")
    for _ in range(5):
        xb = torch.randn(16, 8, generator=gen)
        sb = sample_sigma("log_uniform", 16, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, generator=gen)
        eb = torch.randn(16, 8, generator=gen)
        xs = xb + sb.unsqueeze(1) * eb
        wf = weight_f("edm", "log_uniform", sb, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX)
        opt.zero_grad(set_to_none=True)
        _, f_p = mlp(xs, sb, return_f=True)
        loss = weighted_loss(None, xb, sb, wf, mode="f", pred_f=f_p, eps=eb)
        loss.backward()
        opt.step()

    adam_info = extract_adam_preconditioner(mlp, opt)
    assert all(info["step_prev"] == 5 for info in adam_info.values())

    # Generate 10 synthetic bin gradients g_a (scaled to live Adam RMS gradient scale so |delta| ~ O(lr))
    # and verify exact linearity of delta_precond in both absolute (< 1e-6) and relative (< 1e-6) terms.
    q_weights = q_bin_probs("q_low").numpy()
    bin_grads = []
    for a in range(NUM_NOISE_BINS):
        g_a = {}
        for name, p in mlp.named_parameters():
            if not p.requires_grad:
                continue
            vh = adam_info[name]["v_hat_prev"]
            scale = (torch.sqrt(vh) + adam_info[name]["eps"]).to(dtype=p.dtype) if vh is not None else 0.1
            g_a[name] = torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale
        bin_grads.append(g_a)

    g_mix = {
        name: sum(float(q_weights[a]) * bin_grads[a][name] for a in range(NUM_NOISE_BINS))
        for name in bin_grads[0]
    }
    decomps = [compute_adam_step_decomposition(mlp, opt, bin_grads[a], lr=lr_adam) for a in range(NUM_NOISE_BINS)]
    decomp_mix = compute_adam_step_decomposition(mlp, opt, g_mix, lr=lr_adam)

    for name in g_mix:
        weighted_sum = sum(float(q_weights[a]) * decomps[a]["delta_precond"][name] for a in range(NUM_NOISE_BINS))
        ref_t = decomp_mix["delta_precond"][name]
        lin_err = float((weighted_sum - ref_t).abs().max().item())
        rel_err = lin_err / max(float(ref_t.abs().max().item()), 1e-12)
        assert lin_err < 1e-6, f"delta_precond linearity violated on {name}: abs={lin_err}, rel={rel_err}"
        assert rel_err < 1e-6, f"delta_precond relative linearity violated on {name}: abs={lin_err}, rel={rel_err}"

    # Verify zero gradient yields delta_precond == 0 while delta_live carries stale momentum
    g_zero = {name: torch.zeros_like(t) for name, t in g_mix.items()}
    decomp_zero = compute_adam_step_decomposition(mlp, opt, g_zero, lr=lr_adam)
    mom_norms = [float(v.norm().item()) for v in decomp_zero["delta_live"].values()]
    assert max(mom_norms) > 1e-5
    for name in g_zero:
        assert float(decomp_zero["delta_precond"][name].abs().max().item()) == 0.0
        assert torch.allclose(decomp_zero["delta_live"][name], decomp_zero["delta_mom"][name], atol=1e-7)

    # Verify momentum-decomposed delta_live == delta_mom + delta_grad matches actual opt.step() (< 1e-6)
    saved_params = {n: p.detach().clone() for n, p in mlp.named_parameters()}
    saved_opt = copy.deepcopy(opt.state_dict())
    for name, p in mlp.named_parameters():
        p.grad = g_mix[name].clone()
    opt.step()
    for name, p in mlp.named_parameters():
        actual_delta = p.detach() - saved_params[name]
        recon_live = decomp_mix["delta_mom"][name] + decomp_mix["delta_grad"][name]
        assert float((recon_live - decomp_mix["delta_live"][name]).abs().max().item()) < 1e-7
        step_err = float((actual_delta - decomp_mix["delta_live"][name]).abs().max().item())
        assert step_err < 1e-6, f"Live Adam decomposition mismatch on {name}: {step_err}"

    with torch.no_grad():
        for name, p in mlp.named_parameters():
            p.copy_(saved_params[name])
            p.grad = None
    opt.load_state_dict(saved_opt)

    # 3. Verify run_inline_exp2_probe bit-for-bit RAM snapshot/restore + positive overfit signal + JVP consistency
    # Place non-zero stale gradient before probe to verify cleanup
    for name, p in mlp.named_parameters():
        p.grad = torch.ones_like(p) * 123.0

    params_before = {n: p.detach().cpu().clone() for n, p in mlp.named_parameters()}
    buffers_before = {n: b.detach().cpu().clone() for n, b in mlp.named_buffers()}
    opt_state_before = {
        id(p): {k: v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v) for k, v in st.items()}
        for p, st in opt.state.items()
    }
    was_training_before = mlp.training

    train_pool = torch.randn(32, 8, generator=gen)
    val_pool = torch.randn(32, 8, generator=gen)
    modes_v = {"band1": torch.eye(8, 4), "band2": torch.eye(8)[:, 4:]}
    noise_cfg = {
        "sigma_min": SYNTHETIC_SIGMA_MIN,
        "sigma_max": SYNTHETIC_SIGMA_MAX,
        "sigma_data": 1.0,
        "num_bins": NUM_NOISE_BINS,
        "q_type": "log_uniform",
        "w_type": "edm",
    }

    def wf_fn(sig: torch.Tensor) -> torch.Tensor:
        return weight_f("edm", "log_uniform", sig, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX)

    probe_res = run_inline_exp2_probe(
        model=mlp,
        optimizer=opt,
        opt_type="adam",
        lr=1e-4,
        train_pool=train_pool,
        val_probe_pool=val_pool,
        dist_or_mstar=None,
        modes_V=modes_v,
        noise_cfg=noise_cfg,
        w_f_fn=wf_fn,
        preregistered_interventions=[{"name": "min_snr", "q_type": "log_uniform", "w_type": "min_snr_5"}],
        probe_batch_size=16,
        eval_batch_size=16,
        seed=99,
    )

    # Bit-for-bit invariance checks
    assert mlp.training == was_training_before
    for n, p in mlp.named_parameters():
        assert p.grad is None, f"Stale gradient left on {n}"
        assert torch.equal(p.detach().cpu(), params_before[n]), f"Parameter mutated: {n}"
    for n, b in mlp.named_buffers():
        assert torch.equal(b.detach().cpu(), buffers_before[n]), f"Buffer mutated: {n}"
    for p in mlp.parameters():
        st_after = opt.state[p]
        st_bef = opt_state_before[id(p)]
        for k, vb in st_bef.items():
            va = st_after[k]
            if torch.is_tensor(vb):
                assert torch.equal(va.detach().cpu(), vb), f"Adam state tensor {k} mutated"
            else:
                assert va == vb

    # Empirical vs JVP influence finite & closely aligned at small lr=1e-4
    assert np.isfinite(probe_res["I_val_emp"]).all()
    assert np.isfinite(probe_res["I_val_jvp"]).all()
    assert np.max(np.abs(probe_res["I_val_emp"] - probe_res["I_val_jvp"])) < 1e-4
    assert probe_res["adam_precond_initialized"] is True
    assert "min_snr" in probe_res["intervention_forecasts"]
    assert np.isfinite(probe_res["intervention_forecasts"]["min_snr"]["v_hat_val_jvp"]).all()

    # 4. Rev. 4: Verify step-0 uninitialized Adam probe uses consistent steady-state Adam scaling
    # so an identity intervention (q0, w0) matches baseline v_hat_val_jvp within < 1e-6.
    fresh_opt = torch.optim.Adam(mlp.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8)
    step0_res = run_inline_exp2_probe(
        model=mlp,
        optimizer=fresh_opt,
        opt_type="adam",
        lr=1e-4,
        train_pool=train_pool,
        val_probe_pool=val_pool,
        dist_or_mstar=None,
        modes_V=modes_v,
        noise_cfg=noise_cfg,
        w_f_fn=wf_fn,
        preregistered_interventions=[{"name": "identity_baseline", "q_type": "log_uniform", "w_type": "edm"}],
        probe_batch_size=16,
        eval_batch_size=16,
        seed=101,
    )
    assert step0_res["adam_precond_initialized"] is False
    id_jvp = step0_res["intervention_forecasts"]["identity_baseline"]["v_hat_val_jvp"]
    base_jvp = step0_res["v_hat_val_jvp"]
    assert float(np.max(np.abs(id_jvp - base_jvp))) < 1e-6, (
        f"Step-0 Adam scale mismatch: max_diff={float(np.max(np.abs(id_jvp - base_jvp)))}"
    )
