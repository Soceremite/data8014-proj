"""Experiment 1 exact ODE/GD trajectory baseline & inline FP32 Exp 2 probe audit utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.data.synthetic import build_synthetic_splits, make_synthetic_distribution
from src.models import M1LinearDenoiser, M2aFixedHermiteDenoiser
from src.probes.exp1_modes import extract_acquisition_times
from src.theory.ode_solver import (
    compute_moments,
    dR_star_dtau,
    evaluate_trajectory_risk,
    solve_gd_trajectory,
    solve_ode_trajectory,
)
from src.utils.noise import (
    NUM_NOISE_BINS,
    SYNTHETIC_SIGMA_MAX,
    SYNTHETIC_SIGMA_MIN,
    c_out,
    c_skip,
    f_target,
    get_noise_bins,
    q_bin_probs,
    sample_sigma_in_bin,
    weight_f,
)
from src.utils.seed import derive_seed, make_torch_generator


def _build_dual_res_steps(
    total_steps: int,
    log_every: int,
    early_log_phases: Sequence[Sequence[int]] | None = None,
) -> list[int]:
    """Match trainer.py's exact dual-resolution logging grid."""
    phases = sorted(((int(p[0]), max(1, int(p[1]))) for p in (early_log_phases or []) if int(p[0]) > 0), key=lambda x: x[0])
    steps: list[int] = []
    for s in range(0, int(total_steps) + 1):
        if s == 0 or s == int(total_steps) or (s % int(log_every) == 0):
            steps.append(s)
            continue
        for until_s, stride_s in phases:
            if s <= until_s:
                if s % stride_s == 0:
                    steps.append(s)
                break
    return steps


@torch.no_grad()
def compute_exact_ode_baseline(
    dist_name: str,
    model_id: str = "m1",
    seed: int = 0,
    n_train: int = 5000,
    lr: float = 0.05,
    total_steps: int = 30000,
    log_every: int = 500,
    early_log_phases: Sequence[Sequence[int]] | None = None,
    q_type: str = "log_uniform",
    w_type: str = "edm",
    n_quad_train: int = 400000,
    n_eval: int = 1024,
    device: torch.device | str = "cuda:0",
    dist_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve exact 1/(2d) ODE & discrete GD trajectories for M1 / M2a and evaluate E_v^theory(tau).

    Constructs high-precision stratified empirical training moments (H_D, b_D) and held-out
    val_target moments (H_*, b_*), solves exact ODE beta(tau) at tau = k * lr, evaluates
    through the identical squared-risk functional E_v(tau) / R_*(tau), and extracts
    3-consecutive-checkpoint acquisition times tau_i(rho).
    """
    dev = torch.device(device if (str(device) != "auto") else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    dk = dict(dist_kwargs or {})
    dk.setdefault("dim", 64)
    dk.setdefault("dist_seed", 0)
    dist = make_synthetic_distribution(dist_name, **dk)

    splits = build_synthetic_splits(
        dist=dist,
        n_train=n_train,
        seed=seed,
        n_val_probe=2000,
        n_val_target=2000,
        n_val_cal=20000,
        n_test=10000,
        max_train_pool=max(5000, int(n_train)),
        device="cpu",
        dtype=torch.float32,
    )
    train_pool = splits["train"]
    val_target_pool = splits["val_target"]
    assert train_pool is not None

    mid = model_id.strip().lower()
    if mid == "m1":
        model: torch.nn.Module = M1LinearDenoiser(
            dim=dist.dim,
            sigma_min=SYNTHETIC_SIGMA_MIN,
            sigma_max=SYNTHETIC_SIGMA_MAX,
            n_basis=NUM_NOISE_BINS,
            q_type=q_type,
            init_std=0.0,
        ).to(device=dev, dtype=torch.float64)
    elif mid == "m2a":
        pca_c, pca_l, pca_m = M2aFixedHermiteDenoiser.fit_pca(train_pool, rank=8)
        model = M2aFixedHermiteDenoiser(
            dim=dist.dim,
            rank=8,
            pca_components=pca_c,
            pca_eigenvalues=pca_l,
            pca_mean=pca_m,
            sigma_min=SYNTHETIC_SIGMA_MIN,
            sigma_max=SYNTHETIC_SIGMA_MAX,
            n_basis=NUM_NOISE_BINS,
            q_type=q_type,
            init_std=0.0,
        ).to(device=dev, dtype=torch.float64)
    else:
        raise ValueError(f"Exact ODE baseline supports 'm1' or 'm2a'; got {model_id!r}.")

    # Build high-precision stratified training moments (H_D, b_D) by streaming chunks on GPU
    # (eliminates finite-eps MC overfitting bias in b_D for P=650/810 features).
    q_probs = q_bin_probs(q_type, num_bins=NUM_NOISE_BINS).to(device=dev, dtype=torch.float64)
    per_bin_tr = max(1, int(n_quad_train) // NUM_NOISE_BINS)
    chunk_sz = 4000
    p_dim = int(model.feature_dim)  # type: ignore[attr-defined]
    h_d = torch.zeros(p_dim, p_dim, device=dev, dtype=torch.float64)
    b_d = torch.zeros(p_dim, dist.dim, device=dev, dtype=torch.float64)
    train_gpu = train_pool.to(device=dev, dtype=torch.float64)

    for b in range(NUM_NOISE_BINS):
        gen_b = make_torch_generator(derive_seed(seed, "ode_train_moments", dist.name, mid, b), "cpu")
        hb_acc = torch.zeros(p_dim, p_dim, device=dev, dtype=torch.float64)
        bb_acc = torch.zeros(p_dim, dist.dim, device=dev, dtype=torch.float64)
        remaining = per_bin_tr
        while remaining > 0:
            cur = min(chunk_sz, remaining)
            idx = torch.randint(0, train_pool.shape[0], (cur,), generator=gen_b)
            x0_b = train_gpu[idx.to(device=dev)]
            s_b = sample_sigma_in_bin(
                b, cur, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS, device=dev, generator=gen_b, dtype=torch.float64
            )
            eps_b = torch.randn((cur, dist.dim), generator=gen_b, device="cpu", dtype=torch.float32).to(device=dev, dtype=torch.float64)
            xs_b = x0_b + s_b.unsqueeze(1) * eps_b
            wf_b = weight_f(w_type, q_type, s_b, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX).to(device=dev, dtype=torch.float64)
            ft_b = f_target(x0_b, eps_b, s_b, sigma_data=1.0).to(device=dev, dtype=torch.float64)
            phi_b = model.extract_features(xs_b, s_b)  # type: ignore[operator]
            hb_c, bb_c = compute_moments(phi_b, ft_b, wf_b)
            weight_frac = float(cur) / float(per_bin_tr)
            hb_acc = hb_acc + weight_frac * hb_c
            bb_acc = bb_acc + weight_frac * bb_c
            remaining -= cur
        h_d = h_d + q_probs[b] * hb_acc
        b_d = b_d + q_probs[b] * bb_acc
    h_d = 0.5 * (h_d + h_d.T)

    # Build stratified held-out val_target evaluation batch (matching trainer.py's EXACT val_target batch!)
    per_bin_ev = max(1, min(int(n_eval), int(val_target_pool.shape[0])) // NUM_NOISE_BINS)
    eval_seed_base = derive_seed(seed, "trainer_val_target_eval")
    x0_ev_list, s_ev_list, e_ev_list, b_idx_list = [], [], [], []
    for b in range(NUM_NOISE_BINS):
        gen_e = make_torch_generator(derive_seed(eval_seed_base, "fixed_eval_bin", b), "cpu")
        idx = torch.randperm(val_target_pool.shape[0], generator=gen_e)[:per_bin_ev]
        x0_ev_list.append(val_target_pool[idx].to(device=dev, dtype=torch.float64))
        s_ev_list.append(
            sample_sigma_in_bin(
                b, per_bin_ev, SYNTHETIC_SIGMA_MIN, SYNTHETIC_SIGMA_MAX, NUM_NOISE_BINS, device=dev, generator=gen_e, dtype=torch.float64
            )
        )
        e_ev_list.append(torch.randn((per_bin_ev, dist.dim), generator=gen_e, device="cpu", dtype=torch.float32).to(device=dev, dtype=torch.float64))
        b_idx_list.append(torch.full((per_bin_ev,), b, device=dev, dtype=torch.long))

    x0_ev = torch.cat(x0_ev_list, dim=0)
    s_ev = torch.cat(s_ev_list, dim=0)
    e_ev = torch.cat(e_ev_list, dim=0)
    bin_idx_ev = torch.cat(b_idx_list, dim=0)
    xs_ev = x0_ev + s_ev.unsqueeze(1) * e_ev
    m_star_ev = dist.posterior_mean(xs_ev, s_ev).to(device=dev, dtype=torch.float64)
    cs_ev = c_skip(s_ev, sigma_data=1.0).to(device=dev, dtype=torch.float64)
    co_ev = c_out(s_ev, sigma_data=1.0).to(device=dev, dtype=torch.float64)
    w_eval_ev = 1.0 / co_ev.square()
    f_star_ev = (m_star_ev - cs_ev.unsqueeze(1) * xs_ev) / co_ev.unsqueeze(1)
    phi_ev = model.extract_features(xs_ev, s_ev)  # type: ignore[operator]
    h_star, b_star = compute_moments(phi_ev, f_star_ev, torch.ones_like(s_ev))

    steps = _build_dual_res_steps(total_steps=int(total_steps), log_every=int(log_every), early_log_phases=early_log_phases)
    taus = [float(k) * float(lr) for k in steps]

    beta0 = torch.zeros(p_dim, dist.dim, device=dev, dtype=torch.float64)
    eigs_hd = torch.linalg.eigvalsh(h_d)
    max_eig = float(eigs_hd.max().item())
    min_pos_eig = float(eigs_hd[eigs_hd > 1e-12].min().item()) if bool((eigs_hd > 1e-12).any()) else 0.0

    beta_ode = solve_ode_trajectory(h_d, b_d, beta0, taus)
    modes_v = dist.grouped_modes(device=dev, dtype=torch.float64)
    risk_ode = evaluate_trajectory_risk(
        beta_ode, phi_ev, m_star_ev, xs_ev, s_ev, cs_ev, co_ev, w_eval_ev, modes_v, bin_idx=bin_idx_ev, num_bins=NUM_NOISE_BINS
    )
    dr_dtau = dR_star_dtau(beta_ode, h_d, b_d, h_star, b_star)

    # Also compute exact discrete GD trajectory if lr < 1.9 / max_eig
    gd_stable = float(lr) * max_eig < 1.9
    gd_max_beta_diff: float | None = None
    if gd_stable:
        beta_gd = solve_gd_trajectory(h_d, b_d, beta0, lr=float(lr), steps=int(total_steps), record_steps=steps)
        gd_max_beta_diff = float((beta_gd - beta_ode).abs().max().item())

    ode_curves = {m: risk_ode["E_v"][m].detach().cpu().numpy().tolist() for m in modes_v.keys()}
    acq_times = extract_acquisition_times(ode_curves, thresholds=(0.5, 0.2), consecutive=3, steps=steps, relative=True)

    return {
        "dist": dist.name,
        "model_id": mid,
        "seed": int(seed),
        "n_train": int(n_train),
        "lr": float(lr),
        "steps": steps,
        "taus": taus,
        "H_D_max_eig": max_eig,
        "H_D_min_pos_eig": min_pos_eig,
        "H_D_cond_ratio": max_eig / max(min_pos_eig, 1e-15),
        "gd_stable": gd_stable,
        "gd_vs_ode_max_beta_diff": gd_max_beta_diff,
        "R_star": risk_ode["R_star"].detach().cpu().numpy().tolist(),
        "dR_star_dtau": dr_dtau.detach().cpu().numpy().tolist(),
        "E_v": ode_curves,
        "acquisition_times": acq_times,
    }


def audit_exp2_probes(
    run_dir: str | Path, m4_mode: bool = False, *, write_summary: bool = True,
) -> dict[str, Any]:
    """Audit all saved inline FP32 Exp 2 probe .npz files in `run_dir/probes/`."""
    run_path = Path(run_dir)
    probe_dir = run_path / "probes"
    probe_files = sorted(probe_dir.glob("probe_step_*.npz"))
    if not probe_files:
        raise FileNotFoundError(f"No probe_step_*.npz found in {probe_dir}")

    per_ckpt: list[dict[str, Any]] = []
    for pf in probe_files:
        step = int(pf.stem.split("_")[-1])
        with np.load(pf, allow_pickle=False) as d:
            i_val_emp = d["I_val_emp"]
            i_val_jvp = d["I_val_jvp"]
            i_tr_emp = d["I_train_emp"]
            dl_val_emp = d["delta_L_val_eval_emp"]
            dl_val_jvp = d["delta_L_val_eval_jvp"]
            dl_tr_emp = d["delta_L_train_eval_emp"]

            all_finite = all(
                bool(np.isfinite(d[k]).all())
                for k in ("I_val_emp", "I_val_jvp", "I_train_emp", "I_train_jvp", "v_hat_val_emp", "v_hat_val_jvp")
            )

            def _corr(a: np.ndarray, b: np.ndarray) -> float:
                af = a.reshape(-1)
                bf = b.reshape(-1)
                if np.std(af) < 1e-18 or np.std(bf) < 1e-18:
                    return 0.0
                return float(np.corrcoef(af, bf)[0, 1])

            def _cos(a: np.ndarray, b: np.ndarray) -> float:
                af = a.reshape(-1)
                bf = b.reshape(-1)
                denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
                return float(np.dot(af, bf) / denom) if denom > 1e-18 else 0.0

            abs_i = np.abs(i_val_emp)
            diag_mask = np.eye(i_val_emp.shape[1], dtype=bool)[None, :, :]
            total_mass = float(abs_i.sum())
            offdiag_frac = float(abs_i[~np.broadcast_to(diag_mask, abs_i.shape)].sum() / max(total_mass, 1e-18))

            # Negative cross-noise fraction (positive delta => harm)
            off_vals = dl_val_emp[~np.eye(dl_val_emp.shape[0], dtype=bool)]
            harm_frac = float(np.mean(off_vals > 0.0))

            # Check M4 block-diagonal structure: towers = {0,1,2}, {3,4,5,6}, {7,8,9}
            block_groups = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
            cross_tower_mask = np.array([[block_groups[b] != block_groups[a] for a in range(10)] for b in range(10)], dtype=bool)
            cross_tower_max = float(np.max(np.abs(i_val_emp[:, cross_tower_mask])))
            cross_tower_dl_max = float(np.max(np.abs(dl_val_emp[cross_tower_mask])))

            rec: dict[str, Any] = {
                "step": step,
                "all_finite": all_finite,
                "emp_vs_jvp_I_corr": _corr(i_val_emp, i_val_jvp),
                "emp_vs_jvp_I_cos": _cos(i_val_emp, i_val_jvp),
                "emp_vs_jvp_dL_corr": _corr(dl_val_emp, dl_val_jvp),
                "train_vs_val_I_cos": _cos(i_tr_emp, i_val_emp),
                "train_vs_val_dL_cos": _cos(dl_tr_emp, dl_val_emp),
                "offdiag_energy_frac": offdiag_frac,
                "offdiag_harm_frac": harm_frac,
                "cross_tower_max_I": cross_tower_max,
                "cross_tower_max_dL": cross_tower_dl_max,
                "n_interventions": int(len(d["intervention_names"])),
            }
            per_ckpt.append(rec)

    # Exclude step 0 for steady-state correlation averages (at step 0 Adam has no v_hat yet)
    nonzero = [r for r in per_ckpt if r["step"] > 0]
    ref_list = nonzero if nonzero else per_ckpt
    summary = {
        "run_dir": str(run_path),
        "n_probes": len(per_ckpt),
        "all_finite": all(r["all_finite"] for r in per_ckpt),
        "mean_emp_vs_jvp_I_corr": float(np.mean([r["emp_vs_jvp_I_corr"] for r in ref_list])),
        "mean_emp_vs_jvp_dL_corr": float(np.mean([r["emp_vs_jvp_dL_corr"] for r in ref_list])),
        "early_train_vs_val_I_cos": float(ref_list[0]["train_vs_val_I_cos"]),
        "final_train_vs_val_I_cos": float(ref_list[-1]["train_vs_val_I_cos"]),
        "mean_offdiag_energy_frac": float(np.mean([r["offdiag_energy_frac"] for r in ref_list])),
        "mean_offdiag_harm_frac": float(np.mean([r["offdiag_harm_frac"] for r in ref_list])),
        "max_cross_tower_I": float(np.max([r["cross_tower_max_I"] for r in per_ckpt])),
        "max_cross_tower_dL": float(np.max([r["cross_tower_max_dL"] for r in per_ckpt])),
        "per_ckpt": per_ckpt,
    }
    if m4_mode:
        summary["m4_zero_cross_tower_pass"] = summary["max_cross_tower_I"] < 1e-10 and summary["max_cross_tower_dL"] < 1e-10
    if write_summary:
        with (run_path / "exp2_probe_audit.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return summary
