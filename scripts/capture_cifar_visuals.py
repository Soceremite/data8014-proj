"""Capture real CIFAR-10 image trajectories, paired-latent copy pairs, and 384D representations for slides.

Saves compact .npz bundles into /tmp/cifar_vis_assets/ (never committed to git).
Uses the exact same seed-201 initialization, data splits, and EDM BF16 training
protocol as src/extensions/ext_cifar_solutions.py.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.cifar10 import build_cifar10_splits
from src.extensions.ext_cifar_solutions import (
    DEFAULT_CIFAR_ROOT,
    build_cifar_arm_model,
    extract_cifar_reps,
    get_cifar10_split_labels,
    _eval_cifar_loss_and_risk,
    _make_cifar_eval_batch,
)
from src.extensions.ext_solutions import make_schedule_wf_fn
from src.probes.exp4_memorization import calibrate_copy_detector, nearest_two, ratios, sustained_onset
from src.utils.noise import (
    CIFAR10_SIGMA_MAX,
    CIFAR10_SIGMA_MIN,
    NUM_NOISE_BINS,
    get_noise_bins,
    sample_sigma_in_bin,
    weighted_loss,
)
from src.utils.seed import derive_seed, make_torch_generator, set_seed


def to_uint8_img(x_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> np.ndarray:
    """Convert standardized (N, 3, 32, 32) tensor to (N, 32, 32, 3) uint8 RGB."""
    x = x_norm.detach().cpu().float() * std.view(1, 3, 1, 1) + mean.view(1, 3, 1, 1)
    x = x.clamp(0.0, 1.0)
    return (x.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)


@torch.no_grad()
def heun35_with_trajectory(
    model: torch.nn.Module,
    z0: torch.Tensor,
    device: torch.device,
    steps: int = 35,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    record_indices: tuple[int, ...] = (0, 6, 12, 18, 24, 30, 35),
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Run exact EDM Heun-35 ODE and also record denoised x0-hat & noisy x_t snapshots."""
    model.eval()
    i = torch.arange(steps, device=device, dtype=torch.float32)
    t_steps = (sigma_max ** (1.0 / rho) + i / (steps - 1) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros(1, device=device, dtype=torch.float32)])

    finals = []
    traj_xhat_all = []
    traj_xt_all = []
    rec_sigmas = np.array([float(t_steps[idx].item()) for idx in record_indices], dtype=np.float32)

    for start in range(0, len(z0), batch_size):
        x = z0[start : start + batch_size].to(device, dtype=torch.float32) * t_steps[0]
        rec_xhat = []
        rec_xt = []
        for s_idx in range(steps):
            t_cur = t_steps[s_idx]
            t_next = t_steps[s_idx + 1]
            s_vec = torch.full((len(x),), t_cur.item(), device=device, dtype=torch.float32)
            d_cur = model(x, s_vec)
            if s_idx in record_indices:
                rec_xhat.append(d_cur.cpu())
                rec_xt.append(x.cpu())
            slope_cur = (x - d_cur) / t_cur
            x_next = x + (t_next - t_cur) * slope_cur
            if t_next > 0:
                s_next = torch.full((len(x),), t_next.item(), device=device, dtype=torch.float32)
                d_next = model(x_next, s_next)
                slope_next = (x_next - d_next) / t_next
                x = x + (t_next - t_cur) * 0.5 * (slope_cur + slope_next)
            else:
                x = x_next
        if steps in record_indices:
            rec_xhat.append(x.cpu())
            rec_xt.append(x.cpu())
        finals.append(x.cpu())
        if start == 0:
            # Record trajectories for the first 16 paired images
            traj_xhat_all = torch.stack([r[:16] for r in rec_xhat], dim=1)  # (16, T, 3, 32, 32)
            traj_xt_all = torch.stack([r[:16] for r in rec_xt], dim=1)

    return torch.cat(finals, dim=0), traj_xhat_all, traj_xt_all, rec_sigmas


def capture_one(
    tag: str,
    arm_arch: str,
    schedule: str,
    n_train: int,
    seed: int,
    device: torch.device,
    out_dir: Path,
    capture_early_stop: bool = False,
    total_steps: int = 50000,
) -> None:
    out_path = out_dir / f"{tag}.npz"
    if out_path.exists():
        print(f"[VIS] Already exists: {out_path}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    set_seed(seed)

    splits = build_cifar10_splits(DEFAULT_CIFAR_ROOT, n_train=n_train, seed=seed, include_test=False)
    labels = get_cifar10_split_labels(DEFAULT_CIFAR_ROOT, n_train=n_train, seed=seed)
    mean, std = splits["mean"], splits["std"]
    vt_batch = _make_cifar_eval_batch(splits["val_target"], 250, seed, "cifar_ext_vt", stratified=True)
    tr_batch = _make_cifar_eval_batch(splits["train"], min(250, n_train), seed, "cifar_ext_tr", stratified=True)

    set_seed(derive_seed(seed, "cifar_model_init"))
    model = build_cifar_arm_model(arm_arch, base_ch=96, sigma_data=1.0).to(device)
    wf_fn = make_schedule_wf_fn(
        schedule, total_steps=total_steps, sigma_min=CIFAR10_SIGMA_MIN, sigma_max=CIFAR10_SIGMA_MAX, sigma_data=1.0
    )
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.9, 0.999), eps=1e-8)

    train_gpu = splits["train"].to(device, dtype=torch.float32)
    tgen = torch.Generator(device=device).manual_seed(derive_seed(seed, "cifar_train_loop"))
    log_lo, log_hi = math.log(CIFAR10_SIGMA_MIN), math.log(CIFAR10_SIGMA_MAX)

    canon_steps: list[int] = []
    val_losses: list[float] = []
    tr_losses: list[float] = []
    recent_states: dict[int, dict[str, torch.Tensor]] = {}
    tau_cand_step: int | None = None
    tau_cand_state: dict[str, torch.Tensor] | None = None

    def _clone_cpu() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _check_early(step_val: int) -> None:
        nonlocal tau_cand_step, tau_cand_state
        ev_v = _eval_cifar_loss_and_risk(model, vt_batch, wf_fn, step_val, device, micro_bs=50)
        ev_t = _eval_cifar_loss_and_risk(model, tr_batch, wf_fn, step_val, device, micro_bs=50)
        canon_steps.append(step_val)
        val_losses.append(float(ev_v["R_unweighted"]))
        tr_losses.append(float(ev_t["R_unweighted"]))
        if capture_early_stop and tau_cand_step is None:
            recent_states[step_val] = _clone_cpu()
            for old_s in list(recent_states.keys()):
                if old_s < step_val - 1500:
                    del recent_states[old_s]
            if len(canon_steps) >= 4:
                det = [False] + [
                    (val_losses[i] > val_losses[i - 1]) and (tr_losses[i] < tr_losses[i - 1])
                    for i in range(1, len(canon_steps))
                ]
                onset = sustained_onset(canon_steps, det, consecutive=3, cadence=500)
                if onset is not None:
                    tau_cand_step = int(onset)
                    tau_cand_state = copy.deepcopy(recent_states[onset])

    print(f"[VIS] Training {tag} ({arm_arch}, {schedule}, N={n_train}, seed={seed}) on {device}", flush=True)
    if capture_early_stop:
        _check_early(0)
    for step in range(1, total_steps + 1):
        model.train()
        idx = torch.randint(0, n_train, (128,), generator=tgen, device=device)
        x0 = train_gpu[idx]
        u = torch.rand((128,), generator=tgen, device=device)
        sig = torch.exp(log_lo + u * (log_hi - log_lo))
        eps = torch.randn(x0.shape, generator=tgen, device=device)
        xs = x0 + sig.view(-1, 1, 1, 1) * eps
        wf = wf_fn(sig, step).to(device, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, fp = model(xs, sig, return_f=True)
            loss = weighted_loss(None, x0, sig, wf, mode="f", pred_f=fp.float(), eps=eps)
        loss.backward()
        opt.step()
        if capture_early_stop and tau_cand_step is None and step % 500 == 0:
            _check_early(step)
        if step % 10000 == 0:
            print(f"  [{tag}] step {step}/{total_steps} ({time.time()-t0:.1f}s) tau_cand={tau_cand_step}", flush=True)

    final_state = _clone_cpu()

    # Shared fixed 256 initial Gaussian latents across all models!
    z_gen = make_torch_generator(20268014, "cpu")
    z0_shared = torch.randn((256, 3, 32, 32), generator=z_gen, dtype=torch.float32)

    # Pixel-space copy threshold calibrated on val_cal vs train
    tr_pix = splits["train"].float().flatten(1)
    vc_pix = splits["val_cal"].float().flatten(1)
    d_cal, _ = nearest_two(vc_pix, tr_pix, device)
    r_cal = ratios(d_cal)
    thr_pix = float(np.quantile(r_cal.numpy(), 0.01))

    # Fixed noise batches for 384D representations (mid bin 4 & low bin 1, matched M=1000)
    M = min(1000, n_train)
    rep_gen = make_torch_generator(derive_seed(seed, "vis_reps"), "cpu")
    sig_mid = sample_sigma_in_bin(4, M, CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, generator=rep_gen, dtype=torch.float32)
    sig_low = sample_sigma_in_bin(1, M, CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, generator=rep_gen, dtype=torch.float32)
    eps_tr = torch.randn((M, 3, 32, 32), generator=rep_gen, dtype=torch.float32)
    eps_va = torch.randn((M, 3, 32, 32), generator=rep_gen, dtype=torch.float32)
    x_tr = splits["train"][:M].float()
    x_va = splits["val_target"][:M].float()

    def _dump_state(state_dict: dict[str, torch.Tensor], save_file: Path, ckpt_step: int) -> None:
        model.load_state_dict(state_dict)
        model.eval()
        samples, traj_xhat, traj_xt, rec_sigmas = heun35_with_trajectory(model, z0_shared, device)
        s_pix = samples.float().flatten(1)
        dists, nn_idx = nearest_two(s_pix, tr_pix, device)
        d1, d2 = dists[:, 0], dists[:, 1]
        rat = ratios(dists).numpy()
        nn_imgs = splits["train"][nn_idx]

        # Extract 384D reps (mid & low)
        y_tr_mid = x_tr + sig_mid.view(-1, 1, 1, 1) * eps_tr
        y_va_mid = x_va + sig_mid.view(-1, 1, 1, 1) * eps_va
        y_tr_low = x_tr + sig_low.view(-1, 1, 1, 1) * eps_tr
        y_va_low = x_va + sig_low.view(-1, 1, 1, 1) * eps_va
        r_tr_mid = extract_cifar_reps(model, y_tr_mid, sig_mid, device)
        r_va_mid = extract_cifar_reps(model, y_va_mid, sig_mid, device)
        r_tr_low = extract_cifar_reps(model, y_tr_low, sig_low, device)
        r_va_low = extract_cifar_reps(model, y_va_low, sig_low, device)
        key = "tokens_384" if "tokens_384" in r_tr_mid else "bottleneck_384"

        # Convert trajectory frames to uint8
        T = traj_xhat.shape[1]
        tx_u8 = np.stack([to_uint8_img(traj_xhat[:, t], mean, std) for t in range(T)], axis=1)
        xt_u8 = np.stack([to_uint8_img(traj_xt[:, t], mean, std) for t in range(T)], axis=1)

        np.savez_compressed(
            save_file,
            ckpt_step=np.int32(ckpt_step),
            thr_pix=np.float32(thr_pix),
            samples_u8=to_uint8_img(samples, mean, std),
            nn1_u8=to_uint8_img(nn_imgs, mean, std),
            nn1_idx=nn_idx.numpy().astype(np.int32),
            d1=d1.numpy().astype(np.float32),
            d2=d2.numpy().astype(np.float32),
            ratio=rat.astype(np.float32),
            is_copy=(rat < thr_pix),
            traj_xhat_u8=tx_u8,
            traj_xt_u8=xt_u8,
            rec_sigmas=rec_sigmas,
            reps_mid_tr=r_tr_mid[key].numpy().astype(np.float32),
            reps_mid_va=r_va_mid[key].numpy().astype(np.float32),
            reps_low_tr=r_tr_low[key].numpy().astype(np.float32),
            reps_low_va=r_va_low[key].numpy().astype(np.float32),
            labels_tr=labels["train"][:M].numpy().astype(np.int32),
            labels_va=labels["val_target"][:M].numpy().astype(np.int32),
        )
        print(
            f"  [VIS] Saved {save_file.name} (step={ckpt_step}, copy_rate={100*(rat < thr_pix).mean():.1f}%, thr={thr_pix:.3f})",
            flush=True,
        )

    _dump_state(final_state, out_path, total_steps)
    if capture_early_stop and tau_cand_state is not None:
        _dump_state(tau_cand_state, out_dir / f"{tag}_tau_cand.npz", int(tau_cand_step))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--arch", required=True)
    p.add_argument("--schedule", required=True)
    p.add_argument("--n-train", type=int, required=True)
    p.add_argument("--seed", type=int, default=201)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--early-stop", action="store_true")
    p.add_argument("--total-steps", type=int, default=50000)
    p.add_argument("--out", default="/tmp/cifar_vis_assets")
    args = p.parse_args()
    capture_one(
        tag=args.tag,
        arm_arch=args.arch,
        schedule=args.schedule,
        n_train=args.n_train,
        seed=args.seed,
        device=torch.device(args.device),
        out_dir=Path(args.out),
        capture_early_stop=args.early_stop,
        total_steps=args.total_steps,
    )


if __name__ == "__main__":
    main()
