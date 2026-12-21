"""Phase 2 CIFAR-10 Causal Representation-Bottleneck (M2) & Weighting (W-CIFAR) Suite.

Strictly isolated from Shift B/C locked seeds (101-103): runs ONLY on fresh disjoint
seeds (201-203) with identical BF16 training, FP32 evaluation, exact E_q[w_F] = 1
normalization over sigma in [0.004, 160.0], and offline Heun-35 + Inception/pixel
copy evaluation.

Also computes DATA 8014 / Ch. 4 Representation Geometry on unconditional CIFAR-10
denoisers:
  - Coding rate R_eps(Z_train) vs R_eps(Z_val) (sample-size matched M = min(N, 1000))
  - Effective rank r_eff(Z) across low / mid / high noise scales
  - Spontaneous 10-class MCR^2 Coding Rate Reduction Delta R_eps(Z | CIFAR-10 class)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.image_eval import coverage, inception_features, polynomial_kid
from src.data.cifar10 import build_cifar10_splits, radial_dct_modes
from src.engine.sampler import edm_sde_sample
from src.extensions.ext_rep_geometry import (
    coding_rate_bits,
    effective_rank,
    feature_nn_ratio,
    mcr2_rate_reduction,
)
from src.extensions.ext_solutions import make_schedule_wf_fn
from src.models.image_edm import EDMPrecondWrapper, UNet32, build_dit, build_unet
from src.probes.exp1_modes import evaluate_mode_risks
from src.probes.exp4_memorization import (
    calibrate_copy_detector,
    evaluate_copy_detector,
    nearest_two,
    ratios,
    sustained_onset,
)
from src.utils.noise import (
    CIFAR10_SIGMA_MAX,
    CIFAR10_SIGMA_MIN,
    NUM_NOISE_BINS,
    get_noise_bins,
    sample_sigma,
    sample_sigma_in_bin,
    weighted_loss,
)
from src.utils.seed import derive_seed, make_torch_generator, set_seed


DEFAULT_CIFAR_ROOT = Path("/lyd/code/data8014/shared_diffdyn/data/cifar10")
DEFAULT_INCEPTION_WEIGHTS = Path(
    "/afs2/202612/260010204/data8014-proj/torch_cache/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth"
)


# ---------------------------------------------------------------------------
# 1. Parameter-Matched Bottlenecked U-Net (Causal 32x32 Skip Intervention)
# ---------------------------------------------------------------------------

class BottleneckedUNet32(UNet32):
    """Exact 11.61M-parameter UNet32 with controlled bottleneck on the full-res 32x32 skip h1.

    Modes:
      - 'none'      : Standard UNet32 (identical forward pass).
      - 'zero_h1'   : Zeroes the 32x32 skip h1 into u1, forcing all information through 16x16/8x8.
      - 'drop05_h1' : Applies spatial Dropout2d(p=0.5) to h1 during training.
      - 'zero_h1_h2': Zeroes both 32x32 (h1) and 16x16 (h2) skips, forcing all info through 8x8 attn.
    """

    def __init__(self, c: int = 96, skip_mode: str = "none") -> None:
        super().__init__(c)
        if skip_mode not in ("none", "zero_h1", "drop05_h1", "zero_h1_h2"):
            raise ValueError(f"Unknown skip_mode: {skip_mode}")
        self.skip_mode = skip_mode

    def forward_with_reps(self, x: torch.Tensor, c_noise: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        t_emb = self.time_emb(c_noise)
        h0 = self.in_conv(x)
        h1 = self.d1(h0, t_emb)                 # (B, c, 32, 32)
        h2 = self.d2(self.down1(h1), t_emb)     # (B, 2c, 16, 16)
        hm = self.mid1(self.down2(h2), t_emb)   # (B, 4c, 8, 8)
        hm = self.mid_attn(hm)
        hm = self.mid2(hm, t_emb)

        h2_skip = torch.zeros_like(h2) if self.skip_mode == "zero_h1_h2" else h2
        hu2 = self.u2(torch.cat([self.up2(hm), h2_skip], dim=1), t_emb)

        if self.skip_mode in ("zero_h1", "zero_h1_h2"):
            h1_skip = torch.zeros_like(h1)
        elif self.skip_mode == "drop05_h1":
            h1_skip = F.dropout2d(h1, p=0.5, training=self.training)
        else:
            h1_skip = h1

        hu1 = self.u1(torch.cat([self.up1(hu2), h1_skip], dim=1), t_emb)
        out = self.out_conv(hu1)
        # Compact 384D representations matching DiT's 384D token dim:
        # - bottleneck_384: global average pool of 8x8 bottleneck hm (384D)
        # - preout_384    : 2x2 adaptive avg pool of 32x32 pre-output hu1 flattened (96*4 = 384D)
        reps = {
            "bottleneck_384": hm.float().mean(dim=(2, 3)),
            "preout_384": F.adaptive_avg_pool2d(hu1.float(), (2, 2)).flatten(1),
        }
        return out, reps

    def forward(self, x: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_reps(x, c_noise)
        return out


def build_cifar_arm_model(arm_arch: str, base_ch: int = 96, sigma_data: float = 1.0) -> EDMPrecondWrapper:
    key = arm_arch.strip().lower()
    if key == "unet":
        return EDMPrecondWrapper(BottleneckedUNet32(base_ch, skip_mode="none"), sigma_data)
    if key == "unet_no_skip32":
        return EDMPrecondWrapper(BottleneckedUNet32(base_ch, skip_mode="zero_h1"), sigma_data)
    if key == "unet_skip32_drop05":
        return EDMPrecondWrapper(BottleneckedUNet32(base_ch, skip_mode="drop05_h1"), sigma_data)
    if key == "unet_no_skip32_16":
        return EDMPrecondWrapper(BottleneckedUNet32(base_ch, skip_mode="zero_h1_h2"), sigma_data)
    if key == "dit":
        return build_dit(sigma_data=sigma_data)
    raise ValueError(f"Unknown arm_arch: {arm_arch}")


@torch.no_grad()
def extract_cifar_reps(
    model: EDMPrecondWrapper,
    images: torch.Tensor,
    sigmas: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Extract 384D internal representations in FP32 for U-Net (bottleneck + pre-output) or DiT (mean token)."""
    was_train = model.training
    model.eval()
    inner = model.net
    is_unet = isinstance(inner, BottleneckedUNet32)
    out_lists: dict[str, list[torch.Tensor]] = (
        {"bottleneck_384": [], "preout_384": []} if is_unet else {"tokens_384": []}
    )

    for start in range(0, len(images), batch_size):
        x = images[start : start + batch_size].to(device, dtype=torch.float32)
        s = sigmas[start : start + batch_size].to(device, dtype=torch.float32)
        c_in, _, _, c_noise = model._coeffs(s, x.ndim)
        x_in = c_in * x
        if is_unet:
            _, reps = inner.forward_with_reps(x_in, c_noise)
            for k in out_lists:
                out_lists[k].append(reps[k].cpu())
        else:
            # DiTS4 final normalized token representation before unpatch (mean over 64 tokens -> 384D)
            t_emb = inner.time_emb(c_noise)
            tokens = inner.patch_embed(x_in).flatten(2).transpose(1, 2) + inner.pos_embed
            for blk in inner.blocks:
                tokens = blk(tokens, t_emb)
            shift, scale = inner.final_ada(t_emb).chunk(2, dim=-1)
            tokens = inner.final_norm(tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            out_lists["tokens_384"].append(tokens.float().mean(dim=1).cpu())

    if was_train:
        model.train()
    return {k: torch.cat(v, dim=0) for k, v in out_lists.items()}


# ---------------------------------------------------------------------------
# 2. Exact CIFAR-10 Labels Alignment (matching build_cifar10_splits perm)
# ---------------------------------------------------------------------------

def get_cifar10_split_labels(root: Path, n_train: int, seed: int) -> dict[str, torch.Tensor]:
    from torchvision.datasets import CIFAR10

    folder = Path(root).resolve() / CIFAR10.base_folder
    tr_labels = []
    for name, _ in CIFAR10.train_list:
        with (folder / name).open("rb") as fh:
            tr_labels.extend(pickle.load(fh, encoding="latin1")["labels"])
    tr_all = torch.tensor(tr_labels, dtype=torch.long)

    perm = torch.randperm(len(tr_all), generator=make_torch_generator(derive_seed(seed, "cifar_split"), "cpu"))
    te_labels = []
    for name, _ in CIFAR10.test_list:
        with (folder / name).open("rb") as fh:
            te_labels.extend(pickle.load(fh, encoding="latin1")["labels"])
    return {
        "train": tr_all[perm[:n_train]],
        "val_target": tr_all[perm[42500:45000]],
        "test": torch.tensor(te_labels, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# 3. Fixed Stratified Eval Batches & Loss Helpers (FP32)
# ---------------------------------------------------------------------------

def _make_cifar_eval_batch(
    pool: torch.Tensor,
    n_samples: int,
    seed: int,
    tag: str,
    stratified: bool = True,
) -> dict[str, torch.Tensor]:
    gen = make_torch_generator(derive_seed(seed, tag), "cpu")
    n_tot = min(int(n_samples), len(pool))
    if stratified:
        per_bin = max(1, n_tot // NUM_NOISE_BINS)
        n_tot = per_bin * NUM_NOISE_BINS
        perm = torch.randperm(len(pool), generator=gen)[:n_tot]
        x0 = pool[perm].float()
        sig = torch.cat(
            [
                sample_sigma_in_bin(b, per_bin, CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, generator=gen, dtype=torch.float32)
                for b in range(NUM_NOISE_BINS)
            ],
            dim=0,
        )
    else:
        idx = torch.randint(0, len(pool), (n_tot,), generator=gen)
        x0 = pool[idx].float()
        sig = sample_sigma("log_uniform", n_tot, CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, generator=gen, dtype=torch.float32)
    eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32)
    return {"x0": x0, "sigma": sig, "eps": eps}


@torch.no_grad()
def _eval_cifar_loss_and_risk(
    model: EDMPrecondWrapper,
    batch: Mapping[str, torch.Tensor],
    wf_fn: Any,
    step: int,
    device: torch.device,
    micro_bs: int = 64,
    modes: Mapping[str, torch.Tensor] | None = None,
    edges: torch.Tensor | None = None,
) -> dict[str, Any]:
    was_train = model.training
    model.eval()
    x0_all, s_all, e_all = batch["x0"], batch["sigma"], batch["eps"]
    tot_wloss = 0.0
    tot_r = 0.0
    n_tot = len(x0_all)
    with torch.amp.autocast("cuda", enabled=False):
        for start in range(0, n_tot, micro_bs):
            x0 = x0_all[start : start + micro_bs].to(device, dtype=torch.float32)
            s = s_all[start : start + micro_bs].to(device, dtype=torch.float32)
            e = e_all[start : start + micro_bs].to(device, dtype=torch.float32)
            xs = x0 + s.view(-1, 1, 1, 1) * e
            _, fp = model(xs, s, return_f=True)
            wf = wf_fn(s, step).to(device, dtype=torch.float32)
            l_w = weighted_loss(None, x0, s, wf, mode="f", pred_f=fp, eps=e)
            l_u = weighted_loss(None, x0, s, torch.ones_like(s), mode="f", pred_f=fp, eps=e)
            bs = len(x0)
            tot_wloss += float(l_w.item()) * bs
            tot_r += float(l_u.item()) * bs
    out: dict[str, Any] = {
        "loss_wtrain": tot_wloss / n_tot,
        "R_unweighted": tot_r / n_tot,
    }
    if modes is not None and edges is not None:
        ev = evaluate_mode_risks(
            model,
            x0_all.to(device),
            s_all.to(device),
            e_all.to(device),
            None,
            modes,
            sigma_edges=edges.to(device),
            micro_batch_size=micro_bs,
        )
        out["R_star"] = float(ev["R_star"])
        out["R_star_low"] = float(ev["R_star_low"])
        out["R_star_mid"] = float(ev["R_star_mid"])
        out["R_star_high"] = float(ev["R_star_high"])
        for k, v in ev["E_v"].items():
            out[f"E_{k}"] = float(v)
    if was_train:
        model.train()
    return out


# ---------------------------------------------------------------------------
# 4. Offline Evaluation (KID, Coverage, Affinity, Copy Rates, Rep Geometry)
# ---------------------------------------------------------------------------

def evaluate_cifar_checkpoint_full(
    model: EDMPrecondWrapper,
    state_dict: Mapping[str, torch.Tensor],
    step: int,
    policy: str,
    arm_name: str,
    arm_arch: str,
    schedule: str,
    n_train: int,
    seed: int,
    splits: Mapping[str, Any],
    labels: Mapping[str, torch.Tensor],
    test_batch: Mapping[str, torch.Tensor],
    extractor: nn.Module,
    train_f: torch.Tensor,
    ref_f: torch.Tensor,
    calibrations: Mapping[str, Any],
    realized_fpr: Mapping[str, float],
    initial_noise: torch.Tensor,
    device: torch.device,
    n_samples: int = 5000,
    num_steps: int = 35,
    gen_bs: int = 250,
    eval_reps: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})
    model.eval()
    mean, std = splits["mean"], splits["std"]
    train_imgs = splits["train"]
    pool_size = min(n_samples, len(train_imgs), len(splits["val_cal"]), len(splits["test"]))

    # 1. Locked test denoising risk (10,000 stratified test images)
    wf_ones = lambda s, st: torch.ones_like(s)
    r_te = _eval_cifar_loss_and_risk(model, test_batch, wf_ones, step, device, micro_bs=128)

    # 2. Heun-35 sampling (69 NFE) using paired initial noise
    gen = make_torch_generator(derive_seed(seed, "cifar_ext_heun"), "cpu")
    samples = edm_sde_sample(
        model, n_samples, (3, 32, 32), CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX,
        num_steps=num_steps, S_churn=0.0, device=device, generator=gen,
        batch_size=gen_bs, initial_noise=initial_noise,
    ).cpu()

    sample_f = inception_features(samples, mean, std, extractor, device, batch_size=128)
    d_train, _ = nearest_two(sample_f, train_f[:pool_size], device, cosine=True)
    d_ref, _ = nearest_two(sample_f, ref_f[:pool_size], device, cosine=True)
    affinity = float(((d_train[:, 0] < d_ref[:, 0]).float() + 0.5 * (d_train[:, 0] == d_ref[:, 0])).mean().item())

    row: dict[str, Any] = {
        "arm": arm_name,
        "arch": arm_arch,
        "schedule": schedule,
        "n_train": n_train,
        "seed": seed,
        "policy": policy,
        "ckpt_step": int(step),
        "R_test": float(r_te["R_unweighted"]),
        "kid": float(polynomial_kid(sample_f, ref_f, device)),
        "coverage_k5": float(coverage(sample_f, ref_f, device)),
        "train_affinity": affinity,
        "affinity_pool_size": pool_size,
    }
    for key, query, pool in (("pixel", samples, train_imgs), ("inception", sample_f, train_f)):
        stats = evaluate_copy_detector(query, pool, calibrations[key], device, cosine=(key == "inception"))
        row.update({f"{key}_{k}": v for k, v in stats.items()})
        row[f"{key}_realized_test_fpr"] = float(realized_fpr[key])

    # 3. Prof. Yi Ma DATA 8014 Representation Geometry (Sample-size matched train vs val + 10-class MCR^2!)
    rep_rows: list[dict[str, Any]] = []
    if eval_reps:
        m_match = min(len(train_imgs), 1000)
        g_rep = make_torch_generator(derive_seed(seed, "cifar_rep_geom"), "cpu")
        x_tr_m = train_imgs[:m_match]
        x_va_m = splits["val_target"][:m_match]
        y_tr_m = labels["train"][:m_match]
        y_va_m = labels["val_target"][:m_match]
        for b_id, b_lbl in ((1, "low"), (4, "mid"), (8, "high")):
            sb = sample_sigma_in_bin(b_id, m_match, CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, generator=g_rep)
            eps_m = torch.randn(x_tr_m.shape, generator=g_rep)
            xs_tr = x_tr_m + sb.view(-1, 1, 1, 1) * eps_m
            xs_va = x_va_m + sb.view(-1, 1, 1, 1) * eps_m
            reps_tr = extract_cifar_reps(model, xs_tr, sb, device)
            reps_va = extract_cifar_reps(model, xs_va, sb, device)
            for layer_name in reps_tr:
                z_tr = reps_tr[layer_name]
                z_va = reps_va[layer_name]
                m_tr = mcr2_rate_reduction(z_tr, y_tr_m, eps=0.5, unit_norm=True)
                m_va = mcr2_rate_reduction(z_va, y_va_m, eps=0.5, unit_norm=True)
                rk_tr = effective_rank(z_tr, unit_norm=True, center=True)
                rk_va = effective_rank(z_va, unit_norm=True, center=True)
                rep_rows.append(
                    {
                        "arm": arm_name, "arch": arm_arch, "schedule": schedule,
                        "n_train": n_train, "seed": seed, "policy": policy, "ckpt_step": int(step),
                        "layer": layer_name, "regime": b_lbl, "bin": b_id,
                        "R_eps_train": m_tr["R_eps"], "R_eps_val": m_va["R_eps"],
                        "delta_R_tv": m_tr["R_eps"] - m_va["R_eps"],
                        "Delta_R_mcr2_train": m_tr["Delta_R"], "Delta_R_mcr2_val": m_va["Delta_R"],
                        "eff_rank_train": rk_tr, "eff_rank_val": rk_va,
                        "delta_rank_tv": rk_tr - rk_va,
                        "feat_nn_ratio_val": feature_nn_ratio(z_va, z_tr, exclude_self=False),
                    }
                )
    return row, rep_rows


# ---------------------------------------------------------------------------
# 5. Main Training & Evaluation Runner for One CIFAR-10 Arm
# ---------------------------------------------------------------------------

def run_cifar_arm(
    arm_name: str,
    arm_arch: str,
    schedule: str,
    n_train: int,
    seed: int,
    device: torch.device,
    out_dir: Path,
    cifar_root: Path = DEFAULT_CIFAR_ROOT,
    inception_weights: Path = DEFAULT_INCEPTION_WEIGHTS,
    total_steps: int = 50000,
    eval_early_stop: bool = True,
    n_samples: int = 5000,
) -> None:
    if seed in (0, 101, 102, 103):
        raise ValueError(f"Refusing to run Phase 2 extension on locked Shift B/C seed {seed}! Use seeds >= 201.")
    run_dir = out_dir / f"{arm_name}_n{n_train}_seed{seed}"
    done_marker = run_dir / "summary.json"
    if done_marker.exists():
        print(f"[CIFAR] Skipping already completed {run_dir.name}", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    set_seed(seed)

    splits = build_cifar10_splits(cifar_root, n_train=n_train, seed=seed, include_test=True)
    labels = get_cifar10_split_labels(cifar_root, n_train=n_train, seed=seed)
    modes = radial_dct_modes(device)
    edges = get_noise_bins(CIFAR10_SIGMA_MIN, CIFAR10_SIGMA_MAX, NUM_NOISE_BINS)[0]

    # Fixed validation & fixed train-loss batches (250 images stratified, matching Shift B/C)
    vt_batch = _make_cifar_eval_batch(splits["val_target"], 250, seed, "cifar_ext_vt", stratified=True)
    tr_batch = _make_cifar_eval_batch(splits["train"], min(250, n_train), seed, "cifar_ext_tr", stratified=True)
    test_batch = _make_cifar_eval_batch(splits["test"], 10000, seed, "cifar_ext_test", stratified=True)

    set_seed(derive_seed(seed, "cifar_model_init"))
    model = build_cifar_arm_model(arm_arch, base_ch=96, sigma_data=1.0).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    wf_fn = make_schedule_wf_fn(
        schedule, total_steps=total_steps, sigma_min=CIFAR10_SIGMA_MIN, sigma_max=CIFAR10_SIGMA_MAX, sigma_data=1.0
    )
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.9, 0.999), eps=1e-8)

    train_gpu = splits["train"].to(device, dtype=torch.float32)
    tgen = torch.Generator(device=device).manual_seed(derive_seed(seed, "cifar_train_loop"))
    log_lo, log_hi = math.log(CIFAR10_SIGMA_MIN), math.log(CIFAR10_SIGMA_MAX)

    # Online causal early-stopping tracker
    canon_steps: list[int] = []
    val_losses: list[float] = []
    tr_losses: list[float] = []
    hist_rows: list[dict[str, Any]] = []

    best_val_loss = float("inf")
    best_val_step = 0
    best_val_state: dict[str, torch.Tensor] | None = None
    recent_states: dict[int, dict[str, torch.Tensor]] = {}
    tau_cand_step: int | None = None
    tau_cand_trig: int | None = None
    tau_cand_state: dict[str, torch.Tensor] | None = None
    val_min_causal_step: int | None = None
    val_min_causal_state: dict[str, torch.Tensor] | None = None

    def _clone_cpu() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _log_canon(step_val: int) -> None:
        nonlocal best_val_loss, best_val_step, best_val_state
        nonlocal tau_cand_step, tau_cand_trig, tau_cand_state
        nonlocal val_min_causal_step, val_min_causal_state

        ev_v = _eval_cifar_loss_and_risk(
            model, vt_batch, wf_fn, step_val, device, micro_bs=50,
            modes=(modes if step_val in (0, 2000, 10000, 25000, total_steps) else None),
            edges=edges,
        )
        ev_t = _eval_cifar_loss_and_risk(model, tr_batch, wf_fn, step_val, device, micro_bs=50)
        vl = float(ev_v["R_unweighted"])  # Use unweighted R_val so annealing schedules compare apples-to-apples!
        tl = float(ev_t["R_unweighted"])
        canon_steps.append(step_val)
        val_losses.append(vl)
        tr_losses.append(tl)
        hist_rows.append({"step": step_val, "val_R": vl, "train_R": tl, "val_wloss": ev_v["loss_wtrain"]})

        if eval_early_stop:
            st = _clone_cpu()
            recent_states[step_val] = st
            for old_s in list(recent_states.keys()):
                if old_s < step_val - 1500:
                    del recent_states[old_s]
            if vl < best_val_loss:
                best_val_loss = vl
                best_val_step = step_val
                best_val_state = st
            if tau_cand_step is None and len(canon_steps) >= 4:
                det = [False]
                for i in range(1, len(canon_steps)):
                    det.append((val_losses[i] > val_losses[i - 1]) and (tr_losses[i] < tr_losses[i - 1]))
                onset = sustained_onset(canon_steps, det, consecutive=3, cadence=500)
                if onset is not None:
                    tau_cand_step = int(onset)
                    tau_cand_trig = int(step_val)
                    tau_cand_state = copy.deepcopy(recent_states[onset])
                    val_min_causal_step = int(best_val_step)
                    val_min_causal_state = copy.deepcopy(best_val_state)

    print(
        f"[CIFAR] Start {run_dir.name} ({arm_arch}, {n_params/1e6:.2f}M, sched={schedule}, N={n_train}) on {device}",
        flush=True,
    )
    _log_canon(0)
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

        if step % 500 == 0:
            _log_canon(step)
        if step % 10000 == 0:
            print(
                f"  [{run_dir.name}] step {step}/{total_steps} ({time.time()-t0:.1f}s) "
                f"val_R={val_losses[-1]:.4f} tr_R={tr_losses[-1]:.4f} tau_cand={tau_cand_step}",
                flush=True,
            )

    final_state = _clone_cpu()
    pd.DataFrame(hist_rows).to_csv(run_dir / "train_history.csv", index=False)

    # Prepare offline InceptionV3 evaluator & copy calibrations once per run
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    extractor = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"], str(inception_weights)).eval().to(device)
    mean, std = splits["mean"], splits["std"]
    train_f = inception_features(splits["train"], mean, std, extractor, device, batch_size=128)
    val_f = inception_features(splits["val_cal"], mean, std, extractor, device, batch_size=128)
    ref_f = inception_features(splits["test"][:n_samples], mean, std, extractor, device, batch_size=128)
    test_f_all = inception_features(splits["test"], mean, std, extractor, device, batch_size=128)

    full_pools = {"pixel": splits["train"], "inception": train_f}
    val_pools = {"pixel": splits["val_cal"], "inception": val_f}
    calibrations = {
        key: calibrate_copy_detector(
            full_pools[key], val_pools[key], device,
            make_torch_generator(derive_seed(seed, "cifar_planted_copies"), "cpu"),
            cosine=(key == "inception"),
        )
        for key in full_pools
    }
    realized_fpr = {}
    for key, tq in (("pixel", splits["test"]), ("inception", test_f_all)):
        td, _ = nearest_two(tq, full_pools[key], device, cosine=(key == "inception"))
        realized_fpr[key] = float((ratios(td) <= calibrations[key].threshold).float().mean().item())

    init_gen = make_torch_generator(derive_seed(seed, "cifar_ext_init_noise"), "cpu")
    initial_noise = torch.randn(n_samples, 3, 32, 32, generator=init_gen)

    # Evaluate final_50k (+ causal early-stopped checkpoints when enabled!)
    policies_to_eval: list[tuple[str, int, dict[str, torch.Tensor]]] = [("final_50k", total_steps, final_state)]
    if eval_early_stop:
        if tau_cand_state is not None and tau_cand_step is not None and tau_cand_step < total_steps:
            policies_to_eval.append(("stop_tau_cand", tau_cand_step, tau_cand_state))
        if best_val_state is not None and best_val_step < total_steps:
            policies_to_eval.append(("stop_val_min_50k", best_val_step, best_val_state))

    eval_rows: list[dict[str, Any]] = []
    rep_rows_all: list[dict[str, Any]] = []
    for pol_name, ckpt_step, state in policies_to_eval:
        row, rrows = evaluate_cifar_checkpoint_full(
            model, state, ckpt_step, pol_name, arm_name, arm_arch, schedule, n_train, seed,
            splits, labels, test_batch, extractor, train_f, ref_f, calibrations, realized_fpr,
            initial_noise, device, n_samples=n_samples, num_steps=35, gen_bs=250,
            eval_reps=(pol_name in ("final_50k", "stop_tau_cand", "stop_val_min_50k")),
        )
        row["params"] = n_params
        row["tau_cand"] = tau_cand_step
        row["tau_cand_trigger"] = tau_cand_trig
        row["best_val_step"] = best_val_step
        row["elapsed_s"] = round(time.time() - t0, 1)
        eval_rows.append(row)
        rep_rows_all.extend(rrows)
        print(
            f"  [EVAL {run_dir.name} | {pol_name:16s} @ {ckpt_step:5d}] "
            f"KID={row['kid']:.4f} Cov={100*row['coverage_k5']:.1f}% "
            f"PixCopy={100*row['pixel_copy_rate']:.2f}% (uniq={row['pixel_copy_unique_fraction']:.2f}) "
            f"Aff={row['train_affinity']:.3f} R_test={row['R_test']:.4f}",
            flush=True,
        )

    pd.DataFrame(eval_rows).to_csv(run_dir / "eval_metrics.csv", index=False)
    pd.DataFrame(rep_rows_all).to_csv(run_dir / "rep_geometry.csv", index=False)
    done_marker.write_text(json.dumps({"rows": eval_rows}, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm-name", required=True)
    p.add_argument("--arch", required=True, choices=["unet", "unet_no_skip32", "unet_skip32_drop05", "unet_no_skip32_16", "dit"])
    p.add_argument("--schedule", default="edm", choices=["edm", "min_snr_5", "floored_msnr", "annealed_msnr"])
    p.add_argument("--n-train", type=int, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results/ext_cifar")
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--no-early-stop", action="store_true")
    p.add_argument("--n-samples", type=int, default=5000)
    args = p.parse_args()

    dev = torch.device(args.device)
    for s in args.seeds:
        run_cifar_arm(
            arm_name=args.arm_name,
            arm_arch=args.arch,
            schedule=args.schedule,
            n_train=args.n_train,
            seed=int(s),
            device=dev,
            out_dir=args.out,
            total_steps=args.steps,
            eval_early_stop=(not args.no_early_stop),
            n_samples=args.n_samples,
        )


if __name__ == "__main__":
    main()
