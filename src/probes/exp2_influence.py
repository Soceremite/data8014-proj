"""Inline FP32 Exp 2 mode-resolved cross-noise influence probe & Adam preconditioner helpers.

Conforms to Rev. 3 docs/EXPERIMENTAL_SPEC.md (§1 Pitfall 3, §5.1 Test 7, §5.2, §5.3):
- Runs inline in eager mode on `model._orig_mod` strictly in FP32 (no BF16 autocast).
- Snapshots raw weights, buffers, and live optimizer state to CPU RAM and restores
  bit-for-bit in a `finally` block (leaving zero stale gradients).
- Computes pure marginal bin-a influence via frozen live Adam preconditioner
  P_tau = 1 / (sqrt(v_hat_{tau-1}) + eps), delta_theta_a^precond = -lr * P_tau * g_a,
  eliminating 90% stale-momentum contamination while separately logging momentum-decomposed
  1-step live Adam alignment.
- Evaluates empirical 10x10 total-loss and mode-resolved influence on independent paired
  `train` (fresh sigma/eps draws on D_N) and `val_probe` batches plus 10 forward-mode JVPs.
- Logs inline pre-registered (q^(1), w^(1)) intervention forecasts without saving Adam state.
"""

from __future__ import annotations

from functools import partial

import copy
import inspect
from contextlib import nullcontext
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.func import functional_call, jvp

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
    weighted_loss,
)
from src.utils.seed import derive_seed, make_torch_generator


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def _fp32_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", enabled=False)
    return nullcontext()


def _model_supports_return_f(model: torch.nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return "return_f" in sig.parameters
    except (TypeError, ValueError):
        return False


def _forward_d_and_f(
    model: torch.nn.Module,
    x_sigma: torch.Tensor,
    sigma: torch.Tensor,
    sigma_data: float = 1.0,
    params_and_buffers: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate (D_theta, F_theta) cleanly on both EDM models and simple toy modules."""
    has_ret_f = _model_supports_return_f(model)
    if params_and_buffers is None:
        if has_ret_f:
            d_out, f_out = model(x_sigma, sigma, return_f=True)
            return d_out, f_out
        d_out = model(x_sigma, sigma)
    else:
        if has_ret_f:
            d_out, f_out = functional_call(model, params_and_buffers, (x_sigma, sigma), {"return_f": True})
            return d_out, f_out
        d_out = functional_call(model, params_and_buffers, (x_sigma, sigma))

    if isinstance(d_out, tuple):
        return d_out[0], d_out[1]
    cs = c_skip(sigma, sigma_data=sigma_data).to(device=d_out.device, dtype=d_out.dtype)
    co = c_out(sigma, sigma_data=sigma_data).to(device=d_out.device, dtype=d_out.dtype)
    if cs.ndim == 1:
        shape = (-1,) + (1,) * (d_out.ndim - 1)
        cs = cs.view(shape)
        co = co.view(shape)
    f_out = (d_out - cs * x_sigma) / co.clamp_min(1e-12)
    return d_out, f_out


def _clone_obj_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_obj_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_obj_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_obj_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def snapshot_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Snapshot raw model parameters, buffers, and live optimizer state to CPU RAM."""
    raw_model = _unwrap_model(model)
    params = {name: p.detach().cpu().clone() for name, p in raw_model.named_parameters()}
    buffers = {name: b.detach().cpu().clone() for name, b in raw_model.named_buffers()}
    opt_state = _clone_obj_to_cpu(optimizer.state_dict()) if optimizer is not None else None
    return {
        "params": params,
        "buffers": buffers,
        "opt_state": opt_state,
        "was_training": raw_model.training,
    }


def restore_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    snapshot: Mapping[str, Any],
) -> None:
    """Restore model parameters, buffers, and optimizer state bit-for-bit and clear grads."""
    raw_model = _unwrap_model(model)
    with torch.no_grad():
        for name, p in raw_model.named_parameters():
            p.copy_(snapshot["params"][name].to(device=p.device, dtype=p.dtype))
            p.grad = None
        for name, b in raw_model.named_buffers():
            b.copy_(snapshot["buffers"][name].to(device=b.device, dtype=b.dtype))

    if optimizer is not None and snapshot.get("opt_state") is not None:
        optimizer.load_state_dict(copy.deepcopy(snapshot["opt_state"]))
        optimizer.zero_grad(set_to_none=True)

    if snapshot.get("was_training", True):
        raw_model.train()
    else:
        raw_model.eval()


def _param_group_map(optimizer: torch.optim.Optimizer | None) -> dict[int, dict[str, Any]]:
    if optimizer is None:
        return {}
    mapping: dict[int, dict[str, Any]] = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            mapping[id(p)] = group
    return mapping


def extract_adam_preconditioner(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    default_eps: float = 1e-8,
    default_betas: tuple[float, float] = (0.9, 0.999),
) -> dict[str, dict[str, Any]]:
    """Extract frozen live Adam preconditioner P_tau = 1 / (sqrt(v_hat_{tau-1}) + eps) per param.

    Returns a dict keyed by parameter name with:
        - P_tau: Tensor (same shape/device as param, FP32 or FP64)
        - v_hat_prev: Tensor or None
        - m_prev: Tensor
        - v_prev: Tensor
        - step_prev: int
        - beta1: float
        - beta2: float
        - eps: float
        - lr: float or None
    """
    raw_model = _unwrap_model(model)
    grp_map = _param_group_map(optimizer)
    info: dict[str, dict[str, Any]] = {}

    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        work_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        grp = grp_map.get(id(p), {})
        betas = grp.get("betas", default_betas)
        beta1 = float(betas[0])
        beta2 = float(betas[1])
        eps = float(grp.get("eps", default_eps))
        grp_lr = grp.get("lr", None)

        state = optimizer.state.get(p, {}) if optimizer is not None else {}
        step_val = state.get("step", 0)
        if isinstance(step_val, torch.Tensor):
            step_prev = int(step_val.item())
        else:
            step_prev = int(step_val)

        if step_prev >= 1 and "exp_avg_sq" in state and "exp_avg" in state:
            m_prev = state["exp_avg"].detach().to(device=p.device, dtype=work_dtype)
            v_prev = state["exp_avg_sq"].detach().to(device=p.device, dtype=work_dtype)
            bc2 = 1.0 - (beta2 ** step_prev)
            v_hat_prev = v_prev / bc2
            p_tau = 1.0 / (torch.sqrt(v_hat_prev) + eps)
        else:
            m_prev = torch.zeros_like(p, dtype=work_dtype)
            v_prev = torch.zeros_like(p, dtype=work_dtype)
            v_hat_prev = None
            p_tau = torch.ones_like(p, dtype=work_dtype)

        info[name] = {
            "P_tau": p_tau,
            "v_hat_prev": v_hat_prev,
            "m_prev": m_prev,
            "v_prev": v_prev,
            "step_prev": step_prev,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "lr": float(grp_lr) if grp_lr is not None else None,
        }
    return info


def compute_adam_step_decomposition(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    grads: Mapping[str, torch.Tensor],
    lr: float | None = None,
) -> dict[str, dict[str, torch.Tensor]]:
    """Compute frozen-preconditioner marginal step AND exact 1-step live Adam decomposition.

    For Adam (weight_decay=0, amsgrad=False), the exact live step on gradient g is:
        delta_live = delta_mom + delta_grad
    where:
        delta_mom  = -lr * (beta1 * m_{t-1} / (1 - beta1^t)) / (sqrt(v_hat_t) + eps)
        delta_grad = -lr * ((1 - beta1) * g / (1 - beta1^t)) / (sqrt(v_hat_t) + eps)
    while the frozen-preconditioner marginal step (linear in g, zero momentum contamination) is:
        delta_precond = -lr * P_tau * g.
    """
    adam_info = extract_adam_preconditioner(model, optimizer)
    delta_precond: dict[str, torch.Tensor] = {}
    delta_live: dict[str, torch.Tensor] = {}
    delta_mom: dict[str, torch.Tensor] = {}
    delta_grad: dict[str, torch.Tensor] = {}

    for name, st in adam_info.items():
        if name not in grads:
            continue
        g = grads[name]
        work_dtype = st["P_tau"].dtype
        g_w = g.detach().to(device=st["P_tau"].device, dtype=work_dtype)
        eff_lr = float(lr) if lr is not None else float(st["lr"] if st["lr"] is not None else 1e-3)

        d_pre = -eff_lr * st["P_tau"] * g_w

        t_next = st["step_prev"] + 1
        beta1 = st["beta1"]
        beta2 = st["beta2"]
        eps = st["eps"]
        bc1 = 1.0 - (beta1 ** t_next)
        bc2 = 1.0 - (beta2 ** t_next)

        v_next = beta2 * st["v_prev"] + (1.0 - beta2) * g_w.square()
        denom = torch.sqrt(v_next / bc2) + eps

        d_mom = -eff_lr * (beta1 * st["m_prev"] / bc1) / denom
        d_grd = -eff_lr * ((1.0 - beta1) * g_w / bc1) / denom
        d_liv = d_mom + d_grd

        delta_precond[name] = d_pre
        delta_mom[name] = d_mom
        delta_grad[name] = d_grd
        delta_live[name] = d_liv

    return {
        "delta_precond": delta_precond,
        "delta_live": delta_live,
        "delta_mom": delta_mom,
        "delta_grad": delta_grad,
    }


def _as_column_basis(v: torch.Tensor, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    vt = v.to(device=device, dtype=dtype)
    if vt.ndim == 1:
        return vt.unsqueeze(1)
    if vt.shape[0] == dim:
        return vt
    if vt.shape[1] == dim:
        return vt.t().contiguous()
    raise ValueError(f"Mode basis shape {tuple(vt.shape)} incompatible with dim={dim}")


def _resolve_m_star(
    dist_or_mstar: Any,
    x_sigma: torch.Tensor,
    sigma: torch.Tensor,
    x0: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Return (target_x0_space, has_exact_mstar)."""
    if dist_or_mstar is None:
        return x0, False
    if hasattr(dist_or_mstar, "posterior_mean") and callable(dist_or_mstar.posterior_mean):
        return dist_or_mstar.posterior_mean(x_sigma, sigma).to(device=x0.device, dtype=x0.dtype), True
    if callable(dist_or_mstar):
        return dist_or_mstar(x_sigma, sigma).to(device=x0.device, dtype=x0.dtype), True
    return x0, False


def _sample_from_pool(
    pool: torch.Tensor | None,
    n: int,
    dist_or_mstar: Any,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if pool is None:
        if hasattr(dist_or_mstar, "sample") and callable(dist_or_mstar.sample):
            return dist_or_mstar.sample(n, generator=generator, device=device, dtype=dtype)
        raise ValueError("train_pool is None and dist_or_mstar has no .sample() method.")
    pool_n = pool.shape[0]
    if n == pool_n:
        return pool.to(device=device, dtype=dtype)
    idx = torch.randint(0, pool_n, (n,), generator=generator, device="cpu")
    return pool[idx.to(pool.device)].to(device=device, dtype=dtype)


def _build_eval_bins(
    pool: torch.Tensor | None,
    n_per_bin: int,
    num_bins: int,
    sigma_min: float,
    sigma_max: float,
    sigma_data: float,
    dist_or_mstar: Any,
    w_f_fn: Callable[[torch.Tensor], torch.Tensor],
    seed_base: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, torch.Tensor]]:
    """Build deterministic paired evaluation batches for all 10 noise bins."""
    batches: list[dict[str, torch.Tensor]] = []
    for b in range(num_bins):
        gen = make_torch_generator(derive_seed(seed_base, "eval_bin", b), "cpu")
        x0_b = _sample_from_pool(pool, n_per_bin, dist_or_mstar, gen, device=device, dtype=dtype)
        sigma_b = sample_sigma_in_bin(
            b,
            n_per_bin,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            num_bins=num_bins,
            device=device,
            generator=gen,
            dtype=dtype,
        )
        eps_b = torch.randn(x0_b.shape, generator=gen, device="cpu", dtype=dtype).to(device=device)
        s_view = sigma_b.view(-1, *([1] * (x0_b.ndim - 1)))
        x_sigma_b = x0_b + s_view * eps_b

        m_star_b, has_mstar = _resolve_m_star(dist_or_mstar, x_sigma_b, sigma_b, x0_b)
        f_targ_b = f_target(x0_b, eps_b, sigma_b, sigma_data=sigma_data).to(device=device, dtype=dtype)
        if has_mstar:
            cs_b = c_skip(sigma_b, sigma_data=sigma_data).to(device=device, dtype=dtype).view(
                -1, *([1] * (x0_b.ndim - 1))
            )
            co_b = c_out(sigma_b, sigma_data=sigma_data).to(device=device, dtype=dtype).view(
                -1, *([1] * (x0_b.ndim - 1))
            )
            f_star_b = (m_star_b - cs_b * x_sigma_b) / co_b.clamp_min(1e-12)
        else:
            f_star_b = f_targ_b

        wf_b = w_f_fn(sigma_b).to(device=device, dtype=dtype).reshape(-1)
        batches.append(
            {
                "x0": x0_b,
                "sigma": sigma_b,
                "eps": eps_b,
                "x_sigma": x_sigma_b,
                "target": m_star_b,
                "f_target": f_targ_b,
                "f_star": f_star_b,
                "w_f": wf_b,
            }
        )
    return batches


def _evaluate_batches_vector(
    model: torch.nn.Module,
    val_batches: Sequence[Mapping[str, torch.Tensor]],
    train_batches: Sequence[Mapping[str, torch.Tensor]],
    mode_names: Sequence[str],
    mode_mats: Sequence[torch.Tensor],
    sigma_data: float,
    params_and_buffers: dict[str, torch.Tensor] | None = None,
    micro_batch_size: int | None = None,
) -> torch.Tensor:
    """Pure functional evaluator returning concatenated metrics for all bins/modes/splits.

    Layout of returned 1D vector (num_bins = B, num_modes = M):
      [0 : B]                     -> val L_eval (w_eval=1/c_out^2, using f_star/f_target)
      [B : 2B]                    -> val L_wtrain (w_train-weighted denoising loss)
      [2B : 3B]                   -> train L_eval
      [3B : 4B]                   -> train L_wtrain
      [4B : 4B + M*B]             -> val Q_vb flattened (M, B)
      [4B + M*B : 4B + 2*M*B]     -> train Q_vb flattened (M, B)
    """
    num_bins = len(val_batches)
    num_modes = len(mode_names)

    def _eval_split(
        batches: Sequence[Mapping[str, torch.Tensor]],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]]]:
        l_eval_list: list[torch.Tensor] = []
        l_wtr_list: list[torch.Tensor] = []
        q_modes: list[list[torch.Tensor]] = [[] for _ in range(num_modes)]
        for b in range(num_bins):
            bat = batches[b]
            micro_bs = micro_batch_size or len(bat["x_sigma"])
            outputs = [
                _forward_d_and_f(model, x, s, sigma_data, params_and_buffers)
                for x, s in zip(bat["x_sigma"].split(micro_bs), bat["sigma"].split(micro_bs), strict=True)
            ]
            d_pred, f_pred = (torch.cat(parts) for parts in zip(*outputs, strict=True))
            # Exact 1/(2d) F-space evaluation loss (w_eval = 1/c_out^2 => w_F_eval == 1)
            sq_eval = (f_pred - bat["f_star"]).square().flatten(1).mean(dim=1)
            l_eval = (0.5 * sq_eval).mean()
            # Exact 1/(2d) w_train-weighted denoising loss
            sq_den = (f_pred - bat["f_target"]).square().flatten(1).mean(dim=1)
            l_wtr = (0.5 * bat["w_f"] * sq_den).mean()

            l_eval_list.append(l_eval)
            l_wtr_list.append(l_wtr)

            err = (d_pred - bat["target"]).reshape(d_pred.shape[0], -1)
            for m_idx, v_col in enumerate(mode_mats):
                proj = err @ v_col
                q_modes[m_idx].append((proj.square().mean(dim=1)).mean())
        return l_eval_list, l_wtr_list, q_modes

    val_le, val_lw, val_q = _eval_split(val_batches)
    tr_le, tr_lw, tr_q = _eval_split(train_batches)

    parts: list[torch.Tensor] = [
        torch.stack(val_le),
        torch.stack(val_lw),
        torch.stack(tr_le),
        torch.stack(tr_lw),
    ]
    if num_modes > 0:
        parts.append(torch.stack([torch.stack(row) for row in val_q]).reshape(-1))
        parts.append(torch.stack([torch.stack(row) for row in tr_q]).reshape(-1))
    return torch.cat(parts, dim=0)


def _unpack_eval_vector(
    vec: torch.Tensor,
    num_bins: int,
    mode_names: Sequence[str],
) -> dict[str, Any]:
    arr = vec.detach().cpu().numpy().astype(np.float64)
    m = len(mode_names)
    b = num_bins
    val_le = arr[0:b]
    val_lw = arr[b : 2 * b]
    tr_le = arr[2 * b : 3 * b]
    tr_lw = arr[3 * b : 4 * b]
    val_q = arr[4 * b : 4 * b + m * b].reshape(m, b) if m > 0 else np.zeros((0, b), dtype=np.float64)
    tr_q = arr[4 * b + m * b : 4 * b + 2 * m * b].reshape(m, b) if m > 0 else np.zeros((0, b), dtype=np.float64)
    return {
        "val_L_eval": val_le,
        "val_L_wtrain": val_lw,
        "train_L_eval": tr_le,
        "train_L_wtrain": tr_lw,
        "val_Q": {name: val_q[i] for i, name in enumerate(mode_names)},
        "train_Q": {name: tr_q[i] for i, name in enumerate(mode_names)},
        "val_Q_arr": val_q,
        "train_Q_arr": tr_q,
    }


def _compute_loss_grad_dict(
    model: torch.nn.Module,
    x0: torch.Tensor,
    sigma: torch.Tensor,
    eps: torch.Tensor,
    w_f_vals: torch.Tensor,
    sigma_data: float,
    micro_bs: int | None = None,
    use_target_f: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact FP32 parameter gradients with optional microbatch accumulation."""
    raw_model = _unwrap_model(model)
    n_total = x0.shape[0]
    mbs = n_total if (micro_bs is None or micro_bs <= 0 or micro_bs >= n_total) else int(micro_bs)

    named_trainable = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
    for _, p in named_trainable:
        p.grad = None

    for start in range(0, n_total, mbs):
        end = min(start + mbs, n_total)
        x0_m = x0[start:end]
        s_m = sigma[start:end]
        e_m = eps[start:end]
        wf_m = w_f_vals[start:end]
        s_view = s_m.view(-1, *([1] * (x0_m.ndim - 1)))
        xs_m = x0_m + s_view * e_m

        _, f_pred = _forward_d_and_f(raw_model, xs_m, s_m, sigma_data=sigma_data)
        if use_target_f is None:
            loss_sum = weighted_loss(
                pred_x0=None,
                x0=x0_m,
                sigma=s_m,
                w_f=wf_m,
                mode="f",
                pred_f=f_pred,
                eps=e_m,
                sigma_data=sigma_data,
                reduction="sum",
            )
        else:
            ft_m = use_target_f[start:end]
            sq = (f_pred - ft_m).square().flatten(1).mean(dim=1)
            loss_sum = (0.5 * wf_m * sq).sum()

        (loss_sum / float(n_total)).backward()

    grads: dict[str, torch.Tensor] = {}
    for name, p in named_trainable:
        if p.grad is None:
            grads[name] = torch.zeros_like(p)
        else:
            grads[name] = p.grad.detach().clone()
            p.grad = None
    return grads


def _inner_product_dicts(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> float:
    total = 0.0
    for k, va in a.items():
        if k in b:
            total += float((va.to(torch.float64) * b[k].to(torch.float64)).sum().item())
    return total


def _norm_dict(a: Mapping[str, torch.Tensor]) -> float:
    return float(np.sqrt(max(_inner_product_dicts(a, a), 0.0)))


def _cosine_dicts(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> float:
    na = _norm_dict(a)
    nb = _norm_dict(b)
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return _inner_product_dicts(a, b) / (na * nb)


def run_inline_exp2_probe(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    opt_type: str,
    lr: float,
    train_pool: torch.Tensor | None,
    val_probe_pool: torch.Tensor,
    dist_or_mstar: Any,
    modes_V: Mapping[str, torch.Tensor],
    noise_cfg: Mapping[str, Any],
    w_f_fn: Callable[[torch.Tensor], torch.Tensor],
    preregistered_interventions: Sequence[Mapping[str, Any]] | None = None,
    probe_batch_size: int = 512,
    probe_micro_bs: int | None = None,
    eval_batch_size: int | None = None,
    seed: int = 0,
    eval_micro_bs: int | None = None,
) -> dict[str, Any]:
    """Run inline FP32 Exp 2 cross-noise influence probe with RAM snapshot/restore.

    Args:
        model: Denoiser model (automatically unwraps `model._orig_mod`).
        optimizer: Live optimizer (Adam/AdamW/SGD/None).
        opt_type: Optimizer family string ('adam', 'adamw', 'sgd', 'full_gd', 'gd').
        lr: Current learning rate eta.
        train_pool: Active training dataset D_N (or None when N=inf population stream).
        val_probe_pool: Disjoint `val_probe` tensor.
        dist_or_mstar: SyntheticDistribution instance, callable m_star(x_sigma, sigma), or None.
        modes_V: Dict mapping mode names to (d, r_k) orthonormal basis tensors.
        noise_cfg: Dict with keys `sigma_min`, `sigma_max`, `sigma_data`, `num_bins`,
            `q_type`, `w_type`, optional `q_probs`, `qw_target_q`.
        w_f_fn: Callable w_f_fn(sigma) returning UN-RENORMALIZED F-space weights (E_q[w_F]==1).
        preregistered_interventions: Optional sequence of intervention dicts:
            `{"name": str, "q_type": str, "w_type": str, "qw_target_q": str | None, ...}`.
        probe_batch_size: Update batch size per source bin a (default 512 synthetic / 256 CIFAR).
        probe_micro_bs: Optional microbatch size for gradient accumulation.
        eval_batch_size: Eval batch size per target bin b (defaults to min(256, len(val_probe_pool))).
        seed: Deterministic seed for probe batch sampling.

    Returns:
        Dictionary containing 10x10 empirical and JVP influence tensors (`val` and `train`),
        baseline mode/bin risks, overfitting inner products (positive = deterioration),
        Baseline 2 scalar training gradient similarity, live Adam diagnostic alignment,
        and inline pre-registered intervention forecasts.
    """
    evaluate_batches = partial(_evaluate_batches_vector, micro_batch_size=eval_micro_bs)
    raw_model = _unwrap_model(model)
    snapshot = snapshot_training_state(raw_model, optimizer)

    param_list = list(raw_model.parameters())
    device = param_list[0].device if param_list else val_probe_pool.device
    work_dtype = torch.float64 if (param_list and param_list[0].dtype == torch.float64) else torch.float32

    sigma_min = float(noise_cfg.get("sigma_min", SYNTHETIC_SIGMA_MIN))
    sigma_max = float(noise_cfg.get("sigma_max", SYNTHETIC_SIGMA_MAX))
    sigma_data = float(noise_cfg.get("sigma_data", 1.0))
    num_bins = int(noise_cfg.get("num_bins", NUM_NOISE_BINS))
    q_type = str(noise_cfg.get("q_type", "log_uniform"))
    q_probs_cfg = noise_cfg.get("q_probs", None)
    q0_probs = q_bin_probs(q_type, num_bins=num_bins, q_probs=q_probs_cfg).numpy().astype(np.float64)

    n_eval_b = (
        int(eval_batch_size)
        if eval_batch_size is not None
        else min(256, max(1, int(val_probe_pool.shape[0])))
    )
    opt_key = opt_type.strip().lower()
    is_adam = opt_key in ("adam", "adamw")

    raw_model.eval()
    try:
        with _fp32_ctx(device):
            # Ensure parameters/buffers are at least FP32 during probe (preserving FP64 tests)
            orig_params_work = {
                name: p.detach().to(device=device, dtype=work_dtype).clone()
                for name, p in raw_model.named_parameters()
            }
            buffers_work = {
                name: b.detach().to(device=device, dtype=work_dtype if b.is_floating_point() else b.dtype).clone()
                for name, b in raw_model.named_buffers()
            }
            with torch.no_grad():
                for name, p in raw_model.named_parameters():
                    p.copy_(orig_params_work[name].to(dtype=p.dtype))

            adam_info = extract_adam_preconditioner(raw_model, optimizer) if is_adam else {}

            val_batches = _build_eval_bins(
                pool=val_probe_pool,
                n_per_bin=n_eval_b,
                num_bins=num_bins,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                sigma_data=sigma_data,
                dist_or_mstar=dist_or_mstar,
                w_f_fn=w_f_fn,
                seed_base=derive_seed(seed, "exp2_val_eval"),
                device=device,
                dtype=work_dtype,
            )
            train_batches = _build_eval_bins(
                pool=train_pool,
                n_per_bin=n_eval_b,
                num_bins=num_bins,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                sigma_data=sigma_data,
                dist_or_mstar=dist_or_mstar,
                w_f_fn=w_f_fn,
                seed_base=derive_seed(seed, "exp2_train_eval"),
                device=device,
                dtype=work_dtype,
            )

            dim = int(val_batches[0]["x0"].reshape(n_eval_b, -1).shape[1])
            mode_names = list(modes_V.keys())
            mode_mats = [_as_column_basis(modes_V[name], dim=dim, device=device, dtype=work_dtype) for name in mode_names]
            num_modes = len(mode_names)

            # Baseline unchanged-parameter evaluation
            with torch.no_grad():
                base_vec = evaluate_batches(
                    raw_model,
                    val_batches,
                    train_batches,
                    mode_names,
                    mode_mats,
                    sigma_data=sigma_data,
                    params_and_buffers={**buffers_work, **orig_params_work},
                )
            base_metrics = _unpack_eval_vector(base_vec, num_bins=num_bins, mode_names=mode_names)

            # Prepare update batches for all source bins a in {0..num_bins-1}
            upd_batches: list[dict[str, torch.Tensor]] = []
            for a in range(num_bins):
                gen_u = make_torch_generator(derive_seed(seed, "exp2_update_bin", a), "cpu")
                x0_a = _sample_from_pool(
                    train_pool, int(probe_batch_size), dist_or_mstar, gen_u, device=device, dtype=work_dtype
                )
                sigma_a = sample_sigma_in_bin(
                    a,
                    int(probe_batch_size),
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                    num_bins=num_bins,
                    device=device,
                    generator=gen_u,
                    dtype=work_dtype,
                )
                eps_a = torch.randn(x0_a.shape, generator=gen_u, device="cpu", dtype=work_dtype).to(device=device)
                wf_a = w_f_fn(sigma_a).to(device=device, dtype=work_dtype).reshape(-1)
                upd_batches.append({"x0": x0_a, "sigma": sigma_a, "eps": eps_a, "w_f": wf_a})

            # Allocate 10x10 and (M, 10, 10) result arrays
            delta_L_val_eval_emp = np.zeros((num_bins, num_bins), dtype=np.float64)
            delta_L_val_wtr_emp = np.zeros((num_bins, num_bins), dtype=np.float64)
            delta_L_tr_eval_emp = np.zeros((num_bins, num_bins), dtype=np.float64)
            delta_L_tr_wtr_emp = np.zeros((num_bins, num_bins), dtype=np.float64)
            I_val_emp = np.zeros((num_modes, num_bins, num_bins), dtype=np.float64)
            I_train_emp = np.zeros((num_modes, num_bins, num_bins), dtype=np.float64)

            delta_L_val_eval_jvp = np.zeros((num_bins, num_bins), dtype=np.float64)
            delta_L_val_wtr_jvp = np.zeros((num_bins, num_bins), dtype=np.float64)
            delta_L_tr_eval_jvp = np.zeros((num_bins, num_bins), dtype=np.float64)
            delta_L_tr_wtr_jvp = np.zeros((num_bins, num_bins), dtype=np.float64)
            I_val_jvp = np.zeros((num_modes, num_bins, num_bins), dtype=np.float64)
            I_train_jvp = np.zeros((num_modes, num_bins, num_bins), dtype=np.float64)

            def _eval_fn_for_jvp(p_dict: dict[str, torch.Tensor]) -> torch.Tensor:
                return evaluate_batches(
                    raw_model,
                    val_batches,
                    train_batches,
                    mode_names,
                    mode_mats,
                    sigma_data=sigma_data,
                    params_and_buffers={**buffers_work, **p_dict},
                )

            bin_grads: list[dict[str, torch.Tensor]] = []
            for a in range(num_bins):
                ub = upd_batches[a]
                g_a = _compute_loss_grad_dict(
                    raw_model,
                    ub["x0"],
                    ub["sigma"],
                    ub["eps"],
                    ub["w_f"],
                    sigma_data=sigma_data,
                    micro_bs=probe_micro_bs,
                )
                bin_grads.append(g_a)

            trainable_names = list(bin_grads[0].keys())
            adam_precond_initialized = bool(
                is_adam and all(adam_info[name]["v_hat_prev"] is not None for name in trainable_names)
            )

            # Resolve effective preconditioner P_tau:
            # - For Adam step >= 1: use live frozen P_tau = (sqrt(v_hat_{t-1}) + eps)^-1.
            # - For Adam step == 0 (uninitialized v_hat_prev): use steady-state bin-averaged
            #   v0_est = sum_a q_a g_a^2 so baseline and intervention probes share identical Adam scale.
            eff_p_tau: dict[str, torch.Tensor] = {}
            if is_adam:
                for name in trainable_names:
                    if adam_info[name]["v_hat_prev"] is not None:
                        eff_p_tau[name] = adam_info[name]["P_tau"]
                    else:
                        v0_est = sum(float(q0_probs[a]) * bin_grads[a][name].square() for a in range(num_bins))
                        eff_p_tau[name] = 1.0 / (torch.sqrt(v0_est.clamp_min(0.0)) + adam_info[name]["eps"])

            bin_deltas: list[dict[str, torch.Tensor]] = []
            for a in range(num_bins):
                g_a = bin_grads[a]

                # Pure marginal update step delta_theta_a
                delta_a: dict[str, torch.Tensor] = {}
                for name, g_tensor in g_a.items():
                    if is_adam:
                        delta_a[name] = -float(lr) * eff_p_tau[name] * g_tensor
                    else:
                        delta_a[name] = -float(lr) * g_tensor
                bin_deltas.append(delta_a)

                # 1. Empirical finite-step change: evaluate at theta + delta_a
                perturbed_params = {
                    name: (orig_params_work[name] + delta_a[name]) if name in delta_a else orig_params_work[name]
                    for name in orig_params_work
                }
                with torch.no_grad():
                    after_vec = evaluate_batches(
                        raw_model,
                        val_batches,
                        train_batches,
                        mode_names,
                        mode_mats,
                        sigma_data=sigma_data,
                        params_and_buffers={**buffers_work, **perturbed_params},
                    )
                emp_diff = _unpack_eval_vector(after_vec - base_vec, num_bins=num_bins, mode_names=mode_names)
                delta_L_val_eval_emp[:, a] = emp_diff["val_L_eval"]
                delta_L_val_wtr_emp[:, a] = emp_diff["val_L_wtrain"]
                delta_L_tr_eval_emp[:, a] = emp_diff["train_L_eval"]
                delta_L_tr_wtr_emp[:, a] = emp_diff["train_L_wtrain"]
                if num_modes > 0:
                    I_val_emp[:, :, a] = emp_diff["val_Q_arr"]
                    I_train_emp[:, :, a] = emp_diff["train_Q_arr"]

                # 2. First-order directional derivative via 1 forward-mode JVP per source bin a
                tangents_a = {
                    name: delta_a[name] if name in delta_a else torch.zeros_like(orig_params_work[name])
                    for name in orig_params_work
                }
                _, jvp_vec = jvp(_eval_fn_for_jvp, (orig_params_work,), (tangents_a,))
                jvp_diff = _unpack_eval_vector(jvp_vec, num_bins=num_bins, mode_names=mode_names)
                delta_L_val_eval_jvp[:, a] = jvp_diff["val_L_eval"]
                delta_L_val_wtr_jvp[:, a] = jvp_diff["val_L_wtrain"]
                delta_L_tr_eval_jvp[:, a] = jvp_diff["train_L_eval"]
                delta_L_tr_wtr_jvp[:, a] = jvp_diff["train_L_wtrain"]
                if num_modes > 0:
                    I_val_jvp[:, :, a] = jvp_diff["val_Q_arr"]
                    I_train_jvp[:, :, a] = jvp_diff["train_Q_arr"]

            # Mixed-bin gradient g_bar = sum_a q_a g_a and marginal step delta_mixed = sum_a q_a delta_a
            g_mixed = {
                name: sum(float(q0_probs[a]) * bin_grads[a][name] for a in range(num_bins))
                for name in trainable_names
            }
            delta_mixed = {
                name: sum(float(q0_probs[a]) * bin_deltas[a][name] for a in range(num_bins))
                for name in trainable_names
            }

            # Exact validation gradients for overfitting diagnostic (<grad L_val, delta_theta> > 0 => deterioration!)
            val_x0_all = torch.cat([bat["x0"] for bat in val_batches], dim=0)
            val_s_all = torch.cat([bat["sigma"] for bat in val_batches], dim=0)
            val_e_all = torch.cat([bat["eps"] for bat in val_batches], dim=0)
            val_wf_all = torch.cat(
                [bat["w_f"] * (float(num_bins) * float(q0_probs[b])) for b, bat in enumerate(val_batches)],
                dim=0,
            )
            val_fstar_all = torch.cat([bat["f_star"] for bat in val_batches], dim=0)
            val_ones_all = torch.ones_like(val_wf_all)

            grad_val_wtrain = _compute_loss_grad_dict(
                raw_model,
                val_x0_all,
                val_s_all,
                val_e_all,
                val_wf_all,
                sigma_data=sigma_data,
                micro_bs=probe_micro_bs,
            )
            grad_val_weval = _compute_loss_grad_dict(
                raw_model,
                val_x0_all,
                val_s_all,
                val_e_all,
                val_ones_all,
                sigma_data=sigma_data,
                micro_bs=probe_micro_bs,
                use_target_f=val_fstar_all,
            )

            overfit_inner_wtrain = _inner_product_dicts(grad_val_wtrain, delta_mixed)
            overfit_inner_weval = _inner_product_dicts(grad_val_weval, delta_mixed)

            # Secondary live-Adam diagnostic (momentum + grad decomposition on mixed gradient)
            live_adam_diag: dict[str, float] = {}
            if is_adam:
                decomp = compute_adam_step_decomposition(raw_model, optimizer, g_mixed, lr=lr)
                d_live = decomp["delta_live"]
                d_mom = decomp["delta_mom"]
                d_grd = decomp["delta_grad"]
                live_adam_diag = {
                    "overfit_inner_wtrain_live_adam": _inner_product_dicts(grad_val_wtrain, d_live),
                    "overfit_inner_weval_live_adam": _inner_product_dicts(grad_val_weval, d_live),
                    "cos_precond_vs_live_adam": _cosine_dicts(delta_mixed, d_live),
                    "cos_precond_vs_mom": _cosine_dicts(delta_mixed, d_mom),
                    "norm_delta_precond": _norm_dict(delta_mixed),
                    "norm_delta_live_adam": _norm_dict(d_live),
                    "norm_delta_mom": _norm_dict(d_mom),
                    "norm_delta_grad_part": _norm_dict(d_grd),
                }

            # Baseline 2 scalar training gradient similarity (mean off-diagonal cosine) & scalar velocity
            off_diag_cos: list[float] = []
            for a in range(num_bins):
                for b in range(num_bins):
                    if a != b:
                        off_diag_cos.append(_cosine_dicts(bin_grads[a], bin_grads[b]))
            baseline2_mean_offdiag_cos = float(np.mean(off_diag_cos)) if off_diag_cos else 0.0
            baseline2_scalar_train_vel = float(
                np.sum(q0_probs[:, None] * q0_probs[None, :] * delta_L_tr_wtr_emp)
            )
            baseline2_train_loss = float(np.sum(q0_probs * base_metrics["train_L_wtrain"]))

            # Predicted within-run mode-risk velocity v_hat_{v,b} = sum_a q_a I_val_{v, b<-a}
            v_hat_val_emp = np.tensordot(I_val_emp, q0_probs, axes=([2], [0])) if num_modes > 0 else np.zeros((0, num_bins))
            v_hat_val_jvp = np.tensordot(I_val_jvp, q0_probs, axes=([2], [0])) if num_modes > 0 else np.zeros((0, num_bins))
            q_eval_probs = np.full((num_bins,), 1.0 / float(num_bins), dtype=np.float64)
            r_star_vel_emp = float(np.sum(q_eval_probs[:, None] * q0_probs[None, :] * delta_L_val_eval_emp))
            r_star_vel_jvp = float(np.sum(q_eval_probs[:, None] * q0_probs[None, :] * delta_L_val_eval_jvp))

            # Inline pre-registered (q^(1), w^(1)) intervention forecasts (Task 1b)
            intervention_forecasts: dict[str, dict[str, Any]] = {}
            if preregistered_interventions:
                # Baseline average squared bin gradient scale for Adam steady-state preconditioner matching
                if is_adam:
                    v_est_0_sum = 0.0
                    v_hat_prev_sum = 0.0
                    total_elems = 0
                    for name in trainable_names:
                        v0_p = sum(float(q0_probs[a]) * bin_grads[a][name].square() for a in range(num_bins))
                        v_est_0_sum += float(v0_p.to(torch.float64).sum().item())
                        vh_p = adam_info[name]["v_hat_prev"]
                        if vh_p is not None:
                            v_hat_prev_sum += float(vh_p.to(torch.float64).sum().item())
                        else:
                            v_hat_prev_sum += float(v0_p.to(torch.float64).sum().item())
                        total_elems += int(v0_p.numel())
                    noise_ratio_gamma = (v_hat_prev_sum / max(v_est_0_sum, 1e-18)) if total_elems > 0 else 1.0
                else:
                    noise_ratio_gamma = 1.0

                for iv_idx, iv in enumerate(preregistered_interventions):
                    iv_name = str(iv.get("name", f"intervention_{iv_idx}"))
                    iv_q_type = str(iv.get("q_type", q_type))
                    iv_w_type = str(iv.get("w_type", noise_cfg.get("w_type", "edm")))
                    iv_qw_target = iv.get("qw_target_q", None)
                    iv_q_probs_raw = iv.get("q_probs", None)
                    iv_qw_probs_raw = iv.get("qw_target_probs", None)
                    q1_probs = q_bin_probs(iv_q_type, num_bins=num_bins, q_probs=iv_q_probs_raw).numpy().astype(np.float64)

                    iv_bin_grads: list[dict[str, torch.Tensor]] = []
                    for a in range(num_bins):
                        ub = upd_batches[a]
                        wf1_a = weight_f(
                            w_type=iv_w_type,
                            q_type=iv_q_type,
                            sigma=ub["sigma"],
                            sigma_min=sigma_min,
                            sigma_max=sigma_max,
                            sigma_data=sigma_data,
                            qw_target_q=iv_qw_target,
                            num_bins=num_bins,
                            q_probs=iv_q_probs_raw,
                            qw_target_probs=iv_qw_probs_raw,
                        ).to(device=device, dtype=work_dtype).reshape(-1)
                        g1_a = _compute_loss_grad_dict(
                            raw_model,
                            ub["x0"],
                            ub["sigma"],
                            ub["eps"],
                            wf1_a,
                            sigma_data=sigma_data,
                            micro_bs=probe_micro_bs,
                        )
                        iv_bin_grads.append(g1_a)

                    g1_mix = {
                        name: sum(float(q1_probs[a]) * iv_bin_grads[a][name] for a in range(num_bins))
                        for name in trainable_names
                    }
                    delta1: dict[str, torch.Tensor] = {}
                    for name in trainable_names:
                        if is_adam:
                            v1_est = sum(float(q1_probs[a]) * iv_bin_grads[a][name].square() for a in range(num_bins))
                            eps_p = adam_info[name]["eps"]
                            p1_tau = 1.0 / (torch.sqrt((noise_ratio_gamma * v1_est).clamp_min(0.0)) + eps_p)
                            delta1[name] = -float(lr) * p1_tau * g1_mix[name]
                        else:
                            delta1[name] = -float(lr) * g1_mix[name]

                    # Empirical 1-step & JVP forecast for intervention (q^(1), w^(1))
                    pert1 = {
                        name: (orig_params_work[name] + delta1[name]) if name in delta1 else orig_params_work[name]
                        for name in orig_params_work
                    }
                    with torch.no_grad():
                        after1_vec = evaluate_batches(
                            raw_model,
                            val_batches,
                            train_batches,
                            mode_names,
                            mode_mats,
                            sigma_data=sigma_data,
                            params_and_buffers={**buffers_work, **pert1},
                        )
                    iv_emp = _unpack_eval_vector(after1_vec - base_vec, num_bins=num_bins, mode_names=mode_names)
                    tangents1 = {
                        name: delta1[name] if name in delta1 else torch.zeros_like(orig_params_work[name])
                        for name in orig_params_work
                    }
                    _, jvp1_vec = jvp(_eval_fn_for_jvp, (orig_params_work,), (tangents1,))
                    iv_jvp = _unpack_eval_vector(jvp1_vec, num_bins=num_bins, mode_names=mode_names)

                    intervention_forecasts[iv_name] = {
                        "q_probs": q1_probs,
                        "v_hat_val_emp": iv_emp["val_Q_arr"],
                        "v_hat_val_jvp": iv_jvp["val_Q_arr"],
                        "delta_L_val_eval_emp": iv_emp["val_L_eval"],
                        "delta_L_val_eval_jvp": iv_jvp["val_L_eval"],
                        "r_star_vel_emp": float(np.sum(q_eval_probs * iv_emp["val_L_eval"])),
                        "r_star_vel_jvp": float(np.sum(q_eval_probs * iv_jvp["val_L_eval"])),
                        "overfit_inner_weval": _inner_product_dicts(grad_val_weval, delta1),
                    }
    finally:
        restore_training_state(raw_model, optimizer, snapshot)

    edges_t, centers_t = get_noise_bins(sigma_min=sigma_min, sigma_max=sigma_max, num_bins=num_bins)
    return {
        "mode_names": mode_names,
        "adam_precond_initialized": adam_precond_initialized,
        "sigma_edges": edges_t.cpu().numpy(),
        "sigma_centers": centers_t.cpu().numpy(),
        "q_probs": q0_probs,
        "base_val_L_eval": base_metrics["val_L_eval"],
        "base_val_L_wtrain": base_metrics["val_L_wtrain"],
        "base_train_L_eval": base_metrics["train_L_eval"],
        "base_train_L_wtrain": base_metrics["train_L_wtrain"],
        "base_val_Q": base_metrics["val_Q_arr"],
        "base_train_Q": base_metrics["train_Q_arr"],
        "delta_L_val_eval_emp": delta_L_val_eval_emp,
        "delta_L_val_wtrain_emp": delta_L_val_wtr_emp,
        "delta_L_train_eval_emp": delta_L_tr_eval_emp,
        "delta_L_train_wtrain_emp": delta_L_tr_wtr_emp,
        "I_val_emp": I_val_emp,
        "I_train_emp": I_train_emp,
        "delta_L_val_eval_jvp": delta_L_val_eval_jvp,
        "delta_L_val_wtrain_jvp": delta_L_val_wtr_jvp,
        "delta_L_train_eval_jvp": delta_L_tr_eval_jvp,
        "delta_L_train_wtrain_jvp": delta_L_tr_wtr_jvp,
        "I_val_jvp": I_val_jvp,
        "I_train_jvp": I_train_jvp,
        "v_hat_val_emp": v_hat_val_emp,
        "v_hat_val_jvp": v_hat_val_jvp,
        "r_star_vel_emp": r_star_vel_emp,
        "r_star_vel_jvp": r_star_vel_jvp,
        "overfit_inner_wtrain": overfit_inner_wtrain,
        "overfit_inner_weval": overfit_inner_weval,
        "live_adam_diag": live_adam_diag,
        "baseline2_mean_offdiag_cos": baseline2_mean_offdiag_cos,
        "baseline2_scalar_train_vel": baseline2_scalar_train_vel,
        "baseline2_train_loss": baseline2_train_loss,
        "intervention_forecasts": intervention_forecasts,
    }
