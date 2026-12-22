"""Run from the repo root with PYTHONPATH=. and one seed per process."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.run_exp import load_data
from src.engine.trainer import _build_fixed_stratified_eval_batch
from src.extensions.siyi_models import make_model, predict
from src.utils.noise import weight_f
from src.utils.seed import derive_seed, make_torch_generator, set_seed

ARMS = [
    "m3",
    "zero",
    "half",
    "double",
    "shallow",
    "narrow",
    "no_norm",
    "m1",
    "m4",
    "x0",
    "eps",
    "x0_matched",
    "eps_matched",
    "low",
    "low_first",
    "high_first",
    "minsnr",
    "slow",
    "flat",
    "steep",
    "gated",
]
BANDS = [(0, 4), (4, 16), (16, 32), (32, 64)]
OUT = Path("results/siyi_convergence")


def noise(u, name, step):
    # Same uniform quantile across runs. Piecewise log-uniform with 85/15 mass.
    if name in ("low", "low_first", "high_first"):
        low = name == "low" or ((name == "low_first") == (step <= 500))
        p = 0.85 if low else 0.15
        u = torch.where(u < p, 0.5 * u / p, 0.5 + 0.5 * (u - p) / (1 - p))
    return torch.exp(np.log(0.01) + np.log(8000.0) * u).float()


def objective(model, name, y, x, s, eps):
    if name in ("eps", "eps_matched", "x0", "x0_matched"):
        output = model.forward_F(y, s)
        is_eps = name.startswith("eps")
        mse = (output - (eps if is_eps else x)).square().mean(1)
        if name.endswith("_matched"):
            mse = mse * ((s.square() if is_eps else 1.0) / (1 + s.square()))
        return mse.mean()
    loss = (model(y, s) - x).square().mean(1) * (1 + s.square().reciprocal())
    if name == "minsnr":
        loss *= weight_f("min_snr_5", "log_uniform", s)
    return loss.mean()


def measure(delta, ideal):
    # [10 noise bins, samples per bin, 64 directions]
    energy = ideal.square().mean(1)
    gain = (delta * ideal).mean(1) / energy.clamp_min(1e-25)
    residual = (delta - gain[:, None] * ideal).square().mean(1)
    err = (delta - ideal).square().mean(1)
    return torch.stack(
        [
            torch.stack([a[:, i:j].mean(1) for i, j in BANDS])
            for a in (err, residual, energy)
        ]
    )


def run(name, seed, out):
    set_seed(seed)
    alpha = {"flat": 0.75, "steep": 2.0}.get(name, 1.5)
    data, dist = load_data({"alpha": alpha}, seed)
    arch = {"x0_matched": "x0"}.get(name, name)
    if name in ("low", "low_first", "high_first", "minsnr", "slow", "flat", "steep"):
        arch = "m3"
    model = make_model(arch)
    opt = torch.optim.Adam(model.parameters(), lr=0.0003 if name == "slow" else 0.001)
    val = _build_fixed_stratified_eval_batch(
        data["val_target"],
        1024,
        10,
        0.01,
        80.0,
        1.0,
        dist,
        derive_seed(seed, "trainer_val_target_eval"),
        torch.device("cpu"),
    )
    yv, sv = val["x_sigma"], val["sigma"]
    skip = yv / (1 + sv[:, None].square())

    def project(x):
        return ((x - skip) @ dist.U.float()).reshape(10, -1, 64)

    ideal = project(val["m_star"])
    gen = make_torch_generator(derive_seed(seed, "train_loop"))
    rows = []
    for step in range(1001):
        if step:
            x = data["train"][torch.randint(0, 5000, (64,), generator=gen)]
            s = noise(torch.rand(64, dtype=torch.float64, generator=gen), name, step)
            eps = torch.randn(x.shape, generator=gen)
            y = x + s[:, None] * eps
            opt.zero_grad(set_to_none=True)
            loss = objective(model, name, y, x, s, eps)
            loss.backward()
            opt.step()
        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                delta = project(predict(model, arch, yv, sv))
                rows.append(measure(delta, ideal))
            model.train()
    values = torch.stack(rows).numpy()
    if not np.isfinite(values).all():
        raise ValueError((name, seed))
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / f"{name}_{seed}.npz",
        error=values[:, 0],
        residual=values[:, 1],
        skip=values[0, 2],
        params=sum(p.numel() for p in model.parameters()),
    )
    print(seed, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="*", default=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for arm in args.arms:
        if arm not in ARMS:
            raise ValueError(arm)
        run(arm, args.seed, OUT / "raw")
