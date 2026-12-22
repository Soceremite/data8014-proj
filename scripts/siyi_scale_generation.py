"""Inference only. Stream finished fresh runs, never make optimizer updates."""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from scripts.siyi_scale import ROOT, gen, pred, setup
from src.engine.sampler import heun_ode_sample


@torch.no_grad()
def analyze(r, path):
    data, d, m = setup(r)
    m.eval()
    final = json.loads((path / "done.json").read_text())["steps"]
    model = pred(m, r.target == "edm")
    v = data["val_cal"][:1024].repeat(10, 1)
    s = (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(1024)
    y = v + s[:, None] * torch.randn(1024, 64, generator=gen(850000 + r.seed)).repeat(
        10, 1
    )
    ideal = d.posterior_mean(y, s)
    rows = []
    variances = []
    points = []
    for k in sorted(
        {
            0,
            10,
            50,
            100,
            250,
            400,
            500,
            800,
            1000,
            2000,
            3000,
            4000,
            5000,
            6000,
            7000,
            8000,
            9000,
            10000,
            final,
            *range(15000, final, 5000),
        }
    ):
        state = torch.load(
            path / "ckpts" / f"{k}.pt", weights_only=True, map_location="cpu"
        )
        assert state["cursor"] == k * 64
        m.load_state_dict(state["model"])
        risk = ((model(y, s) - ideal) @ d.U.float()).square().mean(0)
        n = 10000 if k in (10000, 50000, final) else 2048

        def sample(net, n=n):
            x = heun_ode_sample(net, n, 64, 0.01, 80, generator=gen(40000 + r.seed))
            return (x @ d.U.float()).var(0)

        var = sample(model)
        signed = (var / d.eigvals).log()
        err = signed.abs()
        oracle = (
            (sample(d.posterior_mean) / d.eigvals).log().abs().mean().item()
            if k in [10000, 50000, final]
            else None
        )
        assert torch.isfinite(err).all() and torch.isfinite(risk).all()
        rows.append(
            [
                r.arm,
                r.seed,
                k,
                n,
                risk.mean().item(),
                (risk / d.eigvals)[32:].mean().item(),
                err[:4].mean().item(),
                err[32:].mean().item(),
                err.mean().item(),
                signed[32:].mean().item(),
                oracle,
            ]
        )
        points.append(k)
        variances.append(var.numpy())
    np.savez_compressed(
        path / "variances.npz", step=points, variance=variances, lam=d.eigvals.numpy()
    )
    pd.DataFrame(
        rows,
        columns=[
            "arm",
            "seed",
            "step",
            "n",
            "holdout_risk",
            "holdout_tail",
            "head",
            "tail",
            "overall",
            "signed_tail",
            "oracle",
        ],
    ).to_csv(path / "generation.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    plan = pd.read_csv(ROOT / (sys.argv[3] if len(sys.argv) > 3 else "plan.csv"))
    todo = [
        r
        for i, r in enumerate(plan.itertuples())
        if r.arm not in ["G0", "G1", "AN"] and i % int(sys.argv[2]) == int(sys.argv[1])
    ]
    while todo:
        for r in todo.copy():
            path = ROOT / f"{r.arm}_{r.seed}"
            if (path / "done.json").exists():
                if not (path / "generation.csv").exists():
                    analyze(r, path)
                print(path.name, flush=True)
                todo.remove(r)
        if todo:
            time.sleep(3)
