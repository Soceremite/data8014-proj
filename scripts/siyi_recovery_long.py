"""Post-gate monitoring of matching direct and EDM long replays. No optimizer."""

import functools
import json
import operator
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.siyi_loss import validation
from scripts.siyi_recovery import ROOT, gen
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import pred, setup
from src.engine.sampler import heun_ode_sample


@torch.no_grad()
def follow(r):
    torch.set_num_threads(1)
    tag = f"{r.arm}_{r.seed}"
    path = ROOT.parent / "siyi_strict/runs" / tag
    assert json.loads((path / "done.json").read_text())["step"] == 150000
    prefix = pd.read_csv(path / "curves.csv").merge(
        pd.read_csv(OLD / tag / "curves.csv"), on="step"
    )
    np.testing.assert_allclose(prefix.risk_x, prefix.risk_y, rtol=1e-5, atol=1e-7)
    data, d, m = setup(r)
    m.eval()
    val = validation(data, r.seed, r.arm == "A0E")
    rec = []
    for k in range(10000, 150001, 10000):
        state = torch.load(path / "ckpts" / f"{k}.pt", weights_only=True)
        assert state["step"] == k
        if k == 10000:
            old = torch.load(OLD / tag / "ckpts/10000.pt", weights_only=True)
            for key, a in state["model"].items():
                assert torch.equal(a, old["model"][key])
        m.load_state_dict(state["model"])
        x = heun_ode_sample(
            pred(m, r.arm == "A0E"), 2048, 64, 0.01, 80, generator=gen(r.seed + 40000)
        )
        spec = ((x @ d.U.float()).var(0) / d.eigvals).log().abs().mean().item()
        x = x.double() - x.double().mean(0)
        cov = (
            torch.linalg.matrix_norm(x.T @ x / (len(x) - 1) - d.Sigma)
            / torch.linalg.matrix_norm(d.Sigma)
        ).item()
        rec.append([r.arm, r.seed, k, val(m), spec, cov])
    print(tag, flush=True)
    return rec


if __name__ == "__main__":
    jobs = pd.read_csv(OLD / "plan.csv").query("arm in ['A0','A0E']")
    with ProcessPoolExecutor(2) as pool:
        rows = list(
            pool.map(follow, [SimpleNamespace(**r) for r in jobs.to_dict("records")])
        )
    z = pd.DataFrame(
        functools.reduce(operator.iadd, rows, []),
        columns=["arm", "seed", "step", "loss", "spec", "cov"],
    )
    z.to_csv(ROOT / "long.csv", index=False)
