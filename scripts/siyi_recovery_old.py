"""Inference of the existing 78 runs on one fixed generation protocol."""

import json
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.siyi_scale import ROOT, gen, pred, setup
from src.engine.sampler import heun_ode_sample

OUT = ROOT.parent / "siyi_recovery/old"
STEPS = [0, 100, 400, 800, 1000, 2000, 4000, 6000, 8000, 10000]


@torch.no_grad()
def run(row):
    torch.set_num_threads(1)
    _, dist, model = setup(row)
    model.eval()
    torch.testing.assert_close(
        (dist.U * dist.eigvals) @ dist.U.T, dist.Sigma, atol=1e-10, rtol=1e-10
    )
    if row.arm in ("G0", "G1"):
        cov = sum(
            dist.weights[i]
            * (
                (dist.Q_comp[i] * dist.D_comp[i]) @ dist.Q_comp[i].T
                + torch.outer(dist.means[i], dist.means[i])
            )
            for i in range(dist.num_components)
        )
        torch.testing.assert_close(cov, dist.Sigma)

    def measure(net):
        x = heun_ode_sample(
            net, 2048, 64, 0.01, 80, num_steps=30, generator=gen(row.seed + 40000)
        )
        spec = ((x @ dist.U.float()).var(0) / dist.eigvals).log().abs().mean().item()
        centered = x.double() - x.double().mean(0)
        sample_cov = centered.T @ centered / (len(x) - 1)
        cov = (
            torch.linalg.matrix_norm(sample_cov - dist.Sigma)
            / torch.linalg.matrix_norm(dist.Sigma)
        ).item()
        return spec, cov

    oracle_spec, oracle_cov = measure(dist.posterior_mean)
    folder = ROOT / f"{row.arm}_{row.seed}"
    reference = (
        pd.read_csv(folder / "generation.csv")
        if (folder / "generation.csv").exists()
        else None
    )
    rows = []
    for step in STEPS:
        state = torch.load(
            folder / f"ckpts/{step}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        assert state["cursor"] == step * 64
        model.load_state_dict(state["model"])
        spec, cov = measure(pred(model, row.target == "edm"))
        if reference is not None:
            match = reference[(reference.step == step) & (reference.n == 2048)]
            if len(match):
                np.testing.assert_allclose(
                    spec, match.overall.iloc[0], rtol=2e-6, atol=1e-7
                )
        rows.append([row.arm, row.seed, step, spec, cov, oracle_spec, oracle_cov])
    result = pd.DataFrame(
        rows,
        columns=["arm", "seed", "step", "spec", "cov", "oracle_spec", "oracle_cov"],
    )
    assert np.isfinite(result.iloc[:, 1:]).all().all()
    result.to_csv(OUT / f"{row.arm}_{row.seed}.csv", index=False)
    print(row.arm, row.seed, round(spec, 4), round(cov, 4), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(ROOT.parent / "siyi_strict/audit.csv")
    assert len(jobs) == 78
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, [SimpleNamespace(**r) for r in jobs.to_dict("records")]))
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "steps": STEPS,
                "n": 2048,
                "heun_steps": 30,
                "seed_offset": 40000,
                "run_count": 78,
                "covariance": "centered, unbiased",
                "reference_check": "all existing matching n=2048 overall values",
            }
        )
    )
