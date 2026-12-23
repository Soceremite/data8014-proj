"""Frozen generation, matched denoising and independent pool checks."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.eval_offline import compute_multiscale_rbf_mmd2
from scripts.siyi_joint_train import ARMS, ROOT, SEEDS, gen, setup
from src.engine.sampler import heun_ode_sample
from src.probes.exp4_memorization import (
    calibrate_copy_detector,
    evaluate_copy_detector,
    nearest_two,
    ratios,
)


@torch.no_grad()
def run(job):
    torch.set_num_threads(1)
    arm, seed, solver = job
    path = ROOT / f"{arm}_{seed}"
    end = (
        json.loads((path / "done.json").read_text())["step"]
        if (path / "done.json").exists()
        else -1
    )
    steps = sorted(int(p.stem) for p in path.glob("*.pt"))
    if solver == 30:
        steps = [
            k
            for k in steps
            if k
            and (
                k % 1000 == 0
                and k <= 20000
                or k % 5000 == 0
                and k <= 50000
                or k % 25000 == 0
                or k == end
                or (k % 500 == 0 and k <= 10000)
            )
        ]
    else:
        steps = [k for k in steps if k in [1000, 2000, 5000, 10000, 20000]]
    file = path / f"mem{solver}.csv"
    rows = pd.read_csv(file).to_dict("records") if file.exists() else []
    steps = sorted(set(steps) - {r["step"] for r in rows})
    if not steps:
        return
    data, d, m = setup(arm, seed)
    tr = data["train"]
    m.eval()
    alt = d.sample(len(tr), generator=gen(seed + 660001)).float()
    hold = d.sample(2048, generator=gen(seed + 660002)).float()
    cal = calibrate_copy_detector(
        tr, data["val_cal"][4000:16000], "cpu", gen(seed + 603000)
    )
    x = torch.cat([tr[torch.arange(2048) % len(tr)], hold])
    e = torch.randn(2048, 64, generator=gen(seed + 604000)).repeat(2, 1)
    for k in steps:
        m.load_state_dict(torch.load(path / f"{k}.pt", weights_only=True))
        z = heun_ode_sample(
            m.forward_F,
            2048,
            64,
            0.01,
            80.0,
            num_steps=solver,
            generator=gen(seed + 605000),
        )
        assert torch.isfinite(z).all()
        stats = evaluate_copy_detector(z, tr, cal, "cpu")
        a, idx = nearest_two(z, tr, "cpu")
        b, _ = nearest_two(z, alt, "cpu")
        strong = ratios(a) < 1 / 3
        r = dict(
            arm=arm,
            seed=seed,
            step=k,
            strong=float(strong.float().mean()),
            identities=len(idx[strong].unique()),
            alt=float((ratios(b) < 1 / 3).float().mean()),
            distance=float(a[:, 0].median()),
            **stats,
        )
        r["mmd"] = compute_multiscale_rbf_mmd2(z[:1024], hold[:1024])[
            "mmd2_multiscale_mean"
        ]
        for j in range(10):
            s = torch.full((len(x),), 0.01 * 8000 ** ((j + 0.5) / 10))
            y = x + s[:, None] * e
            pred = m.forward_F(y, s)
            t, v = (pred - x).square().reshape(2, -1).mean(1).tolist()
            r[f"gap{j + 1}"] = v - t
            r[f"val{j + 1}"] = v
        rows.append(r)
        pd.DataFrame(rows).sort_values("step").to_csv(
            file.with_suffix(".tmp"), index=False
        )
        file.with_suffix(".tmp").replace(file)
    print(arm, seed, solver, len(steps), flush=True)


if __name__ == "__main__":
    solver = int(sys.argv[1])
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        list(
            pool.map(
                run, [(a, s, solver) for s in SEEDS for a in (sys.argv[3:] or ARMS)]
            )
        )
