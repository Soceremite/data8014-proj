"""Fixed initial noise. Inference only, with a shared x0 loss grid."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from time import sleep
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.siyi_recovery import ARMS, ROOT, STEPS, decode, gen, setup
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import pred
from scripts.siyi_scale import setup as old_setup
from src.engine.sampler import heun_ode_sample


@torch.no_grad()
def run(job):
    torch.set_num_threads(1)
    arm, seed, row = job
    tag = f"{arm}_{seed}"
    dest = ROOT / "inference" / f"{tag}.csv"
    if dest.exists():
        return
    if row is None:
        data, d, m, dim, scale, noise = setup(arm, seed)
        folder = ROOT / "fresh" / tag
        end = json.loads((folder / "done.json").read_text())["step"]

        def net(y, s):
            return decode(arm, y, s, m.forward_F(y, s))
    else:
        data, d, m = old_setup(row)
        dim, scale, noise = 64, 1, 1
        net = pred(m, row.target == "edm")
        folder = OLD / tag
        end = row.previous
    m.eval()
    x = data["val_cal"][:1024].repeat(10, 1) * scale
    e = torch.randn(1024, dim, generator=gen(seed + 3800000)).repeat(10, 1)
    s = noise * (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(1024)
    y = x + s[:, None] * e

    def oracle(y, s):
        return scale * d.posterior_mean(y / scale, s / scale)

    ideal = oracle(y, s)

    def measure(fn):
        z = (
            heun_ode_sample(
                fn,
                2048,
                dim,
                0.01 * noise,
                80 * noise,
                num_steps=30,
                generator=gen(seed + 40000),
            )
            / scale
        )
        err = ((z @ d.U.float()).var(0) / d.eigvals).log().abs().mean().item()
        z = z.double() - z.double().mean(0)
        cov = (
            torch.linalg.matrix_norm(z.T @ z / (len(z) - 1) - d.Sigma)
            / torch.linalg.matrix_norm(d.Sigma)
        ).item()
        return err, cov

    if row is None:
        os, oc = measure(oracle)
    else:
        orig = pd.read_csv(ROOT / "old" / f"{tag}.csv").set_index("step")
        os, oc = orig.iloc[0][["oracle_spec", "oracle_cov"]]
    records = []
    for k in sorted(set(STEPS) | set(range(15000, end + 1, 5000))):
        obj = torch.load(
            folder / "ckpts" / f"{k}.pt",
            mmap=True,
            map_location="cpu",
            weights_only=True,
        )
        assert obj.get("step", obj.get("cursor", 0) // 64) == k
        m.load_state_dict(obj["model"])
        p = net(y, s)
        mse = ((p - x) / scale).square().mean().item()
        risk = ((p - ideal) / scale).square().mean().item()
        if row is not None and k in STEPS:
            spec, cov = orig.loc[k, ["spec", "cov"]]
        else:
            spec, cov = measure(net)
        records.append([arm, seed, k, spec, cov, os, oc, mse, risk])
    tab = pd.DataFrame(
        records,
        columns=[
            "arm",
            "seed",
            "step",
            "spec",
            "cov",
            "oracle_spec",
            "oracle_cov",
            "mse",
            "risk",
        ],
    )
    if not np.isfinite(tab.iloc[:, 1:]).all().all():
        print("NONFINITE", tag, flush=True)
    tab.to_csv(dest, index=False)
    print(tag, round(spec, 3), round(cov, 3), flush=True)


if __name__ == "__main__":
    (ROOT / "inference").mkdir(exist_ok=True)
    jobs = [(a, s, None) for a in ARMS for s in (401, 402, 403)]
    for r in pd.read_csv(OLD.parent / "siyi_strict/audit.csv").to_dict("records"):
        jobs.append((r["arm"], r["seed"], SimpleNamespace(**r)))
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        tasks = []
        while jobs:
            for j in jobs.copy():
                a, s, r = j
                tag = f"{a}_{s}"
                path = (
                    ROOT / "old" / f"{tag}.csv"
                    if r
                    else ROOT / "fresh" / tag / "done.json"
                )
                if path.exists():
                    tasks.append(pool.submit(run, j))
                    jobs.remove(j)
            for f in tasks:
                if f.done():
                    f.result()
            if jobs:
                sleep(5)
        for f in tasks:
            f.result()
