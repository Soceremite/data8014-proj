"""Frozen inference. Shared noise grid for all training policies."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from scripts.siyi_fourier import ROOT, STEPS, dataset, gen, model, sha, sigma
from scripts.siyi_loss import aggregate, check
from src.engine.sampler import heun_ode_sample


def bands(case, p):
    low = np.arange(1, 29)
    high = np.arange(35, 63)
    groups = {
        "low": low,
        "high": high,
        "dc": [0],
        "nyquist": [63],
        "middle": np.arange(29, 35),
    }
    if case == "shuffle":
        for b, i in [("low", low), ("high", high)]:
            groups[b + "_weak"] = i[p[i] < 1]
            groups[b + "_strong"] = i[p[i] > 1]
    return groups


def audit(folder):
    r = json.loads((folder / "done.json").read_text())
    v = pd.read_csv(folder / "val.csv")
    a = np.load(folder / "risk.npz")
    tr = aggregate(a["loss"])
    q = check(tr, v[(v.step > 0) & (v.step % 500 == 0)])
    assert abs(q["score"] - r["score"]) < 1e-9 and r["adam_entries"] == 0
    assert tr.step.iloc[-1] == r["stop"] and (v.step.to_numpy() == a["step"]).all()
    return r


@torch.no_grad()
def evaluate(folder):
    torch.set_num_threads(1)
    r = audit(folder)
    seed, case, arch, policy = [r[k] for k in ("seed", "case", "arch", "policy")]
    U, p, data, v = dataset(case, seed)
    assert sha(data) == r["data"]
    m = model(arch, seed).eval()
    groups = bands(case, p.numpy())
    s = sigma((torch.arange(10) + 0.5) / 10, "exp").repeat_interleave(1024)
    y = (
        v.repeat(10, 1)
        + torch.randn(v.shape, generator=gen(seed + 300)).repeat(10, 1) * s[:, None]
    )
    ideal = (y @ U) * p / (p + s[:, None].square())
    a = np.load(folder / "risk.npz")
    rec = []
    spectra = []
    power = []
    for k in STEPS:
        sample = policy == "exp" and k in (
            0,
            20,
            50,
            100,
            200,
            400,
            800,
            1000,
            2000,
            4000,
            6000,
            8000,
            10000,
        )
        if sample or policy in ("linear", "cosine"):
            m.load_state_dict(torch.load(folder / f"{k}.pt", weights_only=True))
            if k == 0:
                assert sha(*m.parameters()) == r["init"]
        if policy in ("linear", "cosine"):
            pred = torch.cat(
                [m.forward_F(yy, ss) for yy, ss in zip(y.split(1024), s.split(1024))]
            )
            raw = (pred @ U - ideal).square().mean(0).numpy()
        else:
            raw = a["risk"][a["step"] == k][0].mean(0)
        err = raw / p.numpy()
        spectra.append(err)
        for b, i in groups.items():
            rec.append([k, b, err[i].mean(), raw[i].mean()])
        if sample:
            x = heun_ode_sample(
                m.forward_F,
                1024,
                64,
                0.01,
                80.0,
                generator=gen(seed + 700),
                batch_size=512,
            )
            var = (x @ U).var(0)
            for b, i in groups.items():
                ratio = (var[i] / p[i]).log()
                pair = (
                    var[i].view(-1, 2).mean(1) / p[i].view(-1, 2).mean(1)
                    if len(i) > 1
                    else var[i] / p[i]
                )
                power.append(
                    [
                        k,
                        b,
                        pair.log().abs().mean().item(),
                        ratio.mean().item(),
                        pair.mean().item(),
                    ]
                )
    pd.DataFrame(spectra, index=STEPS).to_csv(folder / "mode.csv")
    pd.DataFrame(rec, columns=["step", "band", "error", "raw"]).to_csv(
        folder / "error.csv", index=False
    )
    if power:
        pd.DataFrame(
            power, columns=["step", "band", "power", "signed", "ratio"]
        ).to_csv(folder / "power.csv", index=False)
    print(folder.name, flush=True)


if __name__ == "__main__":
    dirs = [
        p.parent
        for p in sorted(ROOT.glob("*/done.json"))
        if not (p.parent / "error.csv").exists()
    ]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(evaluate, dirs))
