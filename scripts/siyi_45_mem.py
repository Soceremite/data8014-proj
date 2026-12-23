"""Frozen full trajectory copy and risk checks, with independent reference pools."""

import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.eval_offline import compute_multiscale_rbf_mmd2
from scripts.siyi_45_train import ROOT, gen, pred, setup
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
    arm, seed, late = job
    folder = ROOT / f"{arm}_{seed}"
    data, d, m = setup(arm, seed)
    net = pred(m.eval(), arm == "EDM")
    tr = data["train"]
    alt = data["val_cal"][1024:1536]
    cal = calibrate_copy_detector(
        tr, data["val_cal"][4000:16000], "cpu", gen(seed + 603000)
    )
    altcal = calibrate_copy_detector(
        alt, data["val_cal"][4000:16000], "cpu", gen(seed + 603000)
    )
    val = data["val_cal"][16000:18048]
    x = torch.cat([tr.repeat(4, 1), val])
    e = torch.randn(2048, 64, generator=gen(seed + 604000)).repeat(2, 1)
    gains = []
    rec = []
    prefix = "late_" if late else ""
    steps = [0, *range(1000, 30001, 1000)]
    if late:
        import json

        end = json.loads((folder / "done.json").read_text())["step"]
        steps = [k for k in [50000, 75000, 100000, 125000, 150000] if k <= end]
    for k in steps:
        m.load_state_dict(torch.load(folder / f"{k}.pt", weights_only=True)["model"])
        for j in range(10):
            s = torch.full((len(x),), 0.01 * 8000 ** ((j + 0.5) / 10))
            y = x + s[:, None] * e
            p = net(y, s)
            a, b = (p - x).square().view(2, -1).mean(1).tolist()
            risk = (
                (p[2048:] - d.posterior_mean(y[2048:], s[2048:])).square().mean().item()
            )
            gains.append([arm, seed, k, j + 1, a, b, b - a, risk])
        if k == 0:
            continue
        samples = heun_ode_sample(
            net, 2048, 64, 0.01, 80.0, generator=gen(seed + 605000)
        )
        score = evaluate_copy_detector(samples, tr, cal, "cpu")
        alt_score = evaluate_copy_detector(samples, alt, altcal, "cpu")
        a = nearest_two(samples, tr, "cpu")[0]
        b = nearest_two(samples, alt, "cpu")[0]
        mmd = compute_multiscale_rbf_mmd2(samples[:1024], val[:1024])[
            "mmd2_multiscale_mean"
        ]
        rec.append(
            dict(
                arm=arm,
                seed=seed,
                step=k,
                mmd=mmd,
                alternate=alt_score["copy_rate"],
                train_closer=(a[:, 0] < b[:, 0]).float().mean().item(),
                strict=(ratios(a) < 1 / 3).float().mean().item(),
                **score,
            )
        )
    pd.DataFrame(rec).to_csv(folder / (prefix + "copy.csv"), index=False)
    pd.DataFrame(
        gains, columns=["arm", "seed", "step", "bin", "train", "val", "gap", "risk"]
    ).to_csv(folder / (prefix + "gap.csv"), index=False)
    print(folder, flush=True)


if __name__ == "__main__":
    jobs = [
        (a, s, "--late" in sys.argv)
        for a in sys.argv[1:]
        if a != "--late"
        for s in [401, 402, 403]
    ]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, jobs))
