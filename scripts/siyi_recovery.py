"""Part I. Fresh paired training only. Inference is a separate process."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_exp import load_data
from scripts.siyi_execute import gen, replay, sha
from scripts.siyi_loss import aggregate, check
from src.models.mlp import M3TrainableMLP
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[1] / "results/siyi_recovery"
ARMS = [
    "Linear",
    "Cosine",
    "Eps",
    "V",
    "EpsX",
    "VX",
    "Weight",
    "Skip",
    "Out",
    "Scale2",
    "Match2",
    "D32",
    "D128",
    "R8",
    "R16",
    "Low",
    "High",
    "LowIS",
    "HighIS",
    "EH",
    "EL",
    "ISkip",
    "SSkip",
    "LogNormal",
    "Half",
    "HalfMatch",
]
STEPS = (0, 100, 400, 800, 1000, 2000, 4000, 6000, 8000, 10000)


def setup(arm, seed):
    set_seed(seed)
    dim = {"D32": 32, "D128": 128}.get(arm, 64)
    cfg = {
        "dist_seed": seed,
        "dim": dim,
        "alpha": 0 if arm in ["D32", "D128", "ISkip"] else 2 if arm == "SSkip" else 1.5,
    }
    if arm in ("R8", "R16"):
        cfg.pop("alpha")
        cfg.update(dist="lowrank", rank=int(arm[1:]))
    data, d = load_data(cfg, seed)
    model = M3TrainableMLP(dim=dim, width=256)
    scale = (
        2 if arm in ("Scale2", "Match2") else 0.5 if arm in ("Half", "HalfMatch") else 1
    )
    return data, d, model, dim, scale, scale if arm in ("Match2", "HalfMatch") else 1


def decode(arm, y, s, f):
    z = s[:, None]
    if arm in ("Eps", "EpsX"):
        return y - z * f
    if arm in ("V", "VX"):
        return y / (1 + z * z) - z / (1 + z * z).sqrt() * f
    if arm in ("Skip", "ISkip", "SSkip"):
        return y / (1 + z * z) + f
    if arm in ("Out", "EH", "EL"):
        return y / (1 + z * z) + z / (1 + z * z).sqrt() * f
    return f


def objective(arm, x, e, s, f, y):
    if arm == "Eps":
        return (f - e).square().mean()
    if arm == "V":
        z = s[:, None]
        return (f - (e - z * x) / (1 + z * z).sqrt()).square().mean()
    err = (decode(arm, y, s, f) - x).square().mean(1)
    if arm in ("Weight", "EH", "EL"):
        err = err * (1 + s.reciprocal().square())
    elif arm in ("LowIS", "HighIS"):
        prob = torch.where(s < 0.01 * 8000**0.5, 0.8, 0.2)
        err = err * 0.5 / (prob if arm == "LowIS" else 1 - prob)
    return err.mean()


def schedule(arm, s):
    u = (s / 0.01).log() / np.log(8000)
    if arm == "LogNormal":
        norm = torch.distributions.Normal(-1.2, 1.2)
        lo, hi = norm.cdf(
            torch.tensor([np.log(0.01), np.log(80.0)], dtype=torch.float64)
        )
        return norm.icdf(lo + u.double().clamp(0, 1) * (hi - lo)).exp().float()
    if arm == "Linear":
        return 0.01 + 79.99 * u
    if arm == "Cosine":
        return 0.01 + 79.99 * (1 - torch.cos(torch.pi * u)) / 2
    if arm in ("Low", "LowIS", "High", "HighIS"):
        p = 0.8 if arm.startswith("Low") else 0.2
        return 0.01 * 8000 ** torch.where(
            u < p, 0.5 * u / p, 0.5 + 0.5 * (u - p) / (1 - p)
        )
    return s


def train(job):
    torch.set_num_threads(1)
    arm, seed = job
    data, d, m, dim, scale, noise = setup(arm, seed)
    out = ROOT / "fresh" / f"{arm}_{seed}"
    ck = out / "ckpts"
    ck.mkdir(parents=True, exist_ok=False)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    assert not opt.state
    (out / "start.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "seed": seed,
                "init": sha(*m.parameters()),
                "optimizer_entries": len(opt.state),
                "dim": dim,
                "train": sha(data["train"]),
                "scale": scale,
                "noise": noise,
            }
        )
    )
    x = data["val_cal"][:1024].repeat(10, 1) * scale
    e = torch.randn(1024, dim, generator=gen(seed + 3800000)).repeat(10, 1)
    s = noise * (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(1024)
    y = x + s[:, None] * e
    ideal = scale * d.posterior_mean(y / scale, s / scale)
    history = []
    losses = []
    gates = []

    @torch.no_grad()
    def validate(k):
        f = m.forward_F(y, s)
        pred = decode(arm, y, s, f)
        loss = objective(arm if arm not in ["LowIS", "HighIS"] else "A0", x, e, s, f, y)
        history.append(
            [
                k,
                loss.item(),
                ((pred - x) / scale).square().mean().item(),
                ((pred - ideal) / scale).square().mean().item(),
            ]
        )
        assert np.isfinite(history[-1]).all()

    def save(k):
        torch.save({"step": k, "model": m.state_dict()}, ck / f"{k}.pt")

    save(0)
    validate(0)
    for block in range(150):
        bseed = seed + block * 1000
        idx, eps, sigma, order = replay(
            bseed, {"EH": "AH", "EL": "AL"}.get(arm, "A0") if not block else "A0"
        )
        if dim != 64:
            eps = torch.randn(len(idx), dim, generator=gen(bseed + 4000000))
        xb = (data["train"][idx[order]] * scale).view(1000, 64, dim)
        eb = eps[order].view(1000, 64, dim)
        sb = (schedule(arm, sigma[order]) * noise).view(1000, 64)
        for j in range(1000):
            k = block * 1000 + j + 1
            xx, ee, ss = xb[j], eb[j], sb[j]
            yy = xx + ss[:, None] * ee
            opt.zero_grad(set_to_none=True)
            loss = objective(arm, xx, ee, ss, m.forward_F(yy, ss), yy)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if k % 200 == 0 or k in STEPS:
                validate(k)
            if k in STEPS or k % 5000 == 0:
                save(k)
        if k in (10000, 20000, 30000, 50000, 75000, 100000, 125000, 150000):
            tab = pd.DataFrame(history, columns=["step", "loss", "mse", "risk"])
            t = aggregate(losses)
            decision = check(t, tab)
            gates.append(dict(step=k, **decision))
            tab.to_csv(out / "validation.csv", index=False)
            t.to_csv(out / "train.csv", index=False)
            (out / "checks.json").write_text(json.dumps(gates))
            print(
                out.name, k, decision["status"], round(decision["score"], 5), flush=True
            )
            if decision["status"] in ["converged", "overfit_risk"]:
                break
    np.savez_compressed(out / "loss.npz", loss=losses)
    (out / "done.json").write_text(json.dumps(gates[-1]))
    return out.name


if __name__ == "__main__":
    arms = sys.argv[2:] or ARMS
    jobs = [(a, s) for a in arms for s in (401, 402, 403)]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(train, jobs))
