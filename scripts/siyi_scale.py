"""One uninterrupted fresh optimization per row, no checkpoint input."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_exp import load_data
from scripts.siyi_execute import gen, pred, replay, sha, update, validation
from src.models.mlp import M3TrainableMLP
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[1] / "results/siyi_scale"


def setup(r):
    set_seed(r.seed)
    cfg = {"dist_seed": r.seed, "n_train": max(1, r.n), "alpha": r.gamma}
    if r.arm in ["G0", "G1"]:
        cfg.update(dist="gmm", between_frac=0.5 if r.arm == "G0" else 0.2)
    if r.arm == "AN":
        cfg["dist"] = "nongauss"
    data, d = load_data(cfg, r.seed)
    m = M3TrainableMLP(width=r.width)
    if not r.norm:
        m.backbone.out_norm = torch.nn.Identity()
        for block in m.backbone.blocks:
            block.norm = torch.nn.Identity()
    return data, d, m


def decision(w):
    a = np.array(w)
    changes = []
    for i, j in [(-3, -2), (-2, -1), (-3, -1)]:
        changes.append(np.abs(a[j, :2] - a[i, :2]) / np.maximum(a[i, :2], 0.01))
    best = a[:, 0].argmin()
    if (a[-2:, 0] > 1.25 * a[best, 0]).all() and (a[-2:, 2] < a[best, 2]).all():
        return "overfit_risk"
    if np.max(changes) <= 0.1:
        return "local_plateau"
    return "extend"


def train(r):
    t = time.time()
    arm, seed = r.arm, r.seed
    out = ROOT / f"{arm}_{seed}"
    ck = out / "ckpts"
    ck.mkdir(parents=True, exist_ok=False)
    data, d, m = setup(r)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    assert not opt.state
    edm = r.target == "edm"
    x, y, s, ideal = validation(data, d, seed)
    U = d.U.float()
    meta = {
        "initial": sha(*m.parameters()),
        "optimizer_entries": len(opt.state),
        "val": sha(y),
        "params": sum(a.numel() for a in m.parameters()),
        "train": sha(data["train"]) if r.n else "online",
    }
    (out / "start.json").write_text(json.dumps(meta))
    w = []
    history = []
    bins = []
    losses = []

    def save(k):
        torch.save(
            {
                "model": m.state_dict(),
                "optim": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "cursor": k * 64,
                "seed": seed,
            },
            ck / f"{k}.pt",
        )

    with (out / "curves.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "step",
                "risk",
                "mse",
                "head",
                "tail",
                "norm_head",
                "norm_tail",
                "low",
                "high",
                "train_mse",
            ]
        )

        def evaluate(k):
            with torch.no_grad():
                p = pred(m, edm)(y, s)
                a = ((p - ideal) @ U).reshape(10, -1, 64).square().mean(1)
                z = a / d.eigvals
                loss = (p - x).square().mean().item()
                train = (pred(m, edm)(yt, s) - xt).square().mean().item()
                row = [
                    k,
                    a.mean().item(),
                    loss,
                    a[:, :4].mean().item(),
                    a[:, 32:].mean().item(),
                    z[:, :4].mean().item(),
                    z[:, 32:].mean().item(),
                    a[:5].mean().item(),
                    a[5:].mean().item(),
                    train,
                ]
                assert np.isfinite(row).all()
                writer.writerow(row)
                bins.append(a.numpy())
                if k % 100 == 0 and k > 0:
                    history.append([row[1], row[6], train])

        xt = (
            data["train"][:256] if r.n else d.sample(256, generator=gen(seed + 810000))
        ).repeat(10, 1)
        yt = xt + s[:, None] * torch.randn(256, 64, generator=gen(seed + 30000)).repeat(
            10, 1
        )
        save(0)
        evaluate(0)
        decisions = {}
        gates = (
            [50000, 75000, 100000]
            if r.min_steps == 50000
            else [10000, 20000, 30000, 50000]
        )
        for block in range(gates[-1] // 1000):
            idx, eps, sigma, order = replay(
                seed + block * 1000, arm if not block else "A0"
            )
            if not r.n:
                pool = d.sample(64000, generator=gen(300000 + seed + 1000 * block))
            elif r.n != 5000:
                idx = torch.randint(
                    r.n, (64000,), generator=gen(seed + block * 1000 + 20000)
                )
            xb = (data["train"][idx[order]] if r.n else pool[order]).view(1000, 64, 64)
            eb = eps[order].view(1000, 64, 64)
            sb = sigma[order].view(1000, 64)
            for j in range(1000):
                k = block * 1000 + j + 1
                losses.append(update(m, opt, (xb[j], sb[j], eb[j]), edm))
                if k % 100 == 0 or (k < 1000 and (k % 10 == 0 or k in (1, 2, 5))):
                    evaluate(k)
                if k in [10, 50, 100, 250, 400, 500, 800] or k % 1000 == 0:
                    save(k)
            f.flush()
            w.append(np.mean(history[-10:], axis=0).tolist())
            if k in gates:
                status = decision(w)
                decisions[k] = status
                print(out.name, k, status, round(time.time() - t, 1), flush=True)
                if status != "extend":
                    break
    np.savez_compressed(
        out / "detail.npz", loss=losses, risk=bins, lam=d.eigvals.numpy()
    )
    (out / "done.json").write_text(
        json.dumps(
            {
                "steps": k,
                "decisions": decisions,
                "windows": w,
                "seconds": time.time() - t,
            }
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for i, r in enumerate(
        pd.read_csv(
            ROOT / (sys.argv[3] if len(sys.argv) > 3 else "plan.csv")
        ).itertuples()
    ):
        if i % int(sys.argv[2]) == int(sys.argv[1]):
            train(r)
