"""Frozen generation and matched independent baseline copy diagnostics."""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pandas as pd
import torch

from scripts.siyi_recovery import ROOT as NEW
from scripts.siyi_recovery import decode, setup
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import gen, pred
from scripts.siyi_scale import setup as old_setup
from src.engine.sampler import heun_ode_sample

ROOT = OLD.parent / "siyi_copy45"


@torch.no_grad()
def nearest(x, train):
    out = []
    for v in x.split(256):
        d = torch.cdist(v, train).topk(2, largest=False)
        out.append(
            torch.stack(
                [
                    d.values[:, 0] / d.values[:, 1].clamp_min(1e-12),
                    d.values[:, 0],
                    d.indices[:, 0],
                ],
                1,
            )
        )
    return torch.cat(out)


@torch.no_grad()
def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    if arm in ["Low", "High"]:
        data, d, m, _, _, _ = setup(arm, seed)
        folder = NEW / "fresh" / f"{arm}_{seed}"

        def net(y, s):
            return decode(arm, y, s, m.forward_F(y, s))
    else:
        r = pd.read_csv(OLD / "plan.csv").query("arm==@arm and seed==@seed").iloc[0]
        data, d, m = old_setup(SimpleNamespace(**r.to_dict()))
        folder = OLD / f"{arm}_{seed}"
        net = pred(m, arm == "A0E")
    m.eval()
    train = data["train"]
    cal = d.sample(4096, generator=gen(seed + 94001)).float()
    hold = d.sample(2048, generator=gen(seed + 94002)).float()
    caln = nearest(cal, train)
    holdn = nearest(hold, train)
    idx = torch.randperm(len(train), generator=gen(seed + 94003))[
        : min(1024, len(train))
    ]
    tx = train[idx]
    vx = d.sample(len(tx), generator=gen(seed + 94004)).float()
    e = torch.randn(tx.shape, generator=gen(seed + 94005))
    ev = torch.randn(vx.shape, generator=gen(seed + 94006))
    copy = []
    loss = []
    for k in [1000, 4000, 10000]:
        m.load_state_dict(
            torch.load(folder / "ckpts" / f"{k}.pt", weights_only=True)["model"]
        )
        generated = heun_ode_sample(
            net, 2048, 64, 0.01, 80.0, generator=gen(seed + 94007), batch_size=1024
        )
        nn = nearest(generated, train)
        for fpr in [0.005, 0.01, 0.02]:
            threshold = torch.quantile(caln[:, 0], fpr)
            for kind, v in [("generated", nn), ("heldout", holdn)]:
                hits = v[:, 0] <= threshold
                copy.append(
                    [
                        arm,
                        seed,
                        k,
                        fpr,
                        float(threshold),
                        kind,
                        float(hits.float().mean()),
                        int(hits.sum()),
                        len(v),
                        len(v[hits, 2].unique()),
                        float(v[:, 1].median()),
                    ]
                )
        for b, sigma in enumerate(0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10), 1):
            s = sigma.expand(len(tx))
            pt = net(tx + s[:, None] * e, s)
            pv = net(vx + s[:, None] * ev, s)
            loss.append(
                [
                    arm,
                    seed,
                    k,
                    b,
                    float(sigma),
                    float((pt - tx).square().mean()),
                    float((pv - vx).square().mean()),
                ]
            )
    pd.DataFrame(
        copy,
        columns=[
            "arm",
            "seed",
            "step",
            "fpr",
            "threshold",
            "kind",
            "rate",
            "hits",
            "n",
            "identities",
            "distance",
        ],
    ).to_csv(ROOT / f"{arm}_{seed}_copy.csv", index=False)
    pd.DataFrame(
        loss, columns=["arm", "seed", "step", "bin", "sigma", "train", "val"]
    ).to_csv(ROOT / f"{arm}_{seed}_loss.csv", index=False)
    print(arm, seed, flush=True)


if __name__ == "__main__":
    arms = ["N1", "A0", "N20", "Wide", "Large", "AN", "A0E", "Low", "High"]
    gate = pd.read_csv(NEW / "by_seed.csv")
    assert gate.query("arm in @arms and seed<=403").eligible.all()
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, [(a, s) for a in arms for s in [401, 402, 403]]))
