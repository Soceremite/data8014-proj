"""Offline gradient affinity and prefix integrity. No training or optimizer updates."""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.siyi_recovery import ROOT as NEW
from scripts.siyi_recovery import objective
from scripts.siyi_recovery import setup as fresh
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import gen, setup

ROOT = OLD.parent / "siyi_cross"
P1 = OLD.parent / "siyi_execution" / "P1"
ARMS = [
    "A0",
    "I",
    "S",
    "AN",
    "A0E",
    "AH",
    "AL",
    "V",
    "Eps",
    "Low",
    "High",
    "Cosine",
    "Linear",
    "Half",
    "Scale2",
    "HighIS",
    "LowIS",
]


def match(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(match(a[k], b[k]) for k in a)
    if torch.is_tensor(a):
        return torch.equal(a, b)
    return a == b


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    tag = f"{arm}_{seed}"
    folder = OLD / tag
    old = folder.exists()
    if old:
        row = pd.read_csv(OLD / "plan.csv").query("arm==@arm and seed==@seed").iloc[0]
        data, _, m = setup(SimpleNamespace(**row.to_dict()))
        scale = 1
    else:
        folder = NEW / "fresh" / tag
        data, _, m, _, scale, _ = fresh(arm, seed)
    xdata = data["train"] * scale
    out = []
    for k in (100, 800, 10000):
        state = torch.load(folder / "ckpts" / f"{k}.pt", weights_only=True)
        m.load_state_dict(state["model"])
        if arm in ("A0", "AH", "AL") and k == 800:
            st = torch.load(P1 / tag / "ckpts/800.pt", weights_only=True)
            assert all(match(st[name], state[name]) for name in ["model", "optim"])
        m.eval()
        rng = gen(seed + 671000)
        rows = []
        for rep in range(6):
            x = xdata[torch.randint(len(xdata), (128,), generator=rng)]
            e = torch.randn(x.shape, generator=rng)
            grads = []
            for b in range(10):
                s = torch.full((128,), 0.01 * 8000 ** ((b + 0.5) / 10))
                y = x + s[:, None] * e
                if arm == "A0E":
                    loss = (
                        (m(y, s) - x).square().mean(1) * (1 + s.reciprocal().square())
                    ).mean()
                else:
                    loss = objective(arm, x, e, s, m.forward_F(y, s), y)
                grad = torch.autograd.grad(loss, list(m.parameters()))
                grads.append(torch.cat([g.flatten() for g in grad]))
            mat = torch.stack(grads)
            assert (mat.norm(dim=1) > 1e-10).all()
            rows.append(torch.nn.functional.normalize(mat, dim=1))
        for mode in ["shared", "independent"]:
            a = torch.stack(
                [
                    z @ rows[(j + (mode == "independent")) % len(rows)].T
                    for j, z in enumerate(rows)
                ]
            ).mean(0)
            a = (a + a.T) / 2
            for i, j in zip(*np.triu_indices(10, 1)):
                out.append([arm, seed, k, mode, i + 1, j + 1, j - i, float(a[i, j])])
    print(tag, flush=True)
    return out


if __name__ == "__main__":
    jobs = [(a, s) for a in ARMS for s in [401, 402, 403]]
    gate = pd.read_csv(NEW / "by_seed.csv")
    assert set(jobs) <= set(zip(gate[gate.eligible].arm, gate[gate.eligible].seed))
    with ProcessPoolExecutor(5) as pool:
        data = [r for v in pool.map(run, jobs) for r in v]
    pd.DataFrame(
        data, columns=["arm", "seed", "step", "mode", "a", "b", "gap", "cos"]
    ).to_csv(ROOT / "affinity.csv", index=False)
