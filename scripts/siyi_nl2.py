"""Fresh M3 strength/alignment supplement with analytic posterior and native loss gate."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from scripts.siyi_loss import aggregate, check
from src.models.mlp import M3TrainableMLP

ROOT = Path("results/siyi_nl2")


def run(job):
    arm, seed = job[:2]
    extended = len(job) > 2
    torch.set_num_threads(1)
    mu = 0 if arm == "G" else float(arm[1:])
    idx = 0 if arm.startswith("H") else 63
    lam = torch.arange(1, 65).float().pow(-1.5)
    lam *= 64 / lam.sum()
    mvec = torch.zeros(64)
    mvec[idx] = mu
    a = mvec * lam.sqrt()
    v = lam * (1 - mvec.square())

    def sample(n, g):
        return (
            torch.randn(n, 64, generator=g) * v.sqrt()
            + torch.randint(2, (n, 64), generator=g).float().mul(2).sub(1) * a
        )

    def oracle(y, s):
        vv = v + s[:, None].square()
        return v / vv * y + (s[:, None].square() / vv) * a * torch.tanh(y * a / vv)

    folder = (ROOT.parent / "siyi_nl2_long" if extended else ROOT) / f"{arm}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    for budget in (
        [40000, 80000, 160000] if extended else [10000, 20000, 40000, 80000, 160000]
    ):
        torch.manual_seed(seed)
        model = M3TrainableMLP(dim=64, width=64)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        assert not opt.state
        g = torch.Generator().manual_seed(seed + 10000)
        data = sample(5000, g)
        x = sample(1024, g).repeat(10, 1)
        s = (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(1024)
        y = x + s[:, None] * torch.randn(x.shape, generator=g)
        ideal = oracle(y, s)
        linear = lam / (lam + s[:, None].square()) * y
        losses = []
        val = []
        rows = []
        out = folder / str(budget)
        out.mkdir()
        for k in range(budget + 1):
            if k % 200 == 0:
                with torch.no_grad():
                    p = model.forward_F(y, s)
                    val.append([k, float((p - x).square().mean())])
                    gain = (
                        ((linear - ideal).square() - (p - ideal).square())[:, idx]
                        .reshape(10, -1)
                        .mean(1)
                    )
                    for j in range(10):
                        rows.append([k, j + 1, float(gain[j])])
                if k in [0, 1000, 10000, budget]:
                    torch.save(model.state_dict(), out / f"{k}.pt")
            if k == budget:
                break
            ids = torch.randint(5000, (64,), generator=g)
            xx = data[ids]
            ss = 0.01 * 8000 ** torch.rand(64, generator=g)
            yy = xx + ss[:, None] * torch.randn(xx.shape, generator=g)
            loss = (model.forward_F(yy, ss) - xx).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        tr = aggregate(losses)
        va = pd.DataFrame(val, columns=["step", "loss"])
        result = check(tr, va)
        tr.to_csv(out / "train.csv", index=False)
        va.to_csv(out / "validation.csv", index=False)
        pd.DataFrame(rows, columns=["step", "bin", "gain"]).to_csv(
            out / "gain.csv", index=False
        )
        meta = dict(
            arm=arm,
            seed=seed,
            mu=mu,
            index=idx,
            budget=budget,
            params=sum(p.numel() for p in model.parameters()),
            **result,
        )
        (out / "check.json").write_text(json.dumps(meta))
        print(meta, flush=True)
        if result["status"] == "converged":
            (folder / "done.json").write_text(json.dumps(meta))
            return meta
    return meta


if __name__ == "__main__":
    if sys.argv[1:] == ["long"]:
        with ProcessPoolExecutor(4) as pool:
            list(
                pool.map(
                    run,
                    [
                        (a, s, True)
                        for a, s in [
                            ("H0.9", 501),
                            ("T0.9", 501),
                            ("T0.9", 502),
                            ("T0.9", 503),
                        ]
                    ],
                )
            )
        sys.exit()
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                run,
                [
                    (a, s)
                    for a in ["G", "H0.6", "H0.9", "T0.6", "T0.9"]
                    for s in [501, 502, 503]
                ],
            )
        )
