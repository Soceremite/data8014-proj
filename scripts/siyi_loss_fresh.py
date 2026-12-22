"""No checkpoint inputs. Only failed native loss checks trigger extra training."""

import json
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.siyi_loss import DEST, aggregate, check, save, validation
from scripts.siyi_scale import gen, replay, setup, sha, update
from scripts.siyi_strict import OLD, ROOT


def train(row):
    torch.set_num_threads(1)
    folder = DEST / "fresh" / f"{row.arm}_{row.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    data, d, m = setup(row)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    seed = row.seed
    meta = {
        "initial": sha(*m.parameters()),
        "optimizer_entries": len(opt.state),
        "first_step": 0,
    }
    assert not opt.state
    assert (
        meta["initial"]
        == json.loads((OLD / folder.name / "start.json").read_text())["initial"]
    )
    (folder / "start.json").write_text(json.dumps(meta))
    edm = row.target == "edm"
    evaluate = validation(data, seed, edm)
    losses = []
    val = [(0, evaluate(m))]
    gates = sorted(
        {
            2 * row.previous,
            *[
                k
                for k in (30000, 50000, 75000, 100000, 125000, 150000)
                if k >= 2 * row.previous
            ],
        }
    )
    decisions = []
    for block in range(gates[-1] // 1000):
        idx, eps, sigma, order = replay(
            seed + block * 1000, row.arm if not block else "A0"
        )
        if not row.n:
            pool = d.sample(64000, generator=gen(300000 + seed + 1000 * block))
        elif row.n != 5000:
            idx = torch.randint(
                row.n, (64000,), generator=gen(seed + block * 1000 + 20000)
            )
        xb = (data["train"][idx[order]] if row.n else pool[order]).view(1000, 64, 64)
        eb = eps[order].view(1000, 64, 64)
        sb = sigma[order].view(1000, 64)
        for j in range(1000):
            k = block * 1000 + j + 1
            losses.append(update(m, opt, (xb[j], sb[j], eb[j]), edm))
            if k % 200 == 0:
                val.append((k, evaluate(m)))
        if k in gates:
            result = check(
                aggregate(losses),
                pd.DataFrame(val, columns=["step", "loss"]),
                not row.n,
            )
            decisions.append({"step": k, **result})
            (folder / "decisions.json").write_text(json.dumps(decisions))
            if result["status"] in ("converged", "overfit_risk"):
                break
    np.savez_compressed(folder / "detail.npz", loss=losses)
    torch.save({"model": m.state_dict(), "step": k}, folder / "final.pt")
    return save(row, folder, aggregate(losses), val)


if __name__ == "__main__":
    orig = pd.read_csv(DEST / "original.csv")
    failed = orig.loc[orig.status != "converged", ["arm", "seed"]]
    jobs = pd.read_csv(ROOT / "audit.csv").merge(
        failed, on=["arm", "seed"], validate="one_to_one"
    )
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(train, [SimpleNamespace(**r) for r in jobs.to_dict("records")]))
