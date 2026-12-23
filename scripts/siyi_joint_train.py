"""Fresh paired direct x0 on weakly separated GMM. No checkpoint input."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from scripts.run_exp import load_data
from scripts.siyi_45_train import remap
from scripts.siyi_execute import gen, replay, sha, update
from scripts.siyi_loss import aggregate, check
from src.models.mlp import M3TrainableMLP
from src.utils.seed import set_seed

ROOT = Path("results/siyi_joint")
ARMS = {"W384": 384, "Mid": 256, "W256": 256, "W128": 128, "LargeN": 256, "MidIS": 256}
EXTRA = {"Gauss": "Gauss-Spec", "Pair": "nongauss"}
SEEDS = (501, 502, 503)
GATES = (
    30000,
    50000,
    75000,
    100000,
    125000,
    150000,
    175000,
    200000,
    225000,
    250000,
    275000,
    300000,
    350000,
    400000,
)


def setup(arm, seed):
    set_seed(seed)
    if arm in EXTRA:
        data, d = load_data(
            {"dist": EXTRA[arm], "n_train": 256, "alpha": 1.5, "dist_seed": seed}, seed
        )
        return data, d, M3TrainableMLP(width=256)
    data, d = load_data(
        {
            "dist": "gmm",
            "n_train": 5000 if arm == "LargeN" else 256,
            "alpha": 1.0,
            "between_frac": 0.2,
            "dist_seed": seed,
        },
        seed,
    )
    return data, d, M3TrainableMLP(width=ARMS[arm])


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    path = ROOT / f"{arm}_{seed}"
    path.mkdir(parents=True, exist_ok=False)
    data, _, m = setup(arm, seed)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    assert not opt.state
    meta = {
        "arm": arm,
        "seed": seed,
        "width": ARMS.get(arm, 256),
        "params": sum(p.numel() for p in m.parameters()),
        "data": sha(data["train"]),
        "init": sha(*m.parameters()),
        "optimizer_entries": 0,
        "target": "direct_x0",
    }
    (path / "start.json").write_text(json.dumps(meta))
    x = data["val_cal"][:1024].repeat(10, 1)
    e = torch.randn(1024, 64, generator=gen(seed + 3800000)).repeat(10, 1)
    s = (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(1024)
    w = torch.ones_like(s)
    if arm == "Mid":
        w *= torch.where((s > 0.01 * 8000**0.3) & (s < 0.01 * 8000**0.7), 0.5, 4 / 3)
    val = []
    loss = []

    @torch.no_grad()
    def evaluate(k):
        m.eval()
        err = (m.forward_F(x + s[:, None] * e, s) - x).square().mean(1)
        val.append([k, float((err * w).mean())])
        if k <= 10000 or (k <= 30000 and k % 1000 == 0) or k % 5000 == 0:
            torch.save(m.state_dict(), path / "out.tmp")
            (path / "out.tmp").rename(path / f"{k}.pt")
        m.train()

    evaluate(0)
    for b in range(max(GATES) // 1000):
        key = seed + b * 1000
        original, eps, sig, ix = replay(key, "A0")
        idx = torch.randint(256, (64000,), generator=gen(key + 20000))
        if arm == "LargeN":
            idx = original
        if arm in ("Mid", "MidIS"):
            sig = remap(sig)
        xb = data["train"][idx[ix]].view(1000, 64, 64)
        eb = eps[ix].view(1000, 64, 64)
        sb = sig[ix].view(1000, 64)
        for j in range(1000):
            k = 1000 * b + j + 1
            if arm == "MidIS":
                opt.zero_grad(set_to_none=True)
                st = sb[j]
                factors = torch.where(
                    (st > 0.01 * 8000**0.3) & (st < 0.01 * 8000**0.7), 2.0, 0.75
                )
                err = m.forward_F(xb[j] + st[:, None] * eb[j], st) - xb[j]
                objective = (err.square().mean(1) * factors).mean()
                objective.backward()
                opt.step()
                loss.append(objective.item())
            else:
                loss.append(update(m, opt, (xb[j], sb[j], eb[j]), False))
            if k % 500 == 0 or k in [100, 250]:
                evaluate(k)
        if k in GATES:
            t = aggregate(loss)
            v = pd.DataFrame(val, columns=["step", "loss"])
            a = check(t, v.query("step>0 and step%500==0"))
            t.to_csv(path / "train.csv", index=False)
            v.to_csv(path / "validation.csv", index=False)
            (path / f"gate{k}.json").write_text(json.dumps(a))
            print(path, k, a["status"], a["score"], flush=True)
            if a["status"] == "converged":
                break
    (path / "done.json").write_text(json.dumps({**meta, **a, "step": k}))


if __name__ == "__main__":
    arms = sys.argv[1:] or list(ARMS)
    with ProcessPoolExecutor(min(12, len(arms) * 3)) as pool:
        list(pool.map(run, [(a, s) for a in arms for s in SEEDS]))
