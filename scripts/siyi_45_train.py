"""Fresh GMM and N512 controls, one uninterrupted optimization per condition."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from scripts.run_exp import load_data
from scripts.siyi_execute import gen, pred, replay, sha, update
from scripts.siyi_loss import aggregate, check
from src.models.mlp import M3TrainableMLP
from src.utils.seed import set_seed

ROOT = Path("results/siyi_45")


def setup(arm, seed):
    set_seed(seed)
    cfg = {"dist_seed": seed, "n_train": 512, "alpha": 1.5}
    if arm.startswith("G"):
        cfg.update(
            dist="gmm",
            alpha=1.0,
            between_frac={"G0": 0.5, "G1": 0.2, "G2": 0.8}[arm],
            n_train=5000,
        )
    data, d = load_data(cfg, seed)
    return data, d, M3TrainableMLP(width=256)


def remap(s):
    u = (s / 0.01).log() / 8.98719682
    v = torch.where(
        u < 0.4,
        0.75 * u,
        torch.where(u < 0.6, 0.3 + 2 * (u - 0.4), 0.7 + 0.75 * (u - 0.6)),
    )
    return 0.01 * 8000**v


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    folder = ROOT / f"{arm}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    data, _d, m = setup(arm, seed)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    assert not opt.state
    edm = arm == "EDM"
    info = {
        "arm": arm,
        "seed": seed,
        "init": sha(*m.parameters()),
        "data": sha(data["train"]),
        "optimizer_entries": 0,
    }
    (folder / "start.json").write_text(json.dumps(info))
    x = data["val_cal"][:1024].repeat(10, 1)
    e = torch.randn(1024, 64, generator=gen(seed + 3800000)).repeat(10, 1)
    s = (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(1024)
    w = 1 + s.reciprocal().square() if edm else torch.ones_like(s)
    if arm == "Mid":
        w *= torch.where((s > 0.01 * 8000**0.3) & (s < 0.01 * 8000**0.7), 0.5, 4 / 3)
    val = []
    loss = []

    @torch.no_grad()
    def evaluate(k):
        m.eval()
        err = (pred(m, edm)(x + s[:, None] * e, s) - x).square().mean(1)
        val.append([k, float((err * w).mean())])
        torch.save({"model": m.state_dict()}, folder / f"{k}.pt")
        m.train()

    evaluate(0)
    gates = (
        [10000, 20000, 30000, 50000, 75000, 100000, 150000]
        if arm == "G2"
        else [30000, 50000, 75000, 100000, 125000, 150000]
    )
    for block in range(150):
        idx, eps, sig, ix = replay(seed + block * 1000, "A0")
        if arm != "G2":
            idx = torch.randint(
                512, (64000,), generator=gen(seed + block * 1000 + 20000)
            )
        if arm == "Mid":
            sig = remap(sig)
        xb = data["train"][idx[ix]].view(1000, 64, 64)
        eb = eps[ix].view(1000, 64, 64)
        sb = sig[ix].view(1000, 64)
        for j in range(1000):
            k = block * 1000 + j + 1
            loss.append(update(m, opt, (xb[j], sb[j], eb[j]), edm))
            if k % 500 == 0 or k in [10, 50, 100, 250, 400, 800]:
                evaluate(k)
        if k in gates:
            t = aggregate(loss)
            v = pd.DataFrame(val, columns=["step", "loss"])
            a = check(t, v.query("step>0 and step%500==0"))
            t.to_csv(folder / "train.csv", index=False)
            v.to_csv(folder / "validation.csv", index=False)
            (folder / f"gate{k}.json").write_text(json.dumps(a))
            print(folder, k, a["status"], a["score"], flush=True)
            if a["status"] == "converged":
                break
    (folder / "done.json").write_text(json.dumps({**info, **a, "step": k}))


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        list(
            pool.map(
                run,
                [
                    (arm, seed)
                    for arm in ["G2", "Base", "Mid", "EDM"]
                    for seed in [401, 402, 403]
                ],
            )
        )
