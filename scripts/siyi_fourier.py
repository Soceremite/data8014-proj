"""Fresh paired Fourier experiments. No weight or optimizer loading."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.siyi_execute import gen, sha
from scripts.siyi_loss import aggregate, check
from src.models.mlp import M3TrainableMLP

ROOT = Path(__file__).resolve().parents[1] / "results/siyi_fourier"
SEEDS = (611, 612, 613)
STEPS = (
    0,
    10,
    20,
    30,
    50,
    75,
    100,
    150,
    200,
    250,
    300,
    400,
    500,
    650,
    800,
    1000,
    1250,
    1500,
    1750,
    2000,
    2500,
    3000,
    4000,
    5000,
    6000,
    7000,
    8000,
    9000,
    10000,
)


def basis():
    t = torch.arange(64, dtype=torch.float64)
    a = torch.arange(1, 32)[:, None] * t * torch.pi / 32
    return (
        torch.cat(
            [
                torch.ones(1, 64) / 8,
                torch.stack([a.cos(), a.sin()], 1).reshape(62, 64) / np.sqrt(32),
                ((-1.0) ** t)[None, :] / 8,
            ]
        )
        .float()
        .T.contiguous()
    )


def spectrum(case, seed):
    p = torch.ones(33)
    if case != "flat":
        p[1:15] = 1.8
        p[18:32] = 0.2
        if case == "reverse":
            p = p.flip(0)
        if case == "shuffle":
            for offset in [1, 18]:
                idx = torch.randperm(14, generator=gen(seed + offset))[:7] + offset
                p[idx] = 2 - p[idx]
    return torch.cat([p[:1], p[1:-1].repeat_interleave(2), p[-1:]])


class Local(nn.Module):
    """Circular Conv1d(1,16,9), noise FiLM, SiLU, Conv1d(16,1,1)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(9, 16)
        self.cond = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32))
        self.out = nn.Linear(16, 1)

    def forward_F(self, y, s):
        x = y / (1 + s[:, None].square()).sqrt()
        h = self.conv(torch.cat([x[:, -4:], x, x[:, :4]], 1).unfold(1, 9, 1))
        a, b = self.cond(s[:, None].log() / 4).chunk(2, -1)
        return self.out(
            torch.nn.functional.silu(h * (1 + a[:, None]) + b[:, None])
        ).squeeze(-1)


class Scrambled(Local):
    """Identical local network on fixed randomly reordered spatial locations."""

    def __init__(self, seed):
        super().__init__()
        self.register_buffer("order", torch.randperm(64, generator=gen(seed + 1100)))
        self.register_buffer("inverse", self.order.argsort())

    def forward_F(self, y, s):
        return super().forward_F(y[:, self.order], s)[:, self.inverse]


def model(arch, seed):
    if arch == "scrambled":
        return Scrambled(seed)
    return Local() if arch == "cnn" else M3TrainableMLP(dim=64, width=256)


def sigma(u, policy):
    if policy == "linear":
        return 0.01 + 79.99 * u
    if policy == "cosine":
        return 0.01 + 79.99 * (1 - (np.pi * u).cos()) / 2
    return 0.01 * 8000**u


def dataset(case, seed):
    U = basis()
    lam = spectrum(case, seed)
    x = (torch.randn(6024, 64, generator=gen(seed + 200)) * lam.sqrt()) @ U.T
    return U, lam, x[:5000], x[5000:]


def train(task):
    torch.set_num_threads(1)
    arch, case, policy, seed = task
    folder = ROOT / f"{arch}_{case}_{policy}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = model(arch, seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    assert not opt.state
    U, lam, data, v = dataset(case, seed)
    w = lam.reciprocal().clamp_max(5) if policy == "weighted" else torch.ones_like(lam)
    w = w / w.mean()

    def loss(d):
        if policy == "weighted":
            return ((d @ U).square() * w).mean()
        return d.square().mean()

    meta = {
        "arch": arch,
        "case": case,
        "policy": policy,
        "seed": seed,
        "init": sha(*net.parameters()),
        "data": sha(data),
        "params": sum(p.numel() for p in net.parameters()),
        "adam_entries": len(opt.state),
    }
    (folder / "start.json").write_text(json.dumps(meta))
    e = torch.randn(v.shape, generator=gen(seed + 300))
    s = sigma((torch.arange(10) + 0.5) / 10, policy).repeat_interleave(1024)
    y = v.repeat(10, 1) + e.repeat(10, 1) * s[:, None]
    ideal = (y @ U) * lam / (lam + s[:, None].square())
    rng = gen(seed + 400)
    vals = []
    risks = []
    losses = []

    @torch.no_grad()
    def evaluate(k):
        net.eval()
        out = torch.cat(
            [net.forward_F(yy, ss) for yy, ss in zip(y.split(1024), s.split(1024))]
        )
        vals.append([k, loss(out - v.repeat(10, 1)).item()])
        risks.append(((out @ U - ideal).square().view(10, 1024, 64).mean(1)).numpy())
        if k in STEPS or k % 5000 == 0:
            torch.save(net.state_dict(), folder / f"{k}.pt")
        net.train()

    evaluate(0)
    for k in range(1, 150001):
        x = data[torch.randint(5000, (64,), generator=rng)]
        z = sigma(torch.rand(64, generator=rng), policy)
        noisy = x + torch.randn(x.shape, generator=rng) * z[:, None]
        opt.zero_grad(set_to_none=True)
        l = loss(net.forward_F(noisy, z) - x)
        l.backward()
        opt.step()
        losses.append(l.item())
        if k in STEPS or k % 500 == 0:
            evaluate(k)
        if k in [10000, 20000, 30000, 50000, 75000, 100000, 125000, 150000]:
            t = aggregate(losses)
            va = pd.DataFrame(vals, columns=["step", "loss"])
            stats = check(t, va[(va.step > 0) & (va.step % 500 == 0)])
            t.to_csv(folder / "train.csv", index=False)
            va.to_csv(folder / "val.csv", index=False)
            np.savez_compressed(
                folder / "risk.npz", risk=risks, step=va.step, lam=lam, loss=losses
            )
            (folder / f"check{k}.json").write_text(json.dumps(stats))
            print(
                folder.name,
                k,
                stats["status"],
                round(stats["score"] * 100, 3),
                flush=True,
            )
            if stats["status"] == "converged":
                break
    (folder / "done.json").write_text(json.dumps({**meta, "stop": k, **stats}))


if __name__ == "__main__":
    tasks = [
        (arch, c, p, s)
        for c, p in [
            ("natural", "exp"),
            ("reverse", "exp"),
            ("flat", "exp"),
            ("shuffle", "exp"),
        ]
        for arch in ["mlp", "cnn"]
        for s in SEEDS
    ]
    if len(sys.argv) > 2:
        tasks = [
            (a, c, p, s)
            for p in sys.argv[2:]
            for c in (
                ["natural", "reverse"] if p == "weighted" else ["reverse", "flat"]
            )
            for a in ["mlp", "cnn"]
            for s in SEEDS
        ]
    if sys.argv[2:] == ["scrambled"]:
        tasks = [
            ("scrambled", c, "exp", s)
            for c in ["natural", "reverse", "flat", "shuffle"]
            for s in SEEDS
        ]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(train, tasks))
