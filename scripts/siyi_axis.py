"""Fresh M3 coordinate and initialization controls with the existing loss gate."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from scripts.siyi_execute import sha
from scripts.siyi_fourier import Local
from scripts.siyi_loss import aggregate, check
from src.models.mlp import M3TrainableMLP

ROOT = Path("results/siyi_axis")


class Linear(torch.nn.Module):
    """Linearly interpolated denoising matrices at ten log-noise centers."""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(640, 64, bias=False)

    def forward_F(self, y, s):
        u = ((s / 0.01).log() / 8.98719682 * 10 - 0.5).clamp(0, 9)
        weights = (1 - (u[:, None] - torch.arange(10)).abs()).clamp_min(0)
        return self.fc(
            (
                weights[:, :, None] * (y / (1 + s[:, None].square()).sqrt())[:, None, :]
            ).flatten(1)
        )


def run(job):
    arm, seed = job
    torch.set_num_threads(1)
    for budget in [10000, 20000, 40000, 80000]:
        folder = ROOT / f"{arm}_{seed}_{budget}"
        folder.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(seed)
        lam = torch.arange(1, 65).float().pow(-1.5)
        lam *= 64 / lam.sum()
        Q = (
            torch.linalg.qr(torch.randn(64, 64))[0]
            if not arm.endswith("axis")
            else torch.eye(64)
        )
        g = torch.Generator().manual_seed(seed + 1000)
        train = torch.randn(5000, 64, generator=g) * lam.sqrt()
        val = torch.randn(1024, 64, generator=g) * lam.sqrt()
        eps = torch.randn(1024, 64, generator=g)
        sig = 0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)
        s = sig.repeat_interleave(1024)
        y = ((val[None] + sig[:, None, None] * eps[None]).reshape(-1, 64)) @ Q.T
        clean = val.repeat(10, 1) @ Q.T
        ideal = (
            (val[None] + sig[:, None, None] * eps[None])
            * lam
            / (lam + sig[:, None, None] ** 2)
        )
        ideal = ideal.reshape(-1, 64)
        torch.manual_seed(seed + 2000)
        model = (
            Linear()
            if arm.startswith("linear")
            else Local()
            if arm.startswith("cnn")
            else M3TrainableMLP(width=256)
        )
        if arm == "zero":
            with torch.no_grad():
                model.backbone.out_proj.weight.zero_()
                model.backbone.out_proj.bias.zero_()
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        assert not opt.state
        (folder / "start.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "initial": sha(*model.parameters()),
                    "train": sha(train),
                    "optimizer_entries": 0,
                }
            )
        )
        rng = torch.Generator().manual_seed(seed + 3000)
        losses = []
        curves = []
        for k in range(budget + 1):
            if k % 200 == 0 or k in [1, 10, 50, 100]:
                with torch.no_grad():
                    pred = model.forward_F(y, s)
                    e = (
                        ((pred @ Q - ideal) ** 2 / lam)
                        .reshape(10, 1024, 64)
                        .mean((0, 1))
                    )
                    curves.append(
                        [
                            k,
                            (pred - clean).square().mean().item(),
                            e[:4].mean().item(),
                            e[32:].mean().item(),
                        ]
                    )
            if k == budget:
                break
            x = train[torch.randint(5000, (64,), generator=rng)] @ Q.T
            st = 0.01 * 8000 ** torch.rand(64, generator=rng)
            yt = x + st[:, None] * torch.randn(64, 64, generator=rng)
            loss = (model.forward_F(yt, st) - x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        tr = aggregate(losses)
        cv = pd.DataFrame(curves, columns=["step", "loss", "head", "tail"])
        result = check(tr, cv)
        tr.to_csv(folder / "train.csv", index=False)
        cv.to_csv(folder / "curves.csv", index=False)
        torch.save(model.state_dict(), folder / "final.pt")
        result.update(arm=arm, seed=seed, budget=budget)
        (folder / "result.json").write_text(json.dumps(result))
        print(result, flush=True)
        if result["status"] == "converged":
            return result
    return result


if __name__ == "__main__":
    extra = sys.argv[1:] == ["extra"]
    arms = (
        ["cnn_axis", "cnn_rotated", "linear_axis", "linear_rotated"]
        if extra
        else ["rotated", "axis", "zero"]
    )
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        r = list(
            pool.map(
                run,
                [(a, s) for a in arms for s in [401, 402, 403]],
            )
        )
    pd.DataFrame(r).to_csv(
        ROOT / ("extra.csv" if extra else "summary.csv"), index=False
    )
