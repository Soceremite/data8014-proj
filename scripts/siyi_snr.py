"""Reconstruct training draws, measure feature exposure and frozen matched-SNR risk."""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.siyi_execute import gen, replay
from scripts.siyi_recovery import schedule
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import setup
from scripts.siyi_synthesis import OUT as BASE
from scripts.siyi_synthesis import read

OUT = BASE / "snr"
SEEDS = (401, 402, 403)
STATIC = ["A0", "Linear", "Cosine", "High", "Low", "LogNormal"]
ARMS = STATIC + ["LowIS", "HighIS", "AH", "AL"]


def exposure(seed):
    torch.set_num_threads(1)
    r = pd.read_csv(OLD / "plan.csv").query('arm=="A0" and seed==@seed').iloc[0]
    _, d, _ = setup(r)
    lam = d.eigvals.numpy()
    base = []
    for block in range(10):
        _, _, s, ix = replay(seed + block * 1000, "A0")
        base.append(s[ix])
    rows = []
    bins = []
    for a in ARMS:
        ss = base.copy()
        if a in ["AH", "AL"]:
            _, _, s, ix = replay(seed, a)
            ss[0] = s[ix]
            assert torch.equal(
                ss[0][:51200].sort().values, base[0][:51200].sort().values
            )
        z = schedule(a, torch.cat(ss)).numpy().astype(float)
        for k in [400, 800, 1000, 10000] if a in ["AH", "AL", "A0"] else [10000]:
            q = np.sort(z[: 64 * k])
            w = np.ones_like(q)
            if a in ["LowIS", "HighIS"]:
                m = 0.8 if a == "LowIS" else 0.2
                w = 0.5 / np.where(q < np.sqrt(0.8), m, 1 - m)
            cw = np.r_[0, np.cumsum(w)]

            def frac(lam, c, q=q, cw=cw):
                return cw[np.searchsorted(q, np.sqrt(lam / c), side="right")] / cw[-1]

            for name, l in [
                ("global", np.array([1.0])),
                ("head", lam[:4]),
                ("tail", lam[32:]),
            ]:
                vals = [frac(l, c).mean() for c in [0.1, 1, 10]]
                rows.append([a, seed, k, name, *vals])
            n = np.histogram(
                q,
                bins=np.r_[0, 0.01 * 8000 ** (np.arange(1, 10) / 10), np.inf],
                weights=w,
            )[0]
            for j, u in enumerate(n / n.sum(), 1):
                bins.append([a, seed, k, j, u])
    return rows, bins


@torch.no_grad()
def matched(job):
    torch.set_num_threads(1)
    a, seed = job
    r = pd.read_csv(OLD / "plan.csv").query("arm==@a and seed==@seed").iloc[0]
    _, d, m = setup(SimpleNamespace(**r.to_dict()))
    m.eval()
    x = d.sample(2048, generator=gen(seed + 11230000)).float()
    e = torch.randn(x.shape, generator=gen(seed + 11240000))
    out = []
    for k in [100, 1000, 10000]:
        m.load_state_dict(
            torch.load(OLD / f"{a}_{seed}/ckpts/{k}.pt", weights_only=True)["model"]
        )
        for ratio in [0.1, 1, 10]:
            levels = (d.eigvals.float() / ratio).sqrt()
            assert levels.min() >= 0.01 and levels.max() <= 80
            for start in range(0, 64, 8):
                idx = torch.arange(start, start + 8)
                sig = levels[idx]
                y = (x[None, :, :] + sig[:, None, None] * e[None, :, :]).reshape(-1, 64)
                p = m.forward_F(y, sig.repeat_interleave(len(x))).view(8, len(x), 64)
                u = d.U.float()[:, idx].T[:, None, :]
                ypc = (y.view_as(p) * u).sum(-1)
                ideal = ypc * (ratio / (1 + ratio))
                err = (
                    ((p * u).sum(-1) - ideal).square().mean(-1) / d.eigvals[idx]
                ).tolist()
                for i, s, v in zip(idx, sig, err, strict=True):
                    out.append(
                        [
                            a,
                            seed,
                            k,
                            int(i) + 1,
                            float(d.eigvals[i]),
                            ratio,
                            float(s),
                            v,
                        ]
                    )
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    gate = read("recovery/by_seed")
    jobs = [(a, s) for a in ("I", "M", "A0", "S") for s in SEEDS]
    assert set(jobs + [(a, s) for a in ARMS for s in SEEDS]) <= set(
        zip(gate[gate.eligible].arm, gate[gate.eligible].seed)
    )
    with ProcessPoolExecutor(4) as pool:
        u = list(pool.map(exposure, SEEDS))
        f = pd.DataFrame(
            [r for rows, _ in u for r in rows],
            columns=["arm", "seed", "step", "group", "c01", "c1", "c10"],
        )
        f.to_csv(OUT / "exposure.csv", index=False)
        pd.DataFrame(
            [r for _, rows in u for r in rows],
            columns=["arm", "seed", "step", "bin", "mass"],
        ).to_csv(OUT / "mass.csv", index=False)
        print(
            f.query("step==10000").groupby(["arm", "group"]).c1.median().unstack(),
            flush=True,
        )
        v = pd.DataFrame(
            [r for rows in pool.map(matched, jobs) for r in rows],
            columns=["arm", "seed", "step", "pc", "lam", "snr", "sigma", "error"],
        )
        assert len(v) == 6912 and np.isfinite(v.error).all()
        v.to_csv(OUT / "matched.csv", index=False)
