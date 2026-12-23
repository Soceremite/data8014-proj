"""Frozen heldout signal/noise probes across prediction parameterizations."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from scripts.siyi_recovery import ROOT as NEW
from scripts.siyi_recovery import setup as fresh
from scripts.siyi_rep_probe import ridge_decode
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import gen, setup
from src.extensions.ext_rep_geometry import extract_hidden_features

ROOT = Path("results/siyi_decode45")


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    if arm in ["A0", "A0E"]:
        p = pd.read_csv(OLD / "plan.csv").query("arm==@arm and seed==@seed").iloc[0]
        _data, dist, m = setup(SimpleNamespace(**p.to_dict()))
        folder = OLD / f"{arm}_{seed}"
    else:
        _data, dist, m, *_ = fresh(arm, seed)
        folder = NEW / "fresh" / f"{arm}_{seed}"
    x = dist.sample(2048, generator=gen(seed + 912345)).float()
    eps = torch.randn(x.shape, generator=gen(seed + 912346))
    rows = []
    m.eval()
    for k in [0, 100, 800, 10000]:
        m.load_state_dict(
            torch.load(folder / "ckpts" / f"{k}.pt", weights_only=True)["model"]
        )
        for b in range(10):
            s = torch.full((len(x),), 0.01 * 8000 ** ((b + 0.5) / 10))
            y = x + s[:, None] * eps
            with torch.no_grad():
                h = extract_hidden_features(m, y, s).float()
            for name, z in [("input", y), ("hidden", h)]:
                for t, target in [("x0", x), ("epsilon", eps)]:
                    mse, r2 = ridge_decode(z, target)
                    rows.append([arm, seed, k, b + 1, name, t, mse, r2])
    print(arm, seed, flush=True)
    return rows


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    gate = pd.read_csv(NEW / "by_seed.csv")
    jobs = [(a, s) for a in ["A0", "A0E", "Eps", "V"] for s in [401, 402, 403]]
    assert set(jobs) <= set(zip(gate[gate.eligible].arm, gate[gate.eligible].seed))
    with ProcessPoolExecutor(3) as pool:
        r = [r for rows in pool.map(run, jobs) for r in rows]
    pd.DataFrame(
        r, columns=["arm", "seed", "step", "bin", "layer", "target", "mse", "r2"]
    ).to_csv(ROOT / "decode.csv", index=False)
