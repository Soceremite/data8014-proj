"""Incremental frozen balanced heldout probes on shared joint trajectories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.siyi_45_rep import classify, extract
from scripts.siyi_joint_train import ARMS, ROOT, SEEDS, gen, setup

COLUMNS = ["arm", "seed", "step", "bin", "layer", "acc", "raw", "ce", "raw_ce"]
BINS = (2, 5, 6, 7, 8)


def selected_steps(folder):
    end = None
    if (folder / "done.json").exists():
        end = json.loads((folder / "done.json").read_text())["step"]
    return sorted(
        int(p.stem)
        for p in folder.glob("*.pt")
        if p.stem.isdigit()
        and (
            int(p.stem) in (0, 100, 250, 500, end)
            or 0 < int(p.stem) <= 10000
            and int(p.stem) % 500 == 0
            or 0 < int(p.stem) <= 20000
            and int(p.stem) % 1000 == 0
            or 20000 < int(p.stem) <= 50000
            and int(p.stem) % 5000 == 0
            or int(p.stem) > 50000
            and int(p.stem) % 25000 == 0
        )
    )


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    folder = ROOT / f"{arm}_{seed}"
    file = folder / "probe.csv"
    previous = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=COLUMNS)
    complete = previous.groupby("step").size()
    assert complete.empty or complete.eq(10).all()
    steps = [k for k in selected_steps(folder) if k not in complete.index]
    if not steps:
        return 0
    _, d, m = setup(arm, seed)
    m.eval()
    labels = torch.arange(8).repeat(256)
    z = torch.randn(2048, 64, dtype=torch.double, generator=gen(seed + 982000))
    x = torch.empty_like(z)
    for i in range(8):
        x[i::8] = d.means[i] + (z[i::8] * d.D_comp[i].sqrt()) @ d.Q_comp[i].T
    eps = torch.randn(x.shape, generator=gen(seed + 983000))
    prepared = {}
    for j in BINS:
        sigma = 0.01 * 8000 ** ((j - 0.5) / 10)
        y = x.float() + sigma * eps
        s = torch.full((len(x),), sigma)
        raw = classify(y[:1024], labels[:1024], y[1024:], labels[1024:])
        prepared[j] = y, s, raw
    total = 0
    for k in steps:
        m.load_state_dict(torch.load(folder / f"{k}.pt", weights_only=True))
        rows = []
        for j, (y, s, (raw, raw_ce)) in prepared.items():
            h = extract(m, y, s)
            for layer in ("block2", "last"):
                v = h[layer]
                acc, ce = classify(v[:1024], labels[:1024], v[1024:], labels[1024:])
                rows.append([arm, seed, k, j, layer, acc, raw, ce, raw_ce])
        new = pd.DataFrame(rows, columns=COLUMNS)
        assert new[["acc", "raw", "ce", "raw_ce"]].notna().all().all()
        previous = (
            new if previous.empty else pd.concat([previous, new], ignore_index=True)
        )
        previous = previous.sort_values(["step", "bin", "layer"])
        assert not previous.duplicated(["step", "bin", "layer"]).any()
        tmp = folder / "probe.tmp"
        previous.to_csv(tmp, index=False)
        tmp.replace(file)
        total += 10
    print(arm, seed, "new rows", total, "through", steps[-1], flush=True)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        print(
            "Added",
            sum(pool.map(run, [(a, s) for a in ARMS for s in SEEDS])),
            flush=True,
        )
