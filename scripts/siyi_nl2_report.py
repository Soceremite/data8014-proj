"""Read completed supplementary runs only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path("results/siyi_nl2")
rows = []
gains = []
loss = []
for folder in root.iterdir():
    if not folder.is_dir():
        continue
    checks = sorted(folder.glob("*/check.json"), key=lambda p: int(p.parent.name))
    if not checks:
        continue
    p = checks[-1]
    r = json.loads(p.read_text())
    rows.append(r)
    for name, target in [("gain", gains), ("validation", loss)]:
        v = pd.read_csv(p.parent / (name + ".csv"))
        v["arm"] = r["arm"]
        v["seed"] = r["seed"]
        target.append(v)
if rows:
    pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, data, col, axis in [
        ("Validation loss", loss, "loss", ax[0]),
        ("Nonlinear gain on selected coordinate", gains, "gain", ax[1]),
    ]:
        df = pd.concat(data)
        if col == "gain":
            df = df.groupby(["arm", "seed", "step"], as_index=False).gain.mean()
        df.to_csv(root / (col + ".csv"), index=False)
        for arm, g in df.groupby("arm"):
            q = g.groupby("step")[col].median()
            axis.plot(q.index, q.values, label=arm)
        axis.set_xscale("symlog", linthresh=200)
        axis.set_title(name)
        axis.legend()
        axis.grid(alpha=0.2)
    ax[0].set_yscale("log")
    ax[1].axhline(0, color="grey")
    fig.tight_layout()
    fig.savefig(root / "curves.png", dpi=170)
    print(
        pd.DataFrame(rows)[["arm", "seed", "budget", "status", "score"]].to_string(
            index=False
        )
    )
import numpy as np

g = pd.concat(gains)
lam = np.arange(1, 65, dtype=float) ** -1.5
lam *= 64 / lam.sum()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for arm, ax in zip(["H0.9", "T0.9"], axes):
    v = g[g.arm == arm].groupby(["seed", "step"], as_index=False).gain.mean()
    for seed, q in v.groupby("seed"):
        q = q[q.step >= 2000]
        ax.plot(
            q.step, q.gain / (lam[0] if arm[0] == "H" else lam[-1]), label=str(seed)
        )
    ax.axhline(0, color="grey", ls="--")
    ax.set_title(arm + " · nonlinear gain / variance")
    ax.set_xlabel("Training updates")
    ax.legend()
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(root / "alignment.png", dpi=170)
