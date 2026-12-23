"""Summarize certified fresh coordinate controls."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path("results/siyi_axis")
rows = [json.loads(p.read_text()) for p in root.glob("*/result.json")]
r = pd.DataFrame(rows).sort_values("budget").groupby(["arm", "seed"]).tail(1)
r.to_csv(root / "summary.csv", index=False)
curves = []
for row in r.itertuples():
    c = pd.read_csv(root / f"{row.arm}_{row.seed}_{row.budget}" / "curves.csv")
    c["arm"] = row.arm
    c["seed"] = row.seed
    c["eligible"] = row.status == "converged"
    curves.append(c)
x = pd.concat(curves)
x.to_csv(root / "curves.csv", index=False)
fig, axes = plt.subplots(3, 3, figsize=(12, 10))
for group, subaxes in zip(
    [
        ["axis", "rotated", "zero"],
        ["linear_axis", "linear_rotated"],
        ["cnn_axis", "cnn_rotated"],
    ],
    axes,
):
    for ax, col in zip(subaxes, ["loss", "head", "tail"]):
        for arm, g in x.query(
            "step>0 and step<=10000 and eligible and arm in @group"
        ).groupby("arm"):
            z = g.groupby("step")[col].agg(["min", "median", "max"])
            ax.plot(z.index, z["median"], label=arm)
            ax.fill_between(z.index, z["min"], z["max"], alpha=0.12)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(col)
        ax.set_xlabel("Training updates")
        ax.legend()
        ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(root / "curves.png", dpi=160)
print(r[["arm", "seed", "budget", "status", "score"]].to_string(index=False))
print(x.query("step==10000").groupby("arm")[["loss", "head", "tail"]].median())
