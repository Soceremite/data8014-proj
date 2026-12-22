"""Stopping-rule robustness and paired comparisons at common budgets."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "results/siyi_scale"


def main():
    rows = []
    for path in sorted(ROOT.glob("*_*/done.json")):
        arm, seed = path.parent.name.split("_")
        state = json.loads(path.read_text())
        windows = np.array(state["windows"])
        for k in [10000, 20000, 30000, 50000, 75000, 100000]:
            if k > state["steps"]:
                continue
            v = windows[k // 1000 - 3 : k // 1000, :2]
            drift = np.max(
                [
                    abs(v[i] - v[j]) / np.maximum(v[i], 0.01)
                    for i, j in [(0, 1), (1, 2), (0, 2)]
                ],
                axis=0,
            )
            rows.append(
                [
                    arm,
                    int(seed),
                    k,
                    *v[-1],
                    *drift,
                    max(drift) <= 0.05,
                    max(drift) <= 0.10,
                    max(drift) <= 0.15,
                    k == state["steps"],
                ]
            )
    table = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "seed",
            "k",
            "risk",
            "tail",
            "risk_drift",
            "tail_drift",
            "tight",
            "standard",
            "relaxed",
            "terminal",
        ],
    )
    table.to_csv(ROOT / "window_sensitivity.csv", index=False)
    print(table.query("terminal").groupby("k")[["tight", "standard", "relaxed"]].sum())
    first = table.query("k==10000 and seed<=406")
    pairs = []
    for a, b in [
        ("A0E", "A0"),
        ("ME", "M"),
        ("SE", "S"),
        ("IE", "I"),
        ("IE20", "IE"),
        ("AH", "AL"),
        ("AH", "A0"),
        ("AL", "A0"),
        ("N20", "A0"),
        ("N1", "A0"),
        ("Online", "A0"),
        ("NoNorm", "A0"),
        ("Wide", "A0"),
        ("Large", "A0"),
        ("Large", "N20"),
        ("Large", "Wide"),
        ("G0", "G1"),
    ]:
        x = first[first.arm == a].set_index("seed")
        y = first[first.arm == b].set_index("seed")
        for metric in ["risk", "tail"]:
            z = (x[metric] / y[metric] - 1).dropna()
            if len(z):
                pairs.append(
                    [a, b, metric, len(z), z.min(), z.median(), z.max(), (z < 0).sum()]
                )
    pd.DataFrame(
        pairs,
        columns=[
            "arm",
            "reference",
            "metric",
            "seeds",
            "min_change",
            "median_change",
            "max_change",
            "lower",
        ],
    ).to_csv(ROOT / "paired_windows.csv", index=False)
    groups = [
        ["A0", "N1", "N20", "Online", "Wide", "NoNorm", "Large"],
        ["A0", "A0E", "S", "SE"],
        ["AH", "AL", "A0"],
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for j, arms in enumerate(groups):
        for a in arms:
            trajectories = []
            for path in ROOT.glob(f"{a}_*/done.json"):
                if int(path.parent.name.split("_")[1]) > 406:
                    continue
                w = np.array(json.loads(path.read_text())["windows"])[:10]
                trajectories.append(w)
            if not trajectories:
                continue
            for i, key in enumerate(["Excess risk", "Tail risk / variance"]):
                ys = np.array(trajectories)[:, :, i]
                med = np.median(ys, axis=0)
                xs = np.arange(1, 11)
                ax = axes[i, j]
                line = ax.plot(xs, med, label=a, lw=1.8)[0]
                ax.fill_between(
                    xs, ys.min(0), ys.max(0), color=line.get_color(), alpha=0.08
                )
                ax.set(xlabel="Update (thousands)", ylabel=key, yscale="log")
                ax.legend(ncol=2, fontsize=7)
    fig.suptitle("Shared budget • median and range of 1,000-update windows")
    fig.savefig(ROOT / "common.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
