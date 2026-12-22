"""Secondary checks for mixed trends. Never upgrades a rejected model."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_strict import LIMIT, METRICS, ROOT


def inspect(group):
    t = group.step
    f = t / t.max()
    windows = np.stack(
        [
            group.loc[(f > i / 10) & (f <= (i + 1) / 10), METRICS + ["train_mse"]]
            .mean()
            .to_numpy()
            for i in range(7, 10)
        ]
    )
    slopes = np.expm1(
        np.polyfit(np.log(f[f > 0.7]), np.log(group.loc[f > 0.7, METRICS]), 1)[0]
        * np.log(1 / 0.7)
    )
    falling = slopes < -LIMIT
    rising = slopes > LIMIT
    steady = (np.diff(windows[:, :5], axis=0) < 0).all(axis=0)
    return {
        "decline_both_intervals": bool((falling & steady).any()),
        "opposing_trends": bool(falling.any() and rising.any()),
        "risk_change": windows[-1, 0] / windows[0, 0] - 1,
        "train_change": windows[-1, 5] / windows[0, 5] - 1,
        **{
            f"{name}_w{i + 1}": v
            for i, w in enumerate(windows)
            for name, v in zip(METRICS + ["train_mse"], w)
        },
    }


def tail_report(table, dest):
    records = []
    for (arm, seed), group in table.groupby(["arm", "seed"]):
        records.append({"arm": arm, "seed": seed, **inspect(group)})
    pd.DataFrame(records).to_csv(dest / "windows.csv", index=False)
    groups = list(table.groupby("arm"))
    for start in range(0, len(groups), 5):
        sub = groups[start : start + 5]
        fig, axes = plt.subplots(
            len(sub),
            5,
            figsize=(15, len(sub) * 2.35),
            layout="constrained",
            squeeze=False,
        )
        for (arm, data), row in zip(sub, axes):
            for seed, g in data.groupby("seed"):
                t = g.step / g.step.max()
                g = g[t > 0.7]
                # 1% non-overlapping bins, normalized by first 10% window mean.
                curve = g.groupby((100 * g.step + g.step.max() - 1) // g.step.max())[
                    METRICS
                ].mean()
                base = g[g.step <= 0.8 * g.step.max()][METRICS].mean()
                for ax, key in zip(row, METRICS):
                    ax.plot(
                        curve.index,
                        100 * (curve[key] / base[key] - 1),
                        lw=1,
                        label=str(seed),
                    )
            for ax, key, lim in zip(row, METRICS, LIMIT):
                ax.set(title=f"{arm} / {key}", xticks=[70, 80, 90, 100])
                ax.axhspan(-100 * lim, 100 * lim, color="gray", alpha=0.11)
                ax.grid(alpha=0.22)
            row[0].legend(ncol=3, fontsize=6)
        fig.suptitle(
            "Last 30% of updates  /  x = % of run  /  y = % change from window 1  /  1% bins for display only"
        )
        fig.savefig(dest / f"tails_{start // 5 + 1:02d}.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    tail_report(pd.read_csv(ROOT / "after.csv"), ROOT / "plots")
