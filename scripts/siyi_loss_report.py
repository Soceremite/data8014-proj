"""Inspect both native loss curves with the final 30% expanded."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_loss import DEST, check


def plot(data, prefix):
    groups = list(data.groupby("arm"))
    for start in range(0, len(groups), 5):
        sub = groups[start : start + 5]
        fig, axes = plt.subplots(
            len(sub),
            4,
            figsize=(16, 2.6 * len(sub)),
            squeeze=False,
            layout="constrained",
        )
        for (arm, g), row in zip(sub, axes):
            for ax, metric, zoom in zip(
                row, ["train", "validation"] * 2, [False, False, True, True]
            ):
                for seed, d in g[g.metric == metric].groupby("seed"):
                    t = d.step
                    y = d.loss
                    if zoom:
                        f = t / t.max()
                        ref = y[(f > 0.7) & (f <= 0.8)].mean()
                        ax.plot(
                            f[f > 0.7] * 100,
                            (y[f > 0.7] / ref - 1) * 100,
                            ".-",
                            lw=0.85,
                            ms=3,
                            label=str(seed),
                        )
                    else:
                        ax.plot(t / 1000, y, lw=0.95, label=str(seed))
                ax.set_title(
                    arm + " / " + metric + (" / change (%)" if zoom else " / loss")
                )
                if zoom:
                    ax.axhspan(-1, 1, color=".4", alpha=0.13)
                    ax.set_xticks([70, 80, 90, 100])
                else:
                    ax.set_xscale("symlog", linthresh=0.5)
                ax.grid(alpha=0.2)
            row[0].legend(ncol=3, fontsize=6)
        fig.suptitle(
            prefix
            + "   |   Left two panels: thousands of updates    •    Right two: % of run, change vs. first tail window    •    Raw points may exceed ±1%"
        )
        fig.savefig(DEST / f"{prefix}_{start // 5 + 1}.png", dpi=140)
        plt.close(fig)


def report():
    old = pd.read_csv(DEST / "original.csv")
    tables = []
    records = []
    for r in old.itertuples():
        for stage in ["original"] if r.status == "converged" else ["original", "fresh"]:
            path = DEST / stage / f"{r.arm}_{r.seed}"
            result = json.loads((path / "summary.json").read_text())
            train, val = [
                pd.read_csv(path / f"{key}.csv") for key in ["train", "validation"]
            ]
            actual = check(train, val, r.arm == "Online")
            assert actual["status"] == result["status"] and np.isclose(
                actual["score"], result["score"]
            )
            assert train.step.iloc[-1] == val.step.iloc[-1] == result["step"]
            if stage == "fresh":
                assert result["step"] >= 2 * r.step
                start = json.loads((path / "start.json").read_text())
                assert start["first_step"] == start["optimizer_entries"] == 0
            for key, frame in [("train", train), ("validation", val)]:
                tables.append(
                    frame.assign(stage=stage, arm=r.arm, seed=r.seed, metric=key)
                )
        records.append(
            {
                **result,
                "stage": stage,
                "val_points_per_window": result["step"]
                // (2000 if stage == "fresh" else 10000),
            }
        )
    final = pd.DataFrame(records)
    assert len(final) == 78 and not final.duplicated(["arm", "seed"]).any()
    final.to_csv(DEST / "results.csv", index=False)
    final[final.status == "converged"].to_csv(
        DEST / "reliable_loss_only.csv", index=False
    )
    for title, tab in [("original", old), ("final", final)]:
        print(
            title,
            tab.status.value_counts(),
            [(x, (tab.score < x).sum()) for x in (0.005, 0.01, 0.03)],
        )
    summary = final.groupby("arm").agg(
        n=("seed", "size"),
        passed=("status", lambda x: (x == "converged").sum()),
        max_change=("score", "max"),
        min_steps=("step", "min"),
        max_steps=("step", "max"),
    )
    summary.to_csv(DEST / "groups.csv")
    data = pd.concat(tables)
    plot(data.query("stage=='original'"), "original")
    plot(data.query("stage=='fresh'"), "fresh")


if __name__ == "__main__":
    report()
