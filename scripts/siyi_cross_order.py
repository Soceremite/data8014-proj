"""Dense paired curriculum observations from archived direct-x0 training."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_cross import OLD, ROOT
from scripts.siyi_cross_report import draw, save


def main():
    rows = []
    for a in ["A0", "AH", "AL"]:
        for seed in range(401, 407):
            d = OLD / f"{a}_{seed}"
            z = np.load(d / "detail.npz")["risk"]
            k = pd.read_csv(d / "curves.csv").step.to_numpy()
            assert len(k) == len(z)
            for t, v in zip(k, z):
                if t <= 10000:
                    rows.append([a, seed, t, v[:3].mean(), v[3:7].mean(), v[7:].mean()])
    df = pd.DataFrame(rows, columns=["arm", "seed", "step", "Low", "Mid", "High"])
    df.to_csv(ROOT / "dense_order.csv", index=False)
    f, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, b in zip(axes, ["Low", "Mid", "High"]):
        for i, a in enumerate(["A0", "AH", "AL"]):
            draw(
                ax,
                df.query("arm==@a and step>=100 and step<=1500"),
                "step",
                b,
                ["Mixed", "High first", "Low first"][i],
                i,
            )
        for t in [400, 800]:
            ax.axvline(t, ls="--", color="gray", lw=0.8)
        ax.set_title(b + " noise")
        ax.set_yscale("log")
        ax.set_xlabel("Training updates")
    axes[0].set_ylabel("Excess risk · six seeds")
    axes[0].legend(frameon=False)
    save(f, "dense_order")
    print(
        df.query("step in [400,800,1000,10000]")
        .groupby(["arm", "step"])[["Low", "Mid", "High"]]
        .median()
        .round(5)
    )


if __name__ == "__main__":
    main()
