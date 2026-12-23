"""Plot seedwise probe estimates with identical heldout samples."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_decode45 import ROOT


def main():
    x = pd.read_csv(ROOT / "decode.csv")
    assert len(x) == 1920 and np.isfinite(x.select_dtypes("number")).all().all()
    base = (
        x.query('layer=="input"')
        .groupby(["seed", "bin", "target"])
        .r2.agg(["min", "max"])
    )
    assert (base["max"] - base["min"]).abs().max() < 1e-7
    f, axes = plt.subplots(2, 4, figsize=(14, 6), sharey=True)
    for j, a in enumerate(["A0", "A0E", "Eps", "V"]):
        for i, t in enumerate(["x0", "epsilon"]):
            ax = axes[i, j]
            for k in [0, 100, 800, 10000]:
                v = (
                    x.query('arm==@a and layer=="hidden" and step==@k and target==@t')
                    .groupby("bin")
                    .r2.agg(["median", "min", "max"])
                )
                ax.plot(v.index, v["median"], label=str(k))
                ax.fill_between(v.index, v["min"], v["max"], alpha=0.08)
            v = (
                x.query('arm==@a and layer=="input" and step==0 and target==@t')
                .groupby("bin")
                .r2.median()
            )
            ax.plot(v.index, v, "k--", label="Input")
            ax.set_ylim(min(-0.12, x.r2.min() - 0.02), 1.04)
            ax.grid(alpha=0.2)
            ax.set_title(a + " · " + t)
            ax.set_xlabel("Noise bin")
            if not j:
                ax.set_ylabel("Heldout variance-weighted R²")
    axes[0, 0].legend(frameon=False, fontsize=8)
    f.tight_layout()
    f.savefig(ROOT / "decode.png", dpi=160)
    d = x.pivot(
        index=["arm", "seed", "step", "bin", "target"], columns="layer", values="r2"
    ).reset_index()
    d["gain"] = d.hidden - d.input
    d.to_csv(ROOT / "gains.csv", index=False)
    print(
        d.query("step==10000")
        .groupby(["arm", "target"])[["hidden", "input", "gain"]]
        .mean()
        .round(4)
    )
    print(
        d.query("step in [0,10000]")
        .groupby(["arm", "step", "target"])
        .hidden.mean()
        .unstack()
        .round(4)
    )


if __name__ == "__main__":
    main()
