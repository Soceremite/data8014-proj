"""Summarize frozen copy diagnostics with independent false-positive rates."""

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import fisher_exact

from scripts.siyi_copy45 import ROOT


def main():
    c = pd.concat([pd.read_csv(f) for f in ROOT.glob("*_copy.csv")])
    l = pd.concat([pd.read_csv(f) for f in ROOT.glob("*_loss.csv")])
    assert len(c) == 486 and len(l) == 810
    l["gap"] = l.val - l.train
    c.to_csv(ROOT / "copy.csv", index=False)
    l.to_csv(ROOT / "loss.csv", index=False)
    a = c.pivot(
        index=["arm", "seed", "step", "fpr"], columns="kind", values="rate"
    ).reset_index()
    a["excess"] = a.generated - a.heldout
    a.to_csv(ROOT / "paired.csv", index=False)
    hits = c.pivot(
        index=["arm", "seed", "step", "fpr"], columns="kind", values="hits"
    ).reset_index()
    hits["p"] = hits.apply(
        lambda r: (
            fisher_exact(
                [[r.generated, 2048 - r.generated], [r.heldout, 2048 - r.heldout]],
                alternative="greater",
            ).pvalue
        ),
        axis=1,
    )
    hits.to_csv(ROOT / "fisher.csv", index=False)
    print(
        a.query("step==10000 and fpr==.01")
        .groupby("arm")[["generated", "heldout", "excess"]]
        .median()
        .round(5)
    )
    print(
        l.query("step==10000")
        .groupby(["arm", "seed"])[["train", "val", "gap"]]
        .mean()
        .groupby("arm")
        .median()
        .round(5)
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for j, arms in enumerate(
        [
            ["N1", "A0", "N20"],
            ["A0", "Wide", "Large"],
            ["A0", "A0E", "Low", "High", "AN"],
        ]
    ):
        for arm in arms:
            x = a.query("arm==@arm and fpr==.01")
            z = x.groupby("step").excess.agg(["median", "min", "max"])
            axes[0, j].plot(z.index, z["median"], label=arm, marker="o")
            axes[0, j].fill_between(z.index, z["min"], z["max"], alpha=0.1)
            y = (
                l.query("arm==@arm")
                .groupby(["seed", "step"])
                .gap.mean()
                .reset_index()
                .groupby("step")
                .gap.agg(["median", "min", "max"])
            )
            axes[1, j].plot(y.index, y["median"], label=arm, marker="o")
            axes[1, j].fill_between(y.index, y["min"], y["max"], alpha=0.1)
    for ax in axes.flat:
        ax.axhline(0, c="gray", ls=":")
        ax.legend(fontsize=8, frameon=False)
        ax.set_xlabel("Training updates")
        ax.set_xscale("log")
        ax.grid(alpha=0.15)
    axes[0, 0].set_ylabel("NN hit rate minus held-out rate")
    axes[1, 0].set_ylabel("Validation minus training MSE")
    fig.tight_layout()
    fig.savefig(ROOT / "dynamics.png", dpi=160)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, arms in zip(
        axes,
        [
            ["N1", "A0", "N20"],
            ["A0", "Wide", "Large"],
            ["A0", "A0E", "Low", "High", "AN"],
        ],
    ):
        for arm in arms:
            z = (
                l.query("arm==@arm and step==10000")
                .groupby("bin")
                .gap.agg(["min", "median", "max"])
            )
            ax.plot(z.index, z["median"], label=arm)
            ax.fill_between(z.index, z["min"], z["max"], alpha=0.1)
        ax.legend(fontsize=8)
        ax.axhline(0, c="gray", ls=":")
        ax.set_xlabel("Noise bin")
    axes[0].set_ylabel("Validation minus training MSE")
    fig.tight_layout()
    fig.savefig(ROOT / "bins.png", dpi=160)


if __name__ == "__main__":
    main()
