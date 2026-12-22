"""Matched-seed differences and threshold sensitivity without survivor-only averaging."""

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.siyi_recovery import ROOT


def pairs(z, eligible):
    rows = []
    comparisons = [
        ("A0E", "A0"),
        ("SE", "S"),
        ("ME", "M"),
        ("IE", "I"),
        ("AH", "AL"),
        ("AH", "A0"),
        ("AL", "A0"),
        ("EH", "EL"),
        ("EH", "A0E"),
        ("EL", "A0E"),
        ("HighIS", "High"),
        ("LowIS", "Low"),
        ("D128", "I"),
        ("D32", "I"),
        ("R16", "R8"),
        ("Match2", "Scale2"),
        ("HalfMatch", "Half"),
        ("V", "A0E"),
        ("Out", "VX"),
        ("ISkip", "I"),
        ("SSkip", "S"),
    ]
    comparisons += [
        (a, "A0")
        for a in [
            "AN",
            "Linear",
            "Cosine",
            "LogNormal",
            "Low",
            "High",
            "LowIS",
            "HighIS",
            "Skip",
            "Out",
            "Eps",
            "V",
            "VX",
            "N1",
            "N20",
            "Wide",
            "NoNorm",
        ]
    ]
    for a, b in comparisons:
        if a not in eligible or b not in eligible:
            continue
        x = z[z.arm == a].merge(
            z[z.arm == b], on=["step", "seed"], validate="one_to_one"
        )
        for k in [400, 800, 1000, 10000]:
            d = x[x.step == k]
            for key in ["mse", "risk", "cov", "spec"]:
                delta = d[key + "_x"] / d[key + "_y"] - 1
                rows.append(
                    [
                        a,
                        b,
                        k,
                        key,
                        len(delta),
                        delta.median(),
                        delta.min(),
                        delta.max(),
                        (delta < 0).sum(),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "arm",
            "baseline",
            "step",
            "metric",
            "pairs",
            "median",
            "minimum",
            "maximum",
            "lower",
        ],
    ).to_csv(ROOT / "paired.csv", index=False)


def plots(losses, z):
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.1), layout="constrained")
    for axes, aa, ll in [
        (
            axs[0],
            ["A0", "Linear", "Cosine", "LogNormal"],
            ["Exponential", "Linear", "Cosine", "Log-normal"],
        ),
        (
            axs[1],
            ["A0", "Low", "High", "LowIS", "HighIS"],
            ["Balanced", "Low 80%", "High 80%", "Low + IS", "High + IS"],
        ),
    ]:
        for a, lab, c in zip(
            aa, ll, ["#1564de", "#e96116", "#008978", "#9432bc", "#754827"]
        ):
            for ax, key in zip(axes, ["loss", "mse", "spec"]):
                sub = losses if key == "loss" else z
                x = sub[
                    (sub.arm == a)
                    & (sub.seed <= 403)
                    & (sub.step > 0)
                    & (sub.step <= 10000)
                ]
                series = x.groupby("step")[key].median()
                if key == "loss":
                    series = series.rolling(5, min_periods=1).mean()
                ax.plot(
                    series.index / 1000,
                    series,
                    color=c,
                    label=lab,
                    lw=1.7,
                    marker="o" if key != "loss" else None,
                    ms=3,
                )
                ax.set_xscale("log")
                ax.set_xticks(
                    [0.1, 0.4, 1, 2, 4, 10], labels=["0.1", "0.4", "1", "2", "4", "10"]
                )
                ax.minorticks_off()
                ax.grid(axis="y", alpha=0.2)
                ax.set_xlabel("Thousands of updates")
        axes[2].set_yscale("log")
        axes[2].axhline(0.2, ls=":", color="gray")
        axes[0].legend(frameon=True, ncol=2, fontsize=8)
    for ax, t in zip(
        axs[0],
        [
            "Training objective (500-step smoothing)",
            "Shared validation x₀ MSE",
            "Generated spectrum error",
        ],
    ):
        ax.set_title(t, loc="left", weight="bold")
    fig.suptitle(
        "Schedules and sampling   /   median of three matched seeds   /   direct x₀"
    )
    fig.savefig(ROOT / "plots/noise.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    curves = pd.read_csv(ROOT / "curves.csv")
    valid = set(pd.read_csv(ROOT / "groups.csv").query("cohort=='main'").arm)
    pairs(curves, valid)
    plots(pd.read_csv(ROOT / "losses.csv").query("kind=='train'"), curves)
