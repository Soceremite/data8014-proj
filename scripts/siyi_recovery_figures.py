"""Mechanism checks, per-seed paired diagnostics and recovery timing."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_recovery import ROOT


def gap():
    tab = pd.read_csv(ROOT / "late_gap.csv")
    long = pd.read_csv(ROOT / "long.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.65), layout="constrained")
    for ax, a, t in zip(axes, ["A0", "A0E"], ["Direct x₀", "EDM"]):
        for key, color in [("train", "#1461da"), ("validation", "#ec611a")]:
            x = tab[tab.arm == a].pivot(index="step", columns="seed", values=key)
            y = x - x.loc[30000]
            ax.plot(
                y.index / 1000, y.median(axis=1), ".-", lw=2, color=color, label=key
            )
            ax.fill_between(
                y.index / 1000, y.min(axis=1), y.max(axis=1), color=color, alpha=0.1
            )
        ax.set_title(t + "   /   native loss change vs 30k")
        ax.axhline(0, ls=":", color="gray")
    for a, color in [("A0", "#1461da"), ("A0E", "#ec611a")]:
        z = long[long.arm == a].pivot(index="step", columns="seed", values="spec")
        axes[2].plot(
            z.index / 1000,
            z.median(axis=1),
            ".-",
            lw=2,
            color=color,
            label="Direct x₀" if a == "A0" else "EDM",
        )
        axes[2].fill_between(
            z.index / 1000, z.min(axis=1), z.max(axis=1), color=color, alpha=0.1
        )
    axes[2].set_title("Generated variance   /   mean |log ratio|")
    for ax in axes:
        ax.legend(frameon=False)
        ax.set_xlabel("Thousands of updates")
        ax.grid(alpha=0.16)
    fig.suptitle(
        "Long replay   /   standard spectrum   /   median and range across six seeds"
    )
    fig.savefig(ROOT / "gap.png", dpi=145)
    plt.close(fig)


def mode_plot():
    df = pd.read_csv(ROOT / "modes.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for a, ax in zip(["M", "A0", "S"], axes):
        for s, c in zip([401, 402, 403], ["#1461da", "#ec611a", "#008978"]):
            x = df[(df.arm == a) & (df.seed == s)]
            obs = x.dropna()
            slope, inter = np.polyfit(np.log(obs.lam), np.log(obs.time), 1)
            ax.scatter(obs.lam, obs.time, color=c, s=10, alpha=0.45)
            line = np.geomspace(obs.lam.min(), obs.lam.max(), 100)
            ax.plot(
                line,
                np.exp(inter) * line**slope,
                lw=1.3,
                color=c,
                label=f"{s}  slope {slope:.2f}",
            )
        ax.set(
            xlabel="Target variance",
            ylabel="First crossing (updates)",
            title=a
            + "   /   "
            + str(x.shape[0] * 3 - df[df.arm == a].time.notna().sum())
            + " of 192 omitted",
            xscale="log",
            yscale="log",
        )
        if a == "M":
            ax.set_xticks([0.5, 1, 2, 5], labels=["0.5", "1", "2", "5"])
            ax.minorticks_off()
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Geometric midpoint   /   observed crossings only   /   not a recovery tolerance"
    )
    fig.savefig(ROOT / "modes.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    gap()
    mode_plot()
