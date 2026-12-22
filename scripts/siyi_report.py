"""Summarize each trajectory before aggregating seeds. Run with PYTHONPATH=."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_sweep import ARMS, BANDS, OUT
from src.analysis.siyi_metrics import summarize

STEPS = np.arange(0, 1001, 10)
LABELS = [f"{a + 1}-{b}" for a, b in BANDS]
COLORS = ["#b44019", "#9c7920", "#7057ae", "#007687"]
SEEDS = range(301, 306)


def collect():
    curves, rows, bins = [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            with np.load(OUT / "raw" / f"{arm}_{seed}.npz") as f:
                e, b, r = (f[k].astype(float) for k in ("error", "skip", "residual"))
                params = int(f["params"])
            assert e.shape == r.shape == (101, 4, 10) and b.shape == (4, 10)
            assert np.all(r <= e + 1e-5 * np.maximum(e, 1e-10))
            for i, band in enumerate(LABELS):
                key = {"arm": arm, "seed": seed, "band": band}
                err, base, res = e[:, i].mean(1), b[i].mean(), r[:, i].mean(1)
                rows.append(
                    dict(
                        **key,
                        params=params,
                        baseline=base,
                        raw_end=err[-5:].mean(),
                        **summarize(err, base, STEPS),
                    )
                )
                curves.append(
                    pd.DataFrame(
                        dict(
                            **key,
                            step=STEPS,
                            mse=err,
                            skip=base,
                            ratio=err / base,
                            init_ratio=err / err[0],
                            orthogonal=res,
                            parallel=err - res,
                        )
                    )
                )
                for j in range(10):
                    bins.append(
                        dict(
                            **key,
                            bin=j,
                            baseline=b[i, j],
                            raw_end=e[-5:, i, j].mean(),
                            **summarize(e[:, i, j], b[i, j], STEPS),
                        )
                    )
    return pd.concat(curves), pd.DataFrame(rows), pd.DataFrame(bins)


def plot(data, names, file, metric="ratio"):
    fig, axes = plt.subplots(
        len(names), 2, figsize=(11, 2.55 * len(names) + 0.7), squeeze=False
    )
    for row, name in enumerate(names):
        for col, group in enumerate(([0, 3], [1, 2])):
            ax = axes[row, col]
            for j in group:
                y = (
                    data[(data.arm == name) & (data.band == LABELS[j])]
                    .pivot(index="step", columns="seed", values=metric)
                    .values
                )
                ax.fill_between(STEPS, y.min(1), y.max(1), color=COLORS[j], alpha=0.12)
                ax.plot(
                    STEPS,
                    np.median(y, axis=1),
                    color=COLORS[j],
                    label=LABELS[j],
                    lw=1.8,
                )
            if metric != "mse":
                ax.axhline(0.5, ls="--", color=".45", lw=0.9)
            ax.set_yscale("log")
            ax.set_xlim(0, 1000)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.17)
            ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
            if col == 0:
                ax.set_ylabel(name, weight="bold")
            if row == len(names) - 1:
                ax.set_xlabel("Adam updates")
    title = {
        "ratio": "MSE / skip MSE",
        "mse": "Raw excess MSE per direction",
        "init_ratio": "MSE / initial MSE",
    }[metric]
    fig.suptitle(
        title + "    |    median and range of 5 seeds    |    log scale", fontsize=14
    )
    fig.tight_layout()
    fig.savefig(OUT / f"{file}.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    curves, rows, bins = collect()
    for name, frame in [("curves", curves), ("per_seed", rows), ("noise_bins", bins)]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.9g")
    keys = ["arm", "band"]
    groups = rows.groupby(keys, sort=False)
    summary = groups.median(numeric_only=True).drop(columns="seed")
    for metric in ["skip25", "skip50", "skip75", "stable50", "init50"]:
        counts = groups[metric].count()
        summary[metric + "_n"] = counts
        summary.loc[counts < len(SEEDS), metric] = np.nan
    summary.to_csv(OUT / "summary.csv", float_format="%.7g")
    sets = {
        "head": ["m3", "zero", "half", "double"],
        "architecture": ["m3", "m1", "m4", "gated", "shallow", "narrow", "no_norm"],
        "target": ["m3", "x0", "eps", "x0_matched", "eps_matched"],
        "schedule": ["m3", "low", "low_first", "high_first", "minsnr"],
        "sensitivity": ["m3", "slow", "flat", "steep"],
    }
    for name, arms in sets.items():
        plot(curves, arms, name)
    plot(curves, sets["head"], "initial", "init_ratio")
    plot(curves, ARMS[:4], "raw_head", "mse")
    for name in ("architecture", "target", "schedule", "sensitivity"):
        plot(curves, sets[name], "raw_" + name, "mse")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    for ax, metric, title in zip(
        axes[0],
        ["init_ratio", "ratio"],
        ["A    M3  /  own initial error", "B    M3  /  fixed skip error"],
    ):
        for j in (0, 3):
            line = curves[(curves.arm == "m3") & (curves.band == LABELS[j])]
            y = line.pivot(index="step", columns="seed", values=metric).values
            ax.fill_between(STEPS, y.min(1), y.max(1), color=COLORS[j], alpha=0.12)
            ax.plot(
                STEPS,
                np.median(y, axis=1),
                lw=2,
                color=COLORS[j],
                label="PC " + LABELS[j],
            )
        ax.axhline(0.5, ls="--", color=".45", lw=1)
        ax.set(
            xlim=(0, 500),
            ylim=(0, 1.17 if metric == "init_ratio" else 2.8),
            xlabel="Adam updates",
            ylabel="Relative error",
        )
        ax.set_title(title, loc="left", weight="bold")
    ax = axes[1, 0]
    for name, color in [
        ("m3", COLORS[3]),
        ("high_first", COLORS[0]),
        ("low_first", COLORS[2]),
    ]:
        line = curves[(curves.arm == name) & (curves.band == "1-4")]
        ax.plot(
            STEPS, line.groupby("step").mse.median(), color=color, label=name, lw=1.55
        )
    ax.axvline(500, color=".5", ls="--", lw=1)
    ax.set(xlim=(0, 1000), xlabel="Adam updates", ylabel="Raw MSE")
    ax.set_title("C    Noise schedule  /  PC 1–4", loc="left", weight="bold")
    ax = axes[1, 1]
    for name, color in [
        ("m3", COLORS[3]),
        ("eps_matched", COLORS[0]),
        ("x0_matched", COLORS[2]),
    ]:
        line = bins[(bins.arm == name) & (bins.band == "33-64")]
        ax.semilogy(
            range(10),
            line.groupby("bin").raw_end.mean(),
            color=color,
            label=name,
            marker="o",
            ms=4,
        )
    ax.set(xlabel="Noise bin  (low to high)", ylabel="Mean final MSE", xticks=range(10))
    ax.set_title("D    Prediction target  /  PC 33–64", loc="left", weight="bold")
    for ax in axes.flat:
        ax.grid(alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(OUT / "overview.png", dpi=130)
