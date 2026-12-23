"""Summarize stored interventions separately from gradient and outcome comparisons."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_cross import NEW, P1, ROOT

C = ["#1464c8", "#de641c", "#009467", "#834bae", "#424252"]


def save(f, name):
    f.tight_layout()
    f.savefig(ROOT / (name + ".png"), dpi=165)
    plt.close(f)


def draw(ax, v, x, y, label, i):
    t = v.groupby(x)[y].agg(["min", "median", "max"])
    ax.plot(t.index, t["median"], ".-", label=label, c=C[i], lw=2)
    ax.fill_between(t.index, t["min"], t["max"], color=C[i], alpha=0.1)
    ax.grid(alpha=0.15)


def zone(x):
    return np.select([x <= 3, x <= 7], ["Low", "Mid"], "High")


def transfers():
    rows = []
    for arm in ["A0", "AH", "AL"]:
        for seed in [401, 402, 403]:
            z = np.load(P1 / f"{arm}_{seed}" / "transfer_800.npz")
            for j, h in enumerate(z["actual_steps"]):
                for i, s in enumerate(z["source_bins"]):
                    for b in range(10):
                        g = z["actual"][j, b, i]
                        rows.append(
                            [
                                arm,
                                seed,
                                h,
                                s,
                                b + 1,
                                z["before"][b],
                                g,
                                g - z["actual"][j, b, 3],
                                z["actual_mse"][j, b, i],
                                z["virtual"][b, s - 1] if s else np.nan,
                            ]
                        )
    d = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "seed",
            "horizon",
            "source",
            "target",
            "before",
            "gain",
            "vs_mix",
            "mse_gain",
            "virtual",
        ],
    )
    d["zone"] = zone(d.target)
    d.to_csv(ROOT / "interventions.csv", index=False)
    a = d.groupby(["arm", "seed", "horizon", "source", "zone"], as_index=False)[
        ["before", "gain", "vs_mix", "mse_gain"]
    ].mean()
    a["relative"] = a.gain / a.before
    a.to_csv(ROOT / "regions.csv", index=False)
    f, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, (h, key, title) in zip(
        axes,
        [
            (1, "gain", "1 Adam update"),
            (20, "gain", "20 Adam updates"),
            (20, "vs_mix", "20 updates vs mixed sampling"),
        ],
    ):
        for i, s in enumerate([2, 5, 9, 0]):
            if not s and key == "vs_mix":
                continue
            draw(
                ax,
                d.query('arm=="A0" and source==@s and horizon==@h'),
                "target",
                key,
                "Source " + str(s) if s else "Mixed",
                i,
            )
        ax.set_title(title)
        ax.set_xlabel("Target bin · low to high noise")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Risk reduction · positive helps")
    save(f, "transfer")
    f, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for i, s in enumerate([2, 5, 9]):
        for j, arm in enumerate(["A0", "AH", "AL"]):
            draw(
                axes[i],
                d.query("arm==@arm and source==@s and horizon==20"),
                "target",
                "gain",
                ["Mixed history", "High first", "Low first"][j],
                j,
            )
        axes[i].set_title(f"Source {s} · 20 updates")
        axes[i].set_xlabel("Target bin")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Risk reduction")
    save(f, "history")


def affinity():
    x = pd.read_csv(ROOT / "affinity.csv")
    assert len(x) == 13770
    x["distance"] = np.select([x.gap == 1, x.gap >= 6], ["near", "far"], "middle")
    z = x.groupby(
        ["arm", "seed", "step", "mode", "distance"], as_index=False
    ).cos.mean()
    z.to_csv(ROOT / "distance.csv", index=False)
    v = x.groupby(["arm", "seed", "step", "mode", "gap"], as_index=False).cos.mean()
    f, axes = plt.subplots(2, 3, figsize=(12, 7))
    for j, k in enumerate([100, 800, 10000]):
        a = (
            x.query('arm=="A0" and step==@k and mode=="independent"')
            .groupby(["a", "b"])
            .cos.median()
        )
        m = np.full((10, 10), np.nan)
        for (l, r), q in a.items():
            m[l - 1, r - 1] = m[r - 1, l - 1] = q
        ax = axes[0, j]
        im = ax.imshow(m, origin="lower", cmap="RdBu", vmin=-0.8, vmax=0.8)
        for set_ticks in [ax.set_xticks, ax.set_yticks]:
            set_ticks(range(10), range(1, 11))
        ax.set_title(f"{k:,} updates")
        f.colorbar(im, ax=ax, shrink=0.75)
        ax = axes[1, j]
        for i, mode in enumerate(["independent", "shared"]):
            draw(
                ax,
                v.query('arm=="A0" and step==@k and mode==@mode'),
                "gap",
                "cos",
                mode,
                i,
            )
        ax.set_ylim(-0.25, 1.02)
        ax.set_xlabel("Distance in log-noise bins")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].set_ylabel("Gradient cosine")
    f.suptitle("Direct x₀ · independent batches above, batch comparison below")
    save(f, "distance")
    f, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, arms, title in zip(
        axes,
        [
            ["A0", "I", "S", "AN"],
            ["A0", "A0E", "V", "Eps"],
            ["A0", "Low", "High", "Linear", "Cosine"],
        ],
        ["Data spectrum", "Prediction", "Noise allocation"],
    ):
        for j, arm in enumerate(arms):
            draw(
                ax,
                v.query('arm==@arm and step==10000 and mode=="independent"'),
                "gap",
                "cos",
                {
                    "A0": "Direct x₀",
                    "I": "Flat",
                    "S": "Steep",
                    "AN": "Non-Gaussian",
                    "A0E": "EDM",
                }.get(arm, arm),
                j,
            )
        ax.set_title(title)
        ax.set_xlabel("Noise-bin distance")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Independent-batch gradient cosine")
    save(f, "factors")


def outcomes():
    x = pd.read_csv(NEW / "bins.csv")
    x["zone"] = zone(x.bin)
    z = x.groupby(["arm", "seed", "step", "zone"], as_index=False).risk.mean()
    z.to_csv(ROOT / "outcomes.csv", index=False)
    f, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for row, arms in enumerate([["A0", "AH", "AL"], ["A0E", "EH", "EL"]]):
        for j, b in enumerate(["Low", "Mid", "High"]):
            ax = axes[row, j]
            for i, arm in enumerate(arms):
                draw(
                    ax,
                    z.query("arm==@arm and zone==@b"),
                    "step",
                    "risk",
                    ["Mixed", "High first", "Low first"][i],
                    i,
                )
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.set_xticks(
                [400, 800, 1000, 10000], ["400", "800", "1k", "10k"], rotation=30
            )
            ax.set_title(("Direct x₀" if not row else "EDM") + " · " + b)
            if not j:
                ax.legend(frameon=False, fontsize=8)
    save(f, "order")
    f, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, arms, title in zip(
        axes,
        [
            ["A0", "A0E", "V", "Eps"],
            ["A0", "Low", "High", "HighIS", "LowIS"],
            ["A0", "Linear", "Cosine", "LogNormal"],
        ],
        ["Prediction", "Noise sampling", "Schedule"],
    ):
        for i, arm in enumerate(arms):
            draw(
                ax,
                x.query("arm==@arm and step==10000"),
                "bin",
                "risk",
                {"A0": "Direct x₀ · Exp", "A0E": "EDM"}.get(arm, arm),
                i,
            )
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Validation bin")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Excess denoising risk")
    save(f, "bins")


if __name__ == "__main__":
    transfers()
    affinity()
    outcomes()
