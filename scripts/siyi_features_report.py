"""Plot paired training curves and report descriptive sustained thresholds."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path("results/siyi_features")
old = root.parent / "siyi_scale"
x = pd.read_csv(root / "directions.csv")
assert len(x) == 5100 and not x.duplicated(["arm", "seed", "step", "bin"]).any()
gate = pd.read_csv(root.parent / "siyi_recovery/by_seed.csv")
assert x.merge(gate, on=["arm", "seed"], how="left").eligible.eq(True).all()
y = x.groupby(["arm", "seed", "step"], as_index=False)[["head", "tail"]].mean()
z = pd.read_csv(old / "summary/curves.csv").query("seed<=403 and step<=10000")
g = pd.read_csv(old / "generation.csv").query("seed<=403 and step<=10000")
colors = ["#0064c8", "#dc5e19", "#09846d", "#7856b4", "#444455"]
plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
)


def line(ax, data, col, label, c):
    q = data.groupby("step")[col].agg(["min", "median", "max"])
    ax.plot(q.index, q["median"], color=colors[c], label=label, lw=2)
    ax.fill_between(q.index, q["min"], q["max"], color=colors[c], alpha=0.09)


def finish(fig, axes, name):
    for ax in axes.flat:
        ax.grid(alpha=0.17)
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("Training updates")
        if name != "higher":
            ax.set_xscale("log")
            ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(root / (name + ".png"), dpi=170)
    plt.close(fig)


f, axes = plt.subplots(2, 3, figsize=(12, 6))
for i, a in enumerate(["I", "M", "A0", "S", "A0E", "SE"]):
    ax = axes.flat[i]
    for j, b in enumerate(["head", "tail"]):
        line(
            ax,
            z[(z.arm == a) & (z.step >= 10)],
            "norm_" + b,
            ["First 4", "Last 32"][j],
            j,
        )
    ax.set_ylim(0.001, 5)
    ax.set_title(
        ["Flat", "Mild", "Standard", "Steep", "Standard · EDM", "Steep · EDM"][i]
    )
f.suptitle("Denoising error relative to directional variance")
finish(f, axes, "spectrum")
f, axes = plt.subplots(2, 3, figsize=(12, 6))
for i, a in enumerate(["I", "M", "A0", "S", "A0E", "SE"]):
    ax = axes.flat[i]
    for j, b in enumerate(["head", "tail"]):
        line(ax, g[(g.arm == a) & (g.step >= 10)], b, ["First 4", "Last 32"][j], j)
    ax.set_ylim(0.015, 10)
    ax.set_title(
        ["Flat", "Mild", "Standard", "Steep", "Standard · EDM", "Steep · EDM"][i]
    )
f.suptitle("Generated variance · mean absolute log ratio")
finish(f, axes, "generation")
f, axes = plt.subplots(2, 3, figsize=(12, 6))
for i, arms in enumerate(
    [
        ["A0", "Cosine", "Linear", "LogNormal"],
        ["A0", "Low", "High", "LowIS", "HighIS"],
        ["A0", "A0E", "V", "VX"],
    ]
):
    for j, b in enumerate(["head", "tail"]):
        ax = axes[j, i]
        for c, a in enumerate(arms):
            line(
                ax,
                y[(y.arm == a) & (y.step > 0)],
                b,
                {"A0": "Direct x₀ · Exp", "A0E": "EDM", "VX": "v · x₀ loss"}.get(a, a),
                c,
            )
        ax.set_title(["Schedule", "Sampling", "Prediction"][i] + " · " + b)
f.suptitle("Directional denoising error · median and seed range")
finish(f, axes, "factors")
f, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, arms in zip(axes[:2], [["AH", "AL"], ["EH", "EL"]]):
    for c, a in enumerate(arms):
        line(
            ax,
            y[(y.arm == a) & (y.step > 0)],
            "tail",
            ["High first", "Low first"][c],
            c,
        )
    ax.set_title(("Direct x₀" if arms[0] == "AH" else "EDM") + " · tail")
for j in [1, 4, 7, 10]:
    line(
        axes[2],
        x.query('arm=="A0" and bin==@j and step>0'),
        "tail",
        f"Bin {j}",
        [1, 4, 7, 10].index(j),
    )
axes[2].set_title("Direct x₀ · tail by test noise")
finish(f, axes, "noise")
h = pd.read_csv(old / "aux/clone.csv")
f, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for i, ax in enumerate(axes):
    for c, a in enumerate(["A0", "AN"]):
        u = h[(h.arm == a) & (h.step >= 2000)]
        line(
            ax,
            u[u.bin == 7]
            if not i
            else u.groupby(["step", "seed"], as_index=False).gain.mean(),
            "gain",
            ["Gaussian training", "Non-Gaussian training"][c],
            c,
        )
    ax.axhline(0, color="grey", ls="--")
    ax.set_title(["Gain over linear · bin 7", "Gain over linear · all bins"][i])
finish(f, axes, "higher")
rec = []
for df, kind, thresholds in [(z, "norm_", [0.05, 0.1, 0.2]), (g, "", [0.2, 0.3, 0.5])]:
    for (a, s), v in df.groupby(["arm", "seed"]):
        for b in ["head", "tail"]:
            for t in thresholds:
                q = v.sort_values("step")
                ok = q[kind + b].iloc[::-1].cummax().iloc[::-1] <= t
                m = q[ok].step
                rec.append(
                    [
                        kind or "generation",
                        a,
                        s,
                        b,
                        t,
                        m.iloc[0] if len(m) >= 3 else np.nan,
                    ]
                )
r = pd.DataFrame(rec, columns=["metric", "arm", "seed", "group", "threshold", "start"])
r.to_csv(root / "times.csv", index=False)
print(
    r.query('arm in ["I","M","A0","S","A0E","SE"] and threshold in [0.1,0.3]').pivot(
        index=["metric", "arm", "group"], columns="seed", values="start"
    )
)
