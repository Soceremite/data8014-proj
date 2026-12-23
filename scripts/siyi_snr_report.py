"""Part VI. Rebuild matched controls and plots from frozen metrics and replay."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.siyi_45_train import remap
from scripts.siyi_snr import OUT, SEEDS, STATIC, read, replay
from scripts.siyi_synthesis import COL as palette

COL = [*palette, "#be407f"]

torch.set_num_threads(1)


def save(t, name):
    t.to_csv(OUT / (name + ".csv"), index=False)
    return t


def plot():
    return plt.subplots(1, 3, figsize=(13, 3.85), layout="constrained")


def finish(f, name):
    for ax in f.axes:
        ax.grid(axis="y", alpha=0.19)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    f.savefig(OUT / (name + ".png"), dpi=170)
    plt.close(f)


def line(ax, data, x, y, label, i):
    d = data.groupby(x)[y].agg(["median", "min", "max"])
    ax.plot(d.index, d["median"], ".-", color=COL[i], label=label)
    ax.fill_between(d.index, d["min"], d["max"], color=COL[i], alpha=0.13)


def rho(x, y):
    return x.rank().corr(y.rank())


keys = ["arm", "seed", "step"]
d = read("features/directions").groupby(keys, as_index=False)[["head", "tail"]].mean()
r = read("recovery/curves").loc[lambda t: t.seed.isin(SEEDS)]
e = pd.read_csv(OUT / "exposure.csv").query('group=="tail" and step==10000')
areas = []
for (a, seed), g in d[d.arm.isin(STATIC) & d.step.between(100, 10000)].groupby(
    ["arm", "seed"]
):
    g = g.sort_values("step")
    assert len(g) == 9
    areas.append([a, seed, np.trapezoid(g["tail"], np.log10(g.step)) / 2])
auc = pd.DataFrame(areas, columns=["arm", "seed", "area"])
s = save(
    e.merge(d, on=keys).merge(r, on=keys).merge(auc, on=["arm", "seed"], how="left"),
    "policies",
)
assert len(s) == 30
print(s.groupby("arm")[["c01", "c1", "c10", "tail", "mse", "spec"]].median())
rows = []
for seed, g in s[s.arm.isin(STATIC)].groupby("seed"):
    assert len(g) == 6
    for x in ["c01", "c1", "c10"]:
        for y in ["tail", "spec", "mse", "area"]:
            rows.append([seed, x, y, rho(g[x], g[y])])
print(
    save(pd.DataFrame(rows, columns=["seed", "cut", "metric", "rho"]), "rank")
    .groupby(["cut", "metric"])
    .rho.agg(["min", "median", "max"])
)
b = pd.read_csv(OUT / "mass.csv").query("step==10000")
b["logSNR"] = 4 - 2 * np.log10(8000) * (b.bin - 0.5) / 10
f, ax = plot()
for i, a in enumerate(["A0", "Cosine", "Linear"]):
    name = ["Exponential", "Cosine", "Linear"][i]
    line(ax[0], b[b.arm == a], "logSNR", "mass", name, i)
    line(ax[1], d[(d.arm == a) & (d.step >= 100)], "step", "tail", name, i)
    line(
        ax[2],
        r[(r.arm == a) & (r.step >= 100) & (r.step <= 10000)],
        "step",
        "spec",
        name,
        i,
    )
ax[0].set(
    title="Training draws",
    xlabel="log₁₀ SNR  (unit variance)",
    ylabel="Probability per bin",
    yscale="log",
)
for a, title in zip(
    ax[1:], ["Weak PC relative error", "Generated spectrum error"], strict=True
):
    a.set(xscale="log", yscale="log", xlabel="Training step", title=title)
finish(f, "coverage")
m = pd.read_csv(OUT / "matched.csv")
m["band"] = np.where(m.pc <= 4, "first", "last")
h = save(
    m[(m.pc <= 4) | (m.pc > 32)]
    .groupby(keys + ["snr", "band"])
    .error.mean()
    .unstack()
    .reset_index(),
    "bands",
)
print(h.query("snr==1").groupby(["arm", "step"])[["first", "last"]].median())
print(h.query('arm=="A0" and step==10000').groupby("snr")[["first", "last"]].median())
f, ax = plot()
for p, a, title in zip(
    ax,
    ["I", "M", "A0"],
    ["Flat spectrum", "Mild spectrum", "Standard spectrum"],
    strict=True,
):
    for i, y in enumerate(["first", "last"]):
        line(p, h[(h.arm == a) & (h.snr == 1)], "step", y, ["PC 1–4", "PC 33–64"][i], i)
    p.set(
        title=title,
        xscale="log",
        yscale="log",
        ylim=(0.0005, 2),
        xlabel="Training step  ·  PC SNR = 1",
    )
ax[0].set_ylabel("Relative posterior error")
finish(f, "matched")
z = save(
    r.query(
        'arm in ["Half","HalfMatch","Scale2","Match2","A0"] and step>=100 and step<=10000'
    )
    .groupby(["step", "arm"])
    .mse.median()
    .unstack()
    .dropna()
    .reset_index(),
    "scale",
)
print(z.iloc[[0, -1]])
f, ax = plot()
for i, arms in enumerate([["Half", "A0", "Scale2"], ["HalfMatch", "A0", "Match2"]]):
    for j, a in enumerate(arms):
        ax[i].plot(z.step, z[a], ".-", label=["0.5×", "1×", "2×"][j], color=COL[j])
    ax[i].set(
        xscale="log",
        xlabel="Training step",
        title=["Fixed noise", "Noise scaled with data"][i],
        ylim=(0.29, 0.59),
    )
ax[0].set_ylabel("MSE / data variance")
aff = read("cross/affinity").query('arm=="A0" and mode=="independent"').copy()
aff["distance"] = aff.gap * (2 * np.log10(8000) / 10)
v = []
for (seed, k), g in aff.groupby(["seed", "step"]):
    v.append(
        [
            seed,
            k,
            rho(g.distance, g.cos),
            g[g.gap == 1].cos.mean(),
            g[g.gap >= 7].cos.mean(),
        ]
    )
print(
    save(pd.DataFrame(v, columns=["seed", "step", "rho", "near", "far"]), "distance")
    .groupby("step")
    .median()
)
for i, k in enumerate(sorted(aff.step.unique())):
    line(
        ax[2],
        aff[aff.step == k].groupby(["seed", "distance"], as_index=False).cos.mean(),
        "distance",
        "cos",
        str(k) + " steps",
        i,
    )
ax[2].set(
    title="Cross-noise gradients",
    xlabel="Absolute log₁₀ SNR difference",
    ylabel="Cosine similarity",
)
finish(f, "scale_distance")
inter = read("cross/interventions").query(
    'arm=="A0" and horizon==20 and source in [2,9] and target in [2,9] and source!=target'
)
print(save(inter, "transfer").groupby("source")[["before", "gain", "vs_mix"]].median())
ev = read("joint/events")
counts = []
for seed, g in ev.groupby("seed"):
    blocks = []
    for j in range(16):
        _, _, sig, ix = replay(seed + j * 1000, "A0")
        blocks.append(sig[ix])
    sig = torch.cat(blocks)
    for a in g.itertuples():
        if pd.isna(a.t5):
            continue
        t = remap(sig) if a.arm.startswith("Mid") else sig
        mid = (
            ((t > 0.01 * 8000**0.3) & (t < 0.01 * 8000**0.7))
            .view(-1, 64)
            .sum(1)
            .cumsum(0)
        )
        for label, prev, k in [("5%", a.prev5, a.t5), ("50%", a.prev50, a.t50)]:
            n = int(mid[int(k) - 1])
            counts.append(
                [
                    a.arm,
                    seed,
                    label,
                    prev,
                    k,
                    int(mid[int(prev) - 1]) if prev > 0 else 0,
                    n,
                    n * (2 if a.arm == "MidIS" else 1),
                ]
            )
c = save(
    pd.DataFrame(
        counts,
        columns=[
            "arm",
            "seed",
            "target",
            "prev",
            "step",
            "prev_count",
            "count",
            "weighted",
        ],
    ),
    "memory",
)
print(
    c.groupby(["target", "arm"])[["step", "prev_count", "count", "weighted"]].median()
)
p = (
    read("45/probe")
    .query('layer=="block2" and step==10000')
    .groupby(["arm", "bin"], as_index=False)
    .extra.mean()
)
p["logSNR"] = 4 - 2 * np.log10(8000) * (p.bin - 0.5) / 10
print(save(p, "probe").loc[p.groupby("arm").extra.idxmax()])
j = read("joint/paired").query("step<=30000")
f, ax = plot()
for i, a in enumerate(["G1", "G0", "G2"]):
    data = p[p.arm == a]
    ax[0].plot(
        data.logSNR, data.extra, ".-", color=COL[i], label=["20%", "50%", "80%"][i]
    )
ax[0].set(
    title="Class separation  ·  10k",
    xlabel="log₁₀ SNR  (unit variance)",
    ylabel="Probe gain over input (pp)",
)
for t, arms, title in [
    (ax[1], ["W256", "Mid", "MidIS"], "Middle-bin sampling"),
    (ax[2], ["W256", "W128", "W384", "LargeN"], "Fixed noise distribution"),
]:
    for i, a in enumerate(arms):
        line(t, j[j.arm == a], "step", "pct", a, i)
    t.set(xscale="log", xlabel="Training step", title=title, ylabel="Strong hits (%)")
finish(f, "memory")

f, ax = plot()
for i, a in enumerate(["Linear", "Cosine", "High", "A0", "LogNormal", "Low"]):
    label = [
        "Linear",
        "Cosine",
        "High noise",
        "Exponential",
        "Log-normal",
        "Low noise",
    ][i]
    line(ax[0], d[(d.arm == a) & (d.step >= 100)], "step", "tail", label, i)
    g = s[s.arm == a]
    for t, y in zip(ax[1:], ["area", "tail"], strict=True):
        t.scatter(g.c1 * 100, g[y], s=13, alpha=0.45, color=COL[i])
        t.scatter(
            g.c1.median() * 100,
            g[y].median(),
            s=44,
            marker="D",
            color=COL[i],
            label=label,
        )
ax[0].set(
    xscale="log", yscale="log", xlabel="Training step", title="Weak PC relative error"
)
for t, title in zip(ax[1:], ["Mean error over log steps", "Error at 10k"], strict=True):
    t.set(xscale="log", xlabel="Weak PC exposure at SNR ≥ 1 (%)", title=title)
finish(f, "ranking")
