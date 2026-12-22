"""Descriptive first 10k updates for runs passing the native loss rule."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1] / "results"
out = base / "siyi_part1"
out.mkdir(exist_ok=True)
runs = pd.read_csv(base / "siyi_loss/results.csv")
assert len(runs) == 78 and runs.status.eq("converged").all()
traces = []
rows = []
for r in runs.itertuples():
    name = f"{r.arm}_{r.seed}"
    p = base / "siyi_loss/original" / name
    if r.stage == "fresh":
        a = np.load(base / "siyi_loss/fresh" / name / "detail.npz")["loss"]
        b = np.load(base / "siyi_scale" / name / "detail.npz")["loss"]
        np.testing.assert_array_equal(a[: len(b)], b)
    v = pd.read_csv(p / "validation.csv").query("step<=10000")
    t = pd.read_csv(p / "train.csv").query("step<=10000")
    q = pd.read_csv(base / "siyi_scale" / name / "curves.csv").query("step<=10000")
    ref = v.loss.iloc[-3:].mean()
    z = {"arm": r.arm, "seed": r.seed, "reference": ref}
    for tol in [1, 2, 5]:
        ok = v.loss <= ref * (1 + tol / 100)
        keep = ok.iloc[::-1].cummin().iloc[::-1] & (v.step <= 8000)
        z[f"t{tol}"] = v.step[keep].min()
    for i in [0, 100, 400, 800, 1000, 2000, 5000, 10000]:
        for key in ["mse", "risk"]:
            z[f"{key}{i}"] = q.loc[q.step == i, key].iloc[0]
    for i in [1000, 2000, 5000, 10000]:
        z[f"val{i}"] = v.loc[v.step == i, "loss"].iloc[0]
    for key in ["mse", "risk"]:
        z[key + "late"] = q.loc[q.step > 9000, key].mean()
    rows.append(z)
    for tab, key in [(v, "validation"), (t, "training"), (q, "common")]:
        traces.append(tab.assign(arm=r.arm, seed=r.seed, kind=key))
df = pd.DataFrame(rows)
df.to_csv(out / "by_seed.csv", index=False)
data = pd.concat(traces)
d = df.query("seed<=403").groupby("arm").median()
d.to_csv(out / "medians.csv")
print(
    d[
        [
            "t1",
            "t2",
            "t5",
            "val1000",
            "val10000",
            "risk0",
            "risk1000",
            "risklate",
            "mselate",
        ]
    ]
    .round(5)
    .to_string()
)
print(df[df.t1.isna()].arm.tolist())
for x, y in [
    ("AH", "AL"),
    ("AH", "A0"),
    ("AL", "A0"),
    ("A0E", "A0"),
    ("SE", "S"),
    ("IE", "I"),
    ("ME", "M"),
    ("AN", "A0"),
]:
    pair = df.query("seed<=406").set_index(["arm", "seed"])
    a, b = pair.loc[x], pair.loc[y]
    delta = (a / b - 1).dropna(how="all")
    print(
        x,
        y,
        [
            (k, round(100 * delta[k].median(), 2), int((delta[k] < 0).sum()))
            for k in ["risk400", "risk800", "risk1000", "risklate", "mselate"]
        ],
    )
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "text.color": "#142338",
        "axes.titlecolor": "#142338",
        "axes.labelcolor": "#46596f",
        "xtick.color": "#46596f",
        "ytick.color": "#46596f",
    }
)
colors = ["#1461da", "#ee6c26", "#039479", "#883bc0"]


def panel(ax, arms, labels, title, kind, key, lo, hi, n=3, log=False):
    for a, label, c in zip(arms, labels, colors):
        sub = data[
            (data.arm == a)
            & (data.seed <= 400 + n)
            & (data.kind == kind)
            & data.step.between(lo, hi)
        ]
        mat = sub.pivot(index="step", columns="seed", values=key)
        ax.plot(
            mat.index,
            mat.median(axis=1),
            color=c,
            lw=2,
            label=label,
            marker="o" if kind != "common" else None,
            ms=3,
        )
        if len(arms) <= 3:
            ax.fill_between(
                mat.index, mat.min(axis=1), mat.max(axis=1), color=c, alpha=0.09
            )
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel("Optimizer updates")
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.24)
    ax.legend(frameon=False, fontsize=9, ncol=2)


def fig(name, title, panels, foot, vertical=False):
    f, axs = plt.subplots(1, 2, figsize=(12, 4.15))
    f.subplots_adjust(left=0.069, right=0.98, top=0.78, bottom=0.22, wspace=0.21)
    f.text(0.04, 0.91, title, fontsize=16, weight="bold")
    f.text(0.04, 0.035, foot, fontsize=9, color="#46596f")
    for ax, args in zip(axs, panels):
        panel(ax, *args)
        if vertical:
            for x in [400, 800]:
                ax.axvline(x, color="#677993", lw=1, ls="--")
    if name == "edm":
        for ax in axs:
            ax.set_ylim(0.00015, 0.2)
    f.savefig(out / (name + ".png"), dpi=165)
    plt.close(f)


sp = ["I", "M", "A0", "S"]
labels = ["Flat (0)", "Mild (0.75)", "Standard (1.5)", "Steep (2)"]
fig(
    "spectrum",
    "01    Data spectrum   /   Direct x₀",
    [
        (sp, labels, "Native validation loss", "validation", "loss", 1000, 10000),
        (
            sp,
            labels,
            "Excess MSE over the posterior mean",
            "common",
            "risk",
            100,
            10000,
            3,
            True,
        ),
    ],
    "Medians of seeds 401–403.   Left: fixed validation grid.   Right: separate diagnostic grid, log scale.   Total variance = 64 in all four arms.",
)
fig(
    "edm",
    "02    Parameterization   /   Matched prediction task",
    [
        (
            sp,
            labels,
            "Direct x₀   ·   excess MSE",
            "common",
            "risk",
            100,
            10000,
            3,
            True,
        ),
        (
            ["IE", "ME", "A0E", "SE"],
            labels,
            "EDM   ·   excess MSE",
            "common",
            "risk",
            100,
            10000,
            3,
            True,
        ),
    ],
    "Medians of seeds 401–403.   Common posterior target on a log scale.   The optimization objectives have different weights.",
)
curr = ["A0", "AH", "AL"]
cl = ["Mixed", "High first", "Low first"]
fig(
    "course",
    "03    Noise curriculum   /   Same examples, different order",
    [
        (
            curr,
            cl,
            "Training loss   ·   100-update blocks",
            "training",
            "loss",
            100,
            1400,
            6,
        ),
        (curr, cl, "Fixed-grid validation x₀ MSE", "common", "mse", 100, 1400, 6),
    ],
    "Median and range of six seeds.   At 400 updates the bias reverses.   From 800 onward the training stream is identical.",
    True,
)
fig(
    "data",
    "04    Data and model size   /   Direct x₀",
    [
        (
            ["A0", "N1", "N20"],
            ["5k", "1k", "20k"],
            "Native validation loss   ·   dataset size",
            "validation",
            "loss",
            1000,
            10000,
        ),
        (
            ["A0", "Wide", "NoNorm"],
            ["Width 256", "Width 512", "No LayerNorm"],
            "Excess MSE   ·   architecture",
            "common",
            "risk",
            500,
            10000,
            3,
            True,
        ),
    ],
    "Median and range of seeds 401–403.   Update counts are matched; compute per update differs by width.",
)
fig(
    "nonlinear",
    "05    Higher-order statistics   /   Matched population covariance",
    [
        (
            ["A0", "AN"],
            ["Gaussian", "Non-Gaussian"],
            "Native validation loss",
            "validation",
            "loss",
            1000,
            10000,
        ),
        (
            ["A0", "AN"],
            ["Gaussian", "Non-Gaussian"],
            "Excess MSE over each posterior mean",
            "common",
            "risk",
            500,
            10000,
            3,
            True,
        ),
    ],
    "Median and range of seeds 401–403.   Population covariance is matched; finite samples and posterior means differ.",
)

fig(
    "native",
    "00    Native validation loss   /   First 10,000 updates",
    [
        (
            sp,
            labels,
            "Direct x₀   ·   unweighted MSE",
            "validation",
            "loss",
            1000,
            10000,
        ),
        (
            ["IE", "ME", "A0E", "SE"],
            labels,
            "EDM   ·   weighted MSE",
            "validation",
            "loss",
            1000,
            10000,
        ),
    ],
    "Medians of seeds 401–403.   Compare the trajectory within each objective.   Loss scales differ between panels.",
)
pairs = []
for a, b in [
    ("SE", "S"),
    ("A0E", "A0"),
    ("IE", "I"),
    ("ME", "M"),
    ("Wide", "A0"),
    ("NoNorm", "A0"),
    ("N1", "A0"),
    ("N20", "A0"),
    ("AN", "A0"),
    ("AH", "AL"),
    ("AL", "A0"),
    ("AH", "A0"),
]:
    indexed = df.set_index(["arm", "seed"])
    diff = (indexed.loc[a] / indexed.loc[b] - 1).dropna()
    for k in ["val1000", "val10000", "mse400", "mse800", "mselate", "risklate"]:
        if a.endswith("E") and k.startswith("val"):
            continue
        pairs.append([a, b, k, len(diff), diff[k].median(), (diff[k] < 0).sum()])
pd.DataFrame(
    pairs,
    columns=["arm", "baseline", "metric", "pairs", "median_relative_change", "lower"],
).to_csv(out / "paired.csv", index=False)
