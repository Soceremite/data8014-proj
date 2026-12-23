"""Validate frozen evaluations, audit native losses and align time series by seed."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_joint_train import ARMS, ROOT, SEEDS
from scripts.siyi_loss import check
from src.probes.exp4_memorization import sustained_onset

WIDTH = ["W128", "W256", "W384"]
NOISE = ["W256", "Mid", "MidIS", "LargeN"]
LABELS = dict(
    zip(
        ARMS,
        [
            "W = 384",
            "Half middle",
            "W = 256",
            "W = 128",
            "N = 5,000",
            "Half + correction",
        ],
        strict=True,
    )
)
COLORS = {
    "W128": "#208375",
    "W256": "#1762BD",
    "W384": "#BD4B23",
    "Mid": "#C55320",
    "MidIS": "#8249A3",
    "LargeN": "#19846C",
}


def read(name):
    return pd.concat(
        [
            pd.read_csv(f)
            for f in ROOT.glob("*/" + name + ".csv")
            if f.parent.name.split("_")[0] in ARMS
        ],
        ignore_index=True,
    )


def audit():
    rows = []
    loss = []
    for a in ARMS:
        for seed in SEEDS:
            path = ROOT / f"{a}_{seed}"
            rec = json.loads((path / "done.json").read_text())
            t, v = [
                pd.read_csv(path / (name + ".csv")) for name in ["train", "validation"]
            ]
            v = v.query("step>0 and step%500==0").copy()
            assert rec["optimizer_entries"] == 0 and rec["target"] == "direct_x0"
            assert t.step.max() == v.step.max() == rec["step"]
            for f in path.glob("gate*.json"):
                k = int(f.stem[4:])
                report = check(t[t.step <= k], v[v.step <= k])
                assert abs(report["score"] - json.loads(f.read_text())["score"]) < 1e-9
            info = check(t, v)
            assert abs(info["score"] - rec["score"]) < 1e-9
            v["train"] = t.loss.to_numpy().reshape(-1, 5).mean(1)
            loss.append(v.assign(arm=a, seed=seed))
            rows.append(
                {
                    **rec,
                    "best": v.loc[v.loss.idxmin(), "step"],
                    "min_val": v.loss.min(),
                    "pass_half": info["score"] < 0.005,
                    "pass_three": info["score"] < 0.03,
                }
            )
    d = pd.DataFrame(rows)
    assert d.query('arm!="LargeN"').groupby("seed").data.nunique().eq(1).all()
    assert d.query("width==256").groupby("seed").init.nunique().eq(1).all()
    d.to_csv(ROOT / "audit.csv", index=False)
    print(
        d.groupby("arm")
        .agg(
            {
                "params": "first",
                "score": ["min", "max"],
                "step": ["min", "max"],
                "pass_half": "sum",
                "pass_three": "sum",
                "best": "median",
                "min_val": "median",
                "val_w3": "median",
            }
        )
        .to_string()
    )
    return d, pd.concat(loss)


def events(g, spacing):
    g = g[g.step % spacing == 0].sort_values("step")
    result = {}
    for h in [1, 5, 10, 50, 90]:
        k = sustained_onset(g.step, g.strong >= h / 100)
        result[f"t{h}"] = k
        result[f"prev{h}"] = g[g.step < k].step.max() if k else None
    result["calibrated"] = sustained_onset(g.step, g.copy_positive)
    return result


def measurements(audit):
    p = read("probe")
    p["gain"] = 100 * (p.acc - p.raw)
    q = read("confirm")
    m = read("mem30")
    ids = ["arm", "seed", "step"]
    assert not m.duplicated(ids).any()
    assert p.groupby(ids).size().eq(10).all()
    assert q.groupby(ids).size().eq(10).all()
    assert p.groupby(["seed", "bin"]).raw.nunique().eq(1).all()
    assert m.copy_calibration_pass.all()
    m["val"] = m[[f"val{i}" for i in range(1, 11)]].mean(axis=1)
    m["gap"] = m[[f"gap{i}" for i in range(1, 11)]].mean(axis=1)
    m["stepW"] = m.step * m.arm.map(ARMS) / 256
    m["pct"] = 100 * m.strong
    b = p.query("bin==6").pivot(index=ids, columns="layer", values="gain").reset_index()
    joined = m.merge(b, on=ids, validate="one_to_one")
    assert len(joined) == len(m)
    joined.to_csv(ROOT / "paired.csv", index=False)
    out = []
    for row in audit.itertuples():
        a, s = row.arm, row.seed
        g = joined.query("arm==@a and seed==@s").sort_values("step")
        assert g.step.max() == row.step
        assert set(range(500, 10001, 500)) <= set(g.step)
        z = g[g.step <= 30000]
        c = q.query("arm==@a and seed==@s and bin==6").set_index("step")
        entry = {
            "arm": a,
            "seed": s,
            "width": row.width,
            "end": row.step,
            **events(g, 500),
            **{key + "_1k": v for key, v in events(g, 1000).items()},
        }
        for layer in ["block2", "last"]:
            k = z.loc[z[layer].idxmax(), "step"]
            entry[layer + "_peak"] = k
            entry[layer + "_delta"] = (
                z.loc[z.step == k, layer].item() - z.loc[z.step == 30000, layer].item()
            )
            entry[layer + "_confirmed_drop"] = (
                c.loc[k, layer] - c.loc[30000, layer]
            ) * 100
            entry[layer + "_peak_mem"] = g.loc[g.step == k, "pct"].item()
        out.append(entry)
    d = pd.DataFrame(out)
    d["exposures"] = d.t5 * 64 / np.where(d.arm == "LargeN", 5000, 256)
    d["rescaled"] = d.t5 * d.width / np.where(d.arm == "LargeN", 5000, 256)
    d.to_csv(ROOT / "events.csv", index=False)
    print(
        d[
            [
                "arm",
                "seed",
                "t1",
                "t5",
                "t10",
                "t50",
                "t90",
                "t5_1k",
                "calibrated",
                "rescaled",
                "block2_peak",
                "last_peak",
                "block2_confirmed_drop",
                "last_confirmed_drop",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        joined.query("step in [1000,2000,5000,10000,30000]")
        .groupby(["arm", "step"])[["block2", "last", "pct", "mmd", "gap", "val"]]
        .median()
        .round(4)
        .to_string()
    )
    print("Independent pool maximum", m.alt.max())
    q.to_csv(ROOT / "independent.csv", index=False)
    return joined, p, q


def plot(ax, data, arms, y, title, x="step", limit=30000):
    for a in arms:
        z = data[(data.arm == a) & (data.step <= limit)]
        g = z.groupby(x)[y].agg(["min", "median", "max", "size"]).query("size==3")
        ax.plot(g.index / 1000, g["median"], color=COLORS[a], label=LABELS[a], lw=2)
        ax.fill_between(g.index / 1000, g["min"], g["max"], color=COLORS[a], alpha=0.11)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(
        "Updates (thousands)" if x == "step" else "Updates × W / N (thousands)"
    )
    ax.grid(alpha=0.17)
    ax.spines[["top", "right"]].set_visible(False)


def save(f, title, name):
    f.suptitle(title, fontsize=14)
    f.tight_layout()
    f.savefig(ROOT / (name + ".png"), dpi=170)
    plt.close(f)


def figures(d, p, q, l):
    f, ax = plt.subplots(1, 3, figsize=(13, 4))
    for j, (key, title) in enumerate(
        [
            ("pct", "Strong training neighbors (%)"),
            ("val", "Held-out denoising MSE"),
            ("pct", "Rescaled strong neighbors (%)"),
        ]
    ):
        plot(ax[j], d, WIDTH, key, title, x="stepW" if j == 2 else "step")
    ax[0].legend(frameon=False)
    save(f, "Direct x₀   /   Width and memorization   ·   N = 256", "width")
    f, ax = plt.subplots(2, 3, figsize=(13, 7))
    for i, arms in enumerate([WIDTH, NOISE]):
        for j, (key, title) in enumerate(
            [
                ("block2", "Block 2 gain (pp)"),
                ("last", "Pre-readout gain (pp)"),
                ("pct", "Strong training neighbors (%)"),
            ]
        ):
            plot(ax[i, j], d, arms, key, title)
        ax[i, 2].legend(frameon=False, fontsize=8, loc="lower right")
    save(
        f,
        "Same checkpoints   /   Probe gain at σ = 1.40 and full-sample memorization",
        "joint",
    )
    f, ax = plt.subplots(2, 3, figsize=(13, 7))
    for a, axis in zip(
        ["W128", "W256", "W384", "Mid", "MidIS", "LargeN"], ax.flat, strict=True
    ):
        for j, seed in enumerate(SEEDS):
            g = l[(l.arm == a) & (l.seed == seed)]
            for key, col in [("train", "#007469"), ("loss", "#c04d19")]:
                axis.plot(
                    g.step / 1000,
                    g[key],
                    c=col,
                    alpha=0.7,
                    lw=1,
                    label=("Training" if key == "train" else "Validation")
                    if j == 0
                    else None,
                )
            axis.scatter(g.step.iloc[-1] / 1000, g.loss.iloc[-1], c="#c04d19", s=12)
        axis.set_title(LABELS[a])
        axis.set_xlabel("Updates (thousands)")
        axis.grid(alpha=0.15)
    ax[0, 0].legend(frameon=False)
    save(
        f, "Native losses   /   All three seeds up to their own stopping point", "loss"
    )
    f, ax = plt.subplots(1, 3, figsize=(13, 4))
    for j, k in enumerate([2000, 10000, 30000]):
        u = q[q.step == k].copy()
        u["pct"] = 100 * u.strong
        for a in NOISE:
            z = u[u.arm == a].groupby("bin").pct.median()
            ax[j].plot(z.index, z, ".-", lw=2, label=LABELS[a], c=COLORS[a])
        ax[j].set_title(f"{k:,} updates")
        ax[j].set_xlabel("Evaluation noise bin")
        ax[j].grid(alpha=0.15)
    ax[0].set_ylabel("Strong training neighbors (%)")
    ax[0].legend(frameon=False, fontsize=8)
    save(
        f,
        "One denoising prediction   /   Fresh population inputs at each noise level",
        "single",
    )


if __name__ == "__main__":
    a, l = audit()
    d, p, q = measurements(a)
    figures(d, p, q, l)
