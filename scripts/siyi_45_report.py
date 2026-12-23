"""Separate native loss audits from frozen generation diagnostics."""

import json

import matplotlib.pyplot as plt
import pandas as pd

from scripts.siyi_45_figures import C, save
from scripts.siyi_45_train import ROOT
from scripts.siyi_loss import check


def plot(ax, df, key, title, names, x="step", mul=1):
    for i, (a, label) in enumerate(names.items()):
        z = df[df.arm == a].groupby(x)[key].agg(["median", "min", "max"]) * mul
        ax.plot(z.index, z["median"], ".-", color=C[i], label=label, ms=4)
        ax.fill_between(z.index, z["min"], z["max"], color=C[i], alpha=0.1)
    ax.set_title(title)
    ax.set_xlabel("Noise bin" if x == "bin" else "Training updates")
    ax.ticklabel_format(axis="x", style="plain")
    ax.tick_params(labelsize=8)


if __name__ == "__main__":
    records = []
    hits = []
    loss = []
    gaps = []
    for path in sorted(ROOT.glob("*/done.json")):
        folder = path.parent
        rec = json.loads(path.read_text())
        t, v = [
            pd.read_csv(folder / (name + ".csv")) for name in ["train", "validation"]
        ]
        v = v.query("step>0 and step%500==0")
        for gate in folder.glob("gate*.json"):
            k = int(gate.stem[4:])
            info = check(t[t.step <= k], v[v.step <= k])
            assert abs(info["score"] - json.loads(gate.read_text())["score"]) < 1e-10
            records.append(dict(arm=rec["arm"], seed=rec["seed"], step=k, **info))
        if rec["arm"] == "G2":
            continue
        for prefix in ["", "late_"]:
            hits.append(pd.read_csv(folder / (prefix + "copy.csv")))
            gaps.append(pd.read_csv(folder / (prefix + "gap.csv")))
        loss.append(
            v.assign(
                arm=rec["arm"],
                seed=rec["seed"],
                train=t.loss.to_numpy().reshape(-1, 5).mean(1),
            )
        )
    audit = pd.DataFrame(records).sort_values(["arm", "seed", "step"])
    assert len(audit.groupby(["arm", "seed"])) == 12
    audit["pass005"] = audit.score < 0.005
    audit["pass03"] = audit.score < 0.03
    audit.to_csv(ROOT / "audit.csv", index=False)
    print(
        audit.groupby(["arm", "seed"]).tail(1)[
            ["arm", "seed", "step", "status", "score"]
        ]
    )
    h = pd.concat(hits)
    g = pd.concat(gaps)
    d = h.merge(
        g.groupby(["arm", "seed", "step"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns="bin"),
        validate="one_to_one",
    )
    d.to_csv(ROOT / "diagnostic.csv", index=False)
    print(
        d[d.step.isin([1000, 30000, 100000, 150000])]
        .groupby(["arm", "step"])[
            ["copy_rate", "alternate", "strict", "mmd", "gap", "risk"]
        ]
        .median()
        .to_string()
    )
    names = {"Base": "Direct x₀", "Mid": "Direct x₀ · less mid-noise"}
    f, axes = plt.subplots(2, 3, figsize=(13, 7))
    v = pd.concat(loss)
    plot(axes[0, 0], v, "train", "Native training loss", names)
    plot(axes[0, 1], v, "loss", "Native validation loss", names)
    plot(
        axes[0, 2],
        g.query("step==30000"),
        "gap",
        "Validation − train · x₀ MSE at 30k",
        names,
        "bin",
    )
    for j, (key, title) in enumerate(
        [
            ("copy_rate", "Calibrated NN hits (%)"),
            ("strict", "Distance ratio < 1/3 (%)"),
            ("mmd", "Generated vs population · MMD²"),
        ]
    ):
        plot(axes[1, j], d, key, title, names, mul=1 if j == 2 else 100)
    axes[0, 0].legend(frameon=False, fontsize=8)
    f.suptitle(
        "N = 512  /  reduced mid-noise is exploratory     •     median and range over three seeds"
    )
    save(f, axes, "small", False)
    u = pd.read_csv(ROOT / "long.csv")
    print(u.strict.max())
    f, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for j, (key, title) in enumerate(
        [
            ("gap", "Native validation − train"),
            ("copy_rate", "Training pool · hits (%)"),
            ("alt", "Independent pool · hits (%)"),
        ]
    ):
        plot(
            axes[j],
            u,
            key,
            title,
            {"A0": "Direct x₀", "A0E": "EDM"},
            mul=1 if not j else 100,
        )
    axes[0].legend(frameon=False)
    f.suptitle("N = 5,000    /    long-run diagnostics     •     six seeds")
    save(f, axes, "late", False)
