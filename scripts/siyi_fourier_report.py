"""Rebuild paired results, without modifying model files."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_fourier import ROOT
from scripts.siyi_fourier_eval import audit

KEY = ["arch", "case", "policy", "seed"]
CASES = ["natural", "reverse", "flat", "shuffle"]
LABELS = [
    "Low power 1.8 · high 0.2",
    "Low power 0.2 · high 1.8",
    "Equal power",
    "Mixed within bands",
]
C = ["#0864D5", "#DA581D", "#11886D", "#9939AA"]


def collect():
    runs = []
    frames = {x: [] for x in ["train", "val", "error", "power"]}
    for d in sorted(ROOT.glob("*/done.json")):
        f = d.parent
        if not (f / "error.csv").exists():
            continue
        r = audit(f)
        runs.append(r)
        for name, items in frames.items():
            if name == "power" and r["policy"] != "exp":
                continue
            v = pd.read_csv(f / (name + ".csv"))
            assert np.isfinite(v.select_dtypes("number")).all().all()
            items.append(v.assign(**{k: r[k] for k in KEY}))
    a = pd.DataFrame(runs)
    assert not a.duplicated(KEY).any()
    assert a.groupby(["arch", "seed"]).init.nunique().max() == 1
    assert a.groupby(["case", "seed"]).data.nunique().max() == 1
    for _, g in a.query('arch!="mlp"').groupby("seed"):
        assert g.init.nunique() == 1
    a["eligible"] = a.status.eq("converged")
    a.to_csv(ROOT / "audit.csv", index=False)
    out = []
    for name, items in frames.items():
        df = pd.concat(items, ignore_index=True)
        df.to_csv(ROOT / (name + ".csv"), index=False)
        out.append(df.merge(a[a.eligible][KEY], on=KEY))
    return a, *out


def times(e, g):
    rows = []
    for data, col, thresholds in [
        (e, "error", [0.05, 0.1, 0.2]),
        (g, "power", [0.1, 0.2, 0.3]),
    ]:
        for keys, v in data.groupby(KEY + ["band"]):
            v = v.sort_values("step")
            for t in thresholds:
                ok = v[col].le(t)
                hits = v[ok.iloc[::-1].cummin().iloc[::-1]].step
                rows.append([*keys, col, t, hits.iloc[0] if len(hits) >= 3 else np.nan])
    a = pd.DataFrame(rows, columns=KEY + ["band", "metric", "threshold", "time"])
    a.to_csv(ROOT / "times.csv", index=False)
    d = a.pivot(index=KEY + ["metric", "threshold"], columns="band", values="time")
    d["delta"] = d.high - d.low
    d.to_csv(ROOT / "paired.csv")
    v = d.reset_index().groupby(["arch", "case", "policy", "metric", "threshold"])
    c = v[["low", "high", "delta"]].count()
    m = v[["low", "high", "delta"]].median().where(c == 3)
    m.join(c.add_suffix("_n")).to_csv(ROOT / "summary.csv")


def line(ax, v, y, label, i):
    q = v.groupby("step")[y].agg(["median", "min", "max"])
    if q.empty:
        return
    ax.plot(q.index, q["median"], label=label, color=C[i], lw=2)
    ax.fill_between(q.index, q["min"], q["max"], color=C[i], alpha=0.12)


def save(f, axes, name):
    for ax in axes.flat:
        ax.grid(alpha=0.18)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training updates")
        ax.spines[["top", "right"]].set_visible(False)
    f.tight_layout()
    f.savefig(ROOT / (name + ".png"), dpi=165)
    plt.close(f)


def grid(d, col):
    f, axes = plt.subplots(2, 4, figsize=(14, 6.2), sharey=True)
    for row, a in enumerate(["mlp", "cnn"]):
        for j, c in enumerate(CASES):
            ax = axes[row, j]
            v = d.query('arch==@a and case==@c and policy=="exp" and step>0')
            for i, b in enumerate(["low", "high"]):
                line(ax, v[v.band == b], col, ["Low frequency", "High frequency"][i], i)
            ax.axhline(0.1 if col == "error" else 0.2, color="gray", ls=":", lw=1)
            if not row:
                ax.set_title(LABELS[j], fontsize=11)
            if not j:
                ax.set_ylabel(a.upper())
            if not row and not j:
                ax.legend(frameon=False, fontsize=8)
    f.suptitle(
        "Relative denoising error by frequency"
        if col == "error"
        else "Generated power · mean absolute log ratio",
        fontsize=16,
    )
    save(f, axes, col)


def extra(d):
    f, axes = plt.subplots(2, 3, figsize=(12, 6.7))
    for row, a in enumerate(["mlp", "cnn"]):
        v = d.query("arch==@a and step>0")
        for i, b in enumerate(["low_strong", "high_strong", "low_weak", "high_weak"]):
            line(
                axes[row, 0],
                v.query('case=="shuffle" and band==@b'),
                "error",
                b.replace("_", " · "),
                i,
            )
        for i, p in enumerate(["exp", "weighted", "cosine", "linear"]):
            line(
                axes[row, 1],
                v.query('case=="reverse" and band=="low" and policy==@p'),
                "error",
                p,
                i,
            )
            line(
                axes[row, 2],
                v.query('case=="reverse" and band=="high" and policy==@p'),
                "error",
                p,
                i,
            )
        axes[row, 0].set_ylabel(a.upper())
    for ax, l in zip(
        axes[0],
        [
            "Matched powers · mixed spectrum",
            "Reversed · weak low frequencies",
            "Reversed · strong high frequencies",
        ],
    ):
        ax.set_title(l, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    save(f, axes, "controls")
    f, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, c in zip(axes, ["natural", "reverse", "shuffle"]):
        b = {"natural": "high", "reverse": "low", "shuffle": "low_weak"}[c]
        for i, a in enumerate(["mlp", "cnn", "scrambled"]):
            line(
                ax,
                d.query(
                    'arch==@a and case==@c and step>0 and policy=="exp" and band==@b'
                ),
                "error",
                a,
                i,
            )
        ax.set_title(c + " · " + b)
        ax.legend(frameon=False, fontsize=8)
    save(f, axes, "locality")


def loss(a, t, v):
    for j, (policy, p) in enumerate(a.groupby("policy")):
        groups = list(p.groupby(["arch", "case"]))
        f, axes = plt.subplots(
            (len(groups) + 3) // 4,
            4,
            squeeze=False,
            figsize=(14, 2.8 * ((len(groups) + 3) // 4)),
        )
        for ax, ((arch, case), group) in zip(axes.flat, groups):
            for i, df in enumerate([t, v]):
                u = df.query(
                    "arch==@arch and case==@case and policy==@policy and step>0"
                )
                for seed, w in u.groupby("seed"):
                    ax.plot(w.step, w.loss, lw=0.9, color=C[i], alpha=0.65)
            ax.set_title(
                arch + " · " + case + "   " + str(len(group)) + " runs", fontsize=10
            )
        f.suptitle(
            policy + "   |   Native training loss (blue) and validation loss (orange)"
        )
        save(f, axes, "loss_" + policy)


if __name__ == "__main__":
    a, t, v, e, g = collect()
    times(e, g)
    grid(e, "error")
    grid(g, "power")
    extra(e)
    loss(a, t, v)
    print(a.groupby(["policy", "status"]).size())
