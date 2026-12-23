"""Follow-up controls for paired risk, layer changes, solver and scaling."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_joint_report import NOISE, ROOT, SEEDS, WIDTH, plot, read, save

if __name__ == "__main__":
    d = pd.read_csv(ROOT / "paired.csv").query("step<=30000")
    ev = pd.read_csv(ROOT / "events.csv")
    z = ev[ev.arm.isin(WIDTH)]
    print("Seed-wise log slopes vs width")
    for y in ["t5", "t10", "t50"]:
        print(
            y,
            [
                round(np.polyfit(np.log(g.width), np.log(g[y]), 1)[0], 2)
                for _, g in z.groupby("seed")
            ],
        )
    pairs = []
    for seed in SEEDS:
        for a in NOISE[1:3]:
            t = d[(d.arm == a) & (d.seed == seed) & (d.step >= 1000)]
            for k in [2000, 5000, 10000]:
                r = d.query('arm=="W256" and seed==@seed and step==@k').iloc[0]
                u = t.loc[(t.val - r.val).abs().idxmin()]
                pairs.append(
                    [
                        seed,
                        a,
                        k,
                        u.step,
                        r.val,
                        u.val,
                        u.val - r.val,
                        r.pct,
                        u.pct,
                        u.pct - r.pct,
                        r.mmd,
                        u.mmd,
                    ]
                )
    p = pd.DataFrame(
        pairs,
        columns=[
            "seed",
            "arm",
            "base_step",
            "matched_step",
            "base_val",
            "matched_val",
            "error",
            "base_pct",
            "matched_pct",
            "diff",
            "base_mmd",
            "matched_mmd",
        ],
    )
    p.to_csv(ROOT / "matched.csv", index=False)
    print(p.groupby(["arm", "base_step"]).median().round(5).to_string())
    print("Max mismatch", p.error.abs().max())
    q = (
        read("confirm")
        .query("bin==6 and step in [0,500,1000,2000,3000,5000,10000,20000,30000]")
        .copy()
    )
    for layer in ["last", "block2"]:
        q[layer] = (q[layer] - q.raw) * 100
    diffs = []
    for k in [2000, 5000]:
        for layer in ["last", "block2"]:
            y = q.pivot(index=["arm", "seed"], columns="step", values=layer)
            delta = (y[30000] - y[k]).unstack("seed")
            print(k, layer, delta.round(2).to_string())
            for a in delta.index:
                for seed in SEEDS:
                    diffs.append(
                        [
                            a,
                            seed,
                            layer,
                            k,
                            delta.loc[a, seed],
                            delta.loc[a, seed] - delta.loc["LargeN", seed],
                        ]
                    )
    pd.DataFrame(
        diffs, columns=["arm", "seed", "layer", "early", "change", "relative_to_large"]
    ).to_csv(ROOT / "layer_changes.csv", index=False)
    print(
        q[q.step.isin([2000, 5000, 30000])]
        .groupby(["arm", "step"])[["block2", "last"]]
        .median()
        .round(2)
    )
    f, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, k in enumerate(["block2", "last"]):
        plot(
            ax[i],
            q,
            ["W256", "LargeN"],
            k,
            ["Block 2 gain (pp)", "Pre-readout gain (pp)"][i],
        )
    plot(ax[2], d, ["W256", "LargeN"], "pct", "Strong training neighbors (%)")
    ax[0].legend(labels=["N = 256", "N = 5,000"], frameon=False, handles=ax[0].lines)
    save(
        f,
        "Independent probes   /   4,096 fit + 4,096 test   ·   W = 256",
        "replication",
    )
    s = read("mem100")
    x = d.merge(
        s[["arm", "seed", "step", "strong"]],
        on=["arm", "seed", "step"],
        suffixes=("_30", "_100"),
        validate="one_to_one",
    )
    assert len(x) == 45
    print(x.groupby(["arm", "step"])[["strong_30", "strong_100"]].median())
    x.to_csv(ROOT / "solver.csv", index=False)
