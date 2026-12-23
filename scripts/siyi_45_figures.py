"""Readable past and current trajectories, separate experimental cohorts."""

import matplotlib.pyplot as plt
import pandas as pd

from scripts.siyi_45_train import ROOT

C = ["#0768bf", "#d95722", "#008370", "#964db0"]
ARMS = ["G1", "G0", "G2"]


def line(ax, x, key, label, i, col="step", scale=1):
    q = x.groupby(col)[key].agg(["mean", "min", "max"]) * scale
    ax.plot(q.index, q["mean"], ".-", lw=1.9, label=label, c=C[i])
    ax.fill_between(q.index, q["min"], q["max"], alpha=0.10, color=C[i])


def save(f, axes, name, log=True):
    for ax in axes.flat:
        ax.grid(alpha=0.15)
        if log:
            ax.set_xscale("symlog", linthresh=50)
        ax.spines[["top", "right"]].set_visible(False)
    f.tight_layout()
    f.savefig(ROOT / (name + ".png"), dpi=170)
    plt.close(f)


def rep():
    d = pd.concat([pd.read_csv(f) for f in ROOT.glob("G?_*.csv")], ignore_index=True)
    assert len(d) == 3456
    d["extra"] = 100 * (d.acc - d.raw)
    d.to_csv(ROOT / "probe.csv", index=False)
    v = d.query('layer=="block2"')
    peak = []
    for (a, s, k), g in v.groupby(["arm", "seed", "step"]):
        best = g.loc[g.selection.idxmax()]
        peak.append(
            [a, s, k, best.bin, best.acc, best.acc - max(g.acc.iloc[0], g.acc.iloc[-1])]
        )
    pd.DataFrame(
        peak, columns=["arm", "seed", "step", "candidate", "acc", "vs_endpoint"]
    ).to_csv(ROOT / "peaks.csv", index=False)
    f, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for j, arm in enumerate(ARMS):
        u = v.query("step==10000 and arm==@arm")
        for i, (key, label) in enumerate(
            [("acc", "Block 2"), ("raw", "Noisy input"), ("bayes", "Bayes rule")]
        ):
            line(axes[0, j], u, key, label, i, "bin", 100)
        axes[0, j].set_title(f"Between-class variance · {[20, 50, 80][j]}%")
        for i, k in enumerate([0, 250, 1000, 10000]):
            line(
                axes[1, j],
                v.query("arm==@arm and step==@k"),
                "extra",
                f"{k:,}",
                i,
                "bin",
            )
        axes[1, j].set_xlabel("Evaluation noise bin")
        axes[1, j].axhline(0, ls=":", c="gray")
    axes[0, 0].set_ylabel("10k · accuracy (%)")
    axes[1, 0].set_ylabel("Block 2 − input (pp)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    save(f, axes, "peaks", False)
    f, axes = plt.subplots(2, 3, figsize=(12, 6.7))
    z = d.groupby(["arm", "seed", "step", "layer"], as_index=False).mean(
        numeric_only=True
    )
    for rid, name in enumerate(["block2", "last"]):
        for j, (key, title) in enumerate(
            [
                ("ce", "Probe cross-entropy"),
                ("cka10", "CKA vs 10k"),
                ("rank", "Effective rank"),
            ]
        ):
            for i, a in enumerate(ARMS):
                line(
                    axes[rid, j],
                    z.query("arm==@a and layer==@name"),
                    key,
                    ["20%", "50%", "80%"][i],
                    i,
                )
            axes[rid, j].set_title(title)
            axes[rid, j].set_xlabel("Training updates")
        axes[rid, 0].set_ylabel(["Block 2", "Pre-readout"][rid])
    axes[0, 0].legend(frameon=False)
    save(f, axes, "representation")
    f, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for j, arm in enumerate(ARMS):
        u = (
            d.query("arm==@arm and bin in [2,5,8]")
            .groupby(["layer", "step"])
            .ce.mean()
            .unstack()
            .loc[["projection", "block1", "block2", "block3", "block4", "last"]]
        )
        obj = axes[j].imshow(
            u.to_numpy()[:, 0, None] - u.to_numpy(),
            aspect="auto",
            cmap="RdBu",
            vmin=-0.25,
            vmax=0.25,
        )
        axes[j].set_xticks(range(12), u.columns, rotation=60, fontsize=8)
        axes[j].set_yticks(range(6), u.index)
        axes[j].set_title(["20%", "50%", "80%"][j])
        f.colorbar(obj, ax=axes[j], shrink=0.7)
    f.suptitle("Probe cross-entropy reduction since initialization · bins 2, 5, 8")
    save(f, axes, "layers", False)


def history():
    p = ROOT.parent / "siyi_execution"
    x = pd.read_csv(p / "global_history.csv")
    f, axes = plt.subplots(1, 3, figsize=(13, 4))
    for j, keys in enumerate(
        [
            [("Gauss-Spec", 256, 256), ("Gauss-Spec", 512, 256)],
            [("NonGauss-4thPair", 256, 128), ("NonGauss-4thPair", 256, 512)],
            [("NonGauss-4thPair", 1000, 512), ("NonGauss-4thPair", 5000, 512)],
        ]
    ):
        for i, (dist, n, w) in enumerate(keys):
            u = x.query("dist==@dist and n==@n and width==@w").dropna(
                subset=["snap_copy_rate"]
            )
            line(axes[j], u, "snap_copy_rate", f"N={n}, W={w}", i, scale=100)
        axes[j].legend(frameon=False, fontsize=8)
        axes[j].set_xlabel("Training updates")
        axes[j].set_title(
            [
                "Gaussian · sample count",
                "Non-Gaussian · width",
                "Non-Gaussian · sample count",
            ][j]
        )
    axes[0].set_ylabel("NN hits (%) · legacy cohort")
    save(f, axes, "legacy", False)
    print(x.query("step==30000").groupby(["dist", "n", "width"]).snap_copy_rate.mean())


if __name__ == "__main__":
    rep()
    history()
