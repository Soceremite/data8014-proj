"""Long replay and coarse-grid sensitivity, including late reversals."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.siyi_recovery import ARMS, ROOT, schedule
from scripts.siyi_recovery_report import summary


def frequency():
    u = (torch.arange(100000, dtype=torch.float64) + 0.5) / 100000
    s = 0.01 * 8000**u
    rows = []
    for arm in ["A0", "Linear", "Cosine", "LogNormal", "Low", "High"]:
        x = schedule(arm, s)
        rows.append(
            [
                arm,
                (x < 0.01 * 8000**0.5).double().mean().item(),
                (x < 1).double().mean().item(),
                x.median().item(),
            ]
        )
    pd.DataFrame(rows, columns=["arm", "low_half", "below_one", "median_sigma"]).to_csv(
        ROOT / "density.csv", index=False
    )


def long_report():
    tab = pd.read_csv(ROOT / "long.csv")
    assert len(tab) == 180
    new = []
    for (a, s), g in tab.groupby(["arm", "seed"]):
        short = pd.read_csv(ROOT / "inference" / f"{a}_{s}.csv")
        np.testing.assert_allclose(
            g[["spec", "cov"]].iloc[0],
            short.loc[short.step == 10000, ["spec", "cov"]].iloc[0],
            atol=1e-6,
        )
        new.append({"arm": a, "seed": s, **summary(g)})
    pd.DataFrame(new).to_csv(ROOT / "long_times.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
    for a, c in [("A0", "#185ede"), ("A0E", "#ec611a")]:
        for ax, key, title in zip(
            axes,
            ["loss", "spec", "cov"],
            [
                "Native validation loss / 10k loss",
                "Mean |log variance ratio|",
                "Relative covariance error",
            ],
        ):
            x = tab[tab.arm == a].pivot(index="step", columns="seed", values=key)
            if key == "loss":
                x = x / x.iloc[0]
            ax.plot(
                x.index / 1000,
                x.median(axis=1),
                color=c,
                label="Direct x₀" if a == "A0" else "EDM",
                lw=2,
            )
            ax.fill_between(
                x.index / 1000, x.min(axis=1), x.max(axis=1), color=c, alpha=0.09
            )
            ax.set(title=title, xlabel="Thousands of updates")
            ax.grid(alpha=0.17)
    axes[1].axhline(0.20, ls=":", color="gray")
    axes[2].axhline(0.30, ls=":", color="gray")
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Standard spectrum   /   6 paired seeds, median and range   /   long replay"
    )
    fig.savefig(ROOT / "long.png", dpi=145)
    plt.close(fig)


def controls():
    c = pd.concat([pd.read_csv(p) for p in (ROOT / "controls").glob("*.csv")])
    assert c.arm.nunique() == len(ARMS) + 20
    assert not c.duplicated(["arm", "seed", "type", "heun"]).any()
    assert np.isfinite(c[["cov", "spec"]]).all().all()
    assert c.query("heun==30").groupby("arm").size().eq(6).all()
    c.groupby(["arm", "heun", "type"])[["spec", "cov"]].median().to_csv(
        ROOT / "control_medians.csv"
    )
    p = pd.read_csv(ROOT / "by_seed.csv").query("seed<=403")
    q = c.query("heun==30 and type=='model'").merge(
        p, on=["arm", "seed"], suffixes=("_8k", "_2k"), validate="1:1"
    )
    for key, limit in [("spec", 0.2), ("cov", 0.3)]:
        q[key + "_changed"] = (q[key + "_8k"] <= limit) != (q[key + "_2k"] <= limit)
    q[["arm", "seed", "eligible", "spec_changed", "cov_changed"]].to_csv(
        ROOT / "control_sensitivity.csv", index=False
    )


if __name__ == "__main__":
    frequency()
    long_report()
    controls()
