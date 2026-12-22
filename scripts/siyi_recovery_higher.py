"""Inference-only marginal fourth-moment recovery with population controls."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.siyi_scale import gen, setup
from src.engine.sampler import heun_ode_sample

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/siyi_recovery/higher"
TIMES = [0, 400, 800, 1000, 2000, 4000, 6000, 8000, 10000]


@torch.no_grad()
def stats(x, d, target):
    z = x.double() @ d.U / d.eigvals.sqrt()
    z = z - z.mean(0)
    v = z.square().mean(0)
    k = z.pow(4).mean(0) / v.square() - 3
    # Shape kurtosis uses empirical marginal variance, removing variance mismatch.
    return (
        float((k - target).abs().mean()),
        float(k.mean()),
        float(v.log().abs().mean()),
    )


def recovered(t, e, threshold):
    hits = np.asarray(e) <= threshold
    for i in range(len(t) - 2):
        if hits[i:].all():
            return t[i], False
    return np.nan, True


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(ROOT / "results/siyi_scale/plan.csv")
    records = []
    for seed in [401, 402, 403]:
        row = SimpleNamespace(
            **plan.query("arm=='AN' and seed==@seed").iloc[0].to_dict()
        )
        _, d, m = setup(row)
        m.eval()
        target = float(d.target_kurtosis()[0])
        for b in range(8):
            err, k, var = stats(
                d.sample(4096, generator=gen(seed + 910000 + b)), d, target
            )
            records.append(["population", seed, b, 0, 4096, target, err, k, var])
        for steps in [30, 60, 120]:
            x = heun_ode_sample(
                d.posterior_mean,
                4096,
                64,
                0.01,
                80,
                num_steps=steps,
                generator=gen(seed + 920000),
            )
            records.append(
                ["oracle", seed, -1, steps, 4096, target, *stats(x, d, target)]
            )
        for arm in ["A0", "AN"]:
            for t in TIMES:
                obj = torch.load(
                    ROOT / f"results/siyi_scale/{arm}_{seed}/ckpts/{t}.pt",
                    weights_only=True,
                    map_location="cpu",
                )
                assert obj["cursor"] == t * 64
                m.load_state_dict(obj["model"])
                x = heun_ode_sample(
                    m.forward_F,
                    4096,
                    64,
                    0.01,
                    80,
                    num_steps=60,
                    generator=gen(seed + 920000),
                )
                records.append([arm, seed, t, 60, 4096, target, *stats(x, d, target)])
                pd.DataFrame(
                    records,
                    columns=[
                        "arm",
                        "seed",
                        "update",
                        "sampler_steps",
                        "n",
                        "target",
                        "error",
                        "kurtosis",
                        "variance_error",
                    ],
                ).to_csv(OUT / "curves.csv", index=False)
                print(arm, seed, t, records[-1][-3], flush=True)
    tab = pd.DataFrame(
        records,
        columns=[
            "arm",
            "seed",
            "update",
            "sampler_steps",
            "n",
            "target",
            "error",
            "kurtosis",
            "variance_error",
        ],
    )
    tab.to_csv(OUT / "curves.csv", index=False)
    rec = []
    for (arm, seed), g in tab[tab.arm.isin(["AN", "A0"])].groupby(["arm", "seed"]):
        for threshold in [0.1, 0.2, 0.3]:
            t, censor = recovered(g["update"].to_numpy(), g.error.to_numpy(), threshold)
            rec.append([arm, seed, threshold, t, censor, 10000])
    pd.DataFrame(
        rec, columns=["arm", "seed", "threshold", "recovery", "censored", "horizon"]
    ).to_csv(OUT / "recovery.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for arm, color in [("AN", "#1461da"), ("A0", "#ee6c26")]:
        for ax, key in zip(axes, ["kurtosis", "error", "variance_error"]):
            g = tab[tab.arm == arm].pivot(index="update", columns="seed", values=key)
            ax.plot(g.index, g.median(axis=1), label=arm, color=color)
            ax.fill_between(
                g.index, g.min(axis=1), g.max(axis=1), alpha=0.15, color=color
            )
            ax.set(xlabel="Training updates", title=key)
            ax.grid(alpha=0.2)
    axes[0].axhline(target, color="black", ls="--", label="Population")
    for level in [0.1, 0.2, 0.3]:
        axes[1].axhline(level, color="gray", ls=":", lw=0.7)
    for ax in axes:
        ax.legend()
    fig.suptitle("Marginal fourth-order recovery on the matched non-Gaussian target")
    fig.savefig(OUT / "recovery.png", dpi=160)


if __name__ == "__main__":
    main()
