"""Paired summaries and figure generation after each registered phase."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.siyi_execute import PLAN, ROOT, SAVE, gen, restore, setup
from scripts.siyi_transfer import report


def plot(ax, d, metric, groups, title):
    for name in groups:
        x = d[d.arm == name].pivot(index="step", columns="seed", values=metric)
        line = ax.plot(x.index, x.median(axis=1), label=name, lw=1.8)[0]
        ax.plot(x.index, x, color=line.get_color(), alpha=0.16, lw=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Update")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7)


def summary(phase):
    root = ROOT / phase
    plan = pd.read_csv(PLAN)
    rows = []
    generated = []
    meta = []
    pairs = []
    for r in plan[plan.phase == phase].itertuples():
        folder = root / r.run_id
        info = json.loads((folder / "run.json").read_text())
        assert (folder / "done.json").exists() and info["restore_next_update"]
        assert len(list((folder / "ckpts").glob("*.pt"))) == len(SAVE)
        meta.append({"arm": r.arm, "seed": r.seed, **info})
        with np.load(folder / "trajectory.npz") as f:
            a = f["risk"]
            lam = f["lam"]
            z = a / lam
            assert np.isfinite(z).all() and len(a) == 104
            for j, k in enumerate(f["step"]):
                rows.append(
                    [
                        r.arm,
                        r.seed,
                        k,
                        a[j].mean(),
                        f["mse"][j].mean(),
                        a[j, :, :4].mean(),
                        a[j, :, 32:].mean(),
                        z[j, :, :4].mean(),
                        z[j, :, 32:].mean(),
                        a[j, :5].mean(),
                        a[j, 5:].mean(),
                    ]
                )
        if phase == "P1":
            with np.load(folder / "generation.npz") as f:
                log = np.abs(np.log(f["variance"] / lam))
                assert np.isfinite(log).all()
                for i, k in enumerate(f["step"]):
                    generated.append(
                        [
                            r.arm,
                            r.seed,
                            k,
                            log[i, :4].mean(),
                            log[i, 32:].mean(),
                            log[i].mean(),
                            np.abs(np.log(f["oracle"] / lam)).mean(),
                            (log[0] <= np.log(2)).sum(),
                        ]
                    )
        if r.arm in ("A0", "AH", "AL"):
            f = np.load(folder / "transfer_800.npz")
            for j, h in enumerate([1, 20]):
                for m, source in enumerate([2, 5, 9]):
                    for b in range(10):
                        val = f["actual"][j, b, m]
                        pairs.append(
                            [
                                r.arm,
                                r.seed,
                                h,
                                source,
                                b + 1,
                                val,
                                val - f["actual"][j, b, 3],
                                f["virtual"][b, source - 1],
                            ]
                        )
    df = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "seed",
            "step",
            "risk",
            "mse",
            "head",
            "tail",
            "norm_head",
            "norm_tail",
            "low",
            "high",
        ],
    )
    df.to_csv(root / "curves.csv", index=False)
    runs = pd.DataFrame(meta)
    for col in ["triples", "initial", "tail"]:
        assert runs.groupby("seed")[col].nunique().eq(1).all()
    if phase == "P1":
        for arms in [["A0", "AH", "AL", "A0E"], ["M", "ME"], ["I", "IE"], ["S", "SE"]]:
            for col in ["train", "evaluation"]:
                assert (
                    runs[runs.arm.isin(arms)].groupby("seed")[col].nunique().eq(1).all()
                )
        assert (
            runs[~runs.arm.isin(["AH", "AL"])]
            .groupby("seed")
            .sequence.nunique()
            .eq(1)
            .all()
        )
        g = pd.DataFrame(
            generated,
            columns=[
                "arm",
                "seed",
                "step",
                "head",
                "tail",
                "all",
                "oracle",
                "near_init",
            ],
        )
        g.to_csv(root / "generation.csv", index=False)
        pd.DataFrame(
            pairs,
            columns=[
                "arm",
                "seed",
                "horizon",
                "source",
                "target",
                "gain",
                "vs_mix",
                "virtual",
            ],
        ).to_csv(root / "forks.csv", index=False)
        fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
        for ax, metric in zip(axs.flat, ["risk", "low", "high", "head", "tail", "all"]):
            plot(
                ax,
                df if ax in axs[0] else g,
                metric,
                ["A0", "AH", "AL"],
                ("Excess risk • " if ax in axs[0] else "Absolute log variance ratio • ")
                + metric,
            )
            for k in (400, 800):
                ax.axvline(k, ls=":", color="gray")
            if ax in axs[0]:
                ax.set_yscale("log")
        fig.savefig(root / "order.png", dpi=160)
        fig, axs = plt.subplots(4, 4, figsize=(15, 12), layout="constrained")
        for j, arm in enumerate(["I", "M", "A0", "S"]):
            for i, a in enumerate([arm, arm + "E"]):
                for sub, table in enumerate([df, g]):
                    ax = axs[j, 2 * i + sub]
                    tmp = table[table.arm == a]
                    for b in ["head", "tail"]:
                        y = tmp.pivot(
                            index="step",
                            columns="seed",
                            values=b if sub else "norm_" + b,
                        )
                        line = ax.plot(y.index, y.median(axis=1), label=b)[0]
                        ax.plot(y.index, y, color=line.get_color(), alpha=0.15)
                    ax.set(
                        yscale="log",
                        xscale="symlog",
                        xlim=(0, 1000),
                        title=f"{a} • "
                        + ("generation |log ratio|" if sub else "risk / variance"),
                    )
                    ax.legend(fontsize=7)
        fig.savefig(root / "spectrum.png", dpi=145)
    else:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
        if phase == "P2":
            df = pd.concat([df, pd.read_csv(ROOT / "P1/curves.csv").query("arm=='A0'")])
        for ax, key in zip(axs, ["risk", "mse"]):
            plot(ax, df, key, df.arm.unique(), key)
            ax.set_yscale("log")
        fig.savefig(root / "risk.png", dpi=150)
    report(root)
    if phase == "P3":
        from scripts.siyi_rep_probe import report as reps

        reps(root)
    if phase == "P2":
        clone(plan, root)
    plan.loc[plan.phase.str.startswith(phase), "status"] = "complete"
    plan.to_csv(PLAN, index=False)


def clone(plan, root):
    results = []
    for seed in [401, 402, 403]:

        def get(arm, seed=seed):
            return next(plan[(plan.arm == arm) & (plan.seed == seed)].itertuples())

        data, d, m, opt = setup(get("AN"))
        base, gauss, _, _ = setup(get("A0"))
        assert torch.equal(d.Sigma, gauss.Sigma)
        for arm in ["AN", "A0"]:
            for k in SAVE:
                restore(m, opt, ROOT / get(arm).phase / f"{arm}_{seed}/ckpts", k)
                with torch.no_grad():
                    for b in range(10):
                        s = torch.full((2000,), 0.01 * 8000 ** ((b + 0.5) / 10))
                        e = torch.randn(2000, 64, generator=gen(seed + 50000 + b))
                        x = data["val_target"]
                        y = x + s[:, None] * e
                        ideal = d.posterior_mean(y, s)
                        lin = gauss.posterior_mean(y, s)
                        pred = m.forward_F(y, s)
                        ceiling = (lin - ideal).square().mean()
                        gain = ceiling - (pred - ideal).square().mean()
                        y2 = base["val_target"] + s[:, None] * e
                        clone_mse = (
                            (m.forward_F(y2, s) - base["val_target"]).square().mean()
                        )
                        gap = (clone_mse - (pred - x).square().mean()) / s[0].square()
                        results.append(
                            [
                                arm,
                                seed,
                                k,
                                b + 1,
                                ceiling.item(),
                                gain.item(),
                                gap.item(),
                            ]
                        )
    z = pd.DataFrame(
        results, columns=["arm", "seed", "step", "bin", "ceiling", "gain", "eps_gap"]
    )
    z["gap_change"] = z.eps_gap - z.groupby(["arm", "seed", "bin"]).eps_gap.transform(
        "first"
    )
    z.to_csv(root / "clone.csv", index=False)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, key in zip(axs[0], ["gain", "gap_change"]):
        plot(
            ax,
            z.groupby(["arm", "seed", "step"]).mean().reset_index(),
            key,
            ["AN", "A0"],
            key,
        )
        ax.axhline(0, color="gray", ls=":")
    for ax, key in zip(axs[1], ["gain", "eps_gap"]):
        for a in ["AN", "A0"]:
            for k in [100, 1000]:
                v = z[(z.arm == a) & (z.step == k)].groupby("bin")[key].median()
                ax.plot(v.index, v, label=f"{a} {k}")
        ax.axhline(0, color="gray", ls=":")
        ax.set(title=key, xlabel="Noise bin")
        ax.legend(fontsize=7)
    fig.savefig(root / "clone.png", dpi=160)


if __name__ == "__main__":
    torch.set_num_threads(1)
    summary(sys.argv[1])
