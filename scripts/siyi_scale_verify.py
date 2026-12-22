"""Verify fresh-run provenance, stopping and common-budget diagnostics."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.siyi_scale import ROOT, decision, setup, sha, validation


def verify(root: Path = ROOT):
    torch.set_num_threads(1)
    manifest = pd.concat(
        [pd.read_csv(root / name) for name in ("plan.csv", "long.csv", "isocheck.csv")]
    )
    rows = []
    gens = []
    for r in manifest.itertuples():
        path = root / f"{r.arm}_{r.seed}"
        if not (path / "done.json").exists():
            continue
        state = json.loads((path / "start.json").read_text())
        info = json.loads((path / "done.json").read_text())
        model0 = torch.load(path / "ckpts/0.pt", weights_only=True, map_location="cpu")
        assert not model0["optim"]["state"] and not state["optimizer_entries"]
        data, dist, m = setup(r)
        assert sha(*m.parameters()) == state["initial"]
        assert all(
            torch.equal(v, model0["model"][k]) for k, v in m.state_dict().items()
        )
        assert sha(validation(data, dist, r.seed)[1]) == state["val"]
        table = pd.read_csv(path / "curves.csv")
        k = info["steps"]
        assert (
            table.step.iloc[0] == 0
            and table.step.iloc[-1] == k
            and table.step.is_monotonic_increasing
        )
        with np.load(path / "detail.npz") as a:
            assert len(a["loss"]) == k and np.isfinite(a["loss"]).all()
            np.testing.assert_allclose(
                a["risk"].mean(axis=(1, 2)), table.risk, rtol=2e-6
            )
        windows = (
            table.query("step>0 and step%100==0")[["risk", "norm_tail", "train_mse"]]
            .to_numpy()
            .reshape(-1, 10, 3)
            .mean(1)
        )
        np.testing.assert_allclose(windows, info["windows"])
        for step, reason in info["decisions"].items():
            assert decision(windows[: int(step) // 1000]) == reason
        status = decision(windows)
        first = table.query("step==1000").iloc[0]
        rows.append(
            [
                r.arm,
                r.seed,
                r.target,
                r.n,
                state["params"],
                k,
                info["seconds"],
                status,
                first.risk,
                windows[9, 0],
                windows[9, 1],
                windows[-1, 0],
                windows[-1, 1],
                windows[-1, 0] / windows[9, 0] - 1,
            ]
        )
        if (path / "generation.csv").exists():
            g = pd.read_csv(path / "generation.csv")
            assert g.step.max() == k and g[g.step == 10000].n.item() == 10000
            gens.append(g)
    df = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "seed",
            "target",
            "n",
            "parameters",
            "steps",
            "elapsed_s",
            "stop",
            "risk1k",
            "risk10k",
            "tail10k",
            "last_risk",
            "last_tail",
            "change_since10k",
        ],
    )
    df.to_csv(root / "validation.csv", index=False)
    print(df.groupby("stop").steps.agg(["sum", "count"]))
    print(
        df.groupby("arm")[["steps", "risk10k", "tail10k", "last_risk", "last_tail"]]
        .median()
        .round(5)
    )
    if not gens:
        return
    g = pd.concat(gens, ignore_index=True)
    g.to_csv(root / "generation.csv", index=False)
    print("generation", len(gens))
    metrics = [
        "holdout_risk",
        "holdout_tail",
        "head",
        "tail",
        "overall",
        "signed_tail",
        "oracle",
    ]
    long = g[g.seed > 406]
    if not long.empty:
        long.to_csv(root / "long_generation.csv", index=False)
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for ax, key in zip(
            axes.flat, ["holdout_risk", "holdout_tail", "tail", "signed_tail"]
        ):
            for arm, q in long.groupby("arm"):
                t = q.pivot(index="step", columns="seed", values=key)
                line = ax.plot(t.index, t.median(axis=1), label=arm)[0]
                ax.plot(t.index, t, color=line.get_color(), alpha=0.22)
            ax.set(
                title=key,
                xlabel="Update",
                xscale="symlog",
                yscale="linear" if key == "signed_tail" else "log",
            )
            ax.legend()
        fig.savefig(root / "long.png", dpi=160)
        plt.close(fig)
    g = g[g.seed <= 406]
    end = g.query("step==10000").groupby("arm")[metrics].median()
    end.to_csv(root / "generation_10k.csv")
    pairs = []
    for a, b in [
        ("A0E", "A0"),
        ("ME", "M"),
        ("SE", "S"),
        ("IE", "I"),
        ("IE20", "IE"),
        ("AH", "AL"),
        ("N20", "A0"),
        ("N1", "A0"),
        ("Online", "A0"),
        ("NoNorm", "A0"),
        ("Wide", "A0"),
        ("Large", "A0"),
        ("Large", "N20"),
        ("Large", "Wide"),
    ]:
        q = g.query("step==10000").set_index(["arm", "seed"])
        if a not in end.index or b not in end.index:
            continue
        x = q.loc[a, metrics] - q.loc[b, metrics]
        for metric in metrics:
            delta = x[metric].dropna()
            if len(delta):
                pairs.append(
                    [
                        a,
                        b,
                        metric,
                        len(delta),
                        delta.median(),
                        delta.min(),
                        delta.max(),
                        (delta < 0).sum(),
                    ]
                )
    pd.DataFrame(
        pairs,
        columns=[
            "arm",
            "reference",
            "metric",
            "n",
            "median_delta",
            "min_delta",
            "max_delta",
            "lower",
        ],
    ).to_csv(root / "matched_generation.csv", index=False)
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
    for j, arms in enumerate(
        [
            ["A0", "A0E", "S", "SE"],
            ["A0", "AH", "AL"],
            ["A0", "N20", "Online", "Wide", "NoNorm", "Large"],
        ]
    ):
        for ax, key in zip(axes[j], ["holdout_risk", "head", "tail"]):
            for arm in arms:
                t = g[(g.arm == arm) & (g.step <= 10000)].pivot(
                    index="step", columns="seed", values=key
                )
                if t.empty:
                    continue
                line = ax.plot(t.index, t.median(axis=1), label=arm)[0]
                ax.plot(t.index, t, color=line.get_color(), lw=0.6, alpha=0.12)
            ax.set(
                xscale="symlog",
                yscale="log",
                xlabel="Update",
                title={
                    "head": "Top 4  |log variance ratio|",
                    "tail": "Last 32  |log variance ratio|",
                    "holdout_risk": "Separate holdout excess risk",
                }[key],
            )
            if ax.lines:
                ax.legend(fontsize=7, ncol=2)
    fig.savefig(root / "generation.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    verify()
