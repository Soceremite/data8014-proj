"""Summarize scale experiments from their saved curves, without training."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(root):
    root = Path(root)
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for file in sorted(root.glob("*_*/curves.csv")):
        arm, seed = file.parent.name.rsplit("_", 1)
        if int(seed) > 406:
            continue
        d = pd.read_csv(file).assign(arm=arm, seed=int(seed))
        assert not d.step.duplicated().any(), file
        assert (np.diff(d.step) > 0).all(), file
        assert (
            np.isfinite(
                d[
                    [
                        "risk",
                        "mse",
                        "head",
                        "tail",
                        "norm_head",
                        "norm_tail",
                        "low",
                        "high",
                    ]
                ]
            )
            .all()
            .all()
        ), file
        records.append(d)
    if not records:
        raise ValueError(f"No run curves in {root}")
    curves = pd.concat(records, ignore_index=True)
    curves.to_csv(out / "curves.csv", index=False)
    metrics = ["risk", "mse", "head", "tail", "norm_head", "norm_tail", "low", "high"]
    perrun = []
    for (arm, seed), d in curves.groupby(["arm", "seed"]):
        row = {
            "arm": arm,
            "seed": seed,
            "start": d.step.iloc[0],
            "end": d.step.iloc[-1],
            "points": len(d),
        }
        for m in metrics:
            row[m + "_final"] = d[m].iloc[-1]
            row[m + "_last5"] = d[m].tail(5).mean()
            row[m + "_auc"] = (
                np.trapezoid(d[m], d.step) / (d.step.iloc[-1] - d.step.iloc[0])
                if len(d) > 1
                else np.nan
            )
        row["best_risk_step"] = d.loc[d.risk.idxmin(), "step"]
        row["risk_rebound"] = d.risk.iloc[-1] - d.risk.min()
        perrun.append(row)
    pd.DataFrame(perrun).to_csv(out / "per_run.csv", index=False)
    pairs = []
    for arm in sorted(set(curves.arm) - {"A0"}):
        a = curves[curves.arm == arm]
        b = curves[curves.arm == "A0"]
        common = a.merge(b, on=["seed", "step"], suffixes=("_arm", "_base"))
        seeds = sorted(set(a.seed) & set(b.seed))
        shared = None
        for seed in seeds:
            steps = set(common.loc[common.seed == seed, "step"])
            shared = steps if shared is None else shared & steps
        if not shared:
            continue
        endpoints = {"latest_common": max(shared)}
        if 10000 in shared:
            endpoints["10k"] = 10000
        for label, k in endpoints.items():
            for row in common[common.step == k].itertuples(index=False):
                for m in metrics:
                    x = getattr(row, m + "_arm")
                    y = getattr(row, m + "_base")
                    pairs.append(
                        {
                            "arm": arm,
                            "seed": row.seed,
                            "endpoint": label,
                            "step": k,
                            "metric": m,
                            "value": x,
                            "baseline": y,
                            "delta": x - y,
                            "ratio": x / y if y > 1e-12 else np.nan,
                        }
                    )
    paired = pd.DataFrame(pairs)
    paired.to_csv(out / "paired.csv", index=False)
    if not paired.empty:
        summary = paired.groupby(["arm", "endpoint", "step", "metric"]).agg(
            n=("seed", "nunique"),
            median_delta=("delta", "median"),
            minimum_delta=("delta", "min"),
            maximum_delta=("delta", "max"),
            median_ratio=("ratio", "median"),
            improved=("delta", lambda x: int((x < 0).sum())),
        )
        summary.to_csv(out / "paired_summary.csv")
    groups = [
        ["A0", "A0E", "I", "IE", "M", "ME", "S", "SE"],
        ["A0", "AH", "AL", "AN", "G0", "G1"],
        ["A0", "N1", "N20", "Online", "Wide", "NoNorm", "Large"],
    ]
    for number, arms in enumerate(groups, 1):
        arms = [a for a in arms if a in set(curves.arm)]
        if not arms:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        for ax, m in zip(
            axes.ravel(), ["risk", "tail", "norm_tail", "mse", "train_mse", "gap"]
        ):
            for arm in arms:
                d = curves[curves.arm == arm].copy()
                if m == "gap":
                    d["gap"] = d.mse - d.train_mse
                table = d.pivot(index="step", columns="seed", values=m)
                line = ax.plot(table.index, table.median(axis=1), label=arm, lw=1.6)[0]
                ax.plot(table.index, table, color=line.get_color(), alpha=0.18, lw=0.7)
            ax.set(title=m, xlabel="Update")
            if m != "gap":
                ax.set_yscale("log")
            else:
                ax.axhline(0, color="gray", lw=0.7)
            ax.grid(alpha=0.18)
            ax.legend(fontsize=7, ncol=2)
        fig.suptitle(
            "Median and individual seeds / validation MSE minus fixed training-subset MSE is descriptive"
        )
        fig.savefig(out / f"curves_{number}.png", dpi=160)
        plt.close(fig)
    (out / "README.md").write_text(
        "Curves retain observed steps without extrapolation. Paired contrasts use A0 and seeds available in both arms. Latest common endpoint is shared by all paired seeds of that contrast. Different contrasts may use different endpoints. AUC and last-five summaries use each run’s recorded window and are not matched-duration comparisons. Training MSE uses a fixed 256-sample subset (a separate population draw for Online), so validation minus training MSE is only a descriptive diagnostic. GMM and non-Gaussian risks differ in data distribution and do not isolate optimization. No statistical significance is inferred from three seeds.\n"
    )
    return paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="results/siyi_scale")
    args = parser.parse_args()
    result = report(args.root)
    print(f"Saved {len(result)} paired metric rows")
