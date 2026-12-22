"""Plot each arm and every seed from the strict experiment audit tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(ax, data, metric, title, zoom=False):
    for seed, d in data.groupby("seed"):
        d = d.sort_values("step")
        if zoom:
            lo = d.step.min() + 0.7 * (d.step.max() - d.step.min())
            d = d[d.step >= lo]
        ax.plot(d.step, d[metric], label=str(seed), lw=1.2)
    ax.set(title=title, xlabel="Update")
    if metric == "gap":
        ax.axhline(0, color="gray", linewidth=0.7)
    elif (data[metric].dropna() > 0).all():
        ax.set_yscale("log")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7)


def report(phase, root="results/siyi_strict"):
    root = Path(root)
    table = pd.read_csv(root / f"{phase}.csv")
    required = [
        "arm",
        "seed",
        "step",
        "risk",
        "b1",
        "b2",
        "b3",
        "b4",
        "train_mse",
        "mse",
    ]
    assert set(required) <= set(table), table.columns
    assert not table.duplicated(["arm", "seed", "step"]).any()
    assert (
        np.isfinite(table[["step", "risk", "b1", "b2", "b3", "b4", "mse"]]).all().all()
    )
    table["gap"] = table.mse - table.train_mse
    out = root / "plots" / phase
    out.mkdir(parents=True, exist_ok=True)
    groups = list(table.groupby("arm", sort=True))
    files = []
    for arm, data in groups:
        fig, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
        panels = [
            ("risk", "Overall risk", False),
            ("mse", "Validation MSE", False),
            (
                "train_mse",
                "Fixed train subset MSE (online uses fresh reference)",
                False,
            ),
            ("b1", "Band 1 normalized risk", False),
            ("b2", "Band 2 normalized risk", False),
            ("b3", "Band 3 normalized risk", False),
            ("b4", "Band 4 normalized risk", False),
            ("gap", "Validation minus training MSE", False),
            ("risk", "Overall risk / final 30% of each run", True),
        ]
        for ax, (metric, title, zoom) in zip(axes.ravel(), panels):
            draw(ax, data, metric, title, zoom)
        fig.suptitle(
            f"{phase} / {arm} / every seed shown / positive quantities use log scale",
            fontsize=15,
        )
        file = out / f"{arm}.png"
        fig.savefig(file, dpi=150)
        plt.close(fig)
        files.append(file)
    # Paginate contact sheets so each group remains readable, with all seeds.
    for page, start in enumerate(range(0, len(groups), 4), 1):
        subset = groups[start : start + 4]
        fig, axes = plt.subplots(
            len(subset),
            4,
            figsize=(18, 3.5 * len(subset)),
            layout="constrained",
            squeeze=False,
        )
        for row, (arm, data) in zip(axes, subset):
            for ax, (metric, label, zoom) in zip(
                row,
                [
                    ("risk", "Risk", False),
                    ("b4", "Normalized tail", False),
                    ("gap", "Validation − training", False),
                    ("risk", "Risk final 30%", True),
                ],
            ):
                draw(ax, data, metric, f"{arm} / {label}", zoom)
        fig.suptitle(f"{phase} / group audit / page {page}", fontsize=15)
        file = out / f"contact_{page:02d}.png"
        fig.savefig(file, dpi=140)
        plt.close(fig)
        files.append(file)
    table.groupby(["arm", "seed"]).agg(
        points=("step", "size"), start=("step", "min"), end=("step", "max")
    ).to_csv(out / "coverage.csv")
    (out / "README.md").write_text(
        "Each line is one seed. Group figures show all four variance-normalized bands. Contact sheets contain four groups per page. Zoom windows use the final 30% of each individual run. Positive metrics use logarithmic axes. Training MSE uses a fixed subset (a fixed population reference for Online), so the validation-minus-training difference is descriptive and does not alone establish overfitting. S and SE include the independent longer-budget cohort 407–409.\n"
    )
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["before", "after"])
    parser.add_argument("--root", default="results/siyi_strict")
    args = parser.parse_args()
    print(f"Saved {len(report(args.phase, args.root))} figures")
