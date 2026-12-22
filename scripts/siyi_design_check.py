"""Pre-training diagnostics only. No model fitting, no test data."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.synthetic import GMMCrossDistribution
from src.extensions.ext_rep_geometry import sample_gmm_with_labels


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1] / "results"
    out = root / "siyi_execution"
    contrasts = []
    for seed in range(301, 306):

        def risks(arm, seed=seed):
            with np.load(root / f"siyi_convergence/raw/{arm}_{seed}.npz") as f:
                return np.average(f["error"], axis=1, weights=[4, 12, 16, 32])

        gap = risks("high_first") - risks("low_first")
        for step in (500, 1000):
            contrasts.append([seed, step, *gap[step // 10]])
    frame = pd.DataFrame(
        contrasts, columns=["seed", "step", *[f"bin{i}" for i in range(1, 11)]]
    )
    print(frame.groupby("step").median().T)
    frame.to_csv(out / "review_order.csv", index=False)
    rows = []
    for seed in range(301, 306):
        with np.load(root / f"siyi_convergence/raw/m3_{seed}.npz") as f:
            for band, i in [("head", 0), ("tail", 3)]:
                for k in (0, 20, 90, 100, 330, 1000):
                    e = f["error"][k // 10, i].mean()
                    r = f["residual"][k // 10, i].mean()
                    rows.append([seed, band, k, e, r / e, e / f["skip"][i].mean()])
    table = pd.DataFrame(
        rows,
        columns=["seed", "band", "step", "risk", "residual_share", "risk_over_skip"],
    )
    print(table.groupby(["band", "step"]).median())
    table.to_csv(out / "review_m3.csv", index=False)
    rows = []
    for seed in [7401, 7402, 7403]:
        for frac in [0.2, 0.5]:
            d = GMMCrossDistribution(dist_seed=seed, between_frac=frac)
            x, c = sample_gmm_with_labels(d, 10000, seed + 100)
            eps = torch.randn(
                x.shape, generator=torch.Generator().manual_seed(seed + 200)
            )
            for b in range(10):
                sigma = 0.01 * 8000 ** ((b + 0.5) / 10)
                pred = torch.cdist(x + sigma * eps, d.means.float()).argmin(1)
                rows.append(
                    [seed, frac, b + 1, sigma, (pred == c).float().mean().item()]
                )
    table = pd.DataFrame(
        rows,
        columns=[
            "geometry_seed",
            "between_frac",
            "bin",
            "sigma",
            "nearest_true_mean_accuracy",
        ],
    )
    print(
        table.groupby(["bin", "between_frac"])
        .nearest_true_mean_accuracy.mean()
        .unstack()
    )
    table.to_csv(out / "review_gmm.csv", index=False)


if __name__ == "__main__":
    main()
