"""Replay NL2 training sigmas and integrate Bayes nonlinear improvement."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

base = Path("results/siyi_nl2")
out = base / "exposure"
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
lam = torch.arange(1, 65).float().pow(-1.5)
lam *= 64 / lam.sum()
grid = np.linspace(np.log(0.01), np.log(80), 6001)
sig = np.exp(grid)


def calc(mu, t):
    # By symmetry the squared discrepancy has the same mean in both components.
    z = np.linspace(-10, 10, 1001)
    weights = np.exp(-z * z / 2)
    weights /= weights.sum()
    d = 1 - mu**2 + t
    y = mu + np.sqrt(d[:, None]) * z
    delta = (mu * t / d)[:, None] * (
        np.tanh(mu * y / d[:, None]) - mu * y / (1 + t[:, None])
    )
    return np.sum(delta**2 * weights, axis=1)


def draws(seed):
    g = torch.Generator().manual_seed(seed + 10000)
    for n in [5000, 1024]:
        torch.randn(n, 64, generator=g)
        torch.randint(2, (n, 64), generator=g)
    torch.randn(10240, 64, generator=g)
    batch = []
    for _ in range(40000):
        torch.randint(5000, (64,), generator=g)
        batch.append(torch.rand(64, generator=g))
        torch.randn(64, 64, generator=g)
    return np.log((0.01 * 8000 ** torch.cat(batch)).numpy().astype(float))


def main():
    probes = pd.read_csv(base / "matched_snr.csv")
    paired = pd.read_csv(base.parent / "siyi_nl2_long/paired.csv")
    curves = pd.read_csv(base / "gain.csv")
    models = {}
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for arm, color in zip(
        ["H0.6", "T0.6", "H0.9", "T0.9"],
        ["#82b7e6", "#ffba82", "#0065bb", "#da531c"],
        strict=True,
    ):
        l = float(lam[0 if arm[0] == "H" else -1])
        mu = float(arm[1:])
        t = sig**2 / l
        b = calc(mu, t)
        r = 1 / (1 + t) + b
        assert np.all((r >= 0) & (r < 1))
        models[arm] = (l, b, r)
        ax = axs[0]
        ax.semilogx(sig, r, c=color, label=arm)
        axs[1].semilogx(sig, b, c=color, label=arm)
        if mu == 0.9:
            df = (
                paired[paired.arm == arm]
                .query("step>=2000")
                .groupby("step")
                .gain.median()
                / l
            )
            axs[2].plot(df.index, df, c=color, label=arm)
        print(arm, l, b.max(), sig[b.argmax()], np.trapezoid(b, grid) / np.ptp(grid))
    for seed in range(501, 504):
        z = draws(seed)
        for a, (l, b, r) in models.items():
            for k in [10000, 40000] if a.endswith("9") else [10000]:
                sample = z[: 64 * k]
                B = np.interp(sample, grid, b)
                R = np.interp(sample, grid, r)
                df = paired if k == 40000 else curves
                v = df.query("arm==@a and seed==@seed and step==@k").gain.item() / l
                rows.append(
                    [
                        a,
                        seed,
                        k,
                        R.mean(),
                        (R >= 0.5).mean(),
                        B.mean(),
                        (B > 0.01).mean(),
                        B.mean() * l,
                        v,
                    ]
                )
    res = pd.DataFrame(
        rows,
        columns=[
            "arm",
            "seed",
            "step",
            "mean_R",
            "R_half",
            "mean_B",
            "B_01",
            "raw_B",
            "grid_gain",
        ],
    )
    res.to_csv(out / "replay.csv", index=False)
    print(res.groupby(["step", "arm"]).median().round(7).to_string())
    print(
        probes.query('step==10000 and snr==4 and arm!="G"')
        .groupby("arm")[["ceiling", "gain"]]
        .median()
    )
    for ax, title in zip(
        axs,
        [
            "Recoverable variance fraction",
            "Available nonlinear gain / variance",
            "Learned gain / variance, 10 bins",
        ],
        strict=True,
    ):
        ax.set(title=title, xlabel="Training step" if ax == axs[2] else "Noise level σ")
        ax.legend(frameon=False)
        ax.grid(alpha=0.15)
    axs[2].axhline(0, color="black", lw=0.7)
    axs[2].set_yscale("symlog", linthresh=0.003)
    fig.savefig(out / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
