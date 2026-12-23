"""Matched PC1/64 Gaussian and mixture exposure, using frozen NL2 checkpoints."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.siyi_nl_exposure import base, calc, draws, grid, lam, sig
from src.models.mlp import M3TrainableMLP

OUT = base.parent / "siyi_synthesis" / "unified"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)


def state(arm, seed, step):
    folder = base / f"{arm}_{seed}"
    extension = base.parent / "siyi_nl2_long" / folder.name
    if step == 40000 and extension.exists():
        folder = extension
    meta = json.loads((folder / "done.json").read_text())
    assert meta["status"] == "converged" and meta["score"] < 0.01
    return torch.load(folder / str(meta["budget"]) / f"{step}.pt", weights_only=True)


@torch.no_grad()
def evaluate(seed, idx, mu, samples, net):
    n = 65536
    g = torch.Generator().manual_seed(seed + 3200000)
    x = torch.randn(n, 64, generator=g)
    x[:, idx] = (
        mu * (2 * torch.randint(2, (n,), generator=g) - 1)
        + (1 - mu**2) ** 0.5 * x[:, idx]
    )
    x *= lam.sqrt()
    eps = torch.randn(n, 64, generator=g)
    # Stratified empirical quantiles paired with independent population samples.
    levels = np.exp(samples[((np.arange(n) + 0.5) * len(samples) / n).astype(int)])
    for label, s in [
        ("train_q", torch.tensor(levels, dtype=torch.float32)),
        ("snr4", (lam[idx] / 4).sqrt().expand(n)),
    ]:
        y = x + s[:, None] * eps
        u = y[:, idx] / lam[idx].sqrt()
        t = s**2 / lam[idx]
        lin = u / (1 + t)
        d = 1 - mu**2 + t
        oracle = (1 - mu**2) * u / d + mu * t / d * torch.tanh(mu * u / d)
        pred = (
            torch.cat(
                [
                    net.forward_F(a, b)[:, idx]
                    for a, b in zip(y.split(4096), s.split(4096), strict=True)
                ]
            )
            / lam[idx].sqrt()
        )
        B = (lin - oracle).square().mean().item()
        error = (pred - oracle).square().mean().item()
        yield label, B, error, B - error


def run():
    rows = []
    tests = []
    net = M3TrainableMLP(dim=64, width=64).eval()
    for idx in [0, 63]:
        l = float(lam[idx])
        for mu in [0, 0.6, 0.9]:
            arm = "G" if mu == 0 else ("H" if idx == 0 else "T") + str(mu)
            b = calc(mu, sig**2 / l) if mu else np.zeros_like(sig)
            r = l / (l + sig**2) + b
            assert (np.diff(r) <= 1e-12).all() and (r <= 1).all()
            for (seed, k), z in replay.items():
                if k == 40000 and mu != 0.9:
                    continue
                snr = l / np.exp(2 * z)
                B = np.interp(z, grid, b)
                R = snr / (1 + snr) + B
                raw = [(snr >= c).mean() for c in [0.25, 1, 4]]
                effective = [(R >= c).mean() for c in [0.2, 0.5, 0.8]]
                if not mu:
                    np.testing.assert_allclose(raw, effective)
                keys = [arm, seed, k, idx + 1, mu, l]
                rows.append(
                    keys
                    + raw
                    + effective
                    + [R.mean(), B.mean(), l * B.mean(), (B > 0.01).mean()]
                )
                for step in [0, 1000, 10000] if k == 10000 else [40000]:
                    net.load_state_dict(state(arm, seed, step))
                    for result in evaluate(seed, idx, mu, z, net):
                        tests.append([arm, seed, step, idx + 1, mu, l, *result])
    cols = ["arm", "seed", "step", "pc", "mu", "lambda"]
    exp = pd.DataFrame(
        rows,
        columns=cols
        + [
            "s025",
            "s1",
            "s4",
            "R20",
            "R50",
            "R80",
            "mean_R",
            "mean_B",
            "absolute_B",
            "B_over_01",
        ],
    )
    test = pd.DataFrame(tests, columns=cols + ["eval", "B_mc", "err", "gain"])
    old = pd.read_csv(base / "exposure/replay.csv")
    check = exp.merge(old, on=["arm", "seed", "step"])
    assert len(check) == 18
    np.testing.assert_allclose(check.R50, check.R_half, atol=2e-6)
    np.testing.assert_allclose(check.mean_B_x, check.mean_B_y, atol=1e-9)
    paired = exp.merge(test.query('eval=="train_q"'), on=cols)
    assert len(paired) == 24
    assert abs(paired.B_mc - paired.mean_B).max() < 0.0003
    for name, df in [("exposure", exp), ("frozen", test), ("paired", paired)]:
        df.to_csv(OUT / (name + ".csv"), index=False)
    print(
        paired.groupby(["step", "pc", "mu"])[
            ["s1", "R20", "R50", "R80", "mean_R", "mean_B", "absolute_B", "err", "gain"]
        ]
        .median()
        .round(7)
        .to_string()
    )
    print(
        test.query('eval=="snr4" and step>=10000')
        .groupby(["step", "pc", "mu"])[["B_mc", "err", "gain"]]
        .median()
    )
    print(paired.query("mu==.9")[["pc", "seed", "step", "gain"]])
    plot(exp, test)


def plot(exp, test):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for i, pc in enumerate([1, 64]):
        color = ["#0066cc", "#cd5422"][i]
        x = exp.query("pc==@pc and step==10000").groupby("mu").median(numeric_only=True)
        ax[0].plot(x.index, x.R50 * 100, "o-", color=color, label=f"PC{pc}")
        ax[1].plot(
            x.index,
            x.mean_B * 100,
            "o--" if i else "o-",
            ms=4 if i else 8,
            color=color,
            label=f"PC{pc}",
        )
        for mu in [0, 0.9]:
            y = (
                test.query('eval=="train_q" and pc==@pc and mu==@mu and step>0')
                .groupby("step")
                .err.median()
            )
            ax[2].plot(
                y.index,
                y,
                "s--" if mu == 0 else "o-",
                color=color,
                label=f"PC{pc}, μ={mu}",
            )
    for a in ax[:2]:
        a.set(xticks=[0, 0.6, 0.9], xlabel="Mixture strength μ")
    for a, title in zip(
        ax,
        [
            "Effective exposure (%)",
            "Extra Bayes gain (% of variance)",
            "Relative posterior error",
        ],
        strict=True,
    ):
        a.set_title(title)
        a.grid(alpha=0.18)
        a.legend(frameon=False)
    ax[0].set_ylim(0, 100)
    ax[2].set(
        xscale="log",
        yscale="log",
        xlabel="Training updates",
        xticks=[1000, 10000, 40000],
        xticklabels=["1k", "10k", "40k"],
    )
    fig.savefig(OUT / "matched.png", dpi=175)


def scale_control():
    curves = pd.read_csv(base.parent / "siyi_recovery/curves.csv")
    scales = {"Half": 0.5, "HalfMatch": 0.5, "A0": 1.0, "Match2": 2.0, "Scale2": 2.0}
    curves = curves[
        curves.arm.isin(scales)
        & curves.seed.isin([401, 402, 403])
        & curves.step.between(100, 10000)
    ].copy()
    sigma = 0.01 * 8000 ** ((np.arange(10) + 0.5) / 10)

    def floor(a):
        scale = scales[a] if a in ["Half", "Scale2"] else 1
        lv = lam.double().numpy()
        return (lv / (1 + lv * (scale / sigma[:, None]) ** 2)).mean()

    curves["population_floor"] = curves.arm.map({a: floor(a) for a in scales})
    curves["population_mse_est"] = curves.population_floor + curves.risk
    curves.to_csv(OUT / "scale_control.csv", index=False)
    print(
        curves.query("step==10000")
        .groupby("arm")[["population_floor", "population_mse_est", "risk"]]
        .median()
    )
    f, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    for ax, arms, title in zip(
        axs,
        [["Half", "A0", "Scale2"], ["HalfMatch", "A0", "Match2"]],
        ["Fixed noise", "Matched training and test SNR"],
        strict=True,
    ):
        for a in arms:
            u = curves[curves.arm == a].groupby("step").risk.median()
            ax.loglog(u.index, u, ".-", label=f"{scales[a]}× data scale")
        ax.set(title=title, xlabel="Training steps")
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
    axs[0].set_ylabel("Posterior excess MSE / scale²")
    f.savefig(OUT / "scale.png", dpi=165)


if __name__ == "__main__":
    replay = {}
    for seed in [501, 502, 503]:
        stream = draws(seed)
        for k in [10000, 40000]:
            replay[seed, k] = np.sort(stream[: k * 64])
    run()
    scale_control()
