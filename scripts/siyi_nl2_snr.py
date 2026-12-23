"""Independent fixed directional SNR probes for frozen RQ3 checkpoints."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.siyi_nl2 import ROOT
from src.models.mlp import M3TrainableMLP


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    lam = torch.arange(1, 65).float().pow(-1.5)
    lam *= 64 / lam.sum()
    rec = []
    for f in sorted(ROOT.glob("*/done.json")):
        r = json.loads(f.read_text())
        seed = r["seed"]
        assert r["status"] == "converged"
        net = M3TrainableMLP(dim=64, width=64).eval()
        g = torch.Generator().manual_seed(93200 + seed)
        n = 8192
        z = torch.randn(n, 64, generator=g)
        sign = torch.randint(2, (n,), generator=g).float() * 2 - 1
        noise = torch.randn(n, 64, generator=g)
        for k in (0, 1000, 10000):
            net.load_state_dict(
                torch.load(f.parent / str(r["budget"]) / f"{k}.pt", weights_only=True)
            )
            for idx in [0, 63] if r["arm"] == "G" else [r["index"]]:
                for mu in [0.6, 0.9] if r["arm"] == "G" else [r["mu"]]:
                    x = z * lam.sqrt()
                    x[:, idx] = (sign * mu + z[:, idx] * np.sqrt(1 - mu**2)) * lam[
                        idx
                    ].sqrt()
                    for snr in [0.25, 1.0, 4.0, 16.0]:
                        s = (lam[idx] / snr).sqrt().expand(n)
                        y = x + s[:, None] * noise
                        yy = y[:, idx] / lam[idx].sqrt()
                        v = 1 - mu**2
                        d = v + 1 / snr
                        lin = yy / (1 + 1 / snr)
                        oracle = v / d * yy + mu / (snr * d) * torch.tanh(yy * mu / d)
                        pred = net.forward_F(y, s)[:, idx] / lam[idx].sqrt()
                        ceiling = (lin - oracle).square().mean().item()
                        gain = ceiling - (pred - oracle).square().mean().item()
                        rec.append(
                            [
                                r["arm"],
                                seed,
                                k,
                                idx,
                                mu,
                                snr,
                                s[0].item(),
                                ceiling,
                                gain,
                            ]
                        )
    df = pd.DataFrame(
        rec,
        columns=[
            "arm",
            "seed",
            "step",
            "index",
            "mu",
            "snr",
            "sigma",
            "ceiling",
            "gain",
        ],
    )
    df.to_csv(ROOT / "matched_snr.csv", index=False)
    print(
        df.query("step==10000")
        .groupby(["arm", "index", "mu", "snr"])
        .gain.median()
        .unstack()
        .round(5)
    )
    f, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, idx in zip(axes, [0, 63]):
        for (arm, mu), v in df.query("step==10000 and index==@idx").groupby(
            ["arm", "mu"]
        ):
            q = v.groupby("snr").gain.agg(["median", "min", "max"])
            ax.plot(
                q.index,
                q["median"],
                marker="o",
                ls="--" if arm == "G" else "-",
                label=("Gaussian" if arm == "G" else "Mixture") + f" → μ={mu}",
            )
            ax.fill_between(q.index, q["min"], q["max"], alpha=0.09)
        ax.axhline(0, c="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.25, 1, 4, 16], ["0.25", "1", "4", "16"])
        ax.set_xlabel("Directional SNR")
        ax.set_title("Strongest direction" if idx == 0 else "Weakest direction")
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("Gain over best linear / variance")
    f.tight_layout()
    f.savefig(ROOT / "matched_snr.png", dpi=160)


if __name__ == "__main__":
    main()
