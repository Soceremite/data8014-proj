"""Reconcile matched 40k high-strength trajectories and earlier checkpoints."""

import json

import matplotlib.pyplot as plt
import pandas as pd
import torch

from scripts.siyi_loss import check
from scripts.siyi_nl2 import ROOT


def main():
    long = ROOT.parent / "siyi_nl2_long"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rec = []
    for ax, arm in zip(axes, ["H0.9", "T0.9"]):
        for seed in [501, 502, 503]:
            tag = f"{arm}_{seed}"
            orig = ROOT / tag
            d = long / tag if (long / tag).exists() else orig
            meta = json.loads((d / "done.json").read_text())
            src = d / str(meta["budget"])
            early = orig / str(json.loads((orig / "done.json").read_text())["budget"])
            t = pd.read_csv(src / "train.csv")
            v = pd.read_csv(src / "validation.csv")
            assert check(t, v)["status"] == "converged"
            pd.testing.assert_frame_equal(
                pd.read_csv(early / "train.csv").iloc[:100],
                t.iloc[:100],
                check_exact=True,
            )
            old = torch.load(early / "10000.pt", weights_only=True)
            new = torch.load(src / "10000.pt", weights_only=True)
            assert all(torch.equal(old[k], new[k]) for k in old)
            g = (
                pd.read_csv(src / "gain.csv")
                .groupby("step", as_index=False)
                .gain.mean()
                .query("step<=40000")
            )
            g = g.assign(seed=seed, arm=arm)
            rec.append(g)
            u = g.query("step>=2000")
            ax.plot(u.step, u.gain, label=str(seed), alpha=0.85)
        ax.set_title("Highest variance" if arm.startswith("H") else "Lowest variance")
        ax.axhline(0, c="black", ls=":", lw=0.9)
        ax.set_xlabel("Training updates")
        ax.set_ylabel("Gain over linear · native units")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    out = pd.concat(rec)
    out.to_csv(long / "paired.csv", index=False)
    print(out.query("step==40000"))
    fig.tight_layout()
    fig.savefig(long / "paired.png", dpi=160)


if __name__ == "__main__":
    main()
