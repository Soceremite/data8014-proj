"""Follow-up population check of nonlinear gain on unseen data, no updates."""

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.siyi_scale import ROOT, gen, setup


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    plan = pd.read_csv(ROOT / "plan.csv")
    rows = []
    for seed in [401, 402, 403]:
        r = next(plan[(plan.seed == seed) & (plan.arm == "AN")].itertuples())
        _, d, m = setup(r)
        _, g, _ = setup(r._replace(arm="A0"))
        x = d.sample(20000, generator=gen(940000 + seed))
        eps = torch.randn(x.shape, generator=gen(950000 + seed))
        for arm in ["AN", "A0"]:
            for k in [1000, 5000, 10000]:
                state = torch.load(
                    ROOT / f"{arm}_{seed}/ckpts/{k}.pt",
                    weights_only=True,
                    map_location="cpu",
                )
                m.load_state_dict(state["model"])
                m.eval()
                for b in range(10):
                    s = torch.full((len(x),), 0.01 * 8000 ** ((b + 0.5) / 10))
                    y = x + s[:, None] * eps
                    post = d.posterior_mean(y, s)
                    lin = g.posterior_mean(y, s)
                    pred = torch.cat(
                        [
                            m.forward_F(a, c)
                            for a, c in zip(y.split(1024), s.split(1024))
                        ]
                    )
                    gain = ((lin - post).square() - (pred - post).square()).mean(1)
                    rows.append(
                        [
                            arm,
                            seed,
                            k,
                            b + 1,
                            gain.mean().item(),
                            gain.std().item() / np.sqrt(len(x)),
                        ]
                    )
    frame = pd.DataFrame(rows, columns=["arm", "seed", "step", "bin", "gain", "mc_se"])
    frame.to_csv(ROOT / "aux/new_population.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for arm, ax in zip(["AN", "A0"], axes):
        for k, sub in frame[frame.arm == arm].groupby("step"):
            z = sub.pivot(index="bin", columns="seed", values="gain")
            line = ax.plot(z.index, z.median(axis=1), label=str(k))[0]
            ax.plot(z.index, z, alpha=0.24, color=line.get_color())
        ax.axhline(0, ls=":", color="k")
        ax.set(title=arm, xlabel="Noise bin", ylabel="Gain over linear estimate")
        ax.legend()
    fig.savefig(ROOT / "aux/new_population.png", dpi=150)
    print(frame.query("bin==7 and step==10000"))


if __name__ == "__main__":
    check()
