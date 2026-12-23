"""Evaluate directional errors on frozen checkpoints for Part II."""

from types import SimpleNamespace

import pandas as pd
import torch

from scripts.siyi_recovery import ROOT, decode, gen, setup
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import pred
from scripts.siyi_scale import setup as old_setup


@torch.no_grad()
def bins():
    torch.set_num_threads(1)
    rec = []
    plan = pd.read_csv(OLD / "plan.csv")
    for arm in [
        "A0",
        "A0E",
        "V",
        "Eps",
        "VX",
        "Out",
        "Linear",
        "Cosine",
        "LogNormal",
        "Low",
        "High",
        "LowIS",
        "HighIS",
        "AH",
        "AL",
        "EH",
        "EL",
    ]:
        for seed in [401, 402, 403]:
            tag = f"{arm}_{seed}"
            if arm in ("A0", "A0E", "AH", "AL"):
                row = SimpleNamespace(
                    **plan.query("arm==@arm and seed==@seed").iloc[0].to_dict()
                )
                data, d, m = old_setup(row)
                folder = OLD / tag
                net = pred(m, arm == "A0E")
            else:
                data, d, m, _, _, _ = setup(arm, seed)
                folder = ROOT / "fresh" / tag

                def net(y, s, arm=arm, m=m):
                    return decode(arm, y, s, m.forward_F(y, s))

            x = data["val_cal"][4096:5120]
            e = torch.randn(x.shape, generator=gen(seed + 7200000))
            m.eval()
            for k in [0, 100, 400, 800, 1000, 2000, 4000, 6000, 8000, 10000]:
                state = torch.load(folder / "ckpts" / f"{k}.pt", weights_only=True)
                m.load_state_dict(state["model"])
                for j, sigma in enumerate(
                    0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10), 1
                ):
                    s = sigma.expand(len(x))
                    y = x + sigma * e
                    output = net(y, s)
                    diff = output - d.posterior_mean(y, s)
                    raw = (diff @ d.U.float()).square().mean(0)
                    torch.testing.assert_close(raw.mean(), diff.square().mean())
                    norm = raw / d.eigvals
                    rec.append(
                        [
                            arm,
                            seed,
                            k,
                            j,
                            sigma.item(),
                            raw[:4].mean().item(),
                            raw[32:].mean().item(),
                            norm[:4].mean().item(),
                            norm[32:].mean().item(),
                        ]
                    )
    df = pd.DataFrame(
        rec,
        columns=[
            "arm",
            "seed",
            "step",
            "bin",
            "sigma",
            "raw_head",
            "raw_tail",
            "head",
            "tail",
        ],
    )
    df.to_csv(ROOT.parent / "siyi_features" / "directions.csv", index=False)


if __name__ == "__main__":
    bins()
