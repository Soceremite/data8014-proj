"""Evaluate calibrated hits at each certified endpoint, with fixed initial noise."""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pandas as pd
import torch

from scripts.siyi_45_train import ROOT
from scripts.siyi_copy45 import (
    NEW,
    OLD,
    decode,
    gen,
    heun_ode_sample,
    nearest,
    old_setup,
    pred,
    setup,
)


@torch.no_grad()
def run(job):
    torch.set_num_threads(1)
    arm, seed, k = job
    if arm in ["Low", "High", "V", "VX", "Eps"]:
        data, d, m, *_ = setup(arm, seed)
        folder = NEW / "fresh" / f"{arm}_{seed}"

        def net(y, s):
            return decode(arm, y, s, m.forward_F(y, s))
    else:
        r = pd.read_csv(OLD / "plan.csv").query("arm==@arm and seed==@seed").iloc[0]
        data, d, m = old_setup(SimpleNamespace(**r.to_dict()))
        folder = OLD / f"{arm}_{seed}"
        net = pred(m, arm == "A0E")
    m.load_state_dict(
        torch.load(folder / "ckpts" / f"{k}.pt", weights_only=True)["model"]
    )
    m.eval()
    train = data["train"]
    threshold = torch.quantile(
        nearest(d.sample(4096, generator=gen(seed + 94001)).float(), train)[:, 0], 0.01
    )
    hold = nearest(d.sample(2048, generator=gen(seed + 94002)).float(), train)[:, 0]
    z = heun_ode_sample(
        net, 2048, 64, 0.01, 80.0, generator=gen(seed + 94007), batch_size=1024
    )
    a = nearest(z, train)[:, 0]
    assert torch.isfinite(a).all()
    return [
        arm,
        seed,
        k,
        float((a <= threshold).float().mean()),
        float((hold <= threshold).float().mean()),
        float((a < 1 / 3).float().mean()),
    ]


if __name__ == "__main__":
    arms = [
        "N1",
        "A0",
        "N20",
        "Large",
        "Wide",
        "AN",
        "Low",
        "High",
        "V",
        "VX",
        "Eps",
        "A0E",
    ]
    g = pd.read_csv(NEW / "by_seed.csv").query("arm in @arms and seed<=403")
    assert len(g) == 36 and g.eligible.all()
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame(
            pool.map(
                run, g[["arm", "seed", "stop"]].itertuples(index=False, name=None)
            ),
            columns=["arm", "seed", "step", "hits", "control", "strict"],
        )
    df["excess"] = df.hits - df.control
    df.to_csv(ROOT / "endpoints.csv", index=False)
    print(df.groupby("arm").median())
