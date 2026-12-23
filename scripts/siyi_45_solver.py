"""Check if late strong NN hits persist with a finer Heun grid."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.siyi_45_train import ROOT, gen, setup
from scripts.siyi_copy45 import heun_ode_sample, nearest


@torch.no_grad()
def test_seed(seed):
    torch.set_num_threads(1)
    data, _, m = setup("Base", seed)
    m.eval()
    out = []
    for k in (30000, 150000):
        m.load_state_dict(
            torch.load(ROOT / f"Base_{seed}/{k}.pt", weights_only=True)["model"]
        )
        for steps in (30, 100):
            z = heun_ode_sample(
                m.forward_F,
                2048,
                64,
                0.01,
                80.0,
                num_steps=steps,
                generator=gen(seed + 605000),
            )
            v = nearest(z, data["train"])
            hit = v[:, 0] < 1 / 3
            out.append(
                [
                    seed,
                    k,
                    steps,
                    hit.float().mean().item(),
                    len(v[hit, 2].unique()),
                    v[:, 1].median().item(),
                    (nearest(z, data["val_cal"][1024:1536])[:, 0] < 1 / 3)
                    .float()
                    .mean()
                    .item(),
                ]
            )
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        df = pd.DataFrame(
            [r for batch in pool.map(test_seed, [401, 402, 403]) for r in batch],
            columns=[
                "seed",
                "step",
                "heun",
                "strict",
                "identities",
                "distance",
                "independent",
            ],
        )
    df.to_csv(ROOT / "solver.csv", index=False)
    print(df.to_string())
