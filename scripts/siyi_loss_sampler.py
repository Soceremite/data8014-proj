"""Paired inference-only diagnostic. This never changes any loss verdict."""

import pandas as pd
import torch

from scripts.siyi_loss import DEST
from scripts.siyi_scale import gen, setup
from scripts.siyi_strict import BANDS, OLD, ROOT
from src.engine.sampler import heun_ode_sample


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    row = pd.read_csv(ROOT / "audit.csv").query("arm=='Wide' and seed==401").iloc[0]
    from types import SimpleNamespace

    _, d, m = setup(SimpleNamespace(**row.to_dict()))
    m.eval()
    records = []
    for model, path in [
        ("oracle", None),
        ("Wide_20k", OLD / "Wide_401/ckpts/20000.pt"),
        ("Wide_125k", ROOT / "runs/Wide_401/ckpts/125000.pt"),
    ]:
        if path:
            m.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")["model"]
            )
        for k in [30, 60, 120]:
            y = heun_ode_sample(
                m.forward_F if path else d.posterior_mean,
                10000,
                64,
                0.01,
                80,
                num_steps=k,
                generator=gen(401 + 2340000),
            )
            e = ((y @ d.U.float()).var(0) / d.eigvals).log().abs()
            records.append([model, k, *[e[b].mean().item() for b in BANDS]])
            print(records[-1], flush=True)
    pd.DataFrame(records, columns=["model", "steps", "b1", "b2", "b3", "b4"]).to_csv(
        DEST / "sampler.csv", index=False
    )


if __name__ == "__main__":
    main()
