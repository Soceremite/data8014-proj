"""Check late rebounds on the same noise draws, training subset and held-out data."""

from types import SimpleNamespace

import pandas as pd
import torch

from scripts.siyi_recovery import ROOT, gen
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import pred, setup


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    rec = []
    for row in (
        pd.read_csv(OLD / "plan.csv").query("arm in ['A0','A0E']").to_dict("records")
    ):
        r = SimpleNamespace(**row)
        data, _d, m = setup(r)
        m.eval()
        edm = r.arm == "A0E"
        n = 2048
        x = torch.cat([data["train"][:n], data["val_cal"][1024 : 1024 + n]])
        e = torch.randn(n, 64, generator=gen(r.seed + 6600000)).repeat(2, 1)
        for k in [10000, 30000, 50000, 80000, 100000, 120000, 150000]:
            path = (
                ROOT.parent
                / "siyi_strict/runs"
                / f"{r.arm}_{r.seed}"
                / "ckpts"
                / f"{k}.pt"
            )
            m.load_state_dict(torch.load(path, weights_only=True)["model"])
            errors = []
            for s in 0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10):
                sig = s.expand(2 * n)
                err = (pred(m, edm)(x + s * e, sig) - x).square().reshape(2, -1).mean(1)
                errors.append(err * (1 + s**-2 if edm else 1))
            tr, val = torch.stack(errors).mean(0).tolist()
            rec.append([r.arm, r.seed, k, tr, val, val - tr])
    tab = pd.DataFrame(
        rec, columns=["arm", "seed", "step", "train", "validation", "gap"]
    )
    tab.to_csv(ROOT / "late_gap.csv", index=False)
    print(tab.groupby(["arm", "step"]).median().round(5))


if __name__ == "__main__":
    main()
