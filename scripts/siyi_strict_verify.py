"""Post-training inference only. Independent draws for every completed run."""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from scripts.siyi_scale import gen, pred, setup, sha, validation
from scripts.siyi_strict import BANDS, OLD, ROOT
from scripts.siyi_strict_train import distribution


@torch.no_grad()
def verify(row, folder):
    start = json.loads((folder / "start.json").read_text())
    old = json.loads((OLD / folder.name / "start.json").read_text())
    data, d, m = setup(row)
    m.eval()
    assert start["optimizer_entries"] == 0
    assert sha(*m.parameters()) == start["init"] == old["initial"]
    assert sha(validation(data, d, row.seed)[1]) == start["val"] == old["val"]
    state = torch.load(folder / "ckpts/0.pt", weights_only=True)
    assert state["step"] == 0
    for key, v in m.state_dict().items():
        assert torch.equal(state["model"][key], v)
    end = json.loads((folder / "done.json").read_text())["step"]
    steps = sorted({1000, 10000, end, *range(30000, end, 30000)})
    edm = row.target == "edm"
    # Draws kept separate from training blocks, validation, and all gate draws.
    x = d.sample(2048, generator=gen(row.seed + 2100000))
    noise = torch.randn(x.shape, generator=gen(row.seed + 2200000))
    sig = (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(len(x))
    y = x.repeat(10, 1) + sig[:, None] * noise.repeat(10, 1)
    ideal = d.posterior_mean(y, sig)
    records = []
    for step in steps:
        state = torch.load(folder / f"ckpts/{step}.pt", weights_only=True)
        assert state["step"] == step
        m.load_state_dict(state["model"])
        err = ((pred(m, edm)(y, sig) - ideal) @ d.U.float()).square().mean(0)
        rec = {
            "arm": row.arm,
            "seed": row.seed,
            "step": step,
            "risk": err.mean().item(),
        }
        for i, b in enumerate(BANDS, 1):
            rec[f"b{i}"] = (err / d.eigvals)[b].mean().item()
        if row.arm not in ("AN", "G0", "G1"):
            vals, se = distribution(
                m, d, row.seed + 2300000, edm, 10000 if step == end else 2040
            )
            for i, (v, s) in enumerate(zip(vals, se), 1):
                rec[f"g{i}"] = v
                rec[f"se{i}"] = s
        assert np.isfinite(list(rec.values())[1:]).all()
        records.append(rec)
    pd.DataFrame(records).to_csv(folder / "independent.csv", index=False)
    print(folder.name, end, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    pending = list(pd.read_csv(ROOT / "audit.csv").itertuples())
    while pending:
        for row in pending.copy():
            folder = ROOT / "runs" / f"{row.arm}_{row.seed}"
            if (folder / "done.json").exists():
                if not (folder / "independent.csv").exists():
                    verify(row, folder)
                pending.remove(row)
        if "--watch" not in sys.argv:
            break
        if pending:
            time.sleep(10)
