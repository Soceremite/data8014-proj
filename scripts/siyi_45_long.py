"""Frozen late-time copy diagnostics on existing long paired replays."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.siyi_45_train import ROOT, gen, pred, sha
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import setup
from src.engine.sampler import heun_ode_sample
from src.probes.exp4_memorization import (
    calibrate_copy_detector,
    evaluate_copy_detector,
    nearest_two,
    ratios,
)


@torch.no_grad()
def run(r):
    torch.set_num_threads(1)
    data, _, m = setup(r)
    net = pred(m.eval(), r.arm == "A0E")
    train = data["train"]
    alt = data["val_cal"][1024:6024]
    cal = calibrate_copy_detector(
        train, data["val_cal"][6024:], "cpu", gen(911100 + r.seed)
    )
    other = calibrate_copy_detector(
        alt, data["val_cal"][6024:], "cpu", gen(911100 + r.seed)
    )
    tag = f"{r.arm}_{r.seed}"
    out = []
    for k in [10000, 30000, 50000, 80000, 100000, 120000, 150000]:
        state = torch.load(
            ROOT.parent / "siyi_strict" / "runs" / tag / "ckpts" / f"{k}.pt",
            weights_only=True,
        )["model"]
        if k == 10000:
            ref = torch.load(OLD / tag / "ckpts" / "10000.pt", weights_only=True)[
                "model"
            ]
            assert sha(*ref.values()) == sha(*state.values())
        m.load_state_dict(state)
        x = heun_ode_sample(net, 2048, 64, 0.01, 80.0, generator=gen(910600 + r.seed))
        info = evaluate_copy_detector(x, train, cal, "cpu")
        a = nearest_two(x, train, "cpu")[0]
        b = nearest_two(x, alt, "cpu")[0]
        out.append(
            dict(
                arm=r.arm,
                seed=r.seed,
                step=k,
                alt=evaluate_copy_detector(x, alt, other, "cpu")["copy_rate"],
                closer=(a[:, 0] < b[:, 0]).float().mean().item(),
                strict=(ratios(a) < 1 / 3).float().mean().item(),
                **info,
            )
        )
    return out


if __name__ == "__main__":
    rows = (
        pd.read_csv(OLD / "plan.csv")
        .query('arm in ["A0","A0E"]')
        .itertuples(index=False, name=None)
    )
    from types import SimpleNamespace

    jobs = [
        SimpleNamespace(**dict(zip(pd.read_csv(OLD / "plan.csv").columns, r)))
        for r in rows
    ]
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([v for sub in pool.map(run, jobs) for v in sub])
    df = df.merge(
        pd.read_csv(ROOT.parent / "siyi_recovery/late_gap.csv"),
        on=["arm", "seed", "step"],
        validate="one_to_one",
    )
    df.to_csv(ROOT / "long.csv", index=False)
    print(
        df.groupby(["arm", "step"])[
            ["train", "validation", "gap", "copy_rate", "alt", "closer", "strict"]
        ]
        .median()
        .to_string()
    )
