"""Balanced fresh sample probe set. Never use labels for denoising."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.siyi_45_train import ROOT, gen, setup
from scripts.siyi_rep_probe import cka, classify
from scripts.siyi_scale import ROOT as OLD
from src.models.linear_fixed import _edm_coeffs

STEPS = [0, 10, 50, 100, 250, 500, 1000, 2000, 4000, 6000, 8000, 10000]


@torch.no_grad()
def extract(m, y, s):
    b = m.backbone
    cin, _, _, cn, _ = _edm_coeffs(s, 1.0, 2, y.device, y.dtype)
    h = b.in_proj(cin * y)
    time = b.time_emb(cn)
    states = {"projection": h}
    for i, block in enumerate(b.blocks, 1):
        h = block(h, time)
        states[f"block{i}"] = h
    states["last"] = torch.nn.functional.silu(b.out_norm(h))
    torch.testing.assert_close(b.out_proj(states["last"]), m.forward_F(y, s))
    return states


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    tag = f"{arm}_{seed}"
    folder = ROOT / tag if arm == "G2" else OLD / tag / "ckpts"
    _, d, m = setup(arm, seed)
    if arm == "G2":
        assert json.loads((folder / "done.json").read_text())["status"] == "converged"
    else:
        assert (
            pd.read_csv(OLD.parent / "siyi_recovery/by_seed.csv")
            .query("arm==@arm and seed==@seed")
            .eligible.item()
        )
    labels = torch.arange(8).repeat(320)
    z = torch.randn(2560, 64, dtype=torch.double, generator=gen(seed + 82000))
    x = torch.empty_like(z)
    for i in range(8):
        x[i::8] = d.means[i] + (z[i::8] * d.D_comp[i].sqrt()) @ d.Q_comp[i].T
    eps = torch.randn(x.shape, generator=gen(seed + 83000))
    out = []
    for j in range(1, 11):
        sig = 0.01 * 8000 ** ((j - 0.5) / 10)
        y = x.float() + sig * eps
        s = torch.full((len(x),), sig)
        logits = torch.stack(
            [
                -0.5
                * (
                    (
                        ((y.double() - d.means[i]) @ d.Q_comp[i]).square()
                        / (d.D_comp[i] + sig**2)
                    )
                    + (d.D_comp[i] + sig**2).log()
                ).sum(1)
                for i in range(8)
            ],
            1,
        )
        bayes = float((logits[1536:].argmax(1) == labels[1536:]).float().mean())
        raw = classify(y[:1024], labels[:1024], y[1536:], labels[1536:])

        def get(k, y=y, s=s):
            m.load_state_dict(
                torch.load(folder / f"{k}.pt", weights_only=True)["model"]
            )
            return extract(m.eval(), y, s)

        end = get(10000)
        init = get(0)
        for k in STEPS:
            states = get(k)
            for name, h in states.items():
                if name not in ("block2", "last") and j not in (2, 5, 8):
                    continue
                v = h[1536:]
                a, ce = classify(h[:1024], labels[:1024], v, labels[1536:])
                select = (
                    classify(h[:1024], labels[:1024], h[1024:1536], labels[1024:1536])[
                        0
                    ]
                    if name == "block2"
                    else None
                )
                b = v - v.mean(0)
                ev = torch.linalg.eigvalsh(b.T @ b).clamp_min(1e-9)
                p = ev / ev.sum()
                rank = float((-(p * p.log()).sum()).exp())
                out.append(
                    [
                        arm,
                        seed,
                        k,
                        j,
                        name,
                        a,
                        ce,
                        select,
                        raw[0],
                        raw[1],
                        bayes,
                        cka(v, init[name][1536:]),
                        cka(v, end[name][1536:]),
                        rank,
                    ]
                )
    df = pd.DataFrame(
        out,
        columns=[
            "arm",
            "seed",
            "step",
            "bin",
            "layer",
            "acc",
            "ce",
            "selection",
            "raw",
            "raw_ce",
            "bayes",
            "cka0",
            "cka10",
            "rank",
        ],
    )
    df.to_csv(ROOT / f"{tag}.csv", index=False)
    print(tag, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, [(a, s) for a in sys.argv[1:] for s in (401, 402, 403)]))
