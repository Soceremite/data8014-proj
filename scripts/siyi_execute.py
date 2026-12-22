"""Run one registered phase/seed. All diagnostic probes use saved states."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_exp import load_data
from src.engine.sampler import heun_ode_sample
from src.extensions.siyi_models import make_model
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[1] / "results/siyi_execution"
PLAN = ROOT / "planned_runs.csv"
SAVE = (0, 10, 50, 100, 250, 400, 500, 800, 1000)
REP = (0, 10, 50, 100, 250, 500, 1000)


def gen(seed):
    return torch.Generator().manual_seed(seed)


def sha(*tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def replay(seed, arm):
    g = gen(seed + 20000)
    idx = torch.randint(5000, (64000,), generator=g)
    eps = torch.randn(64000, 64, generator=g)
    sigma = 0.01 * 8000 ** (
        (torch.arange(10)[:, None] + torch.rand(10, 6400, generator=g)) / 10
    )
    ids = torch.arange(64000).view(10, -1)

    def shuffle(x):
        return x.flatten()[torch.randperm(x.numel(), generator=g)]

    first = shuffle(torch.cat([ids[:5, :768].flatten(), ids[5:, :4352].flatten()]))
    second = shuffle(
        torch.cat([ids[:5, 768:5120].flatten(), ids[5:, 4352:5120].flatten()])
    )
    mix = shuffle(ids[:, :5120])
    tail = shuffle(ids[:, 5120:])
    order = torch.cat(
        [
            {"AH": torch.cat([first, second]), "AL": torch.cat([second, first])}.get(
                arm, mix
            ),
            tail,
        ]
    )
    assert torch.equal(order.sort().values, torch.arange(64000))
    return idx, eps, sigma.flatten(), order


def config(row):
    if row.phase == "P3":
        return {
            "dist": "gmm",
            "between_frac": row.between_frac,
            "dist_seed": int(row.seed),
        }
    return {
        "dist": "nongauss" if row.arm == "AN" else "Gauss-Spec",
        "alpha": float(row.gamma),
        "dist_seed": int(row.seed),
    }


def setup(row):
    seed = int(row.seed)
    set_seed(seed)
    data, d = load_data(config(row), seed)
    model = make_model("m3")
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    return data, d, model, opt


def pred(m, edm):
    return m if edm else m.forward_F


def update(m, opt, batch, edm):
    x, s, e = batch
    opt.zero_grad(set_to_none=True)
    err = pred(m, edm)(x + s[:, None] * e, s) - x
    loss = (
        err.square().mean(1) * ((1 + s.reciprocal().square()) if edm else 1.0)
    ).mean()
    loss.backward()
    opt.step()
    return loss.item()


def validation(data, d, seed):
    x = data["val_target"][:256].repeat(10, 1)
    s = (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(256)
    y = x + s[:, None] * torch.randn(256, 64, generator=gen(seed + 30000)).repeat(10, 1)
    return x, y, s, d.posterior_mean(y, s)


def train(row, out):
    t = time.time()
    seed = int(row.seed)
    data, d, m, opt = setup(row)
    edm = row.target == "edm"
    idx, eps, sigma, order = replay(seed, row.arm)
    x, y, s, ideal = validation(data, d, seed)
    u = d.U.float()
    z = (y @ u).reshape(10, 256, 64)
    initial = sha(*m.parameters())
    info = {
        "config": config(row),
        "target": row.target,
        "seed": seed,
        "initial": initial,
        "train": sha(data["train"]),
        "evaluation": sha(y),
        "triples": sha(idx, sigma, eps),
        "sequence": sha(order),
        "tail": sha(order[-12800:]),
        "torch": str(torch.__version__),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    def batch(k):
        a = order[k * 64 : (k + 1) * 64]
        return data["train"][idx[a]], sigma[a], eps[a]

    ck = out / "ckpts"
    ck.mkdir(parents=True, exist_ok=True)
    losses = []
    rows = []
    for k in range(1001):
        if k:
            losses.append(update(m, opt, batch(k - 1), edm))
            if k == 501:
                import copy

                m2, o2 = copy.deepcopy((m, opt))
                restore(m2, o2, ck, 500)
                update(m2, o2, batch(500), edm)
                assert sha(*m.parameters()) == sha(*m2.parameters())
                info["restore_next_update"] = True
        if k in SAVE:
            torch.save(
                {
                    "model": m.state_dict(),
                    "optim": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cursor": k * 64,
                    "seed": seed,
                },
                ck / f"{k}.pt",
            )
        if k % 10 == 0 or k in (1, 2, 5):
            with torch.no_grad():
                p = pred(m, edm)(y, s)
                v = (p @ u).reshape(10, 256, 64)
                a = (v * z).sum(1) / z.square().sum(1)

                def sq(r):
                    return r.reshape(10, 256, 64).square().mean(1).numpy()

                rows.append(
                    (
                        k,
                        sq((p - ideal) @ u),
                        sq((p - x) @ u),
                        a.numpy(),
                        sq(v - a[:, None, :] * z),
                    )
                )
    assert np.isfinite(losses).all()
    np.savez_compressed(
        out / "trajectory.npz",
        loss=losses,
        order=order.numpy(),
        sigma=sigma[order].numpy(),
        lam=d.eigvals.numpy(),
        centers=s[::256].numpy(),
        **dict(
            zip(["step", "risk", "mse", "coef", "residual"], map(np.array, zip(*rows)))
        ),
    )
    info["train_seconds"] = time.time() - t
    (out / "run.json").write_text(json.dumps(info, indent=2))


def restore(m, opt, ck, k):
    state = torch.load(ck / f"{k}.pt", map_location="cpu", weights_only=True)
    assert state["cursor"] == 64 * k
    m.load_state_dict(state["model"])
    opt.load_state_dict(state["optim"])
    torch.set_rng_state(state["rng"])


@torch.no_grad()
def generate(model, d, seed):
    x = heun_ode_sample(model, 1024, 64, 0.01, 80, generator=gen(seed + 40000))
    return (x @ d.U.float()).var(0).numpy()


def diagnostics(row, out):
    data, d, m, opt = setup(row)
    seed = int(row.seed)
    if row.phase == "P1":
        var = []
        for k in (*REP[:-1], 800, 1000):
            restore(m, opt, out / "ckpts", k)
            var.append(generate(pred(m, row.target == "edm"), d, seed))
        np.savez(
            out / "generation.npz",
            step=[*REP[:-1], 800, 1000],
            variance=var,
            oracle=generate(d.posterior_mean, d, seed),
        )
    if row.arm in ("A0", "AH", "AL", "AN", "G0", "G1"):
        from scripts.siyi_transfer import probe

        for k in [800] if row.phase == "P3" else [100, 800, 1000]:
            restore(m, opt, out / "ckpts", k)
            probe(m, opt, d, seed, row.arm, k, out, train_data=data["train"])
    if row.phase == "P3":
        from scripts.siyi_rep_probe import measure

        for k in REP:
            restore(m, opt, out / "ckpts", k)
            measure(m, d, seed, k, out)


def run(phase, seed, mode):
    torch.set_num_threads(1)
    table = pd.read_csv(PLAN)
    for row in table[(table.phase == phase) & (table.seed == seed)].itertuples():
        out = ROOT / phase / row.run_id
        t = time.time()
        if mode != "probe" and not (out / "run.json").exists():
            train(row, out)
        if mode != "train" and not (out / "done.json").exists():
            start = time.time()
            diagnostics(row, out)
            (out / "done.json").write_text(
                json.dumps({"probe_seconds": time.time() - start})
            )
        print(row.run_id, mode, round(time.time() - t, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase")
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=["train", "probe", "all"])
    run(**vars(parser.parse_args()))
