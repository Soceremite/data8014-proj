"""Fresh-only continuous strict trial. Separate forward-only snapshots for diagnostics."""

import copy
import csv
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from scripts.siyi_scale import gen, pred, replay, setup, sha, update, validation
from scripts.siyi_strict import BANDS, ROOT, TARGET, assess
from src.engine.sampler import heun_ode_sample


@torch.no_grad()
def distribution(m, d, seed, edm, n):
    x = heun_ode_sample(pred(m, edm), n, 64, 0.01, 80, generator=gen(seed + 40000))
    h = (x @ d.U.float()).reshape(10, n // 10, 64)

    def errors(y):
        log = (y.var(-2) / d.eigvals).log().abs()
        return torch.stack([log[..., b].mean(-1) for b in BANDS], -1)

    return errors(h.flatten(0, 1)).numpy(), errors(h).std(0).numpy() / np.sqrt(10)


def run(r):
    torch.set_num_threads(1)
    start = time.time()
    seed, arm = r.seed, r.arm
    out = ROOT / getattr(r, "collection", "runs") / f"{arm}_{seed}"
    ck = out / "ckpts"
    ck.mkdir(parents=True, exist_ok=False)
    data, d, m = setup(r)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    assert not opt.state
    edm = r.target == "edm"
    x, y, s, ideal = validation(data, d, seed)
    U = d.U.float()
    xt = (
        data["train"][:256] if r.n else d.sample(256, generator=gen(seed + 810000))
    ).repeat(10, 1)
    yt = xt + s[:, None] * torch.randn(256, 64, generator=gen(seed + 30000)).repeat(
        10, 1
    )

    def snapshot():
        return {a: b.detach().clone() for a, b in m.state_dict().items()}

    meta = {
        "arm": arm,
        "seed": seed,
        "init": sha(*m.parameters()),
        "optimizer_entries": len(opt.state),
        "val": sha(y),
        "n": r.n,
        "target": r.target,
        "previous": r.previous,
    }
    (out / "start.json").write_text(json.dumps(meta))
    gates = sorted(
        {
            max(20000, 2 * r.previous),
            *[
                k
                for k in (30000, 50000, 75000, 100000, 125000, 150000)
                if k >= 2 * r.previous
            ],
        }
    )
    if getattr(r, "collection", "runs") == "duration":
        gates = [300000, 400000, 500000]
    needed = {k * i // 20 for k in gates for i in range(15, 20)}
    cache = {}
    rows = []
    decisions = []
    frozen = copy.deepcopy(m).eval()
    gaussian = arm not in ("AN", "G0", "G1")

    def check(k):
        tab = np.array(rows)
        result = assess(tab[:, 0], tab[:, 1:7], not r.n)
        result["step"] = k
        with torch.no_grad():
            val = data["val_cal"][:1024].repeat(10, 1)
            sigma = s[::256].repeat_interleave(1024)
            inp = val + sigma[:, None] * torch.randn(
                1024, 64, generator=gen(seed + 850000)
            ).repeat(10, 1)
            rr = (
                ((pred(m, edm)(inp, sigma) - d.posterior_mean(inp, sigma)) @ U).square()
            ).mean(0)
            hz = rr / d.eigvals
            hold = np.array([rr.mean().item(), *[hz[b].mean().item() for b in BANDS]])
            result["holdout"] = hold.tolist()
            result["accuracy"] = bool(result["accuracy"] and (hold < TARGET).all())
        if result["status"] == "stable" and gaussian:
            values = []
            for j in range(15, 21):
                frozen.load_state_dict(cache[k * j // 20] if j < 20 else m.state_dict())
                q, se = distribution(frozen, d, seed, edm, 10000 if j == 20 else 2040)
                values.append(q.tolist())
            windows = np.array(values).reshape(3, 2, 4).mean(1)
            result.update(generation=values, mc_se=se.tolist())
            result["accuracy"] = bool(
                result["accuracy"]
                and (windows[-1] < np.log(1.1)).all()
                and (q < np.log(1.1)).all()
            )
            if np.ptp(windows, axis=0).max() >= 0.05:
                result["status"] = (
                    "undertraining"
                    if ((windows[0] - windows[-1]) >= 0.05).any()
                    else "unstable"
                )
        if result["status"] == "stable":
            result["status"] = "passed" if result["accuracy"] else "biased_plateau"
        return result

    with (out / "curves.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["step", "risk", "b1", "b2", "b3", "b4", "train_mse", "mse"])

        @torch.no_grad()
        def evaluate(k):
            p = pred(m, edm)(y, s)
            a = ((p - ideal) @ U).square().mean(0)
            z = a / d.eigvals
            row = [
                k,
                a.mean().item(),
                *[z[b].mean().item() for b in BANDS],
                (pred(m, edm)(yt, s) - xt).square().mean().item(),
                (p - x).square().mean().item(),
            ]
            assert np.isfinite(row).all()
            rows.append(row)
            w.writerow(row)

        def save(k):
            torch.save({"model": m.state_dict(), "step": k}, ck / f"{k}.pt")

        save(0)
        evaluate(0)
        for block in range(gates[-1] // 1000):
            idx, eps, sigma, order = replay(
                seed + block * 1000, arm if not block else "A0"
            )
            if not r.n:
                pool = d.sample(64000, generator=gen(300000 + seed + 1000 * block))
            elif r.n != 5000:
                idx = torch.randint(
                    r.n, (64000,), generator=gen(seed + block * 1000 + 20000)
                )
            xb = (data["train"][idx[order]] if r.n else pool[order]).view(1000, 64, 64)
            eb = eps[order].view(1000, 64, 64)
            sb = sigma[order].view(1000, 64)
            for j in range(1000):
                k = block * 1000 + j + 1
                update(m, opt, (xb[j], sb[j], eb[j]), edm)
                if k % 100 == 0 or (k < 1000 and k % 10 == 0):
                    evaluate(k)
                if gaussian and k in needed:
                    cache[k] = snapshot()
                if k in (100, 400, 800, 1000, 5000) or k % 10000 == 0 or k in gates:
                    save(k)
            f.flush()
            if k in gates:
                result = check(k)
                decisions.append(result)
                (out / "decisions.json").write_text(json.dumps(decisions))
                print(
                    out.name,
                    k,
                    result["status"],
                    round(time.time() - start),
                    flush=True,
                )
                if result["status"] in ["passed", "overfit_risk", "biased_plateau"]:
                    break
    if gaussian and "generation" not in result:
        z, se = distribution(m, d, seed, edm, 10000)
        result.update(terminal_gen=z.tolist(), mc_se=se.tolist())
    (out / "done.json").write_text(
        json.dumps({**result, "elapsed": time.time() - start})
    )
    return out.name


if __name__ == "__main__":
    from types import SimpleNamespace

    jobs = pd.read_csv(ROOT / "audit.csv")
    jobs = jobs[jobs.arm.isin(sys.argv[2:])] if len(sys.argv) > 2 else jobs
    with ProcessPoolExecutor(
        int(sys.argv[1]), mp_context=mp.get_context("spawn")
    ) as pool:
        list(pool.map(run, [SimpleNamespace(**r) for r in jobs.to_dict("records")]))
