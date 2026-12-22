"""Independent initial noise and sample size control at 10k."""

from concurrent.futures import ProcessPoolExecutor
from time import sleep
from types import SimpleNamespace

import pandas as pd
import torch

from scripts.siyi_recovery import ARMS, ROOT, decode, gen, setup
from scripts.siyi_scale import ROOT as OLD
from scripts.siyi_scale import pred
from scripts.siyi_scale import setup as old_setup
from src.engine.sampler import heun_ode_sample


@torch.no_grad()
def run(job):
    torch.set_num_threads(1)
    arm, seed, row = job
    tag = f"{arm}_{seed}"
    dest = ROOT / "controls" / f"{tag}.csv"
    if dest.exists():
        return
    if row is None:
        _data, d, m, dim, scale, noise = setup(arm, seed)
        folder = ROOT / "fresh" / tag

        def net(y, s):
            return decode(arm, y, s, m.forward_F(y, s))
    else:
        _data, d, m = old_setup(row)
        dim, scale, noise = 64, 1, 1
        net = pred(m, row.target == "edm")
        folder = OLD / tag
    m.load_state_dict(
        torch.load(folder / "ckpts/10000.pt", weights_only=True, mmap=True)["model"]
    )
    m.eval()

    def oracle(y, s):
        return scale * d.posterior_mean(y / scale, s / scale)

    records = []
    for fn, lab in [(net, "model"), (oracle, "oracle")]:
        for steps in (
            [30, 60]
            if arm in ("A0", "A0E", "V", "Eps", "Linear", "Cosine", "S", "SE")
            else [30]
        ):
            z = (
                heun_ode_sample(
                    fn,
                    8192,
                    dim,
                    0.01 * noise,
                    80 * noise,
                    num_steps=steps,
                    generator=gen(seed + 5340000),
                )
                / scale
            )
            err = ((z @ d.U.float()).var(0) / d.eigvals).log().abs().mean().item()
            z = z.double() - z.double().mean(0)
            cov = (
                torch.linalg.matrix_norm(z.T @ z / (len(z) - 1) - d.Sigma)
                / torch.linalg.matrix_norm(d.Sigma)
            ).item()
            records.append([arm, seed, steps, lab, err, cov])
    pd.DataFrame(
        records, columns=["arm", "seed", "heun", "type", "spec", "cov"]
    ).to_csv(dest, index=False)
    print(tag, flush=True)


if __name__ == "__main__":
    (ROOT / "controls").mkdir(exist_ok=True)
    jobs = [(a, s, None) for a in ARMS for s in (401, 402, 403)]
    for r in pd.read_csv(OLD.parent / "siyi_strict/audit.csv").to_dict("records"):
        if r["seed"] <= 403:
            jobs.append((r["arm"], r["seed"], SimpleNamespace(**r)))
    with ProcessPoolExecutor(2) as pool:
        tasks = []
        while jobs:
            for j in jobs.copy():
                a, s, r = j
                if r or (ROOT / "fresh" / f"{a}_{s}" / "validation.csv").exists():
                    tasks.append(pool.submit(run, j))
                    jobs.remove(j)
            for f in tasks:
                if f.done():
                    f.result()
            if jobs:
                sleep(10)
        for f in tasks:
            f.result()
