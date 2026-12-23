"""Check exploratory bin-6 improvement using fresh balanced draws and a larger probe."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.siyi_45_rep import OLD, ROOT, classify, extract, gen, setup


def run(seed):
    torch.set_num_threads(1)
    _, d, m = setup("G1", seed)
    labels = torch.arange(8).repeat(1024)
    z = torch.randn(8192, 64, dtype=torch.double, generator=gen(940000 + seed))
    x = torch.empty_like(z)
    for i in range(8):
        x[i::8] = d.means[i] + (z[i::8] * d.D_comp[i].sqrt()) @ d.Q_comp[i].T
    e = torch.randn(x.shape, generator=gen(seed + 950000))
    out = []
    for k in [0, 1000, 4000, 10000]:
        m.load_state_dict(
            torch.load(OLD / f"G1_{seed}/ckpts/{k}.pt", weights_only=True)["model"]
        )
        for j in [2, 5, 6, 7, 8]:
            s = torch.full((8192,), 0.01 * 8000 ** ((j - 0.5) / 10))
            y = x.float() + s[:, None] * e
            h = extract(m.eval(), y, s)
            for layer, v in [
                ("input", y),
                ("block2", h["block2"]),
                ("last", h["last"]),
            ]:
                a, ce = classify(v[:4096], labels[:4096], v[4096:], labels[4096:])
                out.append([seed, k, j, layer, a, ce])
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        df = pd.DataFrame(
            [r for g in pool.map(run, [401, 402, 403]) for r in g],
            columns=["seed", "step", "bin", "layer", "acc", "ce"],
        )
    df.to_csv(ROOT / "confirm.csv", index=False)
    print(df.query("step==10000").groupby(["bin", "layer"]).acc.mean().unstack())
