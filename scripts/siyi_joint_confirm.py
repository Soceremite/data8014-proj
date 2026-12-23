"""Independent probe follow-up and matched single denoising measurements."""

import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from scripts.siyi_45_rep import classify, extract
from scripts.siyi_joint_train import ARMS, ROOT, SEEDS, gen, setup
from src.probes.exp4_memorization import nearest_two, ratios


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    path = ROOT / f"{arm}_{seed}"
    end = (
        json.loads((path / "done.json").read_text())["step"]
        if (path / "done.json").exists()
        else -1
    )
    file = path / "confirm.csv"
    rows = pd.read_csv(file).to_dict("records") if file.exists() else []
    steps = {0, 500, 1000, 2000, 3000, 5000, 10000, 20000, 30000, end}
    if (path / "probe.csv").exists():
        v = pd.read_csv(path / "probe.csv").query("bin==6 and 500<=step<=30000")
        if len(v):
            steps.update(v.loc[v.groupby("layer").acc.idxmax()].step)
    steps = sorted(
        steps.intersection(int(p.stem) for p in path.glob("*.pt"))
        - {r["step"] for r in rows}
    )
    if not steps:
        return
    data, d, m = setup(arm, seed)
    m.eval()
    labels = torch.arange(8).repeat(1024)
    z = torch.randn(8192, 64, dtype=torch.double, generator=gen(seed + 1040000))
    x = torch.empty_like(z)
    for i in range(8):
        x[i::8] = d.means[i] + (z[i::8] * d.D_comp[i].sqrt()) @ d.Q_comp[i].T
    e = torch.randn(x.shape, generator=gen(seed + 1050000))
    alt = d.sample(len(data["train"]), generator=gen(seed + 1060000)).float()
    for k in steps:
        m.load_state_dict(torch.load(path / f"{k}.pt", weights_only=True))
        for j in range(1, 11):
            s = torch.full((8192,), 0.01 * 8000 ** ((j - 0.5) / 10))
            y = x.float() + s[:, None] * e
            with torch.no_grad():
                pred = m.forward_F(y[4096:], s[4096:])
                a, _ = nearest_two(pred, data["train"], "cpu")
                b, _ = nearest_two(pred, alt, "cpu")
                value = {
                    "arm": arm,
                    "seed": seed,
                    "step": k,
                    "bin": j,
                    "strong": float((ratios(a) < 1 / 3).float().mean()),
                    "control": float((ratios(b) < 1 / 3).float().mean()),
                    "mse": float((pred - x[4096:]).square().mean()),
                }
            if j == 6:
                h = extract(m, y, s)
                for name, v in [
                    ("raw", y),
                    ("block2", h["block2"]),
                    ("last", h["last"]),
                ]:
                    value[name], value[name + "_ce"] = classify(
                        v[:4096], labels[:4096], v[4096:], labels[4096:]
                    )
            rows.append(value)
        pd.DataFrame(rows).sort_values(["step", "bin"]).to_csv(
            file.with_suffix(".tmp"), index=False
        )
        file.with_suffix(".tmp").replace(file)
    print(arm, seed, len(steps), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, [(a, s) for s in SEEDS for a in ARMS]))
