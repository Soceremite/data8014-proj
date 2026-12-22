"""Loss-only certification. Native objectives, fixed validation and fresh restarts."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from scripts.siyi_scale import gen, pred, setup
from scripts.siyi_strict import OLD, ROOT

DEST = ROOT.parent / "siyi_loss"
LIMIT = 0.01


def loss_stats(t, y):
    t = np.asarray(t)
    y = np.asarray(y)
    assert np.isfinite(y).all() and (y > 0).all()
    f = t / t[-1]
    means = np.array([y[(f > i / 10) & (f <= (i + 1) / 10)].mean() for i in (7, 8, 9)])
    assert np.isfinite(means).all()
    drift = max(abs(means[j] / means[i] - 1) for i, j in [(0, 1), (1, 2), (0, 2)])
    tail = f > 0.7
    trend = np.expm1(
        np.polyfit(np.log(f[tail]), np.log(y[tail]), 1)[0] * np.log(1 / 0.7)
    )
    return {
        "w1": means[0],
        "w2": means[1],
        "w3": means[2],
        "drift": drift,
        "trend": trend,
    }


def check(train, val, online=False):
    a = loss_stats(train.step, train.loss)
    b = loss_stats(val.step, val.loss)
    score = max(a["drift"], b["drift"], abs(a["trend"]), abs(b["trend"]))
    status = "converged" if score < LIMIT else "unstable"
    if score >= LIMIT and min(a["trend"], b["trend"]) < -LIMIT:
        status = "declining"
    if (
        not online
        and b["trend"] >= LIMIT
        and b["w3"] > b["w2"] > b["w1"]
        and a["w3"] < a["w2"] < a["w1"]
    ):
        status = "overfit_risk"
    return {
        **{"train_" + k: v for k, v in a.items()},
        **{"val_" + k: v for k, v in b.items()},
        "score": score,
        "status": status,
    }


def validation(data, seed, edm):
    x = data["val_cal"][:1024]
    assert len(x) == 1024
    eps = torch.randn(x.shape, generator=gen(seed + 3800000))
    s = (0.01 * 8000 ** ((torch.arange(10) + 0.5) / 10)).repeat_interleave(len(x))
    x = x.repeat(10, 1)
    y = x + s[:, None] * eps.repeat(10, 1)
    w = 1 + s.reciprocal().square() if edm else 1.0

    @torch.no_grad()
    def evaluate(model):
        return (((pred(model, edm)(y, s) - x).square().mean(1)) * w).mean().item()

    return evaluate


def aggregate(losses):
    return pd.DataFrame(
        {
            "step": np.arange(100, len(losses) + 1, 100),
            "loss": np.array(losses).reshape(-1, 100).mean(1),
        }
    )


def save(row, folder, train, val):
    v = pd.DataFrame(val, columns=["step", "loss"])
    train.to_csv(folder / "train.csv", index=False)
    v.to_csv(folder / "validation.csv", index=False)
    result = {
        "arm": row.arm,
        "seed": row.seed,
        "target": row.target,
        "previous": row.previous,
        "step": int(train.step.iloc[-1]),
        **check(train, v, not row.n),
    }
    (folder / "summary.json").write_text(json.dumps(result))
    print(folder.name, result["status"], round(result["score"] * 100, 3), flush=True)
    return result


def historical(row):
    torch.set_num_threads(1)
    name = f"{row.arm}_{row.seed}"
    folder = DEST / "original" / name
    folder.mkdir(parents=True, exist_ok=True)
    old = OLD / name
    train = aggregate(np.load(old / "detail.npz")["loss"])
    data, _, m = setup(row)
    m.eval()
    evaluate = validation(data, row.seed, row.target == "edm")
    val = []
    for k in range(0, row.previous + 1, 1000):
        obj = torch.load(
            old / f"ckpts/{k}.pt", weights_only=True, map_location="cpu", mmap=True
        )
        assert obj["cursor"] == k * 64 and obj["seed"] == row.seed
        m.load_state_dict(obj["model"])
        val.append((k, evaluate(m)))
    assert train.step.iloc[-1] == row.previous
    return save(row, folder, train, val)


if __name__ == "__main__":
    from types import SimpleNamespace

    rows = [
        SimpleNamespace(**r) for r in pd.read_csv(ROOT / "audit.csv").to_dict("records")
    ]
    with ProcessPoolExecutor(8) as pool:
        table = pd.DataFrame(pool.map(historical, rows))
    table.to_csv(DEST / "original.csv", index=False)
