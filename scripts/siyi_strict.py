"""Run-specific strict diagnostics. No prior weights are required."""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "results"
ROOT = BASE / "siyi_strict"
OLD = BASE / "siyi_scale"
BANDS = [slice(0, 4), slice(4, 16), slice(16, 32), slice(32, 64)]
METRICS = ["risk", "b1", "b2", "b3", "b4"]
LIMIT = np.array([0.03, 0.05, 0.05, 0.05, 0.05])
TARGET = np.array([0.01, 0.05, 0.05, 0.05, 0.05])


def assess(t, values, online=False):
    end = t[-1]
    use = t > 0.7 * end
    u = t[use] / end
    v = values[use, :5]
    assert np.isfinite(v).all() and (v > 0).all()
    parts = [values[(t > i * end / 10) & (t <= (i + 1) * end / 10)] for i in (7, 8, 9)]
    assert min(map(len, parts)) >= 5
    w = np.array([p.mean(0) for p in parts])
    drift = np.max(
        [abs(w[j, :5] / w[i, :5] - 1) for i, j in ((0, 1), (1, 2), (0, 2))], axis=0
    )
    trend = np.expm1(np.polyfit(np.log(u), np.log(v), 1)[0] * np.log(1 / 0.7))
    past = np.array(
        [
            values[
                (t > i * end / 10) & (t <= (i + 1) * end / 10) & (t % 100 == 0)
            ].mean(0)
            for i in range(8)
        ]
    )
    best = past[past[:, 0].argmin()]
    over = not online and bool(
        (w[1:, 0] > best[0] * 1.1).all() and (w[1:, 5] < best[5]).all()
    )
    stable = bool((drift < LIMIT).all() and (abs(trend) < LIMIT).all())
    status = (
        "overfit_risk"
        if over
        else (
            "stable"
            if stable
            else ("undertraining" if (trend < -LIMIT).any() else "unstable")
        )
    )
    return dict(
        status=status,
        stable=stable,
        accuracy=bool((w[-1, :5] < TARGET).all()),
        **{
            f"{key}_{m}": float(a)
            for key, arr in [("drift", drift), ("trend", trend), ("end", w[-1, :5])]
            for m, a in zip(METRICS, arr)
        },
    )


def audit():
    data = []
    records = []
    for name in ["plan", "long", "isocheck"]:
        for r in pd.read_csv(OLD / f"{name}.csv").to_dict("records"):
            path = OLD / f"{r['arm']}_{r['seed']}"
            frame = pd.read_csv(path / "curves.csv")
            f = np.load(path / "detail.npz")
            z = f["risk"].mean(1) / f["lam"]
            for i, b in enumerate(BANDS):
                frame[f"b{i + 1}"] = z[:, b].mean(1)
            data.append(frame.assign(arm=r["arm"], seed=r["seed"]))
            d = assess(
                frame.step.to_numpy(),
                frame[METRICS + ["train_mse"]].to_numpy(),
                r["n"] == 0,
            )
            end = int(frame.step.max())
            g = path / "variances.npz"
            if g.exists():
                x = np.load(g)
                times = x["step"]
                err = abs(np.log(x["variance"] / x["lam"]))
                groups = np.stack([err[:, b].mean(1) for b in BANDS], axis=1)
                chunks = [
                    groups[(times > i * end / 10) & (times <= (i + 1) * end / 10)]
                    for i in (7, 8, 9)
                ]
                d["gen_min_points"] = min(map(len, chunks))
                d["gen_end_max"] = groups[-1].max()
            records.append(
                {**r, "source": name, "previous": end, **d, "reliable": False}
            )
    df = pd.DataFrame(records)
    assert len(df) == 78
    df.to_csv(ROOT / "audit.csv", index=False)
    pd.concat(data).to_csv(ROOT / "before.csv", index=False)
    print(df.groupby(["status", "accuracy"]).size())


if __name__ == "__main__":
    audit()
