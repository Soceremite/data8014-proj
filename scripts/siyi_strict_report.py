"""Replay decisions from CSV traces and isolate all non-confirmatory runs."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.siyi_strict import LIMIT, METRICS, OLD, ROOT, TARGET, assess

GEN = [f"g{i}" for i in range(1, 5)]
BOUND = np.log(1.1)


def replay_gate(frame, decision, row):
    t = frame[frame.step <= decision["step"]]
    a = assess(t.step.to_numpy(), t[METRICS + ["train_mse"]].to_numpy(), row.n == 0)
    numeric = [k for k in a if k.startswith(("end_", "trend_", "drift_"))]
    np.testing.assert_allclose(
        [a[k] for k in numeric], [decision[k] for k in numeric], atol=1e-10
    )
    assert a["stable"] == decision["stable"]
    status = a["status"]
    good = a["accuracy"] and (np.array(decision["holdout"]) < TARGET).all()
    drift = last = np.nan
    if status == "stable" and row.arm not in ("G0", "G1", "AN"):
        gen = np.array(decision["generation"])
        w = gen.reshape(3, 2, 4).mean(1)
        drift = np.ptp(w, axis=0).max()
        last = max(gen[-1].max(), w[-1].max())
        good = good and last < BOUND
        if drift >= 0.05:
            status = "undertraining" if (w[0] - w[-1] >= 0.05).any() else "unstable"
    if status == "stable":
        status = "passed" if good else "biased_plateau"
    assert status == decision["status"] and good == decision["accuracy"]
    return dict(
        arm=row.arm,
        seed=row.seed,
        step=decision["step"],
        **a,
        gate=status,
        gen_drift=drift,
        gen_error=last,
        holdout_max_ratio=max(np.array(decision["holdout"]) / TARGET),
    )


def independent_figures(frame):
    groups = list(frame.groupby("arm"))
    for start in range(0, len(groups), 5):
        sub = groups[start : start + 5]
        fig, axes = plt.subplots(
            len(sub),
            3,
            figsize=(13, 2.6 * len(sub)),
            layout="constrained",
            squeeze=False,
        )
        for (arm, tab), row in zip(sub, axes):
            for seed, d in tab.groupby("seed"):
                for ax, col in zip(row, ["risk", "b4", "g4"]):
                    if col in d and d[col].notna().any():
                        ax.plot(d.step / 1000, d[col], ".-", lw=1, label=str(seed))
            for ax, col, bound in zip(
                row,
                ["Risk", "Normalized tail", "Heun tail |log variance ratio|"],
                [0.01, 0.05, BOUND],
            ):
                if not ax.lines:
                    ax.set_axis_off()
                    continue
                ax.axhline(bound, color=".3", ls="--", lw=0.8)
                ax.set(
                    title=f"{arm} / {col}", yscale="log", xlabel="Thousands of updates"
                )
                ax.grid(alpha=0.2)
            row[0].legend(fontsize=7, ncol=3)
        fig.savefig(ROOT / f"plots/independent_{start // 5 + 1:02d}.png", dpi=130)
        plt.close(fig)


def report(partial=False):
    traces, probes, records, gates = [], [], [], []
    jobs = pd.read_csv(ROOT / "audit.csv")
    assert len(jobs) == 78 and not jobs.duplicated(["arm", "seed"]).any()
    for row in jobs.itertuples():
        folder = ROOT / "runs" / f"{row.arm}_{row.seed}"
        if partial and not (folder / "independent.csv").exists():
            continue
        t = pd.read_csv(folder / "curves.csv", float_precision="round_trip")
        d = json.loads((folder / "done.json").read_text())
        k = d["step"]
        assert k >= 2 * row.previous and k == t.step.iloc[-1]
        assert t.step.tolist() == list(range(0, 1000, 10)) + list(
            range(1000, k + 1, 100)
        )
        assert np.isfinite(t).all().all()
        old = pd.read_csv(OLD / folder.name / "curves.csv")
        both = t.merge(old, on="step")
        delta = (both.risk_x - both.risk_y).abs().max()
        assert both.step.max() == row.previous
        history = json.loads((folder / "decisions.json").read_text())
        for h in history:
            gates.append(replay_gate(t, h, row))
        assert history[-1]["step"] == k and d["status"] == history[-1]["status"]
        independent = pd.read_csv(folder / "independent.csv")
        z = independent.iloc[-1]
        assert z.step == k and z.seed == row.seed and z.arm == row.arm
        probes.append(independent)
        traces.append(t.assign(arm=row.arm, seed=row.seed))
        gen = z[GEN].max() if "g1" in z else np.nan
        ok = (z[METRICS].to_numpy(float) < TARGET).all() and (
            "g1" not in z or gen < BOUND
        )
        status = d["status"]
        if status == "passed" and not ok:
            status = "failed_replication"
        ratios = [
            max(d["drift_" + name], abs(d["trend_" + name])) / lim
            for name, lim in zip(METRICS, LIMIT)
        ]
        records.append(
            dict(
                arm=row.arm,
                seed=row.seed,
                source=row.source,
                previous=row.previous,
                step=k,
                status=status,
                reliable=status == "passed",
                scope="denoising" if np.isnan(gen) else "denoising+variance",
                max_prefix_difference=delta,
                worst_metric=METRICS[np.argmax(ratios)],
                max_drift_ratio=max(ratios),
                independent_risk=z.risk,
                independent_max_band=max(z[METRICS[1:]]),
                independent_gen_max=gen,
                **{
                    key: d[key]
                    for key in d
                    if key.startswith(("end_", "trend_", "drift_"))
                },
            )
        )
    if not records:
        return
    results = pd.DataFrame(records)
    print(
        results.groupby(["arm", "status"]).size().unstack(fill_value=0),
        results.step.sum(),
    )
    if partial:
        return
    results.to_csv(ROOT / "results.csv", index=False)
    results[results.reliable].to_csv(ROOT / "reliable_only.csv", index=False)
    pd.DataFrame(gates).to_csv(ROOT / "gates.csv", index=False)
    pd.concat(traces).to_csv(ROOT / "after.csv", index=False)
    hold = pd.concat(probes)
    hold.to_csv(ROOT / "independent.csv", index=False)
    independent_figures(hold)
    results.groupby(["arm", "source"]).agg(
        n=("seed", "size"),
        passed=("reliable", "sum"),
        confirmed=("reliable", "all"),
        minimum=("step", "min"),
        maximum=("step", "max"),
    ).to_csv(ROOT / "groups.csv")
    pairs = []
    for left, right in [
        ("I", "IE"),
        ("M", "ME"),
        ("A0", "A0E"),
        ("S", "SE"),
        ("AH", "AL"),
        ("A0", "AH"),
        ("A0", "AL"),
        ("IE", "IE20"),
        ("G0", "G1"),
    ] + [
        ("A0", r)
        for r in ["I", "M", "S", "Wide", "Large", "N1", "N20", "Online", "NoNorm", "AN"]
    ]:
        both = results[results.arm == left].merge(
            results[results.arm == right], on="seed"
        )
        for long, group in both.groupby(both.seed >= 407):
            paired = group.reliable_x & group.reliable_y
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "seeds": ",".join(map(str, group.seed)),
                    "n": len(group),
                    "passed": sum(paired),
                    "eligible": paired.all(),
                }
            )
    pd.DataFrame(pairs).to_csv(ROOT / "pairs.csv", index=False)


if __name__ == "__main__":
    report("--partial" in sys.argv)
