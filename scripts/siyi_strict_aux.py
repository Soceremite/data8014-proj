"""Inference-only diagnostics of independently trained strict runs."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from scripts.siyi_execute import ROOT, gen
from scripts.siyi_rep_probe import measure, report
from scripts.siyi_scale import setup

SCALE = ROOT.parent / "siyi_strict"
PLAN = ROOT.parent / "siyi_scale/plan.csv"


def load_eval(model, ck, k):
    state = torch.load(ck / f"{k}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()


def checkpoints(row):
    new = SCALE / "runs" / row.run_id / "ckpts"
    return {int(p.stem): p.parent for p in new.glob("*.pt")}


def common(rows):
    paths = {r.run_id: checkpoints(r) for r in rows}
    times = sorted(set.intersection(*(set(p) for p in paths.values())))
    if not times:
        raise ValueError("No common saved checkpoints")
    return paths, times


def clone(rows, out, independent=False):
    rows = [r for r in rows if r.arm in ("AN", "A0")]
    paths, times = common(rows)
    if independent:
        times = sorted({0, times[-1]})
    records, moments = [], []
    for seed in sorted({r.seed for r in rows}):
        pair = {r.arm: r for r in rows if r.seed == seed}
        data, d, model = setup(pair["AN"])
        gd, g, _ = setup(pair["A0"])
        assert torch.equal(d.Sigma, g.Sigma)
        if independent:
            data["val_target"] = d.sample(2000, generator=gen(seed + 1700000))
            gd["val_target"] = g.sample(2000, generator=gen(seed + 1700000))
        for name, split, dist in [("AN", data, d), ("A0", gd, g)]:
            for part in ["train", "val_target"]:
                z = split[part].double() @ dist.U
                variance = z.var(0, unbiased=False)
                kurt = ((z - z.mean(0)) ** 4).mean(0) / variance.square() - 3
                for i in range(64):
                    moments.append(
                        [
                            seed,
                            name,
                            part,
                            i + 1,
                            variance[i].item(),
                            kurt[i].item(),
                            dist.eigvals[i].item(),
                        ]
                    )
        for arm, row in pair.items():
            for k in sorted(set(times) | {max(paths[row.run_id])}):
                load_eval(model, paths[row.run_id][k], k)
                with torch.no_grad():
                    for b in range(10):
                        x = data["val_target"]
                        s = torch.full((len(x),), 0.01 * 8000 ** ((b + 0.5) / 10))
                        e = torch.randn(x.shape, generator=gen(seed + 50000 + b))
                        y = x + s[:, None] * e
                        oracle = d.posterior_mean(y, s)
                        linear = g.posterior_mean(y, s)
                        pred = model.forward_F(y, s)
                        ceiling = (linear - oracle).square().mean()
                        gain = ceiling - (pred - oracle).square().mean()
                        xg = gd["val_target"]
                        yp = xg + s[:, None] * e
                        gp = model.forward_F(yp, s)
                        gap = (
                            (gp - xg).square().mean() - (pred - x).square().mean()
                        ) / s[0].square()
                        records.append(
                            [
                                arm,
                                seed,
                                k,
                                b + 1,
                                float(ceiling),
                                float(gain),
                                float(gap),
                                float((gp - g.posterior_mean(yp, s)).square().mean()),
                            ]
                        )
    z = pd.DataFrame(
        records,
        columns=[
            "arm",
            "seed",
            "step",
            "bin",
            "ceiling",
            "gain",
            "eps_gap",
            "gauss_excess",
        ],
    )
    initial = z.query("step==0")[["arm", "seed", "bin", "eps_gap"]].rename(
        columns={"eps_gap": "initial_gap"}
    )
    z = z.merge(initial, on=["arm", "seed", "bin"], validate="many_to_one")
    z["last_common_step"] = times[-1]
    z["is_common_step"] = z.step.isin(times)
    z["gap_change"] = z.eps_gap - z.initial_gap
    z.to_csv(out / "clone.csv", index=False)
    pd.DataFrame(
        moments,
        columns=[
            "seed",
            "distribution",
            "split",
            "direction",
            "variance",
            "excess_kurtosis",
            "population_variance",
        ],
    ).to_csv(out / "moments.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, key in zip(axes[0], ["gain", "gap_change"]):
        for (arm, seed), g in z.groupby(["arm", "seed"]):
            line = g.groupby("step")[key].mean()
            ax.plot(line.index, line.values, label=f"{arm} {seed}", alpha=0.7)
        ax.set(xlabel="Training update", ylabel=key, xscale="symlog")
        ax.axhline(0, color="gray", ls=":")
        ax.legend(fontsize=7)
    for ax, key in zip(axes[1], ["gain", "eps_gap"]):
        for arm in ["AN", "A0"]:
            for k in sorted({1000, times[-1]}.intersection(times)):
                line = z.query("arm==@arm and step==@k").groupby("bin")[key].median()
                ax.plot(line.index, line.values, label=f"{arm} {k}")
        ax.set(xlabel="Noise bin", ylabel=key)
        ax.axhline(0, color="gray", ls=":")
        ax.legend(fontsize=7)
    fig.savefig(out / "clone.png", dpi=160)
    plt.close(fig)
    return times


def gmm(rows, out):
    rows = [r for r in rows if r.arm in ("G0", "G1")]
    paths, times = common(rows)
    for row in rows:
        dest = out / row.run_id
        dest.mkdir(exist_ok=True)
        _, d, m = setup(row)
        for k in times:
            if (dest / f"rep_{k}.csv").exists() and (
                dest / f"rep_features_{k}.npz"
            ).exists():
                continue
            load_eval(m, paths[row.run_id][k], k)
            measure(m, d, int(row.seed), k, dest)
    report(out)
    # Fresh held-out samples for last common and each arm's terminal checkpoint.
    fresh = out / "independent"
    fresh.mkdir(exist_ok=True)
    for row in rows:
        _, d, m = setup(row)
        dest = fresh / row.run_id
        dest.mkdir(exist_ok=True)
        for k in sorted({0, times[-1], max(paths[row.run_id])}):
            if (dest / f"rep_{k}.csv").exists():
                continue
            load_eval(m, paths[row.run_id][k], k)
            measure(m, d, int(row.seed) + 700000, k, dest)
    report(fresh)
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["P2", "P3", "all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = SCALE / "aux"
    out.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(PLAN)
    plan = plan[plan.seed <= 403].copy()
    plan["phase"] = plan.arm.map({"AN": "P2", "G0": "P3", "G1": "P3"}).fillna("P1")
    plan["between_frac"] = plan.arm.map({"G0": 0.5, "G1": 0.2})
    plan["run_id"] = plan.arm + "_" + plan.seed.astype(str)
    rows = list(plan.itertuples())
    manifest = []
    for r in rows:
        if r.arm not in ("AN", "A0", "G0", "G1"):
            continue
        for k in checkpoints(r):
            manifest.append(
                {"run": r.run_id, "step": k, "terminal": k == max(checkpoints(r))}
            )
    pd.DataFrame(manifest).to_csv(out / "checkpoint_manifest.csv", index=False)
    if args.phase in ("P2", "all"):
        print("P2 checkpoints", clone(rows, out), flush=True)
        independent = out / "independent"
        independent.mkdir(exist_ok=True)
        print("P2 independent", clone(rows, independent, independent=True), flush=True)
    if args.phase in ("P3", "all"):
        print("P3 checkpoints", gmm(rows, out), flush=True)


if __name__ == "__main__":
    main()
