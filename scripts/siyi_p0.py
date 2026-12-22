"""Offline P0 reuse analysis, without training or test-set selection."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/siyi_execution/P0"
OUT.mkdir(parents=True, exist_ok=True)


def read(s):
    return pd.read_csv(ROOT / "results" / s)


def save(d, s):
    d.to_csv(OUT / s, index=False)


def pair(d, keys, condition, base, metrics):
    rows = []
    for key, g in d.groupby(keys):
        b = g[g[condition] == base].set_index("seed")
        for arm, a in g.groupby(condition):
            if arm == base:
                continue
            a = a.set_index("seed")
            common = a.index.intersection(b.index)
            assert a.index.is_unique and b.index.is_unique
            for m in metrics:
                delta = (a.loc[common, m] - b.loc[common, m]).dropna()
                rows.append(
                    dict(zip(keys, key if isinstance(key, tuple) else (key,)))
                    | {
                        "condition": arm,
                        "metric": m,
                        "pairs": len(delta),
                        "median_difference": delta.median(),
                        "lower": int((delta < 0).sum()),
                    }
                )
    return pd.DataFrame(rows)


a = read("ext_A/a2_optimizer_spectrum/a2_curves.csv")
b = read("ext_A/a3_dim_scaling/a3_summary_per_seed.csv")
sw = read("ext_solutions/sw_per_seed.csv")
sm = read("ext_solutions/sm_per_seed.csv")
save(
    pair(
        sw,
        ["dist"],
        "arm",
        "m3_edm",
        ["R_test", "R_test_low", "R_test_mid", "R_test_high"],
    ),
    "sw_paired.csv",
)
save(
    pair(
        sm,
        ["dist", "n", "width"],
        "policy",
        "final_30k",
        ["R_test", "mmd2_multiscale_mean", "copy_rate", "compute_steps"],
    ),
    "sm_paired.csv",
)
save(
    b.groupby(["dist", "model_id", "dim"])
    .final_R_star.agg(["mean", "median", "min", "max", "count"])
    .reset_index(),
    "dimension.csv",
)
hist = []
ends = []
for path in sorted((ROOT / "results/ext_cifar").glob("*/eval_metrics.csv")):
    e = pd.read_csv(path)
    e["source"] = path.parent.name
    ends.append(e)
    h = pd.read_csv(path.parent / "train_history.csv")
    h["source"] = path.parent.name
    for col in ["arm", "arch", "schedule", "n_train", "seed"]:
        h[col] = e.iloc[0][col]
    hist.append(h)
c = pd.concat(ends, ignore_index=True)
h = pd.concat(hist, ignore_index=True)
save(c, "cifar_endpoints.csv")
save(h, "cifar_history.csv")
w = c[c.source.str.startswith("w_")]
save(
    pair(
        w,
        ["arch", "n_train"],
        "schedule",
        "edm",
        ["R_test", "kid", "coverage_k5", "pixel_copy_rate", "inception_copy_rate"],
    ),
    "cifar_weight_paired.csv",
)
save(
    c.groupby(["arch", "n_train", "schedule"])
    .agg(
        runs=("source", "size"),
        pixel_calibration=("pixel_copy_calibration_pass", "sum"),
        inception_calibration=("inception_copy_calibration_pass", "sum"),
        pixel_positive=("pixel_copy_positive", "sum"),
        inception_positive=("inception_copy_positive", "sum"),
    )
    .reset_index(),
    "cifar_calibration.csv",
)
fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
for run, g in a.groupby("run"):
    for _, seed in g.groupby("seed"):
        axes[0, 0].plot(seed.step, seed.R_star, alpha=0.12)
    axes[0, 0].plot(g.groupby("step").R_star.median(), label=run)
axes[0, 0].set(
    yscale="log",
    title="A2 optimizer trajectories",
    xlabel="Update",
    ylabel="Posterior excess risk",
)
axes[0, 0].legend(fontsize=6)
for key, g in b.groupby(["dist", "model_id"]):
    axes[0, 1].plot(
        g.groupby("dim").final_R_star.median(), marker="o", label="/".join(key)
    )
axes[0, 1].set(
    yscale="log",
    title="A3 dimension endpoints",
    xlabel="Dimension",
    ylabel="Final excess risk",
)
axes[0, 1].legend(fontsize=7)
for key, g in sw.groupby(["dist", "arm"]):
    axes[0, 2].plot(
        range(1, 11),
        g[[f"R_test_bin{i}" for i in range(10)]].median(),
        label="/".join(key),
    )
axes[0, 2].set(
    yscale="log", title="SW noise profiles", xlabel="Noise bin", ylabel="Test risk"
)
axes[0, 2].legend(fontsize=5)
for policy, g in sm.groupby("policy"):
    axes[1, 0].scatter(g.R_test, g.copy_rate, label=policy, alpha=0.65, s=12)
axes[1, 0].set(
    xscale="log",
    title="SM checkpoint trade-offs",
    xlabel="Test risk",
    ylabel="Copy rate",
)
axes[1, 0].legend(fontsize=7)
for ax, arch in zip(axes[1, 1:], sorted(w.arch.unique())):
    for sched, g in h[h.source.str.startswith("w_") & (h.arch == arch)].groupby(
        "schedule"
    ):
        for _, s in g.groupby("seed"):
            ax.plot(s.step, s.val_R, alpha=0.15)
        ax.plot(g.groupby("step").val_R.median(), label=sched)
    ax.set(
        yscale="log", title=f"CIFAR {arch}", xlabel="Update", ylabel="Validation risk"
    )
    ax.legend()
for ax in axes.ravel():
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "curves.png", dpi=150)
print("P0 complete", len(c), "CIFAR endpoint rows", len(h), "history rows")
print(
    pd.read_csv(OUT / "sw_paired.csv").query("metric=='R_test'").to_string(index=False)
)
print(pd.read_csv(OUT / "cifar_weight_paired.csv").to_string(index=False))
print(
    pd.read_csv(OUT / "sm_paired.csv")
    .groupby(["condition", "metric"])
    .median(numeric_only=True)
    .to_string()
)
