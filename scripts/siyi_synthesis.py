"""Part VI: align frozen trajectories and test held-out phase predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results")
OUT = R / "siyi_synthesis"
OUT.mkdir(exist_ok=True)


def read(name):
    return pd.read_csv(R / ("siyi_" + name + ".csv"))


COL = ["#1667bb", "#ce5221", "#178675", "#8145a0", "#566879"]


def finish(f, name, title):
    for ax in f.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.13)
        ax.tick_params(labelsize=8)
    f.suptitle(title, fontsize=14)
    f.tight_layout()
    f.savefig(OUT / (name + ".png"), dpi=180)
    plt.close(f)


def lines(ax, d, arms, labels, x, y, scale=1):
    for i, (a, label) in enumerate(zip(arms, labels, strict=True)):
        g = d[d.arm == a].groupby(x)[y].agg(["min", "max", "median"])
        ax.plot(g.index / scale, g["median"], ".-", c=COL[i], lw=1.9, ms=4, label=label)
        ax.fill_between(g.index / scale, g["min"], g["max"], color=COL[i], alpha=0.1)


def bridge():
    ids = ["arm", "seed", "step"]
    r = read("recovery/curves").query("seed<=403 and step<=10000")
    g = read("recovery/by_seed").query("eligible and seed<=403")
    d = read("features/directions")
    a = ["A0", "Cosine", "Linear", "High", "HighIS", "Low", "LowIS", "AH", "AL"]
    d = d[d.arm.isin(a)].merge(g[["arm", "seed"]], validate="many_to_one")
    assert len(d) == 9 * 3 * 10 * 10
    u = (
        d.groupby(ids, as_index=False)[["head", "tail"]]
        .mean()
        .merge(r, on=ids, validate="one_to_one")
    )
    x = (
        read("cross/outcomes")
        .pivot(index=ids, columns="zone", values="risk")
        .reset_index()
    )
    v = u.merge(x, on=ids, validate="one_to_one")
    assert len(v) == 54
    v.to_csv(OUT / "aligned.csv", index=False)
    print(
        v.query('step==10000 or (arm in ["AH","AL"] and step in [400,800])')
        .groupby(["arm", "step"])[["Low", "High", "head", "tail", "mse", "spec"]]
        .median()
        .round(5)
        .to_string()
    )
    n = d.query("step==10000").pivot(
        index=["seed", "bin"], columns="arm", values="tail"
    )
    records = []
    for a in ["Linear", "Cosine", "High", "HighIS", "Low", "LowIS"]:
        delta = (n[a] - n.A0).unstack()
        for seed, t in delta.iterrows():
            records.append(
                [
                    a,
                    seed,
                    t.mean(),
                    t.loc[1:3].sum() / 10,
                    t.loc[1:3].sum() / t.sum(),
                    t.loc[1:5].sum() / t.sum(),
                ]
            )
    out = pd.DataFrame(
        records,
        columns=[
            "arm",
            "seed",
            "delta",
            "low_component",
            "low_share",
            "lower_half_share",
        ],
    )
    out.to_csv(OUT / "attribution.csv", index=False)
    print(out.groupby("arm").median().round(5))
    f, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(
        axs,
        ["Low", "tail", "spec"],
        [
            "Low-noise posterior error",
            "Weak-direction relative error",
            "Generated log-variance error",
        ],
        strict=True,
    ):
        w = v if key == "Low" else u[u.step >= 100]
        lines(
            ax, w, ["AH", "AL", "A0"], ["High first", "Low first", "Mixed"], "step", key
        )
        ax.set_title(title, fontsize=11)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([400, 800, 2000, 10000], ["400", "800", "2k", "10k"])
        ax.axvspan(400, 800, color="#c4c4c4", alpha=0.2)
        ax.set_xlabel("Training updates")
    axs[2].legend(frameon=False, fontsize=8)
    finish(
        f,
        "order",
        "Same examples, different order    /    Preference reverses at 400, streams match from 800",
    )
    f, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(
        axs,
        ["head", "tail", "spec"],
        ["Strong directions", "Weak directions", "Generated log-variance error"],
        strict=True,
    ):
        lines(
            ax,
            u[u.step >= 100],
            ["A0", "Cosine", "Linear"],
            ["Log-uniform", "Cosine", "Linear"],
            "step",
            key,
        )
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training updates")
        ax.set_xticks([100, 400, 1000, 4000, 10000], ["100", "400", "1k", "4k", "10k"])
    axs[0].set_ylabel("Relative posterior error")
    axs[2].legend(frameon=False, fontsize=8)
    finish(
        f,
        "schedule",
        "Changing the noise distribution    /    Direct x₀, same spectrum and network",
    )


def phase():
    arms = ["W128", "W256", "W384", "Mid", "MidIS"]
    m = read("joint/paired").query("arm in @arms and 1000<=step<=30000").copy()
    assert read("joint/audit").status.eq("converged").all()
    assert read("joint/geometry").status.eq("converged").all()
    m["scaled"] = m.stepW
    grid = [
        1000,
        2000,
        3000,
        4000,
        5000,
        6000,
        8000,
        10000,
        12000,
        15000,
        20000,
        25000,
        30000,
    ]
    cols = ["step", "scaled", "val", "gap"]
    ext = []
    for a in ["Gauss", "Pair"]:
        for s in [501, 502, 503]:
            e = read(f"joint/{a}_{s}/mem30")
            for key in ["val", "gap"]:
                e[key] = e[[key + str(i) for i in range(1, 11)]].mean(axis=1)
            ext.append(e.assign(pct=100 * e.strong, scaled=e.step))
    all_models = pd.concat([m, *ext]).query("1000<=step<=30000").copy()
    all_models["relative"] = all_models.gap / all_models.groupby(
        ["arm", "seed"]
    ).gap.transform("max")
    all_models.to_csv(OUT / "gap_curves.csv", index=False)
    m = all_models[all_models.arm.isin(arms)]
    test = all_models.query("step in @grid")
    cols.append("relative")
    rec = []
    for (a, s), z in test.groupby(["arm", "seed"]):
        assert len(z) == len(grid)
        ref = m[(m.arm != a) & (m.seed != s)]
        for c in cols:
            preds = []
            inside = []
            for _, b in ref.groupby(["arm", "seed"]):
                b = b.sort_values(c)
                preds.append(np.interp(z[c], b[c], b.pct))
                inside.append(z[c].between(b[c].min(), b[c].max()))
            for k, y, yp, support in zip(
                z.step,
                z.pct,
                np.median(preds, axis=0),
                np.mean(inside, axis=0),
                strict=True,
            ):
                rec.append([a, s, k, c, y, yp, abs(y - yp), support])
    h = pd.DataFrame(
        rec,
        columns=[
            "arm",
            "seed",
            "step",
            "index",
            "actual",
            "predicted",
            "abs_error",
            "support",
        ],
    )
    h.to_csv(OUT / "phase_predictions.csv", index=False)
    scores = h.groupby(["arm", "seed", "index"]).abs_error.mean().unstack()
    scores.to_csv(OUT / "phase_scores.csv")
    print(scores.round(2).to_string())
    print("mean", scores.loc[arms].mean(), " median", scores.loc[arms].median())
    print(scores.groupby("arm").mean())
    keep = h.query('index=="gap" and support==1 and arm in @arms')[
        ["arm", "seed", "step"]
    ]
    robust = (
        h.merge(keep, on=["arm", "seed", "step"])
        .groupby(["arm", "seed", "index"])
        .abs_error.mean()
        .unstack()
    )
    robust.to_csv(OUT / "overlap.csv")
    print("overlap", len(keep), robust.mean())
    f, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, c, title in zip(
        axs,
        ["step", "gap", "relative"],
        [
            "Updates (k)",
            "Validation − training MSE",
            "Fraction of peak gap through 30k",
        ],
        strict=True,
    ):
        for i, a in enumerate(["W256", "Gauss", "Pair"]):
            b = all_models[all_models.arm == a].groupby("step")[[c, "pct"]].median()
            ax.plot(
                b[c] / (1000 if c == "step" else 1),
                b.pct,
                ".-",
                color=COL[i],
                label=["GMM", "Gaussian", "Bimodal coordinates"][i],
                ms=4,
            )
        ax.set_xlabel(title)
    axs[0].set_ylabel("Strong training neighbors (%)")
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    finish(
        f,
        "boundary",
        "When the population changes   /   W = N = 256   ·   Right panel uses future observations",
    )
    f, axs = plt.subplots(1, 3, figsize=(13, 4))
    labels = ["W128", "W256", "W384", "Half middle", "Half + correction"]
    for ax, c, title in zip(
        axs,
        ["step", "scaled", "gap"],
        ["Training updates (k)", "Updates × W / N (k)", "Validation − training MSE"],
        strict=True,
    ):
        for i, a in enumerate(arms):
            b = m[m.arm == a].groupby("step")[[c, "pct"]].median()
            ax.plot(
                b[c] / (1 if c == "gap" else 1000),
                b.pct,
                ".-",
                lw=1.8,
                c=COL[i],
                label=labels[i],
                ms=3,
            )
        ax.set_xlabel(title)
        ax.set_title(f"Held-out MAE   {scores.loc[arms][c].mean():.1f} pp", fontsize=11)
    axs[0].set_ylabel("Strong training neighbors (%)")
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    finish(
        f,
        "phase",
        "What tracks memorization?    /    Five training conditions, one GMM population per seed",
    )


if __name__ == "__main__":
    bridge()
    phase()
