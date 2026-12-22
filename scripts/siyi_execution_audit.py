"""Rebuild the evidence tables for the unified plan. No training or model changes."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.siyi_metrics import summarize

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "siyi_execution"
STEPS = np.arange(0, 1001, 10)


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.9g")


def convergence():
    source = ROOT / "siyi_convergence"
    curves = (
        pd.read_csv(source / "curves.csv")
        .set_index(["arm", "seed", "band", "step"])
        .sort_index()
    )
    bands = ["1-4", "5-16", "17-32", "33-64"]
    runs, pairs, series = [], [], {}
    for path in sorted((source / "raw").glob("*.npz")):
        arm, seed = path.stem.rsplit("_", 1)
        key = (arm, int(seed))
        with np.load(path) as raw:
            e = raw["error"].astype(float)
            b = raw["skip"].astype(float)
        assert e.shape == (101, 4, 10) and b.shape == (4, 10)
        err = e.mean(2)
        ref = b.mean(1)
        for i, band in enumerate(bands):
            old = curves.loc[(*key, band)]
            np.testing.assert_array_equal(old.index, STEPS)
            np.testing.assert_allclose(old.mse, err[:, i], rtol=1e-7)
            np.testing.assert_allclose(old.skip, ref[i], rtol=1e-7)
        by_bin = np.average(e, axis=1, weights=[4, 12, 16, 32])
        y = by_bin.mean(1)
        series[key] = y
        runs.append(
            {
                "arm": arm,
                "seed": int(seed),
                "k100": y[10],
                "k500": y[50],
                "k1000": y[-1],
                "mean_auc": np.trapezoid(y, STEPS) / 1000,
                "last5": y[-5:].mean(),
                "last5_bins9_10_share": by_bin[-5:, -2:].sum() / by_bin[-5:].sum(),
                "last5_bins1_8_mse": by_bin[-5:, :8].mean(),
            }
        )
        head, tail = [summarize(err[:, i], ref[i], STEPS) for i in (0, 3)]
        for metric in ("init50", "skip25", "skip50", "skip75", "stable50"):
            a, c = head[metric], tail[metric]
            outcome = (
                "incomplete"
                if not np.isfinite(a + c)
                else ("tie" if a == c else "head" if a < c else "tail")
            )
            pairs.append(
                {
                    "arm": arm,
                    "seed": int(seed),
                    "metric": metric,
                    "head_k": a,
                    "tail_k": c,
                    "earlier": outcome,
                }
            )
    assert len(runs) == 105 and len(curves) == 105 * 404
    save(pd.DataFrame(runs), "risk")
    order = pd.DataFrame(pairs)
    save(order, "order")
    print(pd.crosstab(order.metric, order.earlier))
    print(
        pd.DataFrame(runs)
        .groupby("arm")
        .median()
        .loc[["m3", "low_first", "high_first", "minsnr", "eps_matched", "x0_matched"]]
        .to_string()
    )
    return pd.DataFrame(series, index=STEPS)


def matched_endpoints():
    table = pd.read_csv(ROOT / "confirmation/val_target/outcomes.csv")
    data = table.query("module == 'exp3'").pivot(
        index="seed", columns="run", values="R_val"
    )
    assert data.shape == (5, 18) and data.notna().all().all()
    rows = []
    for dist in ("gauss", "nongauss", "gmm"):
        base = data[f"{dist}_m3_edm"]
        for arm in ("min_snr_5", "q_low_edm", "qw_control_edm"):
            test = data[f"{dist}_m3_{arm}"]
            rows.append(
                {
                    "dist": dist,
                    "arm": arm,
                    "edm": base.median(),
                    "alternative": test.median(),
                    "median_paired_delta": (test - base).median(),
                    "lower": int((test < base).sum()),
                    "pairs": len(test),
                }
            )
    frame = pd.DataFrame(rows)
    save(frame, "exp3")
    print(frame.to_string(index=False))


def transfer():
    rows = []
    for dist in ("gauss", "nongauss"):
        audit = json.loads(
            (ROOT / f"pilot_exp1_{dist}" / "exp2_probe_audit.json").read_text()
        )
        points = [r for r in audit["per_ckpt"] if r["step"] > 0]
        np.testing.assert_allclose(
            np.mean([r["offdiag_harm_frac"] for r in points]),
            audit["mean_offdiag_harm_frac"],
        )
        rows.extend(
            {
                "dist": dist,
                "step": r["step"],
                "positive_delta_fraction": r["offdiag_harm_frac"],
            }
            for r in points
        )
    save(pd.DataFrame(rows), "influence_sign")


def representations():
    table = pd.read_csv(ROOT / "ext_solutions/r1_rep_geometry_bins.csv")
    g = table.query("dist=='GMM-Cross' and model=='m3_shared'")
    peaks = []
    for col in ("Delta_R_05", "Delta_R_02"):
        for (seed, k), group in g.groupby(["seed", "step"]):
            y = group.set_index("bin")[col].sort_index()
            np.testing.assert_array_equal(y.index, np.arange(10))
            peaks.append(
                {
                    "seed": seed,
                    "step": k,
                    "score": col,
                    "peak_bin_1based": y.idxmax() + 1,
                    "peak": y.max(),
                    "advantage_over_endpoints": y.max() - max(y.iloc[0], y.iloc[-1]),
                }
            )
    save(pd.DataFrame(peaks), "representation_peaks")
    return g.groupby(["step", "bin"]).Delta_R_05.mean().unstack()


def memorization():
    def load(name):
        frame = pd.read_csv(ROOT / f"confirmation/val_target/{name}.csv")
        return frame[frame.module == "exp4"]

    outcomes = load("outcomes")
    samples = load("samples")
    assert (samples.step == 30000).all()
    cols = [
        "run",
        "seed",
        "copy_rate",
        "copy_control_rate",
        "copy_unique_fraction",
        "copy_positive",
        "mmd2_multiscale_mean",
    ]
    m = outcomes.merge(samples[cols], on=["run", "seed"], validate="one_to_one")
    assert len(m) == len(outcomes) == len(samples) == 60
    m["lag"] = m.tau_mem - m.tau_over_candidate
    m["end_excess"] = m.copy_rate - m.copy_control_rate
    events = ["tau_gen", "tau_over_candidate", "tau_over", "tau_mem"]
    save(
        m[
            [
                "run",
                "seed",
                "dist",
                "n",
                "width",
                *events,
                "lag",
                *cols[2:],
                "end_excess",
            ]
        ],
        "events",
    )
    print(
        m[events].count(),
        "median paired lag",
        m.lag.median(),
        "end positives",
        m.copy_positive.sum(),
    )
    ext = pd.read_csv(ROOT / "ext_solutions/r2_memorization_geometry.csv")
    keys = ["dist", "n", "width", "seed", "step"]
    vals = ["train_loss", "val_loss", "R_val", "snap_copy_rate"]
    assert (ext.groupby(keys)[vals].nunique(dropna=False) == 1).all().all()
    clean = ext[keys + vals].drop_duplicates()
    assert len(clean) == 480 and clean.snap_copy_rate.count() == 240
    save(clean, "global_history")
    return m


def figure(y, g, m):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axes.ravel()
    colors = ["#1464cb", "#cc5523", "#008474", "#7652ae"]
    for name, label, color in zip(
        ["m3", "high_first", "low_first", "minsnr"],
        ["EDM", "High first", "Low first", "Min-SNR"],
        colors,
    ):
        a.plot(STEPS, y[name].median(axis=1), label=label, color=color, lw=1.7)
    a.axvline(500, ls=":", color="#88929f")
    a.set(yscale="log", xlabel="Update", ylabel="Excess MSE per dimension")
    a.legend(ncol=2)
    for i, dist in enumerate(["gauss", "nongauss"]):
        t = pd.read_csv(OUT / "influence_sign.csv").query("dist==@dist")
        b.plot(
            t.step,
            t.positive_delta_fraction * 100,
            label=["Gaussian", "Non-Gaussian"][i],
            color=colors[i],
            marker=".",
            lw=1.6,
        )
    b.set(
        xscale="log",
        xlabel="Update (log scale)",
        ylabel="Off-diagonal loss increases (%)",
        ylim=(0, 100),
    )
    b.legend()
    for i, k in enumerate([0, 100, 1000, 30000]):
        c.plot(
            np.arange(1, 11),
            g.loc[k],
            label=f"Step {k:,}",
            color=colors[i],
            marker=".",
            lw=1.6,
        )
    c.set(xlabel="Noise bin (low to high)", ylabel="Coding-rate reduction (bits)")
    c.legend()
    for i, (col, label) in enumerate(
        [
            ("tau_over_candidate", "Loss signal"),
            ("tau_over", "With gradient check"),
            ("tau_mem", "Sustained copying"),
        ]
    ):
        steps = np.arange(0, 30001, 500)
        d.step(
            steps,
            [(m[col] <= k).sum() for k in steps],
            where="post",
            color=colors[i],
            label=label,
            lw=2,
        )
    d.set(
        xlabel="First qualifying update (retrospective)",
        ylabel="Runs out of 60",
        ylim=(0, 62),
    )
    d.legend()
    for ax, title in zip(
        axes.ravel(),
        [
            "A   Training schedule  /  5 paired seeds",
            "B   Virtual updates  /  2 pilot runs",
            "C   GMM hidden features  /  5 seeds",
            "D   Event counts  /  12 settings",
        ],
    ):
        ax.set_title(title, loc="left", pad=12, fontweight="bold", color="#142c49")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(OUT / "audit.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    matched_endpoints()
    data = convergence()
    transfer()
    figure(data, representations(), memorization())
