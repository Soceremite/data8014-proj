"""Native loss, common denoising task, and two distribution recovery summaries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.siyi_recovery import ROOT

PAGES = {
    "geometry": [
        ("Spectrum   ·   direct x₀", ["I", "M", "A0", "S"]),
        ("Spectrum   ·   EDM", ["IE", "ME", "A0E", "SE"]),
        ("Data scale   ·   fixed σ", ["Half", "A0", "Scale2"]),
        ("Data and σ scaled together", ["HalfMatch", "A0", "Match2"]),
    ],
    "structure": [
        ("Dimension   ·   isotropic", ["D32", "I", "D128"]),
        ("Signal rank   ·   D = 64", ["R8", "R16"]),
        ("Matched covariance", ["A0", "AN"]),
        ("Gaussian mixture", ["G0", "G1"]),
    ],
    "schedules": [
        ("Noise schedule   ·   VE", ["A0", "Linear", "Cosine", "LogNormal"]),
        ("Fixed sampling preference", ["A0", "Low", "High"]),
        ("Importance correction", ["A0", "LowIS", "HighIS"]),
    ],
    "curriculum": [
        ("Order   ·   direct x₀", ["A0", "AH", "AL"]),
        ("Order   ·   EDM", ["A0E", "EH", "EL"]),
    ],
    "targets": [
        ("Native objectives", ["A0", "A0E", "Eps", "V"]),
        ("Equal x₀ error weighting", ["A0", "EpsX", "VX", "Out"]),
        ("Ablation   ·   standard spectrum", ["A0", "Skip", "Out", "A0E"]),
        ("Weight only", ["A0", "Weight", "A0E"]),
    ],
    "skip": [
        ("Flat spectrum", ["I", "ISkip", "IE"]),
        ("Steep spectrum", ["S", "SSkip", "SE"]),
    ],
    "size": [
        ("Training set size", ["N1", "A0", "N20", "Online"]),
        ("Width and LayerNorm", ["A0", "Wide", "NoNorm"]),
        ("More data and capacity", ["N20", "Large"]),
        ("Flat spectrum   ·   EDM", ["IE", "IE20"]),
    ],
}
labels = {
    "A0": "x₀ / exp",
    "A0E": "EDM",
    "I": "Flat",
    "IE": "Flat EDM",
    "M": "Mild",
    "ME": "Mild EDM",
    "S": "Steep",
    "SE": "Steep EDM",
    "Linear": "Linear σ",
    "Cosine": "Cosine σ",
    "LowIS": "Low + IS",
    "HighIS": "High + IS",
    "AH": "High first",
    "AL": "Low first",
    "EH": "High first",
    "EL": "Low first",
    "Eps": "ε",
    "V": "v",
    "EpsX": "ε → x₀",
    "VX": "v → x₀",
    "Out": "EDM, MSE",
    "Skip": "Skip only",
    "Weight": "Weight only",
    "ISkip": "Skip only",
    "SSkip": "Skip only",
    "Scale2": "×2",
    "Half": "×0.5",
    "Match2": "×2 both",
    "HalfMatch": "×0.5 both",
}
col = ["#185ede", "#ec611a", "#008978", "#8933ba"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "font.size": 9,
        "axes.labelcolor": "#435167",
        "text.color": "#142438",
        "axes.titlecolor": "#132744",
        "xtick.color": "#54657d",
        "ytick.color": "#54657d",
    }
)


def draw():
    out = ROOT / "plots"
    out.mkdir(exist_ok=True)
    z = pd.read_csv(ROOT / "curves.csv")
    z = z[(z.step <= 10000) & (z.seed <= 403)]
    v = pd.read_csv(ROOT / "losses.csv").query(
        "kind=='validation' and seed<=403 and step>0"
    )
    ok = set(pd.read_csv(ROOT / "groups.csv").query("cohort=='main'").arm)
    for page, rows in PAGES.items():
        f, axes = plt.subplots(
            len(rows), 4, figsize=(15, 2.8 * len(rows) + 1.5), squeeze=False
        )
        f.subplots_adjust(
            left=0.057,
            right=0.976,
            top=1 - 0.82 / f.get_figheight(),
            bottom=1.03 / f.get_figheight(),
            wspace=0.26,
            hspace=0.54,
        )
        f.text(
            0.028,
            1 - 0.32 / f.get_figheight(),
            "Optimization and recovery    /    " + page.title(),
            weight="bold",
            size=15,
        )
        for j, (title, arms) in enumerate(rows):
            for h, (metric, axis) in enumerate(
                zip(["loss", "risk", "spec", "cov"], axes[j])
            ):
                table = v if metric == "loss" else z[z.step > 0]
                for a, color in zip(arms, col):
                    m = table[table.arm == a].pivot(
                        index="step", columns="seed", values=metric
                    )
                    if m.empty:
                        continue
                    t = m.index / 1000
                    axis.plot(
                        t,
                        m.median(axis=1),
                        color=color,
                        lw=1.8,
                        marker="o",
                        ms=2.7,
                        label=labels.get(a, a) + (" *" if a not in ok else ""),
                        ls="-" if a in ok else "--",
                    )
                    if len(arms) <= 3:
                        axis.fill_between(
                            t, m.min(axis=1), m.max(axis=1), color=color, alpha=0.065
                        )
                axis.set_xscale("log")
                if metric != "loss" or (
                    v[v.arm.isin(arms)].loss.max() / v[v.arm.isin(arms)].loss.min() > 3
                ):
                    axis.set_yscale("log")
                if metric in ("cov", "spec"):
                    axis.axhline(
                        0.30 if metric == "cov" else 0.20, color="#5c6577", lw=1, ls=":"
                    )
                ticks = [1, 2, 4, 6, 10] if not h else [0.1, 0.4, 1, 2, 4, 10]
                axis.set_xticks(ticks, labels=list(map(str, ticks)))
                axis.minorticks_off()
                axis.grid(axis="y", alpha=0.18)
                if j == 0:
                    axis.set_title(
                        [
                            "Native validation loss",
                            "Excess x₀ MSE / scale²",
                            "Mean |log variance ratio|",
                            "Relative covariance error",
                        ][h],
                        loc="left",
                        weight="bold",
                        pad=13,
                    )
                if h == 0:
                    axis.text(
                        0.0, -0.24, title, transform=axis.transAxes, weight="bold"
                    )
                    axis.legend(
                        fontsize=7.4,
                        ncol=2,
                        frameon=True,
                        framealpha=0.78,
                        edgecolor="none",
                        loc="best",
                    )
        f.text(
            0.03,
            0.12 / f.get_figheight(),
            "Thousands of updates (log axis)   •   Median of seeds 401–403   •   Shading, where shown, spans seeds   •   Dotted = tolerance   •   * dashed = incomplete loss certification, diagnostic only",
            color="#435167",
        )
        f.savefig(out / f"{page}.png", dpi=140)
        plt.close(f)
    # All training traces including the expensive late extensions, no truncation.
    arms = sorted(p.name.rsplit("_", 1)[0] for p in (ROOT / "fresh").glob("*_401"))
    for i in range(0, len(arms), 6):
        nrow = min(3, (len(arms) - i + 1) // 2)
        fig, axes = plt.subplots(
            nrow, 2, figsize=(12, 3 * nrow), squeeze=False, layout="constrained"
        )
        for ax, a in zip(axes.flat, arms[i : i + 6]):
            for seed, c in zip(range(401, 404), col):
                folder = ROOT / "fresh" / f"{a}_{seed}"
                for key, ls in [("train", "-"), ("validation", "--")]:
                    x = pd.read_csv(folder / f"{key}.csv").query("step>0")
                    ax.plot(x.step / 1000, x.loss, ls, color=c, lw=0.85, alpha=0.62)
            ax.set(xscale="log", yscale="log", title=a + ("" if a in ok else " *"))
            ax.grid(alpha=0.15)
        for ax in list(axes.flat)[len(arms[i : i + 6]) :]:
            ax.axis("off")
        fig.suptitle(
            "All updates (thousands)   /   Training loss (solid) and validation loss (dashed)   /   * incomplete"
        )
        fig.savefig(out / f"full_{i // 6 + 1}.png", dpi=115)
        plt.close(fig)


if __name__ == "__main__":
    draw()
