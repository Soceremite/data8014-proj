"""Build the four vector figures from the compact confirmation tables."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/confirmation"
TEAL, ORANGE, NAVY = "#007D76", "#C4561A", "#192D46"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.8, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#9DADBA", "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "xtick.major.size": 2,
    "ytick.major.size": 0, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def finish(fig, name):
    dest = ROOT / "results/figs"
    dest.mkdir(exist_ok=True)
    path = dest / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=.04, metadata={"CreationDate": None})
    fig.savefig(dest / f"{name}.png", bbox_inches="tight", pad_inches=.04, dpi=300)
    shutil.copyfile(path, ROOT / "paper/figs" / path.name)
    plt.close(fig)


def timing():
    d = pd.read_csv(ROOT / "results/shift_a_exp1_confirm_val_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.1), layout="constrained")
    for ax, dist, title in zip(axes, ["gauss", "nongauss"], ["Gaussian", "Matched non-Gaussian"]):
        for i, cond in enumerate(["m1_adam", "m3_edm", "m4_edm"]):
            r = d[d.condition == f"exp1_{dist}_{cond}"]
            for field, off, c, label in [("1_4", .17, TEAL, "Modes 1–4"), ("33_64", -.17, ORANGE, "33–64")]:
                x = r[f"tau50_band_{field}"]
                ax.barh(2 - i + off, x.mean(), height=.28, color=c, label=label if not i else None)
                ax.text(x.mean() + 2, 2 - i + off, f"{x.mean():.0f}", va="center", fontsize=8)
        ax.set(yticks=[0, 1, 2], yticklabels=["M4 split", "M3 shared", "M1 linear"], xlim=(0, 100),
               xlabel="Mean updates to halve error", title=title)
        ax.grid(axis="x", color="#DCE3E6", linewidth=.5)
        ax.set_axisbelow(True)
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    finish(fig, "acquisition")


def interventions():
    d = pd.read_csv(DATA / "val_target/outcomes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), layout="constrained")
    for ax, dist, title in zip(axes, ["gauss", "nongauss"], ["Gaussian", "Matched non-Gaussian"]):
        for i, iv in enumerate(["edm", "min_snr_5", "q_low_edm", "qw_control_edm"]):
            r = d[d.run == f"{dist}_m3_{iv}"]
            for field, off, c, label in [("1_4", .14, TEAL, "Modes 1–4"), ("33_64", -.14, ORANGE, "33–64")]:
                x = r[f"tau50_band_{field}"]
                ax.scatter(x, 3 - i + off + np.linspace(-.075, .075, len(x)), s=12, alpha=.48, color=c)
                ax.plot(x.mean(), 3 - i + off, "D", ms=5, color=c, markeredgewidth=.4,
                        markeredgecolor="white", label=label if not i else None)
        ax.set(yticks=range(4), yticklabels=["Matched qw", "Low noise", "Min-SNR", "EDM"],
               xlabel="Updates to halve error", title=title)
        ax.set_xlim(0, 315)
        ax.grid(axis="x", color="#DCE3E6", linewidth=.5)
        ax.set_axisbelow(True)
    axes[1].legend(frameon=False, loc="upper right", fontsize=8, handletextpad=0.3)
    finish(fig, "interventions")


def phase():
    p = pd.read_csv(DATA / "pilot/pilot_phase_remote.csv")
    d = pd.read_csv(DATA / "val_target/outcomes.csv")
    p = p[p.dist == "NonGauss-4thPair"]
    d = d[(d.module == "exp4") & (d.dist == "NonGauss-4thPair")]
    fig, axes = plt.subplots(1, 4, figsize=(7.45, 2.18), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.06)
    cmap = LinearSegmentedColormap.from_list("times", ["#00665E", "#C1E5DB"]).with_extremes(bad="#EDF0F4")
    panels = [
        ("tau_gen", "Generalization"),
        ("tau_over_candidate", r"Loss overfit ($\tau_{\mathrm{cand}}$)"),
        ("tau_over", r"Probe-gated ($\tau_{\mathrm{over}}$)"),
        ("tau_mem", r"Copying ($\tau_{\mathrm{mem}}$)"),
    ]
    for ax_i, (ax, (col, label)) in enumerate(zip(axes, panels)):
        grid = p.pivot(index="width", columns="n", values=col).sort_index().sort_index(axis=1) / 1000
        ax.imshow(grid.values, cmap=cmap, vmin=0, vmax=30, origin="lower", aspect="auto")
        for i, w in enumerate(grid.index):
            for j, n in enumerate(grid.columns):
                val = grid.iloc[i, j]
                text = "–" if pd.isna(val) else f"{val:g}"
                block = d[(d.width == w) & (d.n == n)]
                if len(block):
                    text += f"\n({block[col].count()}/5)"
                ax.text(j, i, text, ha="center", va="center", linespacing=1.0, fontsize=6.4,
                        color="white" if (pd.notna(val) and val < 16) else NAVY)
        ax.set(xticks=range(6), xticklabels=["128", "256", "512", "1k", "5k", "∞"],
               yticks=range(4), yticklabels=["64", "128", "256", "512"] if ax_i == 0 else [],
               xlabel="Training examples", title=label)
        ax.title.set_fontsize(7.6)
        ax.tick_params(axis="both", labelsize=7.2, length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("Width")
    finish(fig, "phase")


def forecast():
    s = pd.read_csv(DATA / "test/per_seed.csv")
    s = s[s.comparator.isin(["baseline3", "baseline3b"]) & s.horizon.isin([2000, 5000])]
    pr = pd.read_csv(DATA / "test/per_run.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.55), layout="constrained")
    mag_specs = [
        ("exp3", "1a", 2000, "baseline3", "Exp. 3 path"),
        ("exp3", "1b", 2000, "baseline3b", "Exp. 3 fork"),
        ("exp4", "1a", 2000, "baseline3", "Exp. 4 path"),
        ("cifar", "1a", 5000, "baseline3", "CIFAR path"),
        ("cifar", "1b", 5000, "baseline3b", "CIFAR fork"),
    ]
    risk_specs = [
        ("exp3", "2", "Exp. 3"),
        ("exp4", "2", "Exp. 4"),
        ("cifar", "2", "CIFAR-10"),
    ]

    # Panel 1: Pre-registered Magnitude RMSE (log scale)
    ax0 = axes[0]
    for i, (module, task, _, _, _) in enumerate(mag_specs):
        data = s[(s.module == module) & (s.task == task)]
        for key, off, color, lbl in [("jvp", .12, ORANGE, "JVP"), ("reference", -.12, TEAL, "Local trend (3/3b)")]:
            x = data[key].dropna()
            if len(x):
                ax0.plot([x.min(), x.max()], [i + off] * 2, lw=1.2, color=color)
                ax0.scatter(x, i + off + np.linspace(-.05, .05, len(x)), color=color, s=13,
                            alpha=.78, label=lbl if i == 0 else None)
    ax0.set(yticks=range(len(mag_specs)), yticklabels=[r[-1] for r in mag_specs],
            xscale="log", xlabel="RMSE of log change  ↓", title="Magnitude (primary)")
    ax0.invert_yaxis()
    ax0.grid(axis="x", color="#DCE3E6", linewidth=.5)
    ax0.set_axisbelow(True)
    ax0.margins(y=.14)

    # Panel 2: Secondary Ordering Spearman rho
    ax1 = axes[1]
    for i, (module, task, h, ref, _) in enumerate(mag_specs):
        sub = pr[(pr.module == module) & (pr.task == task) & (pr.horizon == h) & (pr.predictor.isin(["jvp", ref]))]
        piv = sub.pivot(index=["seed", "run"], columns="predictor", values="spearman").dropna()
        sm = piv.groupby("seed").mean()
        for key, off, color in [("jvp", .12, ORANGE), (ref, -.12, TEAL)]:
            x = sm[key].dropna()
            if len(x):
                ax1.plot([x.min(), x.max()], [i + off] * 2, lw=1.2, color=color)
                ax1.scatter(x, i + off + np.linspace(-.05, .05, len(x)), color=color, s=13, alpha=.78)
    ax1.set(yticks=range(len(mag_specs)), yticklabels=[], xlim=(-0.2, 0.72),
            xlabel="Spearman ρ  ↑", title="Ordering (secondary)")
    ax1.axvline(0.0, ls=":", color=NAVY, lw=.8)
    ax1.invert_yaxis()
    ax1.grid(axis="x", color="#DCE3E6", linewidth=.5)
    ax1.set_axisbelow(True)
    ax1.margins(y=.14)

    # Panel 3: Pre-registered Risk-increase AUROC
    ax2 = axes[2]
    for i, (module, task, _) in enumerate(risk_specs):
        data = s[(s.module == module) & (s.task == task)]
        for key, off, color in [("jvp", .12, ORANGE), ("reference", -.12, TEAL)]:
            x = data[key].dropna()
            if len(x):
                ax2.plot([x.min(), x.max()], [i + off] * 2, lw=1.2, color=color)
                ax2.scatter(x, i + off + np.linspace(-.05, .05, len(x)), color=color, s=13, alpha=.78)
    ax2.set(yticks=range(len(risk_specs)), yticklabels=[r[-1] for r in risk_specs],
            xlim=(0.25, 1.02), xlabel="AUROC  ↑", title="Risk increase (primary)")
    ax2.axvline(0.5, ls=":", color=NAVY, lw=.8)
    ax2.invert_yaxis()
    ax2.grid(axis="x", color="#DCE3E6", linewidth=.5)
    ax2.set_axisbelow(True)
    ax2.margins(y=.22)

    handles, labels_leg = ax0.get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="outside lower center", ncol=2, frameon=False, fontsize=8.3)
    finish(fig, "forecast")


if __name__ == "__main__":
    timing()
    interventions()
    phase()
    forecast()
