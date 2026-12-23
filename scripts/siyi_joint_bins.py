"""Compare bin-specific class readout changes on the same training seeds."""

import matplotlib.pyplot as plt

from scripts.siyi_joint_report import COLORS, ROOT, read, save

if __name__ == "__main__":
    p = read("probe")
    p["gain"] = (p.acc - p.raw) * 100
    q = p.query("step in [2000,30000]").pivot(
        index=["arm", "seed", "bin", "layer"], columns="step", values="gain"
    )
    q["change"] = q[30000] - q[2000]
    q.to_csv(ROOT / "bin_changes.csv")
    print(q.groupby(["arm", "layer", "bin"]).change.median().unstack().round(2))
    f, axes = plt.subplots(1, 2, figsize=(9, 4))
    for i, layer in enumerate(["block2", "last"]):
        ax = axes[i]
        for a, n in [("W256", "256"), ("LargeN", "5,000")]:
            t = (
                q.reset_index()
                .query("arm==@a and layer==@layer")
                .groupby("bin")
                .change.agg(["median", "min", "max"])
            )
            ax.errorbar(
                t.index + (-0.06 if a == "W256" else 0.06),
                t["median"],
                yerr=[t["median"] - t["min"], t["max"] - t["median"]],
                fmt="o",
                capsize=4,
                color=COLORS[a],
                label=f"N = {n}",
            )
        ax.set_xticks([2, 5, 6, 7, 8])
        ax.axhline(0, c="gray", lw=1)
        ax.set_xlabel("Evaluation noise bin")
        ax.set_title(["Block 2", "Pre-readout"][i])
        ax.grid(alpha=0.15)
        ax.set_ylim(-5, 11)
    axes[0].set_ylabel("Change in accuracy (pp)")
    axes[0].legend(frameon=False)
    save(f, "Same models   /   Change from 2k to 30k updates", "bins")
