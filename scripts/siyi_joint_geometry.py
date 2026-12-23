"""Additional pair, matched population covariance. No classification labels."""

import json

import matplotlib.pyplot as plt
import pandas as pd
import torch

from scripts.siyi_joint_report import COLORS, LABELS, events, plot, save
from scripts.siyi_joint_train import EXTRA, ROOT, SEEDS, setup
from scripts.siyi_loss import check

if __name__ == "__main__":
    rows = []
    measure = []
    loss = []
    for seed in SEEDS:
        models = [setup(a, seed)[1] for a in EXTRA]
        torch.testing.assert_close(models[0].Sigma, models[1].Sigma)
        for a in EXTRA:
            path = ROOT / f"{a}_{seed}"
            info = json.loads((path / "done.json").read_text())
            t, v = [
                pd.read_csv(path / (name + ".csv")) for name in ["train", "validation"]
            ]
            v = v.query("step>0 and step%500==0").copy()
            v["train"] = t.loss.to_numpy().reshape(-1, 5).mean(1)
            loss.append(v.assign(arm=a, seed=seed))
            assert abs(check(t, v)["score"] - info["score"]) < 1e-9
            m = pd.read_csv(path / "mem30.csv")
            assert m.step.max() == info["step"] and m.copy_calibration_pass.all()
            m["pct"] = m.strong * 100
            m["val"] = m[[f"val{i}" for i in range(1, 11)]].mean(axis=1)
            measure.append(m)
            rows.append(
                {
                    **info,
                    **events(m, 500),
                    "pass_half": info["score"] < 0.005,
                    "pass_three": info["score"] < 0.03,
                }
            )
    df = pd.DataFrame(rows)
    assert df.groupby("seed").init.nunique().eq(1).all()
    df.to_csv(ROOT / "geometry.csv", index=False)
    print(
        df[
            ["arm", "seed", "status", "step", "score", "t1", "t5", "t10", "t50", "t90"]
        ].to_string()
    )
    d = pd.concat(measure)
    print(
        d.query("step in [5000,10000,20000,30000]")
        .groupby(["arm", "step"])[["pct", "alt", "val", "mmd"]]
        .median()
    )
    LABELS.update(Gauss="Gaussian", Pair="Bimodal coordinates")
    COLORS.update(Gauss="#1762BD", Pair="#C55320")
    f, ax = plt.subplots(1, 3, figsize=(13, 4))
    for axis, key, title in zip(
        ax,
        ["train", "loss", "pct"],
        ["Training MSE", "Validation MSE", "Strong training neighbors (%)"],
        strict=True,
    ):
        plot(
            axis,
            d if key == "pct" else pd.concat(loss),
            EXTRA,
            key,
            title,
            limit=df.step.min(),
        )
    ax[0].legend(frameon=False)
    save(f, "Matched covariance   /   Direct x₀,  N = W = 256", "geometry")
