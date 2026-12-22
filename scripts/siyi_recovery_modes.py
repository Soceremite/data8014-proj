"""Geometric first passage on archived 2048-draw mode traces, with all exclusions."""

import numpy as np
import pandas as pd

from scripts.siyi_recovery import ROOT


def main():
    rec = []
    for arm in ["I", "IE", "M", "ME", "A0", "A0E", "S", "SE"]:
        for seed in [401, 402, 403]:
            z = np.load(ROOT.parent / "siyi_scale" / f"{arm}_{seed}" / "variances.npz")
            keep = z["step"] <= 10000
            times = z["step"][keep]
            var = z["variance"][keep]
            for i, lam in enumerate(z["lam"]):
                v = var[:, i]
                ratio = v[0] / lam
                hit = times[v >= np.sqrt(v[0] * lam)]
                eligible = ratio < 0.5
                rec.append(
                    [
                        arm,
                        seed,
                        i + 1,
                        lam,
                        ratio,
                        eligible,
                        hit[0] if eligible and len(hit) else np.nan,
                    ]
                )
    z = pd.DataFrame(
        rec, columns=["arm", "seed", "mode", "lam", "init_ratio", "eligible", "time"]
    )
    z.to_csv(ROOT / "modes.csv", index=False)
    records = []
    for (a, s), g in z.groupby(["arm", "seed"]):
        valid = g.dropna()
        slope = np.nan
        if len(valid) > 2 and valid.lam.nunique() > 1:
            slope = np.polyfit(np.log(valid.lam), np.log(valid.time), 1)[0]
        records.append(
            [
                a,
                s,
                64 - g.eligible.sum(),
                g.eligible.sum() - len(valid),
                len(valid),
                slope,
                valid[valid["mode"] <= 4].time.median(),
                valid[valid["mode"] > 32].time.median(),
            ]
        )
    m = pd.DataFrame(
        records,
        columns=[
            "arm",
            "seed",
            "initial_excluded",
            "uncrossed",
            "observed",
            "slope",
            "head",
            "tail",
        ],
    )
    m.to_csv(ROOT / "mode_summary.csv", index=False)
    print(m.groupby("arm").median().round(3))


if __name__ == "__main__":
    main()
