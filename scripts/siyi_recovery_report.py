"""Summarize complete loss-certified pairs and retain unconfirmed recovery."""

import json
import sys

import numpy as np
import pandas as pd

from scripts.siyi_loss import DEST, check
from scripts.siyi_recovery import ARMS, ROOT, STEPS


def time_to(t, ok, rule):
    t = np.asarray(t)
    ok = np.array(ok, dtype=bool)
    if rule == "first":
        hit = ok
    elif rule == "three":
        hit = ok[:-2] & ok[1:-1] & ok[2:]
    elif rule == "sustained":
        hit = np.logical_and.accumulate(ok[::-1])[::-1][:-2]
    else:
        raise ValueError(rule)
    indices = np.flatnonzero(hit)
    return t[indices[0]] if len(indices) else np.nan


def summary(z):
    t = z.step
    result = {}
    for metric, limit in [("spec", 0.2), ("cov", 0.3)]:
        for rule in ("first", "three", "sustained"):
            result[f"{metric}_{rule}"] = time_to(t, z[metric] <= limit, rule)
        for value in (limit - 0.1, limit, limit + 0.1):
            result[f"{metric}_{round(value * 100)}"] = time_to(
                t, z[metric] <= value, "three"
            )
        result[f"{metric}_pass"] = bool(z[metric].iloc[-1] <= limit)
    result["both_three"] = time_to(t, (z.spec <= 0.20) & (z["cov"] <= 0.30), "three")
    return result


def median_including_misses(v):
    if v.notna().sum() <= len(v) // 2:
        return np.nan
    return v.fillna(float("inf")).median()


def collect(partial=False):
    old = pd.read_csv(DEST / "results.csv")
    assert old.status.eq("converged").all() and len(old) == 78
    jobs = [(r.arm, r.seed, r.step) for r in old.itertuples()] + [
        (a, s, None) for a in ARMS for s in (401, 402, 403)
    ]
    rows = []
    curves = []
    losses = []
    for a, s, k in jobs:
        name = f"{a}_{s}"
        path = ROOT / "inference" / f"{name}.csv"
        if partial and not path.exists():
            continue
        z = pd.read_csv(path)
        assert (z.arm == a).all() and (z.seed == s).all()
        if k is None:
            folder = ROOT / "fresh" / name
            done = json.loads((folder / "done.json").read_text())
            k = done["step"]
            init = json.loads((folder / "start.json").read_text())
            assert init["optimizer_entries"] == 0
            if init["dim"] == 64:
                base = json.loads(
                    (ROOT.parent / "siyi_scale" / f"A0_{s}" / "start.json").read_text()
                )
                assert init["init"] == base["initial"]
            v = pd.read_csv(folder / "validation.csv")
            train = pd.read_csv(folder / "train.csv")
            d = check(train, v)
            assert d["status"] == done["status"] and np.isclose(
                d["score"], done["score"]
            )
            status = d["status"]
            score = d["score"]
            match = v.merge(z, on="step")
            np.testing.assert_allclose(match.mse_x, match.mse_y, rtol=1e-5, atol=1e-7)
        else:
            folder = DEST / "original" / name
            v = pd.read_csv(folder / "validation.csv")
            train = pd.read_csv(folder / "train.csv")
            status = "converged"
            score = old[(old.arm == a) & (old.seed == s)].score.iloc[0]
        v = v[(v.step <= 10000) & (v.step % 1000 == 0)]
        assert len(v) == 11
        losses.append(v[["step", "loss"]].assign(arm=a, seed=s, kind="validation"))
        losses.append(train[train.step <= 10000].assign(arm=a, seed=s, kind="train"))
        curves.append(z)
        common = z[z.step <= 10000]
        assert common.step.tolist() == list(STEPS)
        assert np.isfinite(z.iloc[:, 1:]).all().all()
        ref = v.loss.iloc[-3:].mean()
        record = {
            "arm": a,
            "seed": s,
            "eligible": status == "converged",
            "status": status,
            "stop": k,
            "score": score,
            "last_inference": z.step.max(),
            "ref": ref,
        }
        for tol in [1, 2, 5]:
            record[f"t{tol}"] = time_to(
                v.step, v.loss <= ref * (1 + tol / 100), "sustained"
            )
        for key in ["mse", "risk", "spec", "cov", "oracle_cov", "oracle_spec"]:
            record[key] = common[key].iloc[-1]
        record.update(summary(common))
        record.update({"extended_" + key: value for key, value in summary(z).items()})
        rows.append(record)
    scores = pd.DataFrame(rows)
    if partial:
        print("available", len(scores))
    else:
        assert len(scores) == 78 + 3 * len(ARMS)
        scores.to_csv(ROOT / "by_seed.csv", index=False)
        pd.concat(curves).to_csv(ROOT / "curves.csv", index=False)
        pd.concat(losses).to_csv(ROOT / "losses.csv", index=False)
    groups = []
    for (arm, extra), g in scores.groupby(["arm", scores.seed > 403]):
        if len(g) != 3 or not g.eligible.all():
            continue
        record = {"arm": arm, "cohort": "additional" if extra else "main", "n": len(g)}
        for col in [
            "t1",
            "t2",
            "t5",
            "spec",
            "cov",
            "mse",
            "risk",
            "oracle_spec",
            "oracle_cov",
            "spec_three",
            "cov_three",
            "both_three",
            "spec_first",
            "cov_first",
            "spec_sustained",
            "cov_sustained",
        ]:
            record[col] = median_including_misses(g[col])
        for col in (
            "spec_three",
            "cov_three",
            "both_three",
            "spec_first",
            "cov_first",
            "spec_sustained",
            "cov_sustained",
            "spec_10",
            "spec_30",
            "cov_20",
            "cov_40",
            "extended_spec_three",
            "extended_cov_three",
        ):
            record["n_" + col] = g[col].notna().sum()
        record["n_cov_pass"] = sum(g.cov_pass)
        record["n_spec_pass"] = sum(g.spec_pass)
        groups.append(record)
    report = pd.DataFrame(groups)
    if not partial:
        report.to_csv(ROOT / "groups.csv", index=False)
    print(
        report[report.cohort == "main"][
            [
                "arm",
                "t1",
                "mse",
                "risk",
                "spec",
                "cov",
                "spec_three",
                "cov_three",
                "n_spec_three",
                "n_cov_three",
                "n_both_three",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    collect("--partial" in sys.argv)
